"""Packed row-major spatial grids with validity and absolute coordinates."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
from einops import rearrange
from torch import Tensor

from stackformers.sequence import AllValid, lengths_to_cu_seqlens

if TYPE_CHECKING:
    from collections.abc import Sequence

    from jaxtyping import Bool, Float, Int


def _validate_grids(grids: Sequence[Float[Tensor, "height width d"]]) -> None:
    """Validate compatible nonempty spatial values at the public construction boundary."""
    if not grids:
        raise ValueError("at least one grid is required")
    first = grids[0]
    for grid in grids:
        if grid.ndim != 3 or min(grid.shape) <= 0:
            raise ValueError("grids must have nonempty shape [H, W, C]")
        if grid.shape[-1] != first.shape[-1]:
            raise ValueError("all grids must have the same channel dimension")
        if grid.dtype != first.dtype or grid.device != first.device:
            raise ValueError("all grids must have the same dtype and device")


def _pack_masks(
    grids: Sequence[Float[Tensor, "height width d"]],
    masks: Sequence[Bool[Tensor, "height width"]] | None,
) -> Bool[Tensor, "nt"]:
    """Infer validity from spatial extents unless the caller supplies interior exclusions."""
    if masks is None:
        count = sum(grid.shape[0] * grid.shape[1] for grid in grids)
        return torch.ones(count, dtype=torch.bool, device=grids[0].device)
    if len(masks) != len(grids):
        raise ValueError("masks must contain one validity grid per input grid")
    for grid, mask in zip(grids, masks, strict=True):
        if mask.dtype != torch.bool:
            raise TypeError("masks must have boolean dtype (True means valid)")
        if mask.shape != grid.shape[:2] or mask.device != grid.device:
            raise ValueError("each mask must match its grid's spatial shape and device")
    return torch.cat([rearrange(mask, "y x -> (y x)") for mask in masks])


def _regular_positions(grid: Float[Tensor, "height width d"]) -> Float[Tensor, "height width 2"]:
    """Generate row/column coordinates independently of the feature storage dtype."""
    rows = torch.arange(grid.shape[0], device=grid.device, dtype=torch.float32)
    cols = torch.arange(grid.shape[1], device=grid.device, dtype=torch.float32)
    y, x = torch.meshgrid(rows, cols, indexing="ij")
    return torch.stack((y, x), dim=-1)


def _pack_positions(
    grids: Sequence[Float[Tensor, "height width d"]],
    positions: Sequence[Float[Tensor, "height width 2"]] | None,
) -> Float[Tensor, "nt 2"]:
    """Validate supplied nonuniform coordinates or generate regular spatial coordinates."""
    if positions is None:
        positions = [_regular_positions(grid) for grid in grids]
    if len(positions) != len(grids):
        raise ValueError("abs_positions must contain one coordinate grid per input grid")
    for grid, position in zip(grids, positions, strict=True):
        if position.shape != (*grid.shape[:2], 2) or position.device != grid.device:
            raise ValueError("each coordinate grid must have shape [H, W, 2] on its grid's device")
        if not position.is_floating_point():
            raise TypeError("abs_positions must have floating point dtype")
        if position.dtype != positions[0].dtype:
            raise ValueError("all coordinate grids must have the same dtype")
    return torch.cat([rearrange(position, "y x c -> (y x) c") for position in positions])


class PaddedTensor2d(NamedTuple):
    """Dense spatial values with validity, physical coordinates, and per-grid extents.

    Direct construction trusts metadata. ``from_list`` validates external grids.
    ``AllValid`` asserts every stored slot is valid. Coordinates can be nonuniform;
    integer grid adjacency, rather than coordinate distances, defines windows.
    """

    x: Float[Tensor, "b height width d"]
    mask: Bool[Tensor, "b height width"] | AllValid
    abs_positions: Float[Tensor, "b height width 2"]
    spatial_shapes: Int[Tensor, "b 2"]

    @classmethod
    def from_list(
        cls,
        grids: Sequence[Float[Tensor, "height width d"]],
        *,
        masks: Sequence[Bool[Tensor, "height width"]] | None = None,
        abs_positions: Sequence[Float[Tensor, "height width 2"]] | None = None,
        padding_value: float = 0.0,
    ) -> PaddedTensor2d:
        """Right/bottom pad ragged grids, deriving validity and regular coordinates by default."""
        return PackedTensor2d.from_list(grids, masks=masks, abs_positions=abs_positions).to_padded(
            padding_value=padding_value
        )

    def to_padded(self) -> PaddedTensor2d:
        """Return this dense record unchanged, borrowing its original storage."""
        return self

    def to_packed(self) -> PackedTensor2d:
        """Remove invalid slots while retaining topology and physical coordinates."""
        valid = materialize_spatial_mask(self)
        indices = valid.nonzero()
        counts = valid.sum(dim=(1, 2))
        return PackedTensor2d(
            self.x[valid],
            lengths_to_cu_seqlens(counts),
            (self.x.shape[1], self.x.shape[2]),
            self.spatial_shapes,
            indices[:, 1:],
            self.abs_positions[valid],
        )

    def to_list(self) -> list[Float[Tensor, "height width d"]]:
        """Crop feature views to each grid's extent, retaining masked interior slots; eager-only."""
        shapes = self.spatial_shapes.tolist()
        return [self.x[index, :height, :width] for index, (height, width) in enumerate(shapes)]


class PackedTensor2d(NamedTuple):
    """Valid spatial tokens packed by grid, with topology separate from physical coordinates.

    ``grid_indices`` records integer row/column slots, including holes left by
    excluded tokens. ``abs_positions`` may be nonuniform. Every stored token is
    valid; empty grids have repeated boundaries. ``max_spatial_shape`` bounds the
    dense conversion without inspecting device metadata. Direct construction
    trusts metadata. Factories and conversions retain autograd history.
    """

    x: Float[Tensor, "nt d"]
    cu_seqlens: Int[Tensor, "bp1"]
    max_spatial_shape: tuple[int, int]
    spatial_shapes: Int[Tensor, "b 2"]
    grid_indices: Int[Tensor, "nt 2"]
    abs_positions: Float[Tensor, "nt 2"]

    @classmethod
    def from_list(
        cls,
        grids: Sequence[Float[Tensor, "height width d"]],
        *,
        masks: Sequence[Bool[Tensor, "height width"]] | None = None,
        abs_positions: Sequence[Float[Tensor, "height width 2"]] | None = None,
    ) -> PackedTensor2d:
        """Pack only valid tokens without allocating a shared padded spatial canvas.

        Optional masks exclude interior slots. Omitted positions become regular
        row/column coordinates. Original extents survive even for fully masked grids.
        """
        _validate_grids(grids)
        valid = _pack_masks(grids, masks)
        positions = _pack_positions(grids, abs_positions)
        shapes = torch.tensor(
            [grid.shape[:2] for grid in grids], device=grids[0].device, dtype=torch.int64
        )
        values = torch.cat([rearrange(grid, "y x d -> (y x) d") for grid in grids])
        indices = torch.cat([_grid_indices(grid) for grid in grids])
        counts = torch.stack(
            [
                valid_part.sum()
                for valid_part in valid.split([grid.shape[0] * grid.shape[1] for grid in grids])
            ]
        )
        maximum = (max(grid.shape[0] for grid in grids), max(grid.shape[1] for grid in grids))
        return cls(
            values[valid],
            lengths_to_cu_seqlens(counts),
            maximum,
            shapes,
            indices[valid],
            positions[valid],
        )

    def to_packed(self) -> PackedTensor2d:
        """Return this packed record unchanged, borrowing its original storage."""
        return self

    def to_padded(self, *, padding_value: float = 0.0) -> PaddedTensor2d:
        """Scatter valid slots into dense storage; excluded values and coordinates are padding."""
        batch = self.cu_seqlens.shape[0] - 1
        height, width = self.max_spatial_shape
        owners = torch.repeat_interleave(
            torch.arange(batch, device=self.x.device),
            self.cu_seqlens.diff(),
            output_size=self.x.shape[0],
        )
        rows, cols = self.grid_indices.unbind(dim=-1)
        values = self.x.new_full((batch, height, width, self.x.shape[-1]), padding_value)
        valid = torch.zeros((batch, height, width), dtype=torch.bool, device=self.x.device)
        positions = self.abs_positions.new_zeros((batch, height, width, 2))
        values[owners, rows, cols] = self.x
        valid[owners, rows, cols] = True
        positions[owners, rows, cols] = self.abs_positions
        return PaddedTensor2d(values, valid, positions, self.spatial_shapes)

    def to_list(self) -> list[Float[Tensor, "height width d"]]:
        """Restore cropped feature grids, filling excluded slots with zeros; eager-only."""
        return self.to_padded().to_list()


def _grid_indices(grid: Float[Tensor, "height width d"]) -> Int[Tensor, "tokens 2"]:
    """Enumerate integer row-major topology independently of physical coordinates."""
    local = torch.arange(grid.shape[0] * grid.shape[1], device=grid.device)
    return torch.stack((local // grid.shape[1], local % grid.shape[1]), dim=-1)


def materialize_spatial_mask(input: PaddedTensor2d) -> Bool[Tensor, "b height width"]:
    """Borrow tensor validity or materialize the explicit all-valid assertion."""
    match input.mask:
        case Tensor() as valid:
            return valid
        case AllValid():
            return torch.ones(input.x.shape[:3], dtype=torch.bool, device=input.x.device)
