"""Rectangular spatial grids with absolute positions and packed layout metadata."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from stackformers.attention2d.windows import pack_grid, unpack_grid, validate_window
from stackformers.sequence import lengths_to_cu_seqlens

if TYPE_CHECKING:
    from collections.abc import Sequence

    from jaxtyping import Float, Int


def _validate_grids(grids: Sequence[Float[Tensor, "height width d"]]) -> None:
    """Validate compatible nonempty spatial values at the public construction boundary."""
    if not grids:
        raise ValueError("at least one grid is required")
    first = grids[0]
    for grid in grids:
        if grid.ndim != 3 or any(size <= 0 for size in grid.shape):
            raise ValueError("grids must have nonempty shape [H, W, C]")
        if grid.shape[-1] != first.shape[-1]:
            raise ValueError("all grids must have the same channel dimension")
        if grid.dtype != first.dtype or grid.device != first.device:
            raise ValueError("all grids must have the same dtype and device")


def _regular_positions(grid: Float[Tensor, "height width d"]) -> Float[Tensor, "height width 2"]:
    """Generate row/column coordinates independently of the feature storage dtype."""
    rows = torch.arange(grid.shape[0], device=grid.device, dtype=torch.float32)
    cols = torch.arange(grid.shape[1], device=grid.device, dtype=torch.float32)
    y, x = torch.meshgrid(rows, cols, indexing="ij")
    return torch.stack((y, x), dim=-1)


def _positions(
    grids: Sequence[Float[Tensor, "height width d"]],
    positions: Sequence[Float[Tensor, "height width 2"]] | None,
) -> Sequence[Float[Tensor, "height width 2"]]:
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
    return positions


def _alignment(n: int | tuple[int, int]) -> tuple[int, int]:
    """Use one positive multiple for both axes or explicit per-axis multiples."""
    window = (n, n) if isinstance(n, int) else n
    validate_window(window)
    return window


def _align_grid(
    grid: Float[Tensor, "height width c"], window: tuple[int, int]
) -> Float[Tensor, "aligned_height aligned_width c"]:
    """Zero-pad only when required, preserving the order of every original slot."""
    if window == (1, 1):
        return grid
    height, width = grid.shape[:2]
    wh, ww = window
    pad_h = ((height + wh - 1) // wh) * wh - height
    pad_w = ((width + ww - 1) // ww) * ww - width
    if not torch.compiler.is_compiling() and pad_h == 0 and pad_w == 0:
        return grid
    return F.pad(grid, (0, 0, 0, pad_w, 0, pad_h))


class PackedTensor2d(NamedTuple):
    """Rectangular grids packed by sample, with topology separate from absolute positions.

    Every slot inside a grid's extent is stored. Positions may be nonuniform.
    ``max_spatial_shape`` bounds dense conversion without reading device metadata.
    ``grid_shapes`` retains the known grid dimensions for reshape and export.
    ``window_size`` records the rectangular storage order; (1, 1) is row-major.
    Factories keep it consistent with tensor metadata. Direct construction trusts
    metadata. Conversions retain autograd history.
    """

    x: Float[Tensor, "nt d"]
    cu_seqlens: Int[Tensor, "bp1"]
    max_spatial_shape: tuple[int, int]
    spatial_shapes: Int[Tensor, "b 2"]
    grid_indices: Int[Tensor, "nt 2"]
    abs_positions: Float[Tensor, "nt 2"]
    grid_shapes: tuple[tuple[int, int], ...]
    window_size: tuple[int, int] = (1, 1)

    @classmethod
    def from_list(
        cls,
        grids: Sequence[Float[Tensor, "height width d"]],
        *,
        abs_positions: Sequence[Float[Tensor, "height width 2"]] | None = None,
        alignment: int | tuple[int, int] = 1,
    ) -> PackedTensor2d:
        """Zero-align and pack rectangular windows using the requested alignment shape."""
        _validate_grids(grids)
        window = _alignment(alignment)
        aligned_positions = [
            _align_grid(position, window) for position in _positions(grids, abs_positions)
        ]
        grids = [_align_grid(grid, window) for grid in grids]
        points = [pack_grid(position, window) for position in aligned_positions]
        positions = points[0] if len(points) == 1 else torch.cat(points)
        flattened = [pack_grid(grid, window) for grid in grids]
        values = flattened[0] if len(flattened) == 1 else torch.cat(flattened)
        shapes = tuple((grid.shape[0], grid.shape[1]) for grid in grids)
        return cls._from_flat(values, positions, shapes, window)

    @classmethod
    def _from_flat(
        cls,
        values: Float[Tensor, "nt d"],
        positions: Float[Tensor, "nt 2"],
        grid_shapes: tuple[tuple[int, int], ...],
        window: tuple[int, int],
    ) -> PackedTensor2d:
        """Attach consistent layout metadata to trusted buffers without copying their values."""
        shapes = torch.tensor(grid_shapes, device=values.device, dtype=torch.int64)
        indices = [
            pack_grid(_grid_indices(height, width, values.device), window)
            for height, width in grid_shapes
        ]
        counts = shapes.prod(dim=1)
        maximum = (max(shape[0] for shape in grid_shapes), max(shape[1] for shape in grid_shapes))
        return cls(
            values,
            lengths_to_cu_seqlens(counts),
            maximum,
            shapes,
            indices[0] if len(indices) == 1 else torch.cat(indices),
            positions,
            grid_shapes,
            window,
        )

    @classmethod
    def from_tensor(
        cls,
        x: Float[Tensor, "b height width d"],
        *,
        abs_positions: Float[Tensor, "b height width 2"] | None = None,
        alignment: int | tuple[int, int] = 1,
    ) -> PackedTensor2d:
        """Pack batched 2D data while retaining shape-derived grid dimensions."""
        positions = None if abs_positions is None else list(abs_positions.unbind(0))
        return cls.from_list(list(x.unbind(0)), abs_positions=positions, alignment=alignment)

    def align(self, n: int | tuple[int, int]) -> PackedTensor2d:
        """Pad and pack rectangular windows; borrow matching prepared storage unchanged."""
        window = _alignment(n)
        if window == self.window_size:
            return self
        return self.from_list(
            self.to_list(),
            abs_positions=self.with_features(self.abs_positions).to_list(),
            alignment=window,
        )

    def with_features(self, x: Float[Tensor, "nt d"]) -> PackedTensor2d:
        """Replace features while borrowing grid metadata, including during graph capture."""
        return PackedTensor2d(
            x,
            self.cu_seqlens,
            self.max_spatial_shape,
            self.spatial_shapes,
            self.grid_indices,
            self.abs_positions,
            self.grid_shapes,
            self.window_size,
        )

    def to_packed(self) -> PackedTensor2d:
        """Return this packed record unchanged, borrowing its original storage."""
        return self

    def to_padded(self, *, padding_value: float = 0.0) -> Float[Tensor, "b height width d"]:
        """Pad rectangular grid views into a dense output tensor without index metadata."""
        height, width = self.max_spatial_shape
        return torch.stack(
            [
                F.pad(
                    grid,
                    (0, 0, 0, width - grid.shape[1], 0, height - grid.shape[0]),
                    value=padding_value,
                )
                for grid in self.to_list()
            ]
        )

    def to_list(self) -> list[Float[Tensor, "height width d"]]:
        """Restore rectangular grids from known window order without device metadata reads."""
        shapes = self.grid_shapes
        lengths = [height * width for height, width in shapes]
        values = self.x.split(lengths, dim=0)
        return [
            unpack_grid(value, shape, self.window_size)
            for value, shape in zip(values, shapes, strict=True)
        ]


def _grid_indices(height: int, width: int, device: torch.device) -> Int[Tensor, "height width 2"]:
    """Enumerate integer row-major topology independently of absolute coordinates."""
    local = torch.arange(height * width, device=device).reshape(height, width)
    return torch.stack((local // width, local % width), dim=-1)
