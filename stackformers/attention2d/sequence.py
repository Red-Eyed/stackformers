"""Rectangular spatial grids with absolute positions and packed layout metadata."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from stackformers.attention2d.layout import MortonOrder2d, pack_grid, unpack_grid
from stackformers.sequence import lengths_to_cu_seqlens

if TYPE_CHECKING:
    from collections.abc import Sequence

    from jaxtyping import Bool, Float, Int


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


class _FullGrid(NamedTuple):
    """Every stored slot belongs to a logical grid."""


class _MortonPadding(NamedTuple):
    """Logical extents and the reusable mask for their padded Morton storage."""

    logical_shapes: tuple[tuple[int, int], ...]
    invalid: Bool[Tensor, "nt"]


class PackedTensor2d(NamedTuple):
    """Rectangular grids packed by sample, with topology separate from absolute positions.

    Every slot inside a grid's extent is stored. Positions may be nonuniform.
    ``max_spatial_shape`` bounds dense conversion without reading device metadata.
    ``grid_shapes`` retains the known grid dimensions for reshape and export.
    ``window_size`` is the outer tile; (1, 1) is row-major. ``inner_windows``
    records any smaller contiguous tiles in generalized Morton order.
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
    inner_windows: tuple[tuple[int, int], ...] = ()
    padding: _FullGrid | _MortonPadding = _FullGrid()

    @classmethod
    def from_list(
        cls,
        grids: Sequence[Float[Tensor, "height width d"]],
        *,
        abs_positions: Sequence[Float[Tensor, "height width 2"]] | None = None,
    ) -> PackedTensor2d:
        """Pack rectangular grids by sample in row-major order."""
        _validate_grids(grids)
        return cls._pack_grids(grids, _positions(grids, abs_positions), (1, 1))

    @classmethod
    def _pack_grids(
        cls,
        grids: Sequence[Float[Tensor, "height width d"]],
        positions: Sequence[Float[Tensor, "height width 2"]],
        window: tuple[int, int],
    ) -> PackedTensor2d:
        """Pack trusted grids in single-level rectangular window order."""
        aligned_positions = [_align_grid(position, window) for position in positions]
        grids = [_align_grid(grid, window) for grid in grids]
        points = [pack_grid(position, window) for position in aligned_positions]
        flattened = [pack_grid(grid, window) for grid in grids]
        packed_positions = points[0] if len(points) == 1 else torch.cat(points)
        values = flattened[0] if len(flattened) == 1 else torch.cat(flattened)
        shapes = tuple((grid.shape[0], grid.shape[1]) for grid in grids)
        return cls._from_flat(values, packed_positions, shapes, window)

    @classmethod
    def _from_flat(
        cls,
        values: Float[Tensor, "nt d"],
        positions: Float[Tensor, "nt 2"],
        grid_shapes: tuple[tuple[int, int], ...],
        window: tuple[int, int],
    ) -> PackedTensor2d:
        """Attach consistent layout metadata to trusted buffers without copying their values."""
        shapes = _extent_tensor(grid_shapes, values.device)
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
    ) -> PackedTensor2d:
        """Pack batched 2D data while retaining shape-derived grid dimensions."""
        positions = None if abs_positions is None else list(abs_positions.unbind(0))
        return cls.from_list(list(x.unbind(0)), abs_positions=positions)

    def _for_window(self, window: tuple[int, int]) -> PackedTensor2d:
        """Prepare a single window level when no shared Morton layout is in use."""
        if window == self.window_size and not self.inner_windows:
            return self
        return self._pack_grids(
            self.to_list(),
            self.with_features(self.abs_positions).to_list(),
            window,
        )

    def _for_morton_order(self, order: MortonOrder2d) -> PackedTensor2d:
        """Pack once for the encoder and mark only its temporary padding."""
        source = self._for_window((1, 1))
        wh, ww = order.levels[0]
        tile = self.spatial_shapes.new_tensor((wh, ww))
        tile_shapes = (self.spatial_shapes + tile - 1) // tile
        tile_count = sum(
            ((height + wh - 1) // wh) * ((width + ww - 1) // ww)
            for height, width in self.grid_shapes
        )
        boundaries = lengths_to_cu_seqlens(tile_shapes.prod(dim=1))
        owners, local = _sample_offsets(boundaries, tile_count)
        tile_columns = tile_shapes[owners, 1]
        origins = torch.stack((local // tile_columns * wh, local % tile_columns * ww), dim=-1)
        slots = order.pack(_grid_indices(wh, ww, self.x.device))
        grid_indices = (origins[:, None] + slots).flatten(0, 1)
        extents = self.spatial_shapes[owners, None]
        tiled_indices = grid_indices.reshape(tile_count, wh * ww, 2)
        invalid = (tiled_indices >= extents).any(dim=-1)
        rows, cols = tiled_indices.unbind(-1)
        locations = source.cu_seqlens[owners, None] + rows * extents[..., 1] + cols
        indices = locations.masked_fill(invalid, 0).flatten()
        invalid = invalid.flatten()
        shapes = tuple(
            (((h + wh - 1) // wh) * wh, ((w + ww - 1) // ww) * ww) for h, w in self.grid_shapes
        )
        height, width = self.max_spatial_shape
        return PackedTensor2d(
            source.x.index_select(0, indices).masked_fill(invalid[:, None], 0),
            boundaries * (wh * ww),
            (((height + wh - 1) // wh) * wh, ((width + ww - 1) // ww) * ww),
            tile_shapes * tile,
            grid_indices,
            source.abs_positions.index_select(0, indices).masked_fill(invalid[:, None], 0),
            shapes,
            (wh, ww),
            order.levels[1:],
            _MortonPadding(self.grid_shapes, invalid),
        )

    def _restore_morton_grids(self) -> PackedTensor2d:
        """Discard encoder-owned padding and restore the public logical grids."""
        if isinstance(self.padding, _FullGrid):
            return self
        shapes = self.padding.logical_shapes
        extents = _extent_tensor(shapes, self.x.device)
        counts = extents.prod(dim=1)
        boundaries = lengths_to_cu_seqlens(counts)
        owners, local = _sample_offsets(boundaries, sum(h * w for h, w in shapes))
        widths = extents[owners, 1]
        rows, cols = local // widths, local % widths
        wh, ww = self.window_size
        area = wh * ww
        tile_widths = self.spatial_shapes[owners, 1] // ww
        tiles = rows // wh * tile_widths + cols // ww
        order = MortonOrder2d((self.window_size, *self.inner_windows))
        slots = torch.arange(area, device=self.x.device).reshape(area, 1)
        inverse = order.unpack(slots, (wh, ww)).reshape(area)
        slot = inverse[rows % wh * ww + cols % ww]
        locations = self.cu_seqlens[owners] + tiles * area + slot
        return PackedTensor2d(
            self.x.index_select(0, locations),
            boundaries,
            (max(h for h, _ in shapes), max(w for _, w in shapes)),
            extents,
            torch.stack((rows, cols), dim=-1),
            self.abs_positions.index_select(0, locations),
            shapes,
        )

    def with_features(self, x: Float[Tensor, "nt d"]) -> PackedTensor2d:
        """Replace features at the same token count while borrowing existing grid metadata."""
        return PackedTensor2d(
            x,
            self.cu_seqlens,
            self.max_spatial_shape,
            self.spatial_shapes,
            self.grid_indices,
            self.abs_positions,
            self.grid_shapes,
            self.window_size,
            self.inner_windows,
            self.padding,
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
        if self.inner_windows:
            order = MortonOrder2d((self.window_size, *self.inner_windows))
            return [order.unpack(value, shape) for value, shape in zip(values, shapes, strict=True)]
        return [
            unpack_grid(value, shape, self.window_size)
            for value, shape in zip(values, shapes, strict=True)
        ]


def _sample_offsets(
    boundaries: Int[Tensor, "bp1"],
    count: int,
) -> tuple[Int[Tensor, "nt"], Int[Tensor, "nt"]]:
    """Label nonempty samples and number their tokens without reading device values."""
    starts = boundaries[:-1].long()
    changes = starts.new_zeros(count).scatter(0, starts, torch.ones_like(starts))
    owners = changes.cumsum(0) - 1
    local = torch.arange(count, device=boundaries.device) - starts[owners]
    return owners, local


def _extent_tensor(
    shapes: tuple[tuple[int, int], ...],
    device: torch.device,
) -> Int[Tensor, "b 2"]:
    """Preserve symbolic height and width when constructing tensor metadata."""
    if torch.compiler.is_compiling():
        dims = [
            torch.scalar_tensor(size, device=device, dtype=torch.int64)
            for shape in shapes
            for size in shape
        ]
        return torch.stack(dims).reshape(-1, 2)
    return torch.tensor(shapes, device=device, dtype=torch.int64)


def _grid_indices(height: int, width: int, device: torch.device) -> Int[Tensor, "height width 2"]:
    """Enumerate integer row-major topology independently of absolute coordinates."""
    rows, cols = torch.meshgrid(
        torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij"
    )
    return torch.stack((rows, cols), dim=-1)
