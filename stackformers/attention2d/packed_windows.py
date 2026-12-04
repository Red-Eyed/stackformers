"""Map packed spatial topology to independent packed one-dimensional window sequences."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import Tensor

from stackformers.attention2d.sequence import PackedTensor2d
from stackformers.sequence import PackedTensor, lengths_to_cu_seqlens

if TYPE_CHECKING:
    from collections.abc import Callable

    from jaxtyping import Int


class PackedWindows(NamedTuple):
    """Packed 1D windows retain original source slots and their bound spatial inverse."""

    tokens: PackedTensor
    merge: Callable[[PackedTensor], PackedTensor2d]


class _WindowGrid(NamedTuple):
    """Window topology is independent of absolute absolute coordinates."""

    shapes: Int[Tensor, "b 2"]
    offsets: Int[Tensor, "bp1"]
    owners: Int[Tensor, "windows"]


def _window_grid(input: PackedTensor2d, window: tuple[int, int]) -> _WindowGrid:
    """Enumerate every spatial window, including partially filled right and bottom edge windows."""
    shape = input.spatial_shapes
    wh, ww = window
    grid = torch.div(
        shape + shape.new_tensor([wh - 1, ww - 1]),
        shape.new_tensor([wh, ww]),
        rounding_mode="floor",
    )
    counts = grid.prod(dim=1)
    owners = torch.repeat_interleave(torch.arange(shape.shape[0], device=shape.device), counts)
    return _WindowGrid(grid, lengths_to_cu_seqlens(counts), owners)


def _source_indices(
    input: PackedTensor2d, window: tuple[int, int], grid: _WindowGrid
) -> tuple[Int[Tensor, "nt"], Int[Tensor, "nt"]]:
    """Derive window IDs and source slots from integer topology, never absolute coordinates."""
    owners = torch.repeat_interleave(
        torch.arange(input.spatial_shapes.shape[0], device=input.x.device),
        input.cu_seqlens.diff(),
        output_size=input.x.shape[0],
    )
    rows, cols = input.grid_indices.unbind(dim=-1)
    wh, ww = window
    windows = grid.offsets[owners] + (rows // wh) * grid.shapes[owners, 1] + cols // ww
    slots = (rows % wh) * ww + cols % ww
    return windows, slots


def _tile_merger(
    input: PackedTensor2d,
    grid: _WindowGrid,
    window: tuple[int, int],
    output_window: tuple[int, int],
) -> Callable[[PackedTensor], PackedTensor2d]:
    """Bind output query order to spatial tiles and preserve rectangular grid extents."""
    oh, ow = output_window
    shapes = grid.shapes * grid.shapes.new_tensor([oh, ow])
    dense_offsets = lengths_to_cu_seqlens(shapes.prod(dim=1))
    maximum = (
        ((input.max_spatial_shape[0] + window[0] - 1) // window[0]) * oh,
        ((input.max_spatial_shape[1] + window[1] - 1) // window[1]) * ow,
    )

    def merge(output: PackedTensor) -> PackedTensor2d:
        """Scatter complete output tiles into row-major rectangular grids."""
        window_ids = torch.repeat_interleave(
            torch.arange(grid.owners.shape[0], device=output.x.device),
            output.cu_seqlens.diff(),
            output_size=output.x.shape[0],
        )
        owners = grid.owners[window_ids]
        query_slots = (
            torch.arange(output.x.shape[0], device=output.x.device) - output.cu_seqlens[window_ids]
        )
        tiles = window_ids - grid.offsets[owners]
        rows = (tiles // grid.shapes[owners, 1]) * oh + query_slots // ow
        cols = (tiles % grid.shapes[owners, 1]) * ow + query_slots % ow
        destination = dense_offsets[owners] + rows * shapes[owners, 1] + cols
        values = torch.empty_like(output.x).index_copy_(0, destination, output.x)
        positions = torch.empty_like(output.abs_positions).index_copy_(
            0, destination, output.abs_positions
        )
        indices = torch.stack((rows, cols), dim=-1)
        indices = torch.empty_like(indices).index_copy_(0, destination, indices)
        return PackedTensor2d(
            values,
            dense_offsets,
            maximum,
            shapes,
            indices,
            positions,
        )

    return merge


def partition_packed_windows(
    input: PackedTensor2d, window: tuple[int, int], output_window: tuple[int, int], *, crop: bool
) -> PackedWindows:
    """Scatter rectangular grids into zero-aligned windows for existing packed attention."""
    grid = _window_grid(input, window)
    window_ids, slots = _source_indices(input, window, grid)
    area = window[0] * window[1]
    token_count = grid.owners.shape[0] * area
    source_indices = window_ids * area + slots
    values = input.x.new_zeros((token_count, input.x.shape[-1]))
    values.index_copy_(0, source_indices, input.x)
    positions = input.abs_positions.new_zeros((token_count, 2))
    positions.index_copy_(0, source_indices, input.abs_positions)
    boundaries = torch.arange(grid.owners.shape[0] + 1, device=input.x.device) * area
    tokens = PackedTensor(values, boundaries, area, positions)
    if not crop:
        return PackedWindows(tokens, _tile_merger(input, grid, window, output_window))

    def merge(output: PackedTensor) -> PackedTensor2d:
        """Gather original grid slots, discarding only synthetic window alignment tokens."""
        return input.with_features(output.x[source_indices])

    return PackedWindows(tokens, merge)
