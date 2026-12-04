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
    source_slots: Int[Tensor, "nt"]
    merge: Callable[[PackedTensor], PackedTensor2d]


class _WindowGrid(NamedTuple):
    """Window topology is independent of physical absolute coordinates."""

    shapes: Int[Tensor, "b 2"]
    offsets: Int[Tensor, "bp1"]
    owners: Int[Tensor, "windows"]


def _window_grid(input: PackedTensor2d, window: tuple[int, int]) -> _WindowGrid:
    """Enumerate every spatial window, including windows whose source tokens are all absent."""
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
    """Derive window IDs and source slots from integer topology, never physical coordinates."""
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
    """Bind output query order to spatial tiles and preserve absent window validity."""
    oh, ow = output_window
    shapes = grid.shapes * grid.shapes.new_tensor([oh, ow])
    dense_offsets = lengths_to_cu_seqlens(shapes.prod(dim=1))
    maximum = (
        ((input.max_spatial_shape[0] + window[0] - 1) // window[0]) * oh,
        ((input.max_spatial_shape[1] + window[1] - 1) // window[1]) * ow,
    )

    def merge(output: PackedTensor) -> PackedTensor2d:
        """Order valid output queries by grid, row, and column; empty windows emit no tokens."""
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
        order = (dense_offsets[owners] + rows * shapes[owners, 1] + cols).argsort()
        counts = torch.zeros(
            shapes.shape[0], dtype=torch.int64, device=output.x.device
        ).scatter_add(0, owners, torch.ones_like(owners))
        indices = torch.stack((rows, cols), dim=-1)[order]
        return PackedTensor2d(
            output.x[order],
            lengths_to_cu_seqlens(counts),
            maximum,
            shapes,
            indices,
            output.abs_positions[order],
        )

    return merge


def partition_packed_windows(
    input: PackedTensor2d, window: tuple[int, int], output_window: tuple[int, int], *, crop: bool
) -> PackedWindows:
    """Reorder only valid tokens into packed windows without a padded spatial canvas."""
    grid = _window_grid(input, window)
    window_ids, slots = _source_indices(input, window, grid)
    order = (window_ids * (window[0] * window[1]) + slots).argsort()
    counts = torch.zeros(
        grid.owners.shape[0], dtype=torch.int64, device=input.x.device
    ).scatter_add(0, window_ids, torch.ones_like(window_ids))
    tokens = PackedTensor(
        input.x[order],
        lengths_to_cu_seqlens(counts),
        window[0] * window[1],
        input.abs_positions[order],
    )
    if not crop:
        return PackedWindows(tokens, slots[order], _tile_merger(input, grid, window, output_window))
    inverse = torch.empty_like(order)
    inverse.scatter_(0, order, torch.arange(order.shape[0], device=order.device))

    def merge(output: PackedTensor) -> PackedTensor2d:
        """Restore original valid-token order and preserve its exact spatial metadata."""
        return input._replace(x=output.x[inverse])

    return PackedWindows(tokens, slots[order], merge)
