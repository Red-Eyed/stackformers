"""Prepare existing packed attention inputs by rearranging grids with known dimensions."""

from collections.abc import Callable
from typing import NamedTuple

import torch
from torch import Tensor

from stackformers.attention2d.sequence import PackedTensor2d
from stackformers.attention2d.windows import partition_windows
from stackformers.sequence import PackedTensor


class PackedWindows(NamedTuple):
    """Existing packed 1D inputs and their exact per-grid spatial inverse."""

    tokens: PackedTensor
    merge: Callable[[PackedTensor], PackedTensor2d]


def partition_packed_windows(
    input: PackedTensor2d, window: tuple[int, int], output_window: tuple[int, int], *, crop: bool
) -> PackedWindows:
    """Zero-align and rearrange each grid without data-dependent topology discovery."""
    grids = input.to_list()
    positions = input.with_features(input.abs_positions).to_list()
    values: list[Tensor] = []
    coordinates: list[Tensor] = []
    restores: list[Callable[[Tensor], Tensor]] = []
    output_lengths: list[int] = []
    area = window[0] * window[1]
    output_area = output_window[0] * output_window[1]
    for grid, position in zip(grids, positions, strict=True):
        tokens, restore = partition_windows(grid, window, output_window, crop=crop)
        points, _ = partition_windows(position, window, output_window, crop=crop)
        values.append(tokens)
        coordinates.append(points)
        restores.append(restore)
        output_lengths.append((tokens.shape[0] // area) * output_area)
    features = torch.cat(values)
    points = torch.cat(coordinates)
    boundaries = torch.arange(features.shape[0] // area + 1, device=features.device) * area
    tokens = PackedTensor(features, boundaries, area, points)

    def merge(output: PackedTensor) -> PackedTensor2d:
        """Reverse the per-grid rearrangements while retaining absolute query positions."""
        chunks = output.x.split(output_lengths, dim=0)
        restored = [restore(chunk) for restore, chunk in zip(restores, chunks, strict=True)]
        if crop:
            return input.with_features(torch.cat([grid.flatten(0, 1) for grid in restored]))
        points = output.abs_positions.split(output_lengths, dim=0)
        positions = [restore(chunk) for restore, chunk in zip(restores, points, strict=True)]
        return PackedTensor2d.from_list(restored, abs_positions=positions)

    return PackedWindows(tokens, merge)
