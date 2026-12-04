"""Expose contiguous packed chunks as attention sequences without changing token order."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import Tensor

from stackformers.sequence import PackedTensor

if TYPE_CHECKING:
    from collections.abc import Callable

    from jaxtyping import Int

    from stackformers.attention2d.sequence import PackedTensor2d


def _is_exporting() -> bool:
    """Read the export context without Dynamo's constant-true is_exporting lowering."""
    return getattr(torch.compiler, "_is_exporting_flag", False) or torch.onnx.is_in_onnx_export()


def sequence_boundaries(count: int, length: int, device: torch.device) -> Int[Tensor, "bp1"]:
    """Create native int32 boundaries, using int64 for the ONNX compatibility path."""
    # The installed ONNX repeat_interleave lowering mixes Range types for int32 counts.
    dtype = torch.int64 if _is_exporting() else torch.int32
    return torch.arange(count + 1, device=device, dtype=dtype) * length


class PackedWindows(NamedTuple):
    """Existing 1D packed inputs and a bound spatial inverse."""

    tokens: PackedTensor
    merge: Callable[[PackedTensor], PackedTensor2d]


def validate_window(window: tuple[int, int]) -> None:
    """Reject nonpositive spatial extents before constructing a layer."""
    if len(window) != 2 or any(
        isinstance(size, bool) or not isinstance(size, int) or size <= 0 for size in window
    ):
        raise ValueError("window sizes must contain two positive integers")


def partition_windows(
    input: PackedTensor2d, window: tuple[int, int], output_window: tuple[int, int], *, crop: bool
) -> PackedWindows:
    """Describe contiguous aligned chunks using the native packed attention contract.

    This groups consecutive stored tokens, not rectangular grid tiles. Data and
    positions borrow aligned storage; only cumulative sequence lengths are created.
    """
    aligned = input.align(window)
    area = window[0] * window[1]
    boundaries = sequence_boundaries(aligned.x.shape[0] // area, area, input.x.device)
    tokens = PackedTensor(aligned.x, boundaries, area, aligned.abs_positions)
    output_shapes = tuple(
        (height // window[0] * output_window[0], width // window[1] * output_window[1])
        for height, width in aligned.grid_shapes
    )
    lengths = [height * width for height, width in output_shapes]

    def merge(output: PackedTensor) -> PackedTensor2d:
        """Restore grid views or crop alignment slots without permuting corresponding tokens."""
        if crop and aligned is input:
            return input.with_features(output.x)
        chunks = output.x.split(lengths, dim=0)
        grids = [
            chunk.reshape(height, width, output.x.shape[-1])
            for chunk, (height, width) in zip(chunks, output_shapes, strict=True)
        ]
        if crop:
            cropped = [
                grid.narrow(0, 0, height).narrow(1, 0, width).flatten(0, 1)
                for grid, (height, width) in zip(grids, input.grid_shapes, strict=True)
            ]
            values = cropped[0] if len(cropped) == 1 else torch.cat(cropped)
            return input.with_features(values)
        chunks = output.abs_positions.split(lengths, dim=0)
        positions = [
            chunk.reshape(height, width, 2)
            for chunk, (height, width) in zip(chunks, output_shapes, strict=True)
        ]
        return input.from_list(grids, abs_positions=positions)

    return PackedWindows(tokens, merge)
