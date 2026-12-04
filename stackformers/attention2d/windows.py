"""Store rectangular windows contiguously and expose them through packed sequence boundaries."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
from einops import rearrange
from torch import Tensor

from stackformers.sequence import PackedTensor

if TYPE_CHECKING:
    from collections.abc import Callable

    from jaxtyping import Int, Shaped

    from stackformers.attention2d.sequence import PackedTensor2d


def _is_exporting() -> bool:
    """Read the export context without Dynamo's constant-true is_exporting lowering."""
    return getattr(torch.compiler, "_is_exporting_flag", False) or torch.onnx.is_in_onnx_export()


def sequence_boundaries(count: int, length: int, device: torch.device) -> Int[Tensor, "bp1"]:
    """Create native int32 boundaries, using int64 for the ONNX compatibility path."""
    # The installed ONNX repeat_interleave lowering mixes Range types for int32 counts.
    dtype = torch.int64 if _is_exporting() else torch.int32
    return torch.arange(0, (count + 1) * length, length, device=device, dtype=dtype)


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


def pack_grid(
    grid: Shaped[Tensor, "height width d"], window: tuple[int, int]
) -> Shaped[Tensor, "nt d"]:
    """Place complete rectangular windows consecutively, preserving slots within each window."""
    return rearrange(
        grid, "(rows wh) (cols ww) d -> (rows cols wh ww) d", wh=window[0], ww=window[1]
    )


def unpack_grid(
    values: Shaped[Tensor, "nt d"], shape: tuple[int, int], window: tuple[int, int]
) -> Shaped[Tensor, "height width d"]:
    """Restore a grid from its declared window order, including during shape capture."""
    return rearrange(
        values,
        "(rows cols wh ww) d -> (rows wh) (cols ww) d",
        rows=shape[0] // window[0],
        cols=shape[1] // window[1],
        wh=window[0],
        ww=window[1],
    )


def partition_windows(
    input: PackedTensor2d, window: tuple[int, int], output_window: tuple[int, int], *, crop: bool
) -> PackedWindows:
    """Expose rectangular windows using the native packed attention contract.

    Matching prepared window storage is borrowed unchanged. Other layouts are
    aligned and packed once before boundaries can describe contiguous windows.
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
        """Retain prepared storage or restore the input layout and crop temporary padding."""
        if crop and aligned is input:
            return input.with_features(output.x)
        if not crop:
            return type(input)._from_flat(
                output.x, output.abs_positions, output_shapes, output_window
            )
        chunks = output.x.split(lengths, dim=0)
        grids = [
            unpack_grid(chunk, shape, output_window)
            for chunk, shape in zip(chunks, output_shapes, strict=True)
        ]
        cropped = [
            grid.narrow(0, 0, height).narrow(1, 0, width)
            for grid, (height, width) in zip(grids, input.grid_shapes, strict=True)
        ]
        packed = [pack_grid(grid, input.window_size) for grid in cropped]
        values = packed[0] if len(packed) == 1 else torch.cat(packed)
        return input.with_features(values)

    return PackedWindows(tokens, merge)
