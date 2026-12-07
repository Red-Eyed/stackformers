"""Store rectangular windows contiguously and expose them through packed sequence boundaries."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import Tensor

from stackformers.attention2d.layout import pack_grid, unpack_grid
from stackformers.attention2d.layout import validate_window as validate_window
from stackformers.attention2d.sequence import _MortonPadding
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
    return torch.arange(0, (count + 1) * length, length, device=device, dtype=dtype)


class PackedWindows(NamedTuple):
    """Existing 1D packed inputs and a bound spatial inverse."""

    tokens: PackedTensor
    merge: Callable[[PackedTensor], PackedTensor2d]


def _borrow_window_view(input: PackedTensor2d, window: tuple[int, int]) -> PackedTensor:
    """Expose a known contiguous tile level without validating or copying its buffers."""
    area = window[0] * window[1]
    boundaries = sequence_boundaries(input.x.shape[0] // area, area, input.x.device)
    return PackedTensor(input.x, boundaries, area, input.abs_positions)


def _merge_morton_pool(
    input: PackedTensor2d,
    output: PackedTensor,
    window: tuple[int, int],
    padding: _MortonPadding,
) -> PackedTensor2d:
    """Project the input tile order one resolution down for one query per window."""
    wh, ww = window
    area = wh * ww
    shapes = tuple((h // wh, w // ww) for h, w in input.grid_shapes)
    logical = tuple(((h + wh - 1) // wh, (w + ww - 1) // ww) for h, w in padding.logical_shapes)
    levels = (input.window_size, *input.inner_windows)
    projected = tuple((h // wh, w // ww) for h, w in levels[: levels.index(window) + 1])
    stride = input.grid_indices.new_tensor(window)
    invalid = padding.invalid[::area]
    return type(input)(
        output.x,
        input.cu_seqlens // area,
        (input.max_spatial_shape[0] // wh, input.max_spatial_shape[1] // ww),
        input.spatial_shapes // stride,
        input.grid_indices[::area] // stride,
        output.abs_positions.masked_fill(invalid[:, None], 0),
        shapes,
        projected[0],
        projected[1:],
        _MortonPadding(logical, invalid),
    )


def partition_windows(
    input: PackedTensor2d, window: tuple[int, int], output_window: tuple[int, int], *, crop: bool
) -> PackedWindows:
    """Expose rectangular windows using the native packed attention contract.

    Matching prepared window storage is borrowed unchanged. Other layouts are
    aligned and packed once before boundaries can describe contiguous windows.
    """
    padding = input.padding
    if isinstance(padding, _MortonPadding):
        values = input.x.masked_fill(padding.invalid[:, None], 0)
        tokens = _borrow_window_view(input.with_features(values), window)

        def merge_morton(output: PackedTensor) -> PackedTensor2d:
            """Retain generalized Morton order across attention and pooling."""
            if crop:
                return input.with_features(output.x)
            return _merge_morton_pool(input, output, window, padding)

        return PackedWindows(tokens, merge_morton)

    aligned = input._for_window(window)
    tokens = _borrow_window_view(aligned, window)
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
