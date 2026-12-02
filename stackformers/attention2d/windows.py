"""Pad and partition spatial tensors, binding each layout to its inverse."""

from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Bool, Float, Shaped
from torch import Tensor

from stackformers.attention2d.sequence import PaddedTensor2d, materialize_spatial_mask
from stackformers.sequence import PaddedTensor, materialize_padding_mask


def validate_window(window: tuple[int, int]) -> None:
    """Reject nonpositive spatial extents before constructing a layer."""
    if len(window) != 2 or any(
        isinstance(size, bool) or not isinstance(size, int) or size <= 0 for size in window
    ):
        raise ValueError("window sizes must contain two positive integers")


def partition_windows(
    x: Float[Tensor, "b height width d"],
    window: tuple[int, int],
    mask: Bool[Tensor, "b height width"] | None,
    output_window: tuple[int, int],
    *,
    crop: bool,
) -> tuple[
    Float[Tensor, "windows s d"],
    Bool[Tensor, "windows s"],
    Callable[[Shaped[Tensor, "windows n c"]], Shaped[Tensor, "b output_height output_width c"]],
]:
    """Return row-major windows, source validity, and the exact spatial merge operation.

    Invalid source values are replaced with zero before projection. Input tensors are
    borrowed without mutation. Spatial dimensions must be nonempty.
    """
    if x.ndim != 4:
        raise ValueError("input must have shape [B, H, W, C]")
    batch, height, width, _ = x.shape
    if height <= 0 or width <= 0:
        raise ValueError("spatial dimensions must be nonempty")
    if mask is None:
        mask = torch.ones((batch, height, width), dtype=torch.bool, device=x.device)
    if mask.dtype != torch.bool:
        raise TypeError("mask must have boolean dtype (True means valid)")
    if mask.shape != x.shape[:3] or mask.device != x.device:
        raise ValueError("mask must match the input spatial shape and device")
    wh, ww = window
    rows, cols = (height + wh - 1) // wh, (width + ww - 1) // ww
    pad_h, pad_w = rows * wh - height, cols * ww - width
    values = x.masked_fill(~rearrange(mask, "b y x -> b y x 1"), 0)
    padded = F.pad(values, (0, 0, 0, pad_w, 0, pad_h))
    valid = F.pad(mask, (0, pad_w, 0, pad_h), value=False)
    windows = rearrange(
        padded, "b (y wh) (x ww) d -> (b y x) (wh ww) d", y=rows, x=cols, wh=wh, ww=ww
    )
    validity = rearrange(valid, "b (y wh) (x ww) -> (b y x) (wh ww)", y=rows, x=cols, wh=wh, ww=ww)
    oh, ow = output_window

    def merge(
        output: Shaped[Tensor, "windows n c"],
    ) -> Shaped[Tensor, "b output_height output_width c"]:
        """Restore the bound grid with each output token in its row-major tile position."""
        spatial = rearrange(
            output, "(b y x) (oh ow) d -> b (y oh) (x ow) d", b=batch, y=rows, x=cols, oh=oh, ow=ow
        )
        if not crop:
            return spatial
        # Gather avoids symbolic slice/stride guards when padding becomes zero.
        cropped_height = spatial.index_select(1, torch.arange(height, device=output.device))
        return cropped_height.index_select(2, torch.arange(width, device=output.device))

    return windows, validity, merge


class PaddedWindows(NamedTuple):
    """Dense one-dimensional windows with an inverse bound to spatial metadata."""

    tokens: PaddedTensor
    merge: Callable[[PaddedTensor], PaddedTensor2d]


def partition_padded_windows(
    input: PaddedTensor2d, window: tuple[int, int], output_window: tuple[int, int], *, crop: bool
) -> PaddedWindows:
    """Transform dense spatial values, validity, and arbitrary coordinates together."""
    valid = materialize_spatial_mask(input)
    values, mask, restore = partition_windows(input.x, window, valid, output_window, crop=crop)
    positions, _, _ = partition_windows(
        input.abs_positions, window, valid, output_window, crop=crop
    )
    tokens = PaddedTensor(values, mask, positions)

    def merge(output: PaddedTensor) -> PaddedTensor2d:
        """Restore the original layout or update full output tiles and their metadata."""
        x = restore(output.x)
        if crop:
            return input._replace(x=x)
        mask = restore(rearrange(materialize_padding_mask(output), "b n -> b n 1"))[..., 0]
        positions = restore(output.abs_positions)
        shape = input.spatial_shapes
        shapes = torch.div(
            shape + shape.new_tensor([window[0] - 1, window[1] - 1]),
            shape.new_tensor(window),
            rounding_mode="floor",
        ) * shape.new_tensor(output_window)
        return PaddedTensor2d(x, mask, positions, shapes)

    return PaddedWindows(tokens, merge)
