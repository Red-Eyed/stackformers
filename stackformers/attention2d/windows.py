"""Zero-align image tensors and bind window rearrangements to their spatial inverse."""

from collections.abc import Callable

import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float
from torch import Tensor


def validate_window(window: tuple[int, int]) -> None:
    """Reject nonpositive spatial extents before constructing a layer."""
    if len(window) != 2 or any(
        isinstance(size, bool) or not isinstance(size, int) or size <= 0 for size in window
    ):
        raise ValueError("window sizes must contain two positive integers")


def partition_windows(
    x: Float[Tensor, "height width d"],
    window: tuple[int, int],
    output_window: tuple[int, int],
    *,
    crop: bool,
) -> tuple[Float[Tensor, "nt d"], Callable[[Tensor], Tensor]]:
    """Align a grid and flatten window-major slots, binding the exact inverse dimensions."""
    height, width, _ = x.shape
    wh, ww = window
    rows, cols = (height + wh - 1) // wh, (width + ww - 1) // ww
    aligned = F.pad(x, (0, 0, 0, cols * ww - width, 0, rows * wh - height))
    values = rearrange(aligned, "(y wh) (x ww) d -> (y x wh ww) d", wh=wh, ww=ww)
    oh, ow = output_window

    def merge(output: Tensor) -> Tensor:
        """Restore complete query tiles or crop aligned source slots to the original grid."""
        spatial = rearrange(
            output, "(y x oh ow) d -> (y oh) (x ow) d", y=rows, x=cols, oh=oh, ow=ow
        )
        if not crop:
            return spatial
        # narrow avoids Python slice/stride specialization at zero padding during export.
        return spatial.narrow(0, 0, height).narrow(1, 0, width)

    return values, merge
