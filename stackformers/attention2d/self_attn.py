"""Spatial window adapters over the existing one-dimensional self-attention implementation."""

from typing import TYPE_CHECKING

import torch.nn as nn
from typing_extensions import override

from stackformers.attention.protocols import SelfAttn
from stackformers.attention2d.coordinates import prepare_window_coordinates
from stackformers.attention2d.factory import build_window_coordinates, build_window_self_attention
from stackformers.attention2d.protocols import WindowCoordinates
from stackformers.attention2d.sequence import PackedTensor2d
from stackformers.attention2d.windows import partition_windows, validate_window
from stackformers.positional.protocols import PosEncoding


class WindowSelfAttention2d(nn.Module):
    """Preserve spatial record layout while attending independently inside windows.

    Coordinate preparation and 1D attention are independent collaborators. Defaults
    reuse fused 1D attention, including packed dispatch and hardware fallback.
    Absolute coordinates and grid topology are preserved for every implementation.
    """

    def __init__(
        self,
        dim: int,
        window_size: tuple[int, int],
        num_heads: int,
        *,
        rope: PosEncoding | None = None,
        attention: SelfAttn | None = None,
        coordinates: WindowCoordinates | None = None,
    ) -> None:
        """Construct fused self-attention using absolute coordinates unless overridden."""
        super().__init__()
        validate_window(window_size)
        if dim <= 0 or num_heads <= 0 or dim % num_heads:
            raise ValueError("dim and num_heads must be positive, with dim divisible by num_heads")
        self.dim = dim
        self.window_size = window_size
        self.coordinates = build_window_coordinates(coordinates)
        self.attention = build_window_self_attention(dim, num_heads, window_size, attention, rope)

    @override
    def forward(self, input: PackedTensor2d) -> PackedTensor2d:
        """Prepare aligned packed windows, delegate attention, and restore the grid layout."""
        if input.x.shape[-1] != self.dim:
            raise ValueError("input channel dimension must equal dim")
        windows = partition_windows(input, self.window_size, self.window_size, crop=True)
        tokens = windows.tokens
        context, _ = prepare_window_coordinates(self.coordinates, input, tokens, self.window_size)
        attended = self.attention(context)
        return windows.merge(tokens._replace(x=attended))

    if TYPE_CHECKING:
        __call__ = forward
