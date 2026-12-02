"""Spatial window adapters over the existing one-dimensional self-attention implementation."""

from typing import TYPE_CHECKING, overload

import torch.nn as nn
from einops import rearrange
from typing_extensions import override

from stackformers.attention.protocols import SelfAttn
from stackformers.attention2d.factory import build_window_coordinates, build_window_self_attention
from stackformers.attention2d.packed_windows import partition_packed_windows
from stackformers.attention2d.protocols import WindowCoordinates
from stackformers.attention2d.sequence import PackedTensor2d, PaddedTensor2d
from stackformers.attention2d.windows import partition_padded_windows, validate_window
from stackformers.positional.protocols import PosEncoding
from stackformers.sequence import materialize_padding_mask


class WindowSelfAttention2d(nn.Module):
    """Preserve spatial record layout while attending independently inside windows.

    Coordinate preparation and 1D attention are independent collaborators. Defaults
    reuse fused 1D attention, including packed dispatch and hardware fallback.
    Physical coordinates and grid topology are preserved for every implementation.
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
        """Construct fused self-attention with an injected encoding or normalized-window RoPEND."""
        super().__init__()
        validate_window(window_size)
        if dim <= 0 or num_heads <= 0 or dim % num_heads:
            raise ValueError("dim and num_heads must be positive, with dim divisible by num_heads")
        self.dim = dim
        self.window_size = window_size
        self.coordinates = build_window_coordinates(window_size, coordinates, attention, rope)
        self.attention = build_window_self_attention(dim, num_heads, window_size, attention, rope)

    @overload
    def forward(self, input: PaddedTensor2d) -> PaddedTensor2d:
        """Preserve dense spatial validity, coordinates, and extents."""
        ...

    @overload
    def forward(self, input: PackedTensor2d) -> PackedTensor2d:
        """Preserve valid-token order, integer topology, and nonuniform coordinates."""
        ...

    @override
    def forward(self, input: PaddedTensor2d | PackedTensor2d) -> PaddedTensor2d | PackedTensor2d:
        """Adapt each spatial layout to its existing 1D attention contract and restore it."""
        if input.x.shape[-1] != self.dim:
            raise ValueError("input channel dimension must equal dim")
        match input:
            case PaddedTensor2d():
                windows = partition_padded_windows(
                    input, self.window_size, self.window_size, crop=True
                )
                tokens = windows.tokens
                context, _ = self.coordinates.padded(tokens)
                attended = self.attention(context)
                valid = rearrange(materialize_padding_mask(tokens), "b n -> b n 1")
                return windows.merge(tokens._replace(x=attended.masked_fill(~valid, 0)))
            case PackedTensor2d():
                windows = partition_packed_windows(
                    input, self.window_size, self.window_size, crop=True
                )
                tokens = windows.tokens
                context, _ = self.coordinates.packed(tokens, windows.source_slots)
                attended = self.attention(context)
                return windows.merge(tokens._replace(x=attended))

    if TYPE_CHECKING:
        __call__ = forward
