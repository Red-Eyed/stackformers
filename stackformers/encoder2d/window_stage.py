"""Reuse one prepared spatial partition across an injected one-dimensional encoder."""

from typing import TYPE_CHECKING, overload

import torch.nn as nn
from einops import rearrange
from typing_extensions import override

from stackformers.attention2d.packed_windows import partition_packed_windows
from stackformers.attention2d.protocols import WindowCoordinates
from stackformers.attention2d.sequence import PackedTensor2d, PaddedTensor2d
from stackformers.attention2d.windows import partition_padded_windows, validate_window
from stackformers.mlm.protocols import EncoderLike
from stackformers.sequence import materialize_padding_mask


class WindowEncoderStage2d(nn.Module):
    """Partition once, run shape-preserving 1D blocks, and restore spatial order once.

    The encoder owns its attention, normalization topology, and feed-forward modules.
    Every block must preserve window boundaries and use the prepared coordinates.
    Preparation is local to each forward call; no topology or autograd state is cached.
    """

    def __init__(
        self,
        encoder: EncoderLike,
        window_size: tuple[int, int],
        coordinates: WindowCoordinates,
    ) -> None:
        """Register injected collaborators without choosing model or geometry policies."""
        super().__init__()
        validate_window(window_size)
        self.encoder = encoder
        self.window_size = window_size
        self.coordinates = coordinates

    @overload
    def forward(self, input: PaddedTensor2d) -> PaddedTensor2d:
        """Reuse dense windows across the encoder and preserve original spatial metadata."""
        ...

    @overload
    def forward(self, input: PackedTensor2d) -> PackedTensor2d:
        """Sort packed tokens once and restore their original order after the encoder."""
        ...

    @override
    def forward(self, input: PaddedTensor2d | PackedTensor2d) -> PaddedTensor2d | PackedTensor2d:
        """Prepare one coordinate frame for all blocks while retaining physical output positions."""
        match input:
            case PaddedTensor2d():
                windows = partition_padded_windows(
                    input, self.window_size, self.window_size, crop=True
                )
                context, _ = self.coordinates.padded(windows.tokens)
                encoded = self.encoder(context)
                if encoded.shape != windows.tokens.x.shape:
                    raise ValueError("stage encoder must preserve token count and channel width")
                valid = rearrange(materialize_padding_mask(windows.tokens), "b n -> b n 1")
                output = encoded.masked_fill(~valid, 0)
                return windows.merge(windows.tokens._replace(x=output))
            case PackedTensor2d():
                windows = partition_packed_windows(
                    input, self.window_size, self.window_size, crop=True
                )
                context, _ = self.coordinates.packed(windows.tokens, windows.source_slots)
                encoded = self.encoder(context)
                if encoded.shape != windows.tokens.x.shape:
                    raise ValueError("stage encoder must preserve token count and channel width")
                return windows.merge(windows.tokens._replace(x=encoded))

    if TYPE_CHECKING:
        __call__ = forward
