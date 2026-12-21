"""Reuse one prepared spatial partition across an injected one-dimensional encoder."""

from typing import TYPE_CHECKING

import torch.nn as nn
from typing_extensions import override

from stackformers.attention2d.coordinates import prepare_window_coordinates
from stackformers.attention2d.protocols import WindowCoordinates
from stackformers.attention2d.sequence import PackedTensor2d
from stackformers.attention2d.windows import partition_windows, validate_window
from stackformers.mlm.protocols import EncoderLike


class WindowEncoderStage2d(nn.Module):
    """Partition once, run shape-preserving 1D blocks, and restore spatial order once.

    The encoder owns its attention, normalization topology, and feed-forward modules.
    Every block must preserve window boundaries and use the prepared coordinates.
    The 1D encoder must be equivariant to token permutations within a window,
    since compatible encoder stages can share generalized Morton order.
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

    @override
    def forward(self, input: PackedTensor2d) -> PackedTensor2d:
        """Prepare one packed partition for all blocks and restore absolute output positions."""
        windows = partition_windows(input, self.window_size, self.window_size, crop=True)
        context, _ = prepare_window_coordinates(
            self.coordinates, input, windows.tokens, self.window_size
        )
        encoded = self.encoder(context)
        if encoded.shape != windows.tokens.x.shape:
            raise ValueError("stage encoder must preserve token count and channel width")
        return windows.merge(windows.tokens._replace(x=encoded))

    if TYPE_CHECKING:
        __call__ = forward
