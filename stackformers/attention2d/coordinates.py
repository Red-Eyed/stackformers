"""Normalize window coordinates independently of attention and preserve absolute metadata."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from einops import rearrange

from stackformers.attention2d._geometry_module import GeometryModule
from stackformers.attention2d.geometry_precision import accumulation_positions
from stackformers.attention2d.windows import validate_window

if TYPE_CHECKING:
    from collections.abc import Callable

    from stackformers.sequence import PackedTensor


class AbsolutePositions(GeometryModule):
    """Pass supplied absolute positions through unchanged."""

    def __init__(self) -> None:
        """Version the identity position policy for checkpoint loading."""
        super().__init__(1, 1, ())

    def packed(
        self, context: PackedTensor
    ) -> tuple[PackedTensor, Callable[[PackedTensor], PackedTensor]]:
        """Preserve packed source and query coordinates exactly."""
        return context, _absolute_packed


def _absolute_packed(queries: PackedTensor) -> PackedTensor:
    """Borrow packed queries without transforming their positions."""
    return queries


class NormalizedWindowCoordinates(GeometryModule):
    """Optionally center complete windows and scale by mean adjacent-axis spacing."""

    def __init__(self, window: tuple[int, int]) -> None:
        """Bind the rectangular window topology independently of supplied positions."""
        validate_window(window)
        super().__init__(2, 2, window)
        self.window = window

    def packed(
        self, context: PackedTensor
    ) -> tuple[PackedTensor, Callable[[PackedTensor], PackedTensor]]:
        """Bind one frame for all slots, including zero alignment padding."""
        with torch.autocast(device_type=context.x.device.type, enabled=False):
            batch = context.cu_seqlens.shape[0] - 1
            positions = accumulation_positions(context.abs_positions)
            positions = rearrange(positions, "(b s) c -> b s c", b=batch, s=context.max_seqlen)
            origin = positions[:, :1]
            relative = positions - origin
            center = relative.mean(dim=1, keepdim=True)
            grid = rearrange(relative, "b (h w) c -> b h w c", h=self.window[0])
            wh, ww = self.window
            unit = positions.new_ones(positions.shape[0])
            sy = (grid[:, 1:, :, 0] - grid[:, :-1, :, 0]).abs().mean((1, 2)) if wh > 1 else unit
            sx = (grid[:, :, 1:, 1] - grid[:, :, :-1, 1]).abs().mean((1, 2)) if ww > 1 else unit
            spacing = torch.stack((sy, sx), dim=-1)
            spacing = torch.where(spacing > 0, spacing, torch.ones_like(spacing))
            scale = rearrange(spacing, "b c -> b 1 c")

        def transform(queries: PackedTensor) -> PackedTensor:
            """Reuse source calibration for independently sized query tiles."""
            with torch.autocast(device_type=queries.x.device.type, enabled=False):
                positions = accumulation_positions(queries.abs_positions)
                positions = rearrange(positions, "(b n) c -> b n c", b=batch, n=queries.max_seqlen)
                normalized = ((positions - origin) - center) / scale
            positions = rearrange(normalized.float(), "b n c -> (b n) c")
            return queries._replace(abs_positions=positions)

        return transform(context), transform
