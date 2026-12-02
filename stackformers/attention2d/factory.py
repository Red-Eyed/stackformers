"""Compose default window collaborators at independent substitution boundaries."""

from __future__ import annotations

from typing import TYPE_CHECKING

from stackformers.attention import (
    PackedCrossAttentionConfig,
    PackedSelfAttentionConfig,
    build_cross_attn,
    build_self_attn,
)
from stackformers.attention2d.centroid_queries import CentroidQueryPositions
from stackformers.attention2d.coordinates import NormalizedWindowCoordinates, PhysicalCoordinates
from stackformers.positional import RoPENDConfig, RotaryEmbeddingND

if TYPE_CHECKING:
    from stackformers.attention.protocols import CrossAttn, SelfAttn
    from stackformers.attention2d.protocols import QueryPositions, WindowCoordinates
    from stackformers.positional.protocols import PosEncoding


def _default_rope(dim_head: int, window: tuple[int, int]) -> PosEncoding:
    """Calibrate RoPEND for window coordinates measured in unit neighbour spacing."""
    return RotaryEmbeddingND(
        RoPENDConfig(
            dim_head=dim_head,
            coords=2,
            r_min=(1.0, 1.0),
            r_max=(float(max(2, window[0] - 1)), float(max(2, window[1] - 1))),
        )
    )


def build_window_self_attention(
    dim: int,
    heads: int,
    window: tuple[int, int],
    attention: SelfAttn | None,
    rope: PosEncoding | None,
) -> SelfAttn:
    """Use injected attention or compose existing fused 1D attention with RoPEND."""
    if attention is not None:
        if rope is not None:
            raise ValueError("injected attention owns its positional encoding; omit rope")
        return attention
    encoding = _default_rope(dim // heads, window) if rope is None else rope
    return build_self_attn(
        PackedSelfAttentionConfig(dim=dim, heads=heads, dim_head=dim // heads), encoding
    )


def build_window_cross_attention(
    dim: int,
    window: tuple[int, int],
    attention: CrossAttn | None,
    rope: PosEncoding | None,
) -> CrossAttn:
    """Allow arbitrary projected cross-attention while keeping the single-head default."""
    if attention is not None:
        if rope is not None:
            raise ValueError("injected attention owns its positional encoding; omit rope")
        return attention
    encoding = _default_rope(dim, window) if rope is None else rope
    return build_cross_attn(PackedCrossAttentionConfig(dim=dim, heads=1, dim_head=dim), encoding)


def build_window_coordinates(
    window: tuple[int, int],
    coordinates: WindowCoordinates | None,
    attention: SelfAttn | CrossAttn | None,
    rope: PosEncoding | None,
) -> WindowCoordinates:
    """Honor coordinate injection; custom attention/encoding defaults to physical units."""
    if coordinates is not None:
        return coordinates
    if attention is not None or rope is not None:
        return PhysicalCoordinates()
    return NormalizedWindowCoordinates(window)


def build_query_positions(
    window: tuple[int, int], output: tuple[int, int], positions: QueryPositions | None
) -> QueryPositions:
    """Default to physical region centroids without constraining custom query geometry."""
    return CentroidQueryPositions(window, output) if positions is None else positions
