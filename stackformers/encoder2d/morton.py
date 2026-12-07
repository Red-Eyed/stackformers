"""Derive a shared Morton order from the encoder's declared spatial partitions."""

from collections.abc import Sequence
from itertools import pairwise

from torch import nn

from stackformers.attention.bias import NoAttnBias
from stackformers.attention.cross_attn import CrossAttention
from stackformers.attention.packed_cross_attn import PackedCrossAttention
from stackformers.attention.packed_self_attn import PackedSelfAttention
from stackformers.attention.self_attn import SelfAttention
from stackformers.attention2d.coordinates import AbsolutePositions, NormalizedWindowCoordinates
from stackformers.attention2d.cross_attn_pooling import CrossAttnPooling2d
from stackformers.attention2d.layout import MortonOrder2d
from stackformers.attention2d.query_anchors import CentroidQueryPositions
from stackformers.attention2d.self_attn import WindowSelfAttention2d
from stackformers.encoder2d.layer import TransformerLayer2d
from stackformers.encoder2d.window_stage import WindowEncoderStage2d
from stackformers.positional.none import NoPosEncoding
from stackformers.positional.rope_nd import RotaryEmbeddingND

_Shape = tuple[int, int]
_TileStage = WindowSelfAttention2d | WindowEncoderStage2d | CrossAttnPooling2d


def _window_stage(layer: nn.Module) -> _TileStage | None:
    """Extract the window operator from a known shape-preserving residual wrapper."""
    candidate = layer.self_attn if isinstance(layer, TransformerLayer2d) else layer
    if isinstance(candidate, (WindowSelfAttention2d, WindowEncoderStage2d, CrossAttnPooling2d)):
        return candidate
    return None


def _supports_morton(stage: _TileStage) -> bool:
    """Require geometry policies and attention that can use permuted slots."""
    if not isinstance(stage.coordinates, (AbsolutePositions, NormalizedWindowCoordinates)):
        return False
    if isinstance(stage, WindowEncoderStage2d):
        return True
    attention = stage.attention
    if isinstance(stage, CrossAttnPooling2d):
        return (
            stage.output_window_size == (1, 1)
            and type(stage.query_positions) is CentroidQueryPositions
            and isinstance(attention, (CrossAttention, PackedCrossAttention))
            and type(attention.pos_encoding) in (RotaryEmbeddingND, NoPosEncoding)
        )
    return (
        isinstance(attention, (SelfAttention, PackedSelfAttention))
        and not attention.config.causal
        and attention.config.window_size is None
        and type(attention.attn_bias) is NoAttnBias
        and type(attention.pos_encoding) in (RotaryEmbeddingND, NoPosEncoding)
    )


def encoder_morton_order(layers: Sequence[nn.Module]) -> MortonOrder2d | None:
    """Share storage when every lifted partition nests and every stage supports that order."""
    stride_h, stride_w = 1, 1
    windows: list[_Shape] = []
    for layer in layers:
        if isinstance(layer, (nn.Identity, nn.Linear)):
            continue
        stage = _window_stage(layer)
        if stage is None or not _supports_morton(stage):
            return None
        height, width = stage.window_size
        windows.append((stride_h * height, stride_w * width))
        if isinstance(stage, CrossAttnPooling2d):
            stride_h *= height
            stride_w *= width

    levels = tuple(sorted(set(windows), reverse=True))
    if len(windows) < 2 or levels == ((1, 1),):
        return None
    if any(h % ih or w % iw for (h, w), (ih, iw) in pairwise(levels)):
        return None
    return MortonOrder2d(levels)
