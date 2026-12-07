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
from stackformers.result import Err, Ok, Result

_Shape = tuple[int, int]
_TileStage = WindowSelfAttention2d | WindowEncoderStage2d | CrossAttnPooling2d


def _window_stage(layer: nn.Module) -> _TileStage | None:
    """Extract the window operator from a known shape-preserving residual wrapper."""
    candidate = layer.self_attn if isinstance(layer, TransformerLayer2d) else layer
    if isinstance(candidate, (WindowSelfAttention2d, WindowEncoderStage2d, CrossAttnPooling2d)):
        return candidate
    return None


def _morton_blocker(stage: _TileStage) -> str | None:
    """Identify the collaborator or setting that requires local window preparation."""
    if not isinstance(stage.coordinates, (AbsolutePositions, NormalizedWindowCoordinates)):
        return f"uses custom coordinate policy {type(stage.coordinates).__name__}"
    if isinstance(stage, WindowEncoderStage2d):
        return None
    attention = stage.attention
    if isinstance(stage, CrossAttnPooling2d):
        if stage.output_window_size != (1, 1):
            return (
                f"uses pooling output_window_size={stage.output_window_size} "
                "and the shared layout requires (1, 1)"
            )
        if type(stage.query_positions) is not CentroidQueryPositions:
            return f"uses custom query position policy {type(stage.query_positions).__name__}"
        if not isinstance(attention, (CrossAttention, PackedCrossAttention)):
            return f"uses custom cross-attention {type(attention).__name__}"
    else:
        if not isinstance(attention, (SelfAttention, PackedSelfAttention)):
            return f"uses custom self-attention {type(attention).__name__}"
        if attention.config.causal or attention.config.window_size is not None:
            return "uses causal or local self-attention with order-dependent masking"
        if type(attention.attn_bias) is not NoAttnBias:
            return f"uses attention bias {type(attention.attn_bias).__name__}"
    if type(attention.pos_encoding) not in (RotaryEmbeddingND, NoPosEncoding):
        return f"uses position encoding {type(attention.pos_encoding).__name__}"
    return None


def encoder_morton_order(layers: Sequence[nn.Module]) -> Result[MortonOrder2d | None, str]:
    """Derive a layout or explain what prevents it for a multi-window encoder."""
    stages = tuple(_window_stage(layer) for layer in layers)
    window_sizes = [stage.window_size for stage in stages if stage is not None]
    if len(window_sizes) < 2 or all(window == (1, 1) for window in window_sizes):
        return Ok(None)

    stride_h, stride_w = 1, 1
    windows: list[_Shape] = []
    for index, (layer, stage) in enumerate(zip(layers, stages, strict=True)):
        if isinstance(layer, (nn.Identity, nn.Linear)):
            continue
        if stage is None:
            return Err(f"layer_{index} ({type(layer).__name__}) has no supported window geometry")
        blocker = _morton_blocker(stage)
        if blocker is not None:
            return Err(f"layer_{index} {blocker}")
        height, width = stage.window_size
        windows.append((stride_h * height, stride_w * width))
        if isinstance(stage, CrossAttnPooling2d):
            stride_h *= height
            stride_w *= width

    levels = tuple(sorted(set(windows), reverse=True))
    for (height, width), (inner_h, inner_w) in pairwise(levels):
        if height % inner_h or width % inner_w:
            return Err(
                f"window {(inner_h, inner_w)} must divide {(height, width)} on the input grid"
            )
    return Ok(MortonOrder2d(levels))
