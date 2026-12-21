from __future__ import annotations

from typing import TYPE_CHECKING, assert_never

from stackformers.positional.compass_rope import CompassRotaryEmbedding2D
from stackformers.positional.config import (
    CompassRoPE2DConfig,
    DirectionalRoPEConfig,
    LearnedPosEncodingConfig,
    NoPosEncodingConfig,
    PosEncodingConfig,
    RoPE1DConfig,
    RoPE2DConfig,
    RoPEConfig,
    RoPENDConfig,
    UniformDirectionalRoPE2DConfig,
)
from stackformers.positional.directional_rope import (
    DirectionalRotaryEmbedding,
    uniform_2d_frequencies,
)
from stackformers.positional.learned import LearnedPosEncoding
from stackformers.positional.none import NoPosEncoding
from stackformers.positional.rope1d import RotaryEmbedding1D
from stackformers.positional.rope2d import RotaryEmbedding2D
from stackformers.positional.rope_nd import RotaryEmbeddingND

if TYPE_CHECKING:
    from stackformers.positional.protocols import PosEncoding


def build_rope(config: RoPEConfig) -> PosEncoding:
    """Construct a rotary positional encoding from the selected config variant."""
    match config:
        case RoPE1DConfig():
            return RotaryEmbedding1D(config)
        case RoPE2DConfig():
            return RotaryEmbedding2D(config)
        case RoPENDConfig():
            return RotaryEmbeddingND(config)
        case DirectionalRoPEConfig():
            return DirectionalRotaryEmbedding(config)
        case UniformDirectionalRoPE2DConfig():
            return DirectionalRotaryEmbedding(uniform_2d_frequencies(config))
        case CompassRoPE2DConfig():
            return CompassRotaryEmbedding2D(config)
        case _:
            assert_never(config)


def build_pos_encoding(config: PosEncodingConfig) -> PosEncoding:
    match config:
        case NoPosEncodingConfig():
            return NoPosEncoding(config)
        case LearnedPosEncodingConfig():
            return LearnedPosEncoding(config)
        case _:
            return build_rope(config)
