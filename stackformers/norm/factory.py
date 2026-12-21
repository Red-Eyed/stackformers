from __future__ import annotations

from typing import TYPE_CHECKING, assert_never

import torch.nn as nn

from stackformers.norm.config import (
    DynamicErfConfig,
    DynamicTanhConfig,
    LayerNormConfig,
    NormConfig,
    RMSNormConfig,
)
from stackformers.norm.dynamic_erf import DynamicErf
from stackformers.norm.dynamic_tanh import DynamicTanh

if TYPE_CHECKING:
    from stackformers.norm.protocols import Norm

__all__ = ["NormConfig", "build_norm"]


def build_norm(config: NormConfig) -> Norm:
    match config:
        case RMSNormConfig():
            return nn.RMSNorm(config.dim, eps=config.eps)
        case LayerNormConfig():
            return nn.LayerNorm(config.dim, eps=config.eps)
        case DynamicTanhConfig():
            return DynamicTanh(config)
        case DynamicErfConfig():
            return DynamicErf(config)
        case _:
            assert_never(config)
