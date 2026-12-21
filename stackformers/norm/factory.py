from __future__ import annotations

from typing import TYPE_CHECKING

from stackformers.norm.config import NormConfig

if TYPE_CHECKING:
    from stackformers.norm.protocols import Norm, NormSpec

__all__ = ["NormConfig", "build_norm"]


def build_norm(config: NormSpec) -> Norm:
    """Build the normalization layer described by the config."""
    return config.build()
