"""Normalization implementation and placement configuration types."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field

NormPlacement = Literal["pre", "post", "sandwich", "reordered"]


class RMSNormConfig(BaseModel):
    kind: Literal["rms"] = "rms"
    dim: int = Field(gt=0)
    eps: float = Field(default=1e-6, gt=0)


class LayerNormConfig(BaseModel):
    kind: Literal["layer_norm"] = "layer_norm"
    dim: int = Field(gt=0)
    eps: float = 1e-5


class DynamicTanhConfig(BaseModel):
    """Elementwise alternative to normalization (CVPR 2025)."""

    kind: Literal["dynamic_tanh"] = "dynamic_tanh"
    dim: int = Field(gt=0)
    init_alpha: float = Field(default=0.5, gt=0.0)


class DynamicErfConfig(BaseModel):
    """Shifted error-function alternative to normalization (CVPR 2026)."""

    kind: Literal["dynamic_erf"] = "dynamic_erf"
    dim: int = Field(gt=0)
    init_alpha: float = Field(default=0.5, gt=0.0)
    init_shift: float = 0.0


NormConfig = Annotated[
    RMSNormConfig | LayerNormConfig | DynamicTanhConfig | DynamicErfConfig,
    Field(discriminator="kind"),
]
