"""Normalization implementation and placement configuration types."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from stackformers.norm.protocols import Norm

NormPlacement = Literal["pre", "post", "sandwich", "reordered"]


class RMSNormConfig(BaseModel):
    kind: Literal["rms"] = "rms"
    dim: int = Field(gt=0)
    eps: float = Field(default=1e-6, gt=0)

    def build(self) -> Norm:
        """Build an RMSNorm with the configured width and epsilon."""
        from torch import nn

        return nn.RMSNorm(self.dim, eps=self.eps)


class LayerNormConfig(BaseModel):
    kind: Literal["layer_norm"] = "layer_norm"
    dim: int = Field(gt=0)
    eps: float = 1e-5

    def build(self) -> Norm:
        """Build a LayerNorm with the configured width and epsilon."""
        from torch import nn

        return nn.LayerNorm(self.dim, eps=self.eps)


NormConfig = Annotated[RMSNormConfig | LayerNormConfig, Field(discriminator="kind")]
