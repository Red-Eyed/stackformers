"""Dynamic Tanh: a pointwise replacement for normalization."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from jaxtyping import Float

    from stackformers.norm.config import DynamicTanhConfig


class DynamicTanh(nn.Module):
    """Apply a learned scalar input scale and channel-wise output affine map."""

    def __init__(self, config: DynamicTanhConfig) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(config.init_alpha))
        self.weight = nn.Parameter(torch.ones(config.dim))
        self.bias = nn.Parameter(torch.zeros(config.dim))

    def forward(self, x: Float[Tensor, "... d"]) -> Float[Tensor, "... d"]:
        return self.weight * torch.tanh(self.alpha * x) + self.bias

    if TYPE_CHECKING:
        __call__ = forward
