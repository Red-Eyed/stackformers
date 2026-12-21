"""Dynamic erf: a pointwise replacement for normalization."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from jaxtyping import Float

    from stackformers.norm.config import DynamicErfConfig


class DynamicErf(nn.Module):
    """Apply a shifted learned error function and channel-wise output affine map."""

    def __init__(self, config: DynamicErfConfig) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(config.init_alpha))
        self.shift = nn.Parameter(torch.tensor(config.init_shift))
        self.weight = nn.Parameter(torch.ones(config.dim))
        self.bias = nn.Parameter(torch.zeros(config.dim))

    def forward(self, x: Float[Tensor, "... d"]) -> Float[Tensor, "... d"]:
        return self.weight * torch.erf(self.alpha * x + self.shift) + self.bias

    if TYPE_CHECKING:
        __call__ = forward
