"""Query-conditioned gates applied after SDPA and before the output projection."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch.nn as nn
from einops import rearrange
from torch import Tensor

if TYPE_CHECKING:
    from jaxtyping import Float

    from stackformers.attention.config import ChannelwiseGateConfig, HeadwiseGateConfig


class HeadwiseGate(nn.Module):
    """Multiply each attention head by a query-dependent sigmoid scalar."""

    def __init__(self, config: HeadwiseGateConfig) -> None:
        super().__init__()
        self.heads = config.heads
        self.linear = nn.Linear(config.dim, config.heads)
        self.sigmoid = nn.Sigmoid()

    def forward(
        self, query: Float[Tensor, "... d"], output: Float[Tensor, "... h*dh"]
    ) -> Float[Tensor, "... h*dh"]:
        gate = self.sigmoid(self.linear(query)).unsqueeze(-1)
        heads = rearrange(output, "... (h dh) -> ... h dh", h=self.heads)
        return rearrange(heads * gate, "... h dh -> ... (h dh)")

    if TYPE_CHECKING:
        __call__ = forward


class ChannelwiseGate(nn.Module):
    """Multiply each projected attention channel by a query-dependent sigmoid."""

    def __init__(self, config: ChannelwiseGateConfig) -> None:
        super().__init__()
        self.linear = nn.Linear(config.dim, config.heads * config.dim_head)
        self.sigmoid = nn.Sigmoid()

    def forward(
        self, query: Float[Tensor, "... d"], output: Float[Tensor, "... h*dh"]
    ) -> Float[Tensor, "... h*dh"]:
        return output * self.sigmoid(self.linear(query))

    if TYPE_CHECKING:
        __call__ = forward
