"""Learnable zero-value attention sinks and an exact SDPA reference."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

if TYPE_CHECKING:
    from jaxtyping import Float

    from stackformers.attention.config import LearnableSinkConfig


class LearnableAttentionSink(nn.Module):
    """Allocate part of the attention denominator to a learned zero-value sink.

    The fast equation uses ordinary attention output and its logsumexp, normalized to
    token-first layout. LSE must remain differentiable when training this equation.
    An exact SDPA reference with an extra zero-value key is available independently.
    """

    def __init__(self, config: LearnableSinkConfig) -> None:
        super().__init__()
        self.logit = nn.Parameter(torch.full((config.heads,), config.init_logit))

    def forward(
        self,
        output: Float[Tensor, "... h dh"],
        lse: Float[Tensor, "... h"],
    ) -> Float[Tensor, "... h dh"]:
        """Rescale finite ordinary attention outputs; an empty row has LSE = -inf."""
        scale = torch.sigmoid(lse - self.logit.to(dtype=lse.dtype))
        return output * scale.to(dtype=output.dtype).unsqueeze(-1)

    def reference(
        self,
        q: Float[Tensor, "b h n dh"],
        k: Float[Tensor, "b h s dh"],
        v: Float[Tensor, "b h s dh"],
        bias: Tensor,
    ) -> Float[Tensor, "b h n dh"]:
        """Exact SDPA with a virtual key, zero value, and a per-head additive sink logit.

        The supplied additive bias must broadcast to (b, h, n, s) and include every
        padding/causal/pair restriction for real keys. The sink is always visible,
        including rows with no real keys. This is deliberately a correctness reference,
        not a guarantee of a fused or memory-efficient kernel.
        """
        b, h, n, dh = q.shape
        s = k.shape[-2]
        sink_bias = rearrange(self.logit, "h -> 1 h 1 1").to(dtype=q.dtype)
        sink_bias = sink_bias.expand(b, h, n, 1)
        real_bias = bias.to(dtype=q.dtype).expand(b, h, n, s)
        mask = torch.cat((real_bias, sink_bias), dim=-1)
        k_with_sink = torch.cat((k, k.new_zeros(b, h, 1, dh)), dim=-2)
        v_with_sink = torch.cat((v, v.new_zeros(b, h, 1, dh)), dim=-2)
        return F.scaled_dot_product_attention(q, k_with_sink, v_with_sink, attn_mask=mask)

    if TYPE_CHECKING:
        __call__ = forward
