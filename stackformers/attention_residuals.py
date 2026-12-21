"""Full depth-wise attention residuals for a manually assembled encoder.

Reference: Attention Residuals (2026), https://arxiv.org/abs/2603.15031.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import torch
import torch.nn as nn
from torch import Tensor

from stackformers.attention.layout import call_self_attention

if TYPE_CHECKING:
    from collections.abc import Sequence

    from stackformers.attention.masking import SelfAttentionMask
    from stackformers.attention.protocols import SelfAttn
    from stackformers.feedforward.protocols import FeedForward
    from stackformers.norm.protocols import Norm
    from stackformers.sequence import SequenceInput


class DepthRead(Protocol):
    """Select a token representation from an immutable history of branch outputs."""

    def __call__(self, history: tuple[Tensor, ...]) -> Tensor: ...


class AttentionResidualRead(nn.Module):
    """A learned static query selects normalized keys and unnormalized depth values.

    Initialization gives uniform mixing. Softmax operates over depth, never tokens,
    so padded and packed representations admit exactly the same equation.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.key_norm = nn.RMSNorm(dim, eps=eps)
        self.query = nn.Linear(dim, 1, bias=False)
        nn.init.zeros_(self.query.weight)

    def forward(self, history: tuple[Tensor, ...]) -> Tensor:
        values = torch.stack(history, dim=0)
        keys = self.key_norm(values)
        logits = self.query(keys)
        weights = logits.softmax(dim=0)
        return (weights * values).sum(dim=0)

    if TYPE_CHECKING:
        __call__ = forward


class AttentionResidualLayer(nn.Module):
    """Replace both fixed residual sums by depth-wise reads.

    Each branch appends its raw output to the history; the input embedding remains
    the first value. Distinct read and normalization modules are injected for
    attention and feed-forward computation.
    """

    def __init__(
        self,
        self_attn: SelfAttn,
        ff: FeedForward,
        norm_attn: Norm,
        norm_ff: Norm,
        read_attn: DepthRead,
        read_ff: DepthRead,
    ) -> None:
        super().__init__()
        self.self_attn = self_attn
        self.ff = ff
        self.norm_attn = norm_attn
        self.norm_ff = norm_ff
        self.read_attn = read_attn
        self.read_ff = read_ff

    def forward(
        self,
        input: SequenceInput,
        history: tuple[Tensor, ...],
        *,
        self_attn_mask: SelfAttentionMask = "default",
    ) -> tuple[Tensor, ...]:
        attn_input = self.read_attn(history)
        normalized_attn = self.norm_attn(attn_input)
        self_out = call_self_attention(
            self.self_attn, input._replace(x=normalized_attn), self_attn_mask=self_attn_mask
        )
        history = (*history, self_out)

        ff_input = self.read_ff(history)
        normalized_ff = self.norm_ff(ff_input)
        ff_out = self.ff(normalized_ff)
        return (*history, ff_out)

    if TYPE_CHECKING:
        __call__ = forward


class AttentionResidualEncoder(nn.Module):
    """Full attention residual encoder with no changes to the ordinary Encoder.

    This reference retains all branch outputs and materializes a depth stack per read.
    It is intended for shallow research models, not a memory-optimized Block AttnRes
    implementation. All branches must preserve the input model width.
    """

    def __init__(
        self,
        layers: Sequence[AttentionResidualLayer],
        final_read: DepthRead,
        final_norm: Norm,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.final_read = final_read
        self.final_norm = final_norm

    def forward(
        self, input: SequenceInput, *, self_attn_mask: SelfAttentionMask = "default"
    ) -> Tensor:
        history = (input.x,)
        for layer in self.layers:
            history = layer(input, history, self_attn_mask=self_attn_mask)
        mixed = self.final_read(history)
        return self.final_norm(mixed)

    if TYPE_CHECKING:
        __call__ = forward
