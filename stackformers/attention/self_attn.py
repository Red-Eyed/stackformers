"""Self-attention over padded, packed and explicitly all-valid sequences."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch.nn as nn
from einops import rearrange, repeat
from torch import Tensor
from typing_extensions import override

from stackformers._result import unwrap_or_raise
from stackformers.attention.bias import NoAttnBias
from stackformers.attention.masking import SelfAttentionMask, resolve_self_mask
from stackformers.attention.ops import (
    _repeat_padded_kv_heads,
    packed_attn_or_fallback,
    padded_sdpa,
)
from stackformers.sequence import (
    AllValid,
    PackedTensor,
    PaddedTensor,
    SequenceInput,
    packed_to_padded,
)

if TYPE_CHECKING:
    from stackformers.attention.config import SelfAttentionConfig
    from stackformers.attention.packed_self_attn import PackedSelfAttention
    from stackformers.attention.protocols import AttnBias
    from stackformers.positional.protocols import PosEncoding


class SelfAttention(nn.Module):
    """Multi-head self-attention.

    window_size=None (default) → global attention.
    window_size=w             → sliding-window attention with width w.

    Pass PaddedTensor for inference or export, PackedTensor for training — same weights.
    Falls back to padded SDPA when varlen_attn is unavailable (CPU, float32, torch.export)
    or when an attention bias is provided.
    """

    def __init__(
        self,
        config: SelfAttentionConfig,
        pos_encoding: PosEncoding,
        attn_bias: AttnBias | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        h, kv_h, dh = config.heads, config.effective_kv_heads, config.dim_head
        self.to_q = nn.Linear(config.dim, h * dh, bias=False)
        self.to_k = nn.Linear(config.dim, kv_h * dh, bias=False)
        self.to_v = nn.Linear(config.dim, kv_h * dh, bias=False)
        self.to_out = nn.Linear(h * dh, config.dim, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        self.pos_encoding = pos_encoding
        self.attn_bias = NoAttnBias() if attn_bias is None else attn_bias
        self.q_norm: nn.Module = nn.RMSNorm(dh) if config.qk_norm else nn.Identity()
        self.k_norm: nn.Module = nn.RMSNorm(dh) if config.qk_norm else nn.Identity()
        nn.init.normal_(self.to_out.weight, std=0.02)

    def _project_output(self, query: Tensor, output: Tensor) -> Tensor:
        """Project merged attention heads; subclasses can modulate them first."""
        return self.dropout(self.to_out(output))

    def _forward_padded(self, input: PaddedTensor, self_attn_mask: SelfAttentionMask) -> Tensor:
        """Share projection and positional math across the two dense validity contracts."""
        cfg = self.config
        h, kv_h, groups = cfg.heads, cfg.effective_kv_heads, cfg.groups
        x = input.x
        q = self.q_norm(rearrange(self.to_q(x), "b n (h d) -> b h n d", h=h))
        k = self.k_norm(rearrange(self.to_k(x), "b n (h d) -> b h n d", h=kv_h))
        v = rearrange(self.to_v(x), "b n (h d) -> b h n d", h=kv_h)
        if groups > 1:
            k = _repeat_padded_kv_heads(k, groups)
            v = _repeat_padded_kv_heads(v, groups)
        q, k = self.pos_encoding.forward_padded(q, k, input.abs_positions, input.abs_positions)
        match input.mask:
            case AllValid():
                if type(self.attn_bias) is not NoAttnBias:
                    raise ValueError("all-valid attention requires NoAttnBias")
                bias = None
            case Tensor():
                bias = self.attn_bias(input)
        causal, window, allowed = unwrap_or_raise(
            resolve_self_mask(
                self_attn_mask, cfg.causal, cfg.window_size, input.x.shape[1], input.x.device
            )
        )
        out = padded_sdpa(q, k, v, input.mask, causal, window, bias, allowed)
        projected = self._project_output(x, rearrange(out, "b h n d -> b n (h d)"))
        return projected

    def _forward_packed(self, input: PackedTensor, self_attn_mask: SelfAttentionMask) -> Tensor:
        cfg = self.config
        h, kv_h, groups = cfg.heads, cfg.effective_kv_heads, cfg.groups
        x = input.x
        q = self.q_norm(rearrange(self.to_q(x), "nt (h d) -> nt h d", h=h))
        k = self.k_norm(rearrange(self.to_k(x), "nt (h d) -> nt h d", h=kv_h))
        v = rearrange(self.to_v(x), "nt (h d) -> nt h d", h=kv_h)
        if groups > 1:
            k = repeat(k, "nt h d -> nt (h g) d", g=groups)
            v = repeat(v, "nt h d -> nt (h g) d", g=groups)
        q, k = self.pos_encoding.forward_packed(q, k, input.abs_positions, input.abs_positions)
        match self.attn_bias:
            case NoAttnBias():
                bias = None
            case _:
                bias = self.attn_bias(packed_to_padded(input))
        causal, window, allowed = unwrap_or_raise(
            resolve_self_mask(
                self_attn_mask, cfg.causal, cfg.window_size, input.max_seqlen, input.x.device
            )
        )
        out = packed_attn_or_fallback(q, k, v, input, input, causal, window, bias, allowed)
        projected = self._project_output(x, rearrange(out, "nt h d -> nt (h d)"))
        return projected

    @override
    def forward(
        self, input: SequenceInput, *, self_attn_mask: SelfAttentionMask = "default"
    ) -> Tensor:
        """Attend with per-call visibility; explicit masks override causal/window defaults."""
        match input:
            case PaddedTensor():
                return self._forward_padded(input, self_attn_mask)
            case PackedTensor():
                return self._forward_packed(input, self_attn_mask)

    def to_packed(self) -> PackedSelfAttention:
        """Copy weights into packed QKV projections; convert before creating an optimizer."""
        from stackformers.attention.packed_self_attn import PackedSelfAttention

        return PackedSelfAttention.from_unpacked(self)

    if TYPE_CHECKING:
        __call__ = forward
