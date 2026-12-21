"""Opt-in attention modules with query-conditioned SDPA output gates."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import Tensor

from stackformers.attention.cross_attn import CrossAttention
from stackformers.attention.self_attn import SelfAttention

if TYPE_CHECKING:
    from stackformers.attention.config import CrossAttentionConfig, SelfAttentionConfig
    from stackformers.attention.packed_cross_attn import PackedCrossAttention
    from stackformers.attention.packed_self_attn import PackedSelfAttention
    from stackformers.attention.protocols import AttentionOutputGate, AttnBias
    from stackformers.positional.protocols import PosEncoding


class GatedSelfAttention(SelfAttention):
    """Reuse self-attention projection, masks and layouts with an injected output gate."""

    def __init__(
        self,
        config: SelfAttentionConfig,
        pos_encoding: PosEncoding,
        output_gate: AttentionOutputGate,
        attn_bias: AttnBias | None = None,
    ) -> None:
        super().__init__(config, pos_encoding, attn_bias)
        self.output_gate = output_gate

    def _project_output(self, query: Tensor, output: Tensor) -> Tensor:
        gated = self.output_gate(query, output)
        return super()._project_output(query, gated)

    def to_packed(self) -> PackedSelfAttention:
        raise TypeError("Gated attention supports packed tokens but not fused QKV conversion")


class GatedCrossAttention(CrossAttention):
    """Reuse cross-attention with an injected gate computed from the query stream."""

    def __init__(
        self,
        config: CrossAttentionConfig,
        pos_encoding: PosEncoding,
        output_gate: AttentionOutputGate,
    ) -> None:
        super().__init__(config, pos_encoding)
        self.output_gate = output_gate

    def _project_output(self, query: Tensor, output: Tensor) -> Tensor:
        gated = self.output_gate(query, output)
        return super()._project_output(query, gated)

    def to_packed(self) -> PackedCrossAttention:
        raise TypeError("Gated attention supports packed tokens but not fused KV conversion")
