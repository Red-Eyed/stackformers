"""Construct attention implementations and biases from their configurations."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from stackformers.attention.config import (
        AttnBiasConfig,
        CrossAttentionVariantConfig,
        SelfAttentionVariantConfig,
    )
    from stackformers.attention.protocols import AttnBias, CrossAttn, SelfAttn
    from stackformers.positional.protocols import PosEncoding


def build_attn_bias(config: AttnBiasConfig) -> AttnBias:
    """Build the attention bias described by the config."""
    return config.build()


def build_self_attn(
    config: SelfAttentionVariantConfig,
    pos_encoding: PosEncoding,
    attn_bias: AttnBias | None = None,
) -> SelfAttn:
    """Construct the configured QKV layout directly, without an intermediate conversion."""
    return config.build(pos_encoding, attn_bias)


def build_cross_attn(config: CrossAttentionVariantConfig, pos_encoding: PosEncoding) -> CrossAttn:
    """Construct the configured context KV layout directly."""
    return config.build(pos_encoding)
