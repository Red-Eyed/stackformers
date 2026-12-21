"""Attention settings with Result-based geometry checks and Pydantic admission."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import (
    BaseModel,
    BeforeValidator,
    Field,
    JsonValue,
    ValidationInfo,
    field_validator,
    model_validator,
)

from stackformers._result import unwrap_or_raise
from stackformers.alignment import AlignmentConfig
from stackformers.result import Err, Ok, Result

if TYPE_CHECKING:
    from stackformers.attention.protocols import AttnBias, CrossAttn, SelfAttn
    from stackformers.positional.protocols import PosEncoding

_ALIGN = 64  # tensor-core alignment for FP16/BF16


def _validate_head_grouping(heads: int, kv_heads: int | None) -> Result[tuple[()], ValueError]:
    """Check head grouping without emitting warnings or raising validation failures."""
    kv_h = kv_heads if kv_heads is not None else heads
    if heads % kv_h != 0:
        return Err(ValueError(f"heads ({heads}) must be divisible by kv_heads ({kv_h})"))
    return Ok(())


def _warn_attn_dims(dim: int, heads: int, dim_head: int) -> None:
    """Emit construction-time throughput and non-square projection diagnostics."""
    if dim_head % _ALIGN != 0:
        warnings.warn(
            f"dim_head={dim_head} is not a multiple of {_ALIGN}. "
            "Unaligned head dimension reduces GPU throughput on tensor-core hardware. "
            f"Nearest aligned values: {(dim_head // _ALIGN) * _ALIGN} or "
            f"{(dim_head // _ALIGN + 1) * _ALIGN}.",
            UserWarning,
            stacklevel=3,
        )
    projected = heads * dim_head
    if projected != dim:
        warnings.warn(
            f"heads * dim_head = {heads} * {dim_head} = {projected}, "
            f"which does not equal dim={dim}. "
            "The Q/K/V projections are non-square — this is valid but may not be intentional. "
            f"Standard transformers use dim_head = dim // heads = {dim // heads}.",
            UserWarning,
            stacklevel=3,
        )


class _SelfAttentionConfigBase(BaseModel, frozen=True):
    """Immutable attention geometry and execution settings fixed at construction."""

    dim: int = Field(
        gt=0,
        description="Model (embedding) dimension — input and output width of the attention sublayer.",  # noqa: E501
    )
    heads: int = Field(default=8, gt=0, description="Number of query heads.")
    alignment: AlignmentConfig | None = None
    dim_head: int = Field(
        default=64,
        validate_default=True,
        gt=0,
        description=(
            "Dimension per head. Internal query width is heads * dim_head,"
            " which need not equal dim (non-square projections are valid)."
        ),
    )
    kv_heads: int | None = Field(
        default=None,
        description=(
            "Number of key/value heads. None = equal to heads (standard MHA)."
            " Set to 1 for MQA or any divisor of heads for GQA."
        ),
    )
    causal: bool = Field(
        default=False,
        description=(
            "Apply a causal mask so each position attends only to itself and earlier positions."
        ),
    )
    dropout: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Dropout probability applied to the output projection, during training only.",
    )
    window_size: int | None = Field(
        default=None,
        description=(
            "Sliding-window width. None = global attention."
            " A positive integer restricts each token to a local window of that width."
        ),
    )
    qk_norm: bool = Field(
        default=False,
        description=(
            "Apply RMSNorm to queries and keys (in head space) before the dot product."
            " Stabilises logit scale at large depth or large dim_head."
        ),
    )

    @field_validator("dim_head")
    @classmethod
    def _round_dim_head(cls, value: int, info: ValidationInfo) -> int:
        """Resolve head geometry before admission, warnings, and module construction."""
        match info.data.get("alignment"):
            case AlignmentConfig() as rounding:
                return unwrap_or_raise(rounding.round_dimension(value))
            case _:
                return value

    @model_validator(mode="after")
    def _validate(self) -> Self:
        """Translate core validation failures into the existing Pydantic error contract."""
        unwrap_or_raise(_validate_head_grouping(self.heads, self.kv_heads))
        _warn_attn_dims(self.dim, self.heads, self.dim_head)
        return self

    @property
    def effective_kv_heads(self) -> int:
        return self.kv_heads if self.kv_heads is not None else self.heads

    @property
    def groups(self) -> int:
        return self.heads // self.effective_kv_heads


class SelfAttentionConfig(_SelfAttentionConfigBase):
    """Self-attention with separate Q/K/V projections and ordinary checkpoint names."""

    kind: Literal["self_attention"] = "self_attention"

    def build(self, pos_encoding: PosEncoding, attn_bias: AttnBias | None = None) -> SelfAttn:
        """Build self-attention with separate projections."""
        from stackformers.attention.self_attn import SelfAttention

        return SelfAttention(self, pos_encoding, attn_bias)


class PackedSelfAttentionConfig(_SelfAttentionConfigBase):
    """Self-attention with one QKV projection, including unequal GQA/MQA widths."""

    kind: Literal["packed_self_attention"] = "packed_self_attention"

    def build(self, pos_encoding: PosEncoding, attn_bias: AttnBias | None = None) -> SelfAttn:
        """Build self-attention with a packed QKV projection."""
        from stackformers.attention.packed_self_attn import PackedSelfAttention

        return PackedSelfAttention(self, pos_encoding, attn_bias)


def _legacy_self_attention_kind(
    value: SelfAttentionConfig | PackedSelfAttentionConfig | dict[str, JsonValue],
) -> SelfAttentionConfig | PackedSelfAttentionConfig | dict[str, JsonValue]:
    """Read legacy untagged attention JSON as the original separate-projection layout."""
    match value:
        case dict() if "kind" not in value:
            return {**value, "kind": "self_attention"}
        case _:
            return value


SelfAttentionVariantConfig = Annotated[
    SelfAttentionConfig | PackedSelfAttentionConfig,
    Field(discriminator="kind"),
    BeforeValidator(_legacy_self_attention_kind),
]


class NoAttnBiasConfig(BaseModel):
    """No attention bias — leaves varlen_attn available on the packed path."""

    kind: Literal["none"] = "none"

    def build(self) -> AttnBias:
        """Build the null attention bias."""
        from stackformers.attention.bias import NoAttnBias

        return NoAttnBias()


class DistanceBiasConfig(BaseModel):
    """Config for RelativeDistanceBias.

    Attention logits gain a learned function of the Euclidean distance between node
    positions, making them invariant to global translation and rotation of the node set.
    Use with NoPosEncodingConfig: a rotary encoding would reintroduce a preferred frame.
    """

    kind: Literal["distance"] = "distance"
    heads: int = Field(gt=0, description="Number of query heads. Must match the attention config.")
    r_max: float = Field(
        gt=0.0,
        description=(
            "Largest pairwise node distance to resolve. Radial-basis shells are spread over"
            " [0, r_max]; pairs further apart fall in the tail of the outermost shell and become"
            " indistinguishable. Measure it from the data — a high percentile of the pairwise"
            " distance distribution, not the maximum, which is an outlier."
        ),
    )
    num_rbf: int = Field(
        default=32,
        gt=1,
        description=(
            "Number of Gaussian radial-basis shells. Distance resolution is r_max / (num_rbf - 1);"
            " raising it sharpens the profile a head can learn but costs a (b, n, s, num_rbf)"
            " intermediate, which dominates activation memory at large node counts."
        ),
    )

    def build(self) -> AttnBias:
        """Build the learned relative distance bias."""
        from stackformers.attention.distance_bias import RelativeDistanceBias

        return RelativeDistanceBias(self)


AttnBiasConfig = Annotated[
    NoAttnBiasConfig | DistanceBiasConfig,
    Field(discriminator="kind"),
]


class _CrossAttentionConfigBase(BaseModel, frozen=True):
    """Immutable cross-attention settings shared with the constructed projections."""

    dim: int = Field(
        gt=0,
        description="Model (embedding) dimension — input and output width of the attention sublayer.",  # noqa: E501
    )
    heads: int = Field(default=8, gt=0, description="Number of query heads.")
    alignment: AlignmentConfig | None = None
    dim_head: int = Field(
        default=64,
        validate_default=True,
        gt=0,
        description=(
            "Dimension per head. Internal query width is heads * dim_head,"
            " which need not equal dim (non-square projections are valid)."
        ),
    )
    kv_heads: int | None = Field(
        default=None,
        description=(
            "Number of key/value heads. None = equal to heads (standard MHA)."
            " Set to 1 for MQA or any divisor of heads for GQA."
        ),
    )
    dropout: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Dropout probability applied to the output projection, during training only.",
    )
    qk_norm: bool = Field(
        default=False,
        description=(
            "Apply RMSNorm to queries and keys (in head space) before the dot product."
            " Stabilises logit scale at large depth or large dim_head."
        ),
    )

    @field_validator("dim_head")
    @classmethod
    def _round_dim_head(cls, value: int, info: ValidationInfo) -> int:
        """Resolve head geometry before admission, warnings, and module construction."""
        match info.data.get("alignment"):
            case AlignmentConfig() as rounding:
                return unwrap_or_raise(rounding.round_dimension(value))
            case _:
                return value

    @model_validator(mode="after")
    def _validate(self) -> Self:
        """Translate core validation failures into the existing Pydantic error contract."""
        unwrap_or_raise(_validate_head_grouping(self.heads, self.kv_heads))
        _warn_attn_dims(self.dim, self.heads, self.dim_head)
        return self

    @property
    def effective_kv_heads(self) -> int:
        return self.kv_heads if self.kv_heads is not None else self.heads

    @property
    def groups(self) -> int:
        return self.heads // self.effective_kv_heads


class CrossAttentionConfig(_CrossAttentionConfigBase):
    """Cross-attention with separate query, key, and value projections."""

    kind: Literal["cross_attention"] = "cross_attention"

    def build(self, pos_encoding: PosEncoding) -> CrossAttn:
        """Build cross-attention with separate projections."""
        from stackformers.attention.cross_attn import CrossAttention

        return CrossAttention(self, pos_encoding)


class PackedCrossAttentionConfig(_CrossAttentionConfigBase):
    """Cross-attention with a separate query projection and one context KV projection."""

    kind: Literal["packed_cross_attention"] = "packed_cross_attention"

    def build(self, pos_encoding: PosEncoding) -> CrossAttn:
        """Build cross-attention with a packed context KV projection."""
        from stackformers.attention.packed_cross_attn import PackedCrossAttention

        return PackedCrossAttention(self, pos_encoding)


def _legacy_cross_attention_kind(
    value: CrossAttentionConfig | PackedCrossAttentionConfig | dict[str, JsonValue],
) -> CrossAttentionConfig | PackedCrossAttentionConfig | dict[str, JsonValue]:
    """Read legacy untagged cross-attention JSON without changing its checkpoint layout."""
    match value:
        case dict() if "kind" not in value:
            return {**value, "kind": "cross_attention"}
        case _:
            return value


CrossAttentionVariantConfig = Annotated[
    CrossAttentionConfig | PackedCrossAttentionConfig,
    Field(discriminator="kind"),
    BeforeValidator(_legacy_cross_attention_kind),
]
