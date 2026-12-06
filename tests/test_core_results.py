"""Expected core failures stay inspectable while public APIs keep their exceptions."""

from typing import TYPE_CHECKING

import pytest
import torch
from pydantic import ValidationError

from stackformers import decoder_cache as dc
from stackformers.attention.cache_validation import (
    matching_layer_counts,
    single_token,
    supported_self_attention,
)
from stackformers.attention.cached import CachedSelfAttentionWrapper
from stackformers.attention.config import (
    CrossAttentionConfig,
    SelfAttentionConfig,
    _validate_head_grouping,
)
from stackformers.attention.layout import matching_layouts
from stackformers.attention.self_attn import SelfAttention
from stackformers.decoder import Decoder, DecoderLayerBase
from stackformers.decoder_cache import CachedDecoderWrapper, _cached_layer, _unwrap_decoder
from stackformers.positional.config import RoPE1DConfig, RoPE2DConfig, RoPENDConfig, YaRNConfig
from stackformers.positional.none import NoPosEncoding
from stackformers.positional.rope1d import RotaryEmbedding1D
from stackformers.positional.rope2d import RotaryEmbedding2D
from stackformers.positional.validation import rotary_head_width
from stackformers.presets.decoder import TransformerDecoder, plain_decoder_config
from stackformers.presets.variable_width_encoder import (
    _validate_width_schedule,
    variable_width_encoder_config,
)
from stackformers.result import Err, Ok
from stackformers.sequence import PaddedTensor
from tests.sequence_helpers import make_padded_input

if TYPE_CHECKING:
    from stackformers.sequence import SequenceInput


@pytest.fixture
def padded_input() -> PaddedTensor:
    """Provide native sequence records for joint layout validation."""
    return make_padded_input(torch.zeros(1, 2, 64), torch.ones(1, 2, dtype=torch.bool))


@pytest.fixture
def decoder() -> Decoder:
    """Provide a supported decoder whose cache admission can be exercised independently."""
    return TransformerDecoder(plain_decoder_config(dim=64, heads=1, num_layers=1))._decoder


@pytest.mark.parametrize("packed_queries", [False, True])
def test_layout_failure_is_a_result(padded_input: PaddedTensor, packed_queries: bool) -> None:
    """Both mismatched orders return inspectable errors without raising in the core."""
    packed = padded_input.to_packed()
    queries: SequenceInput = packed if packed_queries else padded_input
    context: SequenceInput = padded_input if packed_queries else packed
    outcome = matching_layouts(queries, context)
    assert isinstance(outcome, Err)
    assert isinstance(outcome.error, ValueError)
    assert str(outcome.error) == "cross-attention inputs must have matching layouts"


@pytest.mark.parametrize("packed", [False, True])
def test_layout_success_preserves_native_records(padded_input: PaddedTensor, packed: bool) -> None:
    """Validation returns the original pair rather than copying tensors or metadata."""
    sequence: SequenceInput = padded_input.to_packed() if packed else padded_input
    outcome = matching_layouts(sequence, sequence)
    assert isinstance(outcome, Ok)
    queries, context = outcome.value
    assert queries is sequence
    assert context is sequence


@pytest.mark.parametrize(
    ("heads", "kv_heads", "message"),
    [
        (4, 3, "heads (4) must be divisible by kv_heads (3)"),
        (4, 8, "heads (4) must be divisible by kv_heads (8)"),
    ],
)
@pytest.mark.parametrize("config_type", [SelfAttentionConfig, CrossAttentionConfig])
def test_head_geometry_failure_is_data_then_pydantic_error(
    config_type: type[SelfAttentionConfig] | type[CrossAttentionConfig],
    heads: int,
    kv_heads: int | None,
    message: str,
    recwarn: pytest.WarningsRecorder,
) -> None:
    """Core dimension failures are silent data; the public config retains ValidationError."""
    outcome = _validate_head_grouping(heads, kv_heads)
    assert isinstance(outcome, Err)
    assert str(outcome.error) == message
    assert len(recwarn) == 0
    with pytest.raises(ValidationError) as caught:
        config_type(dim=512, heads=heads, kv_heads=kv_heads)
    assert caught.value.errors()[0]["ctx"]["error"].args == (message,)


def test_yarn_ordering_failure_is_data_then_pydantic_error() -> None:
    """Bypass ingress only to test the pure check, then exercise real public admission."""
    config = YaRNConfig.model_construct(
        scale=2.0, original_max_seq_len=16, beta_fast=1.0, beta_slow=2.0
    )
    outcome = config._beta_ordering_result()
    assert isinstance(outcome, Err)
    with pytest.raises(ValidationError) as caught:
        YaRNConfig(scale=2.0, original_max_seq_len=16, beta_fast=1.0, beta_slow=2.0)
    assert caught.value.errors()[0]["ctx"]["error"].args == outcome.error.args


@pytest.mark.parametrize(("dim_head", "r_max"), [(6, 2.0), (4, 2.0), (8, 1.0)])
def test_rotary_geometry_failure_is_data_then_pydantic_error(dim_head: int, r_max: float) -> None:
    """Divisibility, band count, and spatial range failures retain boundary diagnostics."""
    config = RoPENDConfig.model_construct(dim_head=dim_head, coords=2, r_min=1.0, r_max=r_max)
    outcome = config._geometry_result()
    assert isinstance(outcome, Err)
    with pytest.raises(ValidationError) as caught:
        RoPENDConfig(dim_head=dim_head, coords=2, r_min=1.0, r_max=r_max)
    assert caught.value.errors()[0]["ctx"]["error"].args == outcome.error.args


@pytest.mark.parametrize(
    ("d_models", "dim_heads"), [([], []), ([64], []), ([0], [64]), ([65], [64])]
)
def test_width_schedule_failure_is_data_then_value_error(
    d_models: list[int],
    dim_heads: list[int],
) -> None:
    """The preset still raises the same validation message from its Result core."""
    outcome = _validate_width_schedule(d_models, dim_heads)
    assert isinstance(outcome, Err)
    with pytest.raises(ValueError) as caught:
        variable_width_encoder_config(d_models=d_models, dim_heads=dim_heads)
    assert caught.value.args == outcome.error.args


@pytest.mark.parametrize(("dim_head", "divisor"), [(3, 2), (6, 4)])
def test_rotary_width_validation_boundary(dim_head: int, divisor: int) -> None:
    """1D retains its constructor assertion; calibrated 2D validates geometry in its config."""
    match divisor:
        case 2:
            message = "dim_head must be even for RoPE"
        case _:
            message = "dim_head must be divisible by 4 for 2-D RoPE"
    outcome = rotary_head_width(dim_head, divisor, message)
    assert isinstance(outcome, Err)
    if divisor == 4:
        with pytest.raises(ValueError, match="divisible by 2"):
            RoPE2DConfig(dim_head=dim_head, r_min=1.0, r_max=64.0)
        return
    with pytest.raises(AssertionError) as caught:
        match divisor:
            case 2:
                RotaryEmbedding1D(RoPE1DConfig(dim_head=dim_head))
            case _:
                RotaryEmbedding2D(RoPE2DConfig(dim_head=dim_head, r_min=1.0, r_max=64.0))
    assert caught.value.args == outcome.error.args


@pytest.mark.parametrize(("causal", "window_size"), [(False, None), (True, 4)])
@pytest.mark.parametrize("packed", [False, True])
def test_unsupported_cache_equation_is_data_then_exception(
    causal: bool,
    window_size: int | None,
    packed: bool,
) -> None:
    """Cache admission reports unsupported equations before the wrapper applies policy."""
    attention = SelfAttention(
        SelfAttentionConfig(dim=64, heads=1, causal=causal, window_size=window_size),
        NoPosEncoding(),
    )
    wrapped = attention.to_packed() if packed else attention
    outcome = supported_self_attention(wrapped)
    assert isinstance(outcome, Err)
    with pytest.raises(NotImplementedError) as caught:
        CachedSelfAttentionWrapper(wrapped)
    assert caught.value.args == outcome.error.args


@pytest.mark.parametrize("token_count", [0, 2])
def test_invalid_cached_token_count_is_data(token_count: int) -> None:
    """Unsupported step lengths return the existing diagnostic without unwinding."""
    outcome = single_token(token_count)
    assert isinstance(outcome, Err)
    assert str(outcome.error) == "cached self-attention requires exactly one target token"


@pytest.mark.parametrize(
    ("cross_layers", "self_layers", "message"),
    [
        (1, 1, "cross cache has 1 layers, decoder has 2"),
        (2, 1, "self cache has 1 layers, decoder has 2"),
    ],
)
def test_cache_layer_failures_preserve_validation_order(
    cross_layers: int,
    self_layers: int,
    message: str,
) -> None:
    """Core validation selects the established first error when both caches mismatch."""
    outcome = matching_layer_counts(cross_layers, self_layers, 2)
    assert isinstance(outcome, Err)
    assert str(outcome.error) == message


def test_decoder_resolution_failure_is_data_then_type_error() -> None:
    """An unsupported public module stays diagnosable through the core Result interface."""
    module = torch.nn.Identity()
    outcome = _unwrap_decoder(module)
    assert isinstance(outcome, Err)
    with pytest.raises(TypeError) as caught:
        CachedDecoderWrapper(module)
    assert caught.value.args == outcome.error.args


def test_cached_layer_returns_expected_admission_failure(decoder: Decoder) -> None:
    """Recoverable cache admission fails as data before a public executor is constructed."""
    layer = decoder.layers[0]
    assert isinstance(layer, DecoderLayerBase)
    layer.self_attn = SelfAttention(SelfAttentionConfig(dim=64, heads=1), NoPosEncoding())
    outcome = _cached_layer(layer)
    assert isinstance(outcome, Err)
    assert isinstance(outcome.error, NotImplementedError)
    with pytest.raises(NotImplementedError) as caught:
        CachedDecoderWrapper(decoder)
    assert caught.value.args == outcome.error.args


@pytest.mark.parametrize("component", ["self_type", "self_equation", "cross_type"])
def test_cached_layer_rejects_before_constructor(
    decoder: Decoder, monkeypatch: pytest.MonkeyPatch, component: str
) -> None:
    """Expected validation failures never enter a constructor and unwind an exception."""
    layer = decoder.layers[0]
    assert isinstance(layer, DecoderLayerBase)
    match component:
        case "self_type":
            layer.self_attn = torch.nn.Identity()
        case "self_equation":
            layer.self_attn = SelfAttention(SelfAttentionConfig(dim=64, heads=1), NoPosEncoding())
        case "cross_type":
            layer.cross_attn = torch.nn.Identity()

    def construct(layer: DecoderLayerBase) -> dc.CachedDecoderLayerBase:
        """Fail if core admission incorrectly delegates validation to a raising constructor."""
        pytest.fail("recoverable admission must finish before construction")

    monkeypatch.setattr(dc, "CachedDecoderLayer", construct)
    outcome = _cached_layer(layer)
    assert isinstance(outcome, Err)
