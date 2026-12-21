from __future__ import annotations

import pytest
import torch

from stackformers.attention.config import HeadwiseGateConfig, SelfAttentionConfig
from stackformers.attention.gated_attention import GatedSelfAttention
from stackformers.attention.output_gate import HeadwiseGate
from stackformers.attention.self_attn import SelfAttention
from stackformers.positional.config import NoPosEncodingConfig
from stackformers.positional.none import NoPosEncoding
from stackformers.sequence import PaddedTensor
from tests.conftest import atol

DIM, HEADS, DH = 128, 2, 64


@pytest.fixture
def attention(
    device_dtype: tuple[torch.device, torch.dtype],
) -> GatedSelfAttention:
    device, dtype = device_dtype
    config = SelfAttentionConfig(dim=DIM, heads=HEADS, dim_head=DH)
    gate = HeadwiseGate(HeadwiseGateConfig(dim=DIM, heads=HEADS))
    with torch.no_grad():
        gate.linear.weight.zero_()
        gate.linear.bias.zero_()
    return GatedSelfAttention(config, NoPosEncoding(NoPosEncodingConfig()), gate).to(
        device=device, dtype=dtype
    )


def test_constant_gate_halves_attention_output(
    attention: GatedSelfAttention, device_dtype: tuple[torch.device, torch.dtype]
) -> None:
    device, dtype = device_dtype
    plain = SelfAttention(attention.config, NoPosEncoding(NoPosEncodingConfig())).to(
        device=device, dtype=dtype
    )
    plain.load_state_dict(
        {k: v for k, v in attention.state_dict().items() if not k.startswith("output_gate.")}
    )
    x = PaddedTensor.from_list([torch.randn(4, DIM, device=device, dtype=dtype)])
    for sequence in (x, x.to_packed()):
        torch.testing.assert_close(
            attention(sequence), plain(sequence) * 0.5, atol=atol(dtype), rtol=atol(dtype)
        )


def test_fused_projection_conversion_rejected(attention: GatedSelfAttention) -> None:
    with pytest.raises(TypeError, match="fused QKV"):
        attention.to_packed()
