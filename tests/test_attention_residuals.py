from __future__ import annotations

import pytest
import torch

from stackformers.attention.config import SelfAttentionConfig
from stackformers.attention.self_attn import SelfAttention
from stackformers.attention_residuals import (
    AttentionResidualEncoder,
    AttentionResidualLayer,
    AttentionResidualRead,
)
from stackformers.feedforward.config import SwiGLUConfig
from stackformers.feedforward.factory import build_ff
from stackformers.positional.config import NoPosEncodingConfig
from stackformers.positional.none import NoPosEncoding
from stackformers.sequence import PaddedTensor
from tests.conftest import atol

DIM = 64


@pytest.fixture
def mixer(device_dtype: tuple[torch.device, torch.dtype]) -> AttentionResidualRead:
    device, dtype = device_dtype
    return AttentionResidualRead(DIM).to(device=device, dtype=dtype)


def test_zero_initialized_read_is_uniform(
    mixer: AttentionResidualRead, device_dtype: tuple[torch.device, torch.dtype]
) -> None:
    device, dtype = device_dtype
    history = tuple(torch.randn(5, DIM, device=device, dtype=dtype) for _ in range(3))
    expected = torch.stack(history).mean(dim=0)
    torch.testing.assert_close(mixer(history), expected, atol=atol(dtype), rtol=atol(dtype))


def test_read_has_depth_query_gradient(device: torch.device) -> None:
    mixer = AttentionResidualRead(DIM).to(device)
    history = tuple(torch.randn(4, DIM, device=device, requires_grad=True) for _ in range(3))
    mixer(history).square().sum().backward()
    assert mixer.query.weight.grad is not None
    assert torch.isfinite(mixer.query.weight.grad).all()
    for value in history:
        assert value.grad is not None


@pytest.fixture
def encoder(device_dtype: tuple[torch.device, torch.dtype]) -> AttentionResidualEncoder:
    device, dtype = device_dtype
    layers = [
        AttentionResidualLayer(
            SelfAttention(
                SelfAttentionConfig(dim=DIM, heads=1, dim_head=DIM),
                NoPosEncoding(NoPosEncodingConfig()),
            ),
            build_ff(SwiGLUConfig(dim=DIM)),
            torch.nn.RMSNorm(DIM),
            torch.nn.RMSNorm(DIM),
            AttentionResidualRead(DIM),
            AttentionResidualRead(DIM),
        )
        for _ in range(2)
    ]
    return AttentionResidualEncoder(layers, AttentionResidualRead(DIM), torch.nn.RMSNorm(DIM)).to(
        device=device, dtype=dtype
    )


def test_encoder_layout_parity(
    encoder: AttentionResidualEncoder, device_dtype: tuple[torch.device, torch.dtype]
) -> None:
    device, dtype = device_dtype
    input = PaddedTensor.from_list(
        [
            torch.randn(5, DIM, device=device, dtype=dtype),
            torch.randn(3, DIM, device=device, dtype=dtype),
        ]
    )
    assert isinstance(input.mask, torch.Tensor)
    padded = encoder(input)
    packed = encoder(input.to_packed())
    torch.testing.assert_close(padded[input.mask], packed, atol=atol(dtype), rtol=atol(dtype))
