from __future__ import annotations

import math

import pytest
import torch
from einops import rearrange

from stackformers.attention.attention_sink import LearnableAttentionSink
from stackformers.attention.config import LearnableSinkConfig
from tests.conftest import atol

HEADS, DH = 2, 8


@pytest.fixture
def sink(device_dtype: tuple[torch.device, torch.dtype]) -> LearnableAttentionSink:
    device, dtype = device_dtype
    return LearnableAttentionSink(LearnableSinkConfig(heads=HEADS)).to(device=device, dtype=dtype)


def test_lse_rescale_matches_reference(
    sink: LearnableAttentionSink, device_dtype: tuple[torch.device, torch.dtype]
) -> None:
    device, dtype = device_dtype
    q = torch.randn(2, HEADS, 4, DH, device=device, dtype=dtype)
    k = torch.randn(2, HEADS, 5, DH, device=device, dtype=dtype)
    v = torch.randn_like(k)
    bias = torch.zeros(1, 1, 4, 5, device=device, dtype=dtype)
    bias[..., -1] = -torch.inf
    logits = q.float() @ k.float().transpose(-1, -2) / math.sqrt(DH) + bias.float()
    lse = torch.logsumexp(logits, dim=-1)
    output = logits.softmax(dim=-1) @ v.float()
    rescaled = sink(
        rearrange(output, "b h n dh -> b n h dh"),
        rearrange(lse, "b h n -> b n h"),
    )
    reference = sink.reference(q, k, v, bias)
    torch.testing.assert_close(
        rearrange(rescaled, "b n h dh -> b h n dh").to(dtype),
        reference,
        atol=atol(dtype),
        rtol=atol(dtype),
    )


def test_empty_real_key_rows(
    sink: LearnableAttentionSink, device_dtype: tuple[torch.device, torch.dtype]
) -> None:
    device, dtype = device_dtype
    q = torch.randn(1, HEADS, 2, DH, device=device, dtype=dtype)
    bias = torch.full((1, 1, 2, 2), -torch.inf, device=device, dtype=dtype)
    result = sink.reference(q, q, q, bias)
    torch.testing.assert_close(result, torch.zeros_like(result))


def test_gradients(device: torch.device) -> None:
    sink = LearnableAttentionSink(LearnableSinkConfig(heads=HEADS)).to(device)
    output = torch.randn(4, HEADS, DH, device=device, requires_grad=True)
    lse = torch.randn(4, HEADS, device=device, requires_grad=True)
    sink(output, lse).square().sum().backward()
    for gradient in (output.grad, lse.grad, sink.logit.grad):
        assert gradient is not None
        assert torch.isfinite(gradient).all()
