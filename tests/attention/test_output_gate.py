from __future__ import annotations

import pytest
import torch
from einops import rearrange

from stackformers.attention.config import ChannelwiseGateConfig, HeadwiseGateConfig
from stackformers.attention.factory import build_output_gate
from stackformers.attention.output_gate import ChannelwiseGate, HeadwiseGate
from tests.conftest import atol

DIM, HEADS, DH = 32, 4, 8


@pytest.fixture(
    params=[
        HeadwiseGateConfig(dim=DIM, heads=HEADS),
        ChannelwiseGateConfig(dim=DIM, heads=HEADS, dim_head=DH),
    ]
)
def gate(
    request: pytest.FixtureRequest, device_dtype: tuple[torch.device, torch.dtype]
) -> HeadwiseGate | ChannelwiseGate:
    device, dtype = device_dtype
    module = build_output_gate(request.param)
    assert isinstance(module, (HeadwiseGate, ChannelwiseGate))
    return module.to(device=device, dtype=dtype)


def test_gates_modulate_heads(
    gate: HeadwiseGate | ChannelwiseGate,
    device_dtype: tuple[torch.device, torch.dtype],
) -> None:
    device, dtype = device_dtype
    with torch.no_grad():
        gate.linear.weight.zero_()
        gate.linear.bias.zero_()
    query = torch.randn(2, 5, DIM, device=device, dtype=dtype)
    output = torch.randn(2, 5, HEADS * DH, device=device, dtype=dtype)
    torch.testing.assert_close(gate(query, output), output * 0.5)
    flat = gate(rearrange(query, "b n d -> (b n) d"), rearrange(output, "b n d -> (b n) d"))
    torch.testing.assert_close(
        flat, rearrange(output * 0.5, "b n d -> (b n) d"), atol=atol(dtype), rtol=atol(dtype)
    )
