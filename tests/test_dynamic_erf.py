from __future__ import annotations

import pytest
import torch
from einops import rearrange
from pydantic import TypeAdapter

from stackformers.norm.config import DynamicErfConfig, NormConfig
from stackformers.norm.dynamic_erf import DynamicErf
from stackformers.norm.factory import build_norm
from tests.conftest import atol

DIM = 32


@pytest.fixture
def norm(device_dtype: tuple[torch.device, torch.dtype]) -> DynamicErf:
    device, dtype = device_dtype
    config = DynamicErfConfig(dim=DIM)
    layer = build_norm(config)
    assert isinstance(layer, DynamicErf)
    return layer.to(device=device, dtype=dtype)


def test_config_roundtrip() -> None:
    config = DynamicErfConfig(dim=DIM)
    adapter = TypeAdapter(NormConfig)
    assert adapter.validate_json(adapter.dump_json(config)) == config


def test_equation_and_layouts(
    norm: DynamicErf, device_dtype: tuple[torch.device, torch.dtype]
) -> None:
    device, dtype = device_dtype
    x = torch.randn(2, 5, DIM, device=device, dtype=dtype)
    expected = torch.erf(norm.alpha * x + norm.shift)
    torch.testing.assert_close(norm(x), expected, atol=atol(dtype), rtol=atol(dtype))
    packed = rearrange(x, "b n d -> (b n) d")
    torch.testing.assert_close(
        norm(packed), rearrange(norm(x), "b n d -> (b n) d"), atol=atol(dtype), rtol=atol(dtype)
    )


def test_parameter_gradients(device: torch.device) -> None:
    norm = DynamicErf(DynamicErfConfig(dim=DIM)).to(device)
    x = torch.randn(3, DIM, device=device, requires_grad=True)
    norm(x).square().sum().backward()
    assert x.grad is not None
    for parameter in norm.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
