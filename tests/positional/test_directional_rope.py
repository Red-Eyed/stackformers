from __future__ import annotations

import pytest
import torch
from einops import rearrange
from pydantic import TypeAdapter

from stackformers.positional.config import (
    DirectionalRoPEConfig,
    PosEncodingConfig,
    UniformDirectionalRoPE2DConfig,
)
from stackformers.positional.directional_rope import (
    DirectionalRotaryEmbedding,
    uniform_2d_frequencies,
)
from stackformers.positional.factory import build_pos_encoding
from tests.conftest import atol

CONFIG = UniformDirectionalRoPE2DConfig(dim_head=16, directions=4, r_min=1, r_max=100)


@pytest.fixture
def rope(device_dtype: tuple[torch.device, torch.dtype]) -> DirectionalRotaryEmbedding:
    device, _ = device_dtype
    layer = build_pos_encoding(CONFIG)
    assert isinstance(layer, DirectionalRotaryEmbedding)
    return layer.to(device)


def test_config_roundtrip() -> None:
    adapter = TypeAdapter(PosEncodingConfig)
    config = uniform_2d_frequencies(CONFIG)
    assert len(config.frequency_vectors) == CONFIG.dim_head // 2
    for value in (CONFIG, config):
        assert adapter.validate_json(adapter.dump_json(value)) == value


def test_invalid_geometry() -> None:
    with pytest.raises(ValueError, match="one frequency vector"):
        DirectionalRoPEConfig(dim_head=4, coords=2, frequency_vectors=((1.0, 0.0),))


def test_padded_packed_translation_parity(
    rope: DirectionalRotaryEmbedding, device_dtype: tuple[torch.device, torch.dtype]
) -> None:
    device, dtype = device_dtype
    q = torch.randn(2, 2, 3, CONFIG.dim_head, device=device, dtype=dtype)
    k = torch.randn_like(q)
    pos = torch.randn(2, 3, 2, device=device)
    shift = torch.tensor([1.0, 2.0], device=device)
    q0, k0 = rope.forward_padded(q, k, pos, pos)
    q1, k1 = rope.forward_padded(q, k, pos + shift, pos + shift)
    scores = q0.float() @ k0.float().transpose(-1, -2)
    shifted = q1.float() @ k1.float().transpose(-1, -2)
    torch.testing.assert_close(scores, shifted, atol=atol(dtype), rtol=atol(dtype))
    qp, kp = rope.forward_packed(
        rearrange(q, "b h n d -> (b n) h d"),
        rearrange(k, "b h n d -> (b n) h d"),
        rearrange(pos, "b n c -> (b n) c"),
        rearrange(pos, "b n c -> (b n) c"),
    )
    torch.testing.assert_close(qp, rearrange(q0, "b h n d -> (b n) h d"))
    torch.testing.assert_close(kp, rearrange(k0, "b h n d -> (b n) h d"))
