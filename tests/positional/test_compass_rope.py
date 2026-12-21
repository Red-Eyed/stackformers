from __future__ import annotations

import pytest
import torch
from einops import rearrange
from pydantic import TypeAdapter, ValidationError

from stackformers import (
    CompassFrequencies,
    PosEncodingConfig,
    RoPENDConfig,
    build_pos_encoding,
)
from stackformers.positional.compass_rope import CompassRotaryEmbedding2D
from tests.conftest import atol


@pytest.fixture
def config() -> RoPENDConfig:
    return RoPENDConfig(
        dim_head=10, r_min=1.0, r_max=(64.0, 64.0), frequencies=CompassFrequencies(heads=2)
    )


@pytest.fixture
def rope(config: RoPENDConfig) -> CompassRotaryEmbedding2D:
    layer = build_pos_encoding(config)
    assert isinstance(layer, CompassRotaryEmbedding2D)
    return layer


def test_config_round_trip_and_dispatch(config: RoPENDConfig) -> None:
    adapter = TypeAdapter(PosEncodingConfig)
    restored = adapter.validate_json(adapter.dump_json(config))
    assert restored == config
    assert isinstance(build_pos_encoding(restored), CompassRotaryEmbedding2D)


@pytest.mark.parametrize(
    ("coords", "dim_head", "r_min", "message"),
    [
        (3, 10, 1.0, "two coordinate axes"),
        (2, 5, 1.0, "even dim_head"),
        (2, 2, 1.0, "at least 4"),
        (2, 10, (1.0, 2.0), "matching bounds"),
    ],
)
def test_invalid_compass_geometry(
    coords: int, dim_head: int, r_min: float | tuple[float, ...], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        RoPENDConfig(
            dim_head=dim_head,
            coords=coords,
            r_min=r_min,
            r_max=64.0,
            frequencies=CompassFrequencies(heads=2),
        )


def _paper_mixed_frequencies(rope: CompassRotaryEmbedding2D) -> torch.Tensor:
    """Evaluate the unitary complex transform from Section 5.2 and Appendix F."""
    directions = torch.polar(torch.ones_like(rope.angles), rope.angles)
    return torch.fft.fft(rope.radii * directions, norm="ortho")


def _paper_phase(positions: torch.Tensor, frequencies: torch.Tensor) -> torch.Tensor:
    """Evaluate the polar cosine expression in Equation 11."""
    x, y = positions.unbind(dim=-1)
    distance = torch.hypot(x, y)
    azimuth = torch.atan2(y, x)
    relative_angle = azimuth[..., None, None] - frequencies.angle()
    return distance[..., None, None] * frequencies.abs() * relative_angle.cos()


def _complex_pairs(tensor: torch.Tensor) -> torch.Tensor:
    real, imaginary = tensor.float().chunk(2, dim=-1)
    return torch.complex(real, imaginary)


def _reference_rotation(
    tensor: torch.Tensor, positions: torch.Tensor, frequencies: torch.Tensor
) -> torch.Tensor:
    phase = _paper_phase(positions, frequencies)
    phase = rearrange(phase, "b n h p -> b h n p")
    factors = torch.polar(torch.ones_like(phase), phase)
    rotated = _complex_pairs(tensor) * factors
    return torch.cat((rotated.real, rotated.imag), dim=-1).to(tensor.dtype)


def test_matches_paper_rotation_in_both_layouts(
    rope: CompassRotaryEmbedding2D, device_dtype: tuple[torch.device, torch.dtype]
) -> None:
    device, dtype = device_dtype
    rope = rope.to(device)
    q = torch.randn(2, rope.heads, 3, rope.dim_head, device=device, dtype=dtype)
    k = torch.randn(2, rope.heads, 4, rope.dim_head, device=device, dtype=dtype)
    q_positions = torch.randn(2, 3, 2, device=device)
    k_positions = torch.randn(2, 4, 2, device=device)
    q_positions[0, 0] = 0.0

    with torch.no_grad():
        rope.radii[:, ::2].neg_()
    frequencies = _paper_mixed_frequencies(rope)
    q_padded, k_padded = rope.forward_padded(q, k, q_positions, k_positions)
    q_packed, k_packed = rope.forward_packed(
        rearrange(q, "b h n dh -> (b n) h dh"),
        rearrange(k, "b h s dh -> (b s) h dh"),
        rearrange(q_positions, "b n c -> (b n) c"),
        rearrange(k_positions, "b s c -> (b s) c"),
    )

    tolerance = atol(dtype)
    for padded, packed, original, positions in (
        (q_padded, q_packed, q, q_positions),
        (k_padded, k_packed, k, k_positions),
    ):
        expected = _reference_rotation(original, positions, frequencies)
        torch.testing.assert_close(padded, expected, atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(packed, rearrange(padded, "b h n dh -> (b n) h dh"))


def test_attention_scores_match_relative_phases(
    rope: CompassRotaryEmbedding2D, device: torch.device
) -> None:
    """Check Equation 12 with distinct query and key coordinates and a shared origin shift."""
    rope = rope.to(device)
    q = torch.randn(2, rope.heads, 3, rope.dim_head, device=device)
    k = torch.randn(2, rope.heads, 4, rope.dim_head, device=device)
    q_positions = torch.randn(2, 3, 2, device=device)
    k_positions = torch.randn(2, 4, 2, device=device)
    displacement = k_positions[:, None, :, :] - q_positions[:, :, None, :]
    phase = _paper_phase(displacement, _paper_mixed_frequencies(rope))
    phase = rearrange(phase, "b n s h p -> b h n s p")
    factors = torch.polar(torch.ones_like(phase), phase)
    query_pairs = _complex_pairs(q).conj().unsqueeze(-2)
    key_pairs = _complex_pairs(k).unsqueeze(-3)
    expected = (query_pairs * key_pairs * factors).real.sum(dim=-1)

    shift = torch.tensor([3.0, -2.0], device=device)
    for origin in (torch.zeros_like(shift), shift):
        q_out, k_out = rope.forward_padded(q, k, q_positions + origin, k_positions + origin)
        scores = q_out @ k_out.transpose(-2, -1)
        torch.testing.assert_close(scores, expected, atol=1e-5, rtol=1e-5)


def test_trainable_frequencies(
    rope: CompassRotaryEmbedding2D, config: RoPENDConfig, device: torch.device
) -> None:
    rope = rope.to(device)
    q = torch.randn(3, rope.heads, rope.dim_head, device=device)
    k = torch.randn_like(q)
    positions = torch.randn(3, 2, device=device)
    q_out, k_out = rope.forward_packed(q, k, positions, positions)
    (q_out.sum() + k_out.sum()).backward()

    for parameter in (rope.radii, rope.angles):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad)

    restored = build_pos_encoding(config)
    assert isinstance(restored, CompassRotaryEmbedding2D)
    restored = restored.to(device)
    restored.load_state_dict(rope.state_dict())
    torch.testing.assert_close(restored.forward_packed(q, k, positions, positions), (q_out, k_out))
