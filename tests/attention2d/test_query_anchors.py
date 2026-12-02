"""Pooling centroids retain finite physical coordinates across feature and geometry dtypes."""

import pytest
import torch
from jaxtyping import Float
from torch import Tensor

from stackformers.attention2d.query_anchors import packed_queries, padded_queries, query_regions
from stackformers.sequence import PackedTensor, PaddedTensor


@pytest.fixture
def context(device_dtype: tuple[torch.device, torch.dtype]) -> PaddedTensor:
    """Eight coordinates per output region have a finite half-precision mean but overflowing sum."""
    device, dtype = device_dtype
    values = torch.randn(1, 16, 8, device=device, dtype=dtype)
    valid = torch.ones(1, 16, device=device, dtype=torch.bool)
    positions = torch.full((1, 16, 2), 10_000.0, device=device, dtype=dtype)
    return PaddedTensor(values, valid, positions)


@pytest.fixture
def features(context: PaddedTensor) -> Float[Tensor, "n d"]:
    """Use two learned-query feature rows independently of physical coordinate accumulation."""
    return context.x.new_zeros((2, 8))


@pytest.mark.parametrize("packed", [False, True])
def test_large_finite_centroids(
    context: PaddedTensor, features: Float[Tensor, "n d"], packed: bool
) -> None:
    """Half-precision coordinates must not overflow while averaging a 4x4 window to 1x2."""
    regions = query_regions((4, 4), (1, 2)).to(context.x.device)
    if packed:
        source = PackedTensor(
            context.x[0],
            torch.tensor([0, 16], dtype=torch.int32, device=context.x.device),
            16,
            context.abs_positions[0],
        )
        slots = torch.arange(16, device=context.x.device)
        result = packed_queries(source, slots, features, regions)
        expected = context.abs_positions[0, :2]
    else:
        result = padded_queries(context, features, regions)
        expected = context.abs_positions[:, :2]
    assert torch.isfinite(result.abs_positions).all()
    assert result.abs_positions.dtype == context.abs_positions.dtype
    torch.testing.assert_close(result.abs_positions, expected)


@pytest.mark.parametrize("packed", [False, True])
def test_float64_centroid_precision(
    context: PaddedTensor, features: Float[Tensor, "n d"], packed: bool
) -> None:
    """Float64 physical offsets survive even when learned features use half precision."""
    positions = torch.arange(16, dtype=torch.float64, device=context.x.device)
    positions = torch.stack((positions, positions + 0.25), dim=-1) + 1e9
    regions = query_regions((4, 4), (1, 1)).to(context.x.device)
    if packed:
        source = PackedTensor(
            context.x[0],
            torch.tensor([0, 16], dtype=torch.int32, device=context.x.device),
            16,
            positions,
        )
        actual = packed_queries(
            source, torch.arange(16, device=context.x.device), features[:1], regions
        ).abs_positions[0]
    else:
        source = context._replace(abs_positions=positions[None])
        actual = padded_queries(source, features[:1], regions).abs_positions[0, 0]
    expected = positions.new_tensor([1e9 + 7.5, 1e9 + 7.75])
    assert actual.dtype == torch.float64
    assert torch.equal(actual, expected)
