"""Pooling centroids retain finite absolute coordinates across feature and geometry dtypes."""

import pytest
import torch
from jaxtyping import Float
from torch import Tensor

from stackformers.attention2d.query_anchors import packed_queries, query_regions
from stackformers.sequence import PackedTensor


@pytest.fixture
def context(device_dtype: tuple[torch.device, torch.dtype]) -> PackedTensor:
    """Eight coordinates per output region have a finite half-precision mean but overflowing sum."""
    device, dtype = device_dtype
    values = torch.randn(1, 16, 8, device=device, dtype=dtype)
    positions = torch.full((1, 16, 2), 10000.0, device=device, dtype=dtype)
    return PackedTensor(values[0], torch.tensor([0, 16], device=device), 16, positions[0])


@pytest.fixture
def features(context: PackedTensor) -> Float[Tensor, "n d"]:
    """Use two learned-query feature rows independently of absolute coordinate accumulation."""
    return context.x.new_zeros((2, 8))


def test_large_finite_centroids(context: PackedTensor, features: Float[Tensor, "n d"]) -> None:
    """Half-precision coordinates must not overflow while averaging a 4x4 window to 1x2."""
    regions = query_regions((4, 4), (1, 2)).to(context.x.device)
    source = PackedTensor(
        context.x,
        torch.tensor([0, 16], dtype=torch.int32, device=context.x.device),
        16,
        context.abs_positions,
    )
    result = packed_queries(source, features, regions)
    expected = context.abs_positions[:2]
    assert torch.isfinite(result.abs_positions).all()
    assert result.abs_positions.dtype == context.abs_positions.dtype
    torch.testing.assert_close(result.abs_positions, expected)


def test_float64_centroid_precision(context: PackedTensor, features: Float[Tensor, "n d"]) -> None:
    """Float64 absolute offsets survive even when learned features use half precision."""
    positions = torch.arange(16, dtype=torch.float64, device=context.x.device)
    positions = torch.stack((positions, positions + 0.25), dim=-1) + 1000000000.0
    regions = query_regions((4, 4), (1, 1)).to(context.x.device)
    source = PackedTensor(
        context.x, torch.tensor([0, 16], dtype=torch.int32, device=context.x.device), 16, positions
    )
    actual = packed_queries(source, features[:1], regions).abs_positions[0]
    expected = positions.new_tensor([1000000000.0 + 7.5, 1000000000.0 + 7.75])
    assert actual.dtype == torch.float64
    assert torch.equal(actual, expected)


@pytest.fixture(params=[(1, 2), (1, 8)])
def output(request: pytest.FixtureRequest) -> tuple[int, int]:
    """Include output regions with no assigned source slot."""
    shape: tuple[int, int] = request.param
    return shape


@pytest.fixture
def ramp_context(context: PackedTensor) -> PackedTensor:
    """Distinct source positions expose mixing between output regions."""
    ramp = torch.arange(16, device=context.x.device, dtype=torch.float64)
    positions = torch.stack((ramp, ramp + 1), dim=-1)
    return context._replace(abs_positions=positions)


@pytest.fixture
def region_features(context: PackedTensor, output: tuple[int, int]) -> Float[Tensor, "n d"]:
    """Supply one learned feature row per requested output region."""
    return context.x.new_zeros((output[0] * output[1], 8))


def test_region_centroids(
    ramp_context: PackedTensor, region_features: Float[Tensor, "n d"], output: tuple[int, int]
) -> None:
    """Region means remain distinct and unassigned regions use the whole-window centroid."""
    regions = query_regions((4, 4), output).to(ramp_context.x.device)
    result = packed_queries(ramp_context, region_features, regions)
    actual = result.abs_positions
    means = [6.5, 8.5] if output == (1, 2) else [6, 7.5, 7, 7.5, 8, 7.5, 9, 7.5]
    first = actual.new_tensor(means)
    expected = torch.stack((first, first + 1), dim=-1)
    torch.testing.assert_close(actual, expected)
