"""Local coordinate frames preserve small float64 separations at large absolute origins."""

import pytest
import torch
from einops import rearrange

from stackformers.attention2d.coordinates import NormalizedWindowCoordinates
from stackformers.sequence import PackedTensor
from tests.conftest import atol


@pytest.fixture
def context(device_dtype: tuple[torch.device, torch.dtype]) -> PackedTensor:
    """Supply nonuniform float64 positions with small separations at a large origin."""
    device, dtype = device_dtype
    values = torch.randn(3, 6, 8, device=device, dtype=dtype)
    rows, cols = torch.meshgrid(
        torch.tensor([0.0, 1.0], device=device, dtype=torch.float64),
        torch.tensor([0.0, 1.0, 4.0], device=device, dtype=torch.float64),
        indexing="ij",
    )
    positions = rearrange(torch.stack((rows, cols), dim=-1), "h w c -> 1 (h w) c") + 1000000000.0
    return PackedTensor(values[1], torch.tensor([0, 6], device=device), 6, positions[0])


def test_source_and_queries_share_precise_frame(context: PackedTensor) -> None:
    """Remove the large origin before float32 conversion and bind the same frame for queries."""
    coordinates = NormalizedWindowCoordinates((2, 3))
    device = context.x.device
    query_position = context.abs_positions.new_tensor([[1000000000.0 + 0.25, 1000000000.0 + 2.5]])
    source = PackedTensor(
        context.x, torch.tensor([0, 6], device=device, dtype=torch.int32), 6, context.abs_positions
    )
    prepared, transform = coordinates.packed(source)
    queries = PackedTensor(
        context.x[:1], torch.tensor([0, 1], device=device, dtype=torch.int32), 1, query_position
    )
    actual = prepared.abs_positions
    query_actual = transform(queries).abs_positions[0]
    relative = context.abs_positions - 1000000000.0
    expected = (relative - relative.new_tensor([0.5, 5.0 / 3.0])) / relative.new_tensor([1.0, 2.0])
    tol = atol(torch.float32)
    torch.testing.assert_close(actual, expected.float(), atol=tol, rtol=tol)
    query_expected = actual.new_tensor([-0.25, 5.0 / 12.0])
    torch.testing.assert_close(query_actual, query_expected, atol=tol, rtol=tol)
    assert actual.dtype == torch.float32
