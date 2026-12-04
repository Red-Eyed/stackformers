"""Local coordinate frames preserve small float64 separations at large physical origins."""

import pytest
import torch
from einops import rearrange

from stackformers.attention2d.coordinates import NormalizedWindowCoordinates
from stackformers.sequence import PackedTensor, PaddedTensor, materialize_padding_mask
from tests.conftest import atol


@pytest.fixture(params=[(2, 3), (1, 6), (6, 1)])
def window(request: pytest.FixtureRequest) -> tuple[int, int]:
    """Exercise rectangular windows and axes without any possible neighbours."""
    shape: tuple[int, int] = request.param
    return shape


@pytest.fixture(params=[[0, 2, 3, 5], [1], []])
def sparse_context(context: PaddedTensor, request: pytest.FixtureRequest) -> PaddedTensor:
    """Retain topology holes, singleton packs, or fully empty packs."""
    valid = torch.zeros_like(materialize_padding_mask(context))
    valid[1, request.param] = True
    return context._replace(mask=valid)


def test_sparse_packed_matches_dense(sparse_context: PaddedTensor, window: tuple[int, int]) -> None:
    """Packed neighbour lookup excludes holes and never crosses a window boundary."""
    coordinates = NormalizedWindowCoordinates(window)
    packed = sparse_context.to_packed()
    valid = materialize_padding_mask(sparse_context)
    slots = torch.arange(6, device=packed.x.device).expand(3, -1)[valid]
    dense, _ = coordinates.padded(sparse_context)
    actual, transform = coordinates.packed(packed, slots)
    tolerance = atol(torch.float32)
    torch.testing.assert_close(
        actual.abs_positions, dense.abs_positions[valid], atol=tolerance, rtol=tolerance
    )
    torch.testing.assert_close(
        transform(packed).abs_positions, actual.abs_positions, atol=tolerance, rtol=tolerance
    )


@pytest.fixture
def context(device_dtype: tuple[torch.device, torch.dtype]) -> PaddedTensor:
    """Surround a nonuniform float64 window with empty windows and NaN invalid coordinates."""
    device, dtype = device_dtype
    values = torch.randn(3, 6, 8, device=device, dtype=dtype)
    valid = torch.zeros(3, 6, device=device, dtype=torch.bool)
    valid[1] = True
    rows, cols = torch.meshgrid(
        torch.tensor([0.0, 1.0], device=device, dtype=torch.float64),
        torch.tensor([0.0, 1.0, 4.0], device=device, dtype=torch.float64),
        indexing="ij",
    )
    positions = torch.full((3, 6, 2), float("nan"), device=device, dtype=torch.float64)
    positions[1] = rearrange(torch.stack((rows, cols), dim=-1), "h w c -> (h w) c") + 1e9
    return PaddedTensor(values, valid, positions)


@pytest.mark.parametrize("packed", [False, True])
def test_source_and_queries_share_precise_frame(context: PaddedTensor, packed: bool) -> None:
    """Remove the large origin before float32 conversion and bind the same frame for queries."""
    coordinates = NormalizedWindowCoordinates((2, 3))
    device = context.x.device
    query_position = context.abs_positions.new_tensor([[1e9 + 0.25, 1e9 + 2.5]])
    if packed:
        source = PackedTensor(
            context.x[1],
            torch.tensor([0, 0, 6, 6], device=device, dtype=torch.int32),
            6,
            context.abs_positions[1],
        )
        prepared, transform = coordinates.packed(source, torch.arange(6, device=device))
        queries = PackedTensor(
            context.x[1, :1],
            torch.tensor([0, 0, 1, 1], device=device, dtype=torch.int32),
            1,
            query_position,
        )
        actual = prepared.abs_positions
        query_actual = transform(queries).abs_positions[0]
    else:
        prepared, transform = coordinates.padded(context)
        queries = PaddedTensor(
            context.x[:, :1],
            torch.tensor([[False], [True], [False]], device=device),
            query_position[None].expand(3, -1, -1),
        )
        actual = prepared.abs_positions[1]
        query_actual = transform(queries).abs_positions[1, 0]
        assert torch.equal(prepared.abs_positions[0], torch.zeros_like(actual))
        assert torch.equal(prepared.abs_positions[2], torch.zeros_like(actual))
    relative = context.abs_positions[1] - 1e9
    expected = (relative - relative.new_tensor([0.5, 5.0 / 3.0])) / relative.new_tensor([1.0, 2.0])
    tol = atol(torch.float32)
    torch.testing.assert_close(actual, expected.float(), atol=tol, rtol=tol)
    query_expected = actual.new_tensor([-0.25, 5.0 / 12.0])
    torch.testing.assert_close(query_actual, query_expected, atol=tol, rtol=tol)
    assert actual.dtype == torch.float32
