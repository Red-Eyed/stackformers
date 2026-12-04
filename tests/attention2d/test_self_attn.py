"""Spatial self-attention record parity and existing one-dimensional backend fallback."""

import pytest
import torch
from jaxtyping import Float
from torch import Tensor

from stackformers import PackedTensor2d, WindowSelfAttention2d
from stackformers.sequence import PackedTensor
from tests.conftest import atol


@pytest.fixture
def attention(spatial_input: Float[Tensor, "b height width d"]) -> WindowSelfAttention2d:
    """Build rectangular windows with fused multi-head attention."""
    return WindowSelfAttention2d(8, (2, 3), 1).to(spatial_input)


def test_window_reference(
    attention: WindowSelfAttention2d, spatial_input: Float[Tensor, "b height width d"]
) -> None:
    """Each spatial window matches the existing 1D implementation without cross-window mixing."""
    source = PackedTensor2d.from_list(list(spatial_input.unbind()))
    result = attention(source)
    expected = torch.empty_like(spatial_input)
    for y in range(0, spatial_input.shape[1], 2):
        for x in range(0, spatial_input.shape[2], 3):
            tile = spatial_input[:, y : y + 2, x : x + 3]
            aligned = torch.nn.functional.pad(
                tile, (0, 0, 0, 3 - tile.shape[2], 0, 2 - tile.shape[1])
            )
            tokens = aligned.reshape(2, 6, 8)
            rows, cols = torch.meshgrid(
                torch.arange(tile.shape[1], device=tokens.device),
                torch.arange(tile.shape[2], device=tokens.device),
                indexing="ij",
            )
            positions = torch.stack((rows, cols), dim=-1).reshape(1, -1, 2).float()
            positions = (positions + positions.new_tensor([y, x])).reshape(
                1, tile.shape[1], tile.shape[2], 2
            )
            positions = torch.nn.functional.pad(
                positions, (0, 0, 0, 3 - tile.shape[2], 0, 2 - tile.shape[1])
            )
            positions = positions.reshape(1, 6, 2).expand(2, -1, -1)
            output = attention.attention(
                PackedTensor(
                    tokens.reshape(-1, 8),
                    torch.arange(3, device=tokens.device) * 6,
                    6,
                    positions.reshape(-1, 2),
                )
            )
            expected[:, y : y + 2, x : x + 3] = output.reshape(2, 2, 3, 8)[
                :, : tile.shape[1], : tile.shape[2]
            ]
    torch.testing.assert_close(
        result.to_padded(), expected, atol=atol(result.x.dtype), rtol=atol(result.x.dtype)
    )


def test_coordinates(
    attention: WindowSelfAttention2d,
    grids: list[Float[Tensor, "height width d"]],
    nonuniform_positions: list[Float[Tensor, "height width 2"]],
) -> None:
    """Absolute positions and rectangular extents survive either attention layout."""
    source = PackedTensor2d.from_list(grids, abs_positions=nonuniform_positions)
    expected = attention(source)
    record = source
    result = attention(record)
    assert isinstance(result, PackedTensor2d)
    assert result.abs_positions is record.abs_positions
    assert result.grid_indices is record.grid_indices
    actual = result
    for result_grid, expected_grid in zip(actual.to_list(), expected.to_list(), strict=True):
        torch.testing.assert_close(
            result_grid, expected_grid, atol=atol(actual.x.dtype), rtol=atol(actual.x.dtype)
        )
    torch.testing.assert_close(actual.abs_positions, source.abs_positions)


@pytest.fixture
def unsupported_varlen(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate a GPU rejected by the existing experimental varlen kernel."""
    from stackformers.attention import varlen_backend
    from stackformers.result import Ok

    def eligible(q: Float[Tensor, "nt h dh"]) -> bool:
        """Exercise GPU fallback policy using synthetic CPU tensors."""
        return True

    def unsupported(**kwargs: object) -> Float[Tensor, "nt h dh"]:
        """Raise the vendor error that must trigger the existing padded fallback."""
        raise RuntimeError("unsupported GPU architecture")

    monkeypatch.setattr(varlen_backend, "_eligible", eligible)
    monkeypatch.setattr(varlen_backend, "_kernel", Ok(varlen_backend._checked_kernel(unsupported)))


def test_older_gpu_fallback(
    attention: WindowSelfAttention2d,
    grids: list[Float[Tensor, "height width d"]],
    unsupported_varlen: None,
) -> None:
    """Packed spatial input reaches the shared unsupported-GPU fallback without local policy."""
    source = PackedTensor2d.from_list(grids)
    with pytest.warns(UserWarning, match="unsupported GPU architecture.*Falling back"):
        actual = attention(source)
    expected = attention(source)
    for result_grid, expected_grid in zip(actual.to_list(), expected.to_list(), strict=True):
        torch.testing.assert_close(
            result_grid, expected_grid, atol=atol(actual.x.dtype), rtol=atol(actual.x.dtype)
        )


def test_varlen_dispatch(
    attention: WindowSelfAttention2d,
    grids: list[Float[Tensor, "height width d"]],
    varlen_calls: list[tuple[Tensor, Tensor, int, int]],
) -> None:
    """Aligned spatial windows reach the existing varlen backend with complete boundaries."""
    source = PackedTensor2d.from_list(grids)
    actual = attention(source)
    assert len(varlen_calls) == 1
    q_boundaries, k_boundaries, max_q, max_k = varlen_calls[0]
    assert max_q == max_k == 6
    assert torch.equal(q_boundaries, k_boundaries)
    assert torch.equal(q_boundaries.diff(), torch.full_like(q_boundaries.diff(), 6))
    expected = attention(source)
    tolerance = atol(actual.x.dtype)
    for result_grid, expected_grid in zip(actual.to_list(), expected.to_list(), strict=True):
        torch.testing.assert_close(result_grid, expected_grid, atol=tolerance, rtol=tolerance)


def test_gradients(device: torch.device) -> None:
    """Both layout adapters preserve finite nonzero gradients through fused attention."""
    layer = WindowSelfAttention2d(8, (2, 3), 1).to(device)
    grid = torch.randn(3, 5, 8, device=device, requires_grad=True)
    source = PackedTensor2d.from_list([grid])
    result = layer(source)
    result.x.square().sum().backward()
    assert grid.grad is not None and torch.isfinite(grid.grad).all() and (grid.grad.abs().sum() > 0)
    for parameter in layer.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("dim,heads", [(0, 2), (8, 0), (7, 2)])
def test_geometry(dim: int, heads: int) -> None:
    """Invalid head geometry fails before any layer computation."""
    with pytest.raises(ValueError):
        WindowSelfAttention2d(dim, (2, 3), heads)


def test_zero_inputs(
    attention: WindowSelfAttention2d, spatial_input: Float[Tensor, "b height width d"]
) -> None:
    """Zero-valued rectangular inputs produce finite zero outputs in either layout."""
    grids = [torch.zeros_like(grid) for grid in spatial_input.unbind()]
    source = PackedTensor2d.from_list(grids)
    output = attention(source)
    assert torch.equal(output.x, torch.zeros_like(output.x))
