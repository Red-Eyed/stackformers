"""Spatial self-attention record parity and existing one-dimensional backend fallback."""

import pytest
import torch
from jaxtyping import Float
from torch import Tensor

from stackformers import PackedTensor2d, PaddedTensor2d, WindowSelfAttention2d
from stackformers.attention2d.sequence import materialize_spatial_mask
from stackformers.sequence import PaddedTensor
from tests.conftest import atol


@pytest.fixture
def attention(spatial_input: Float[Tensor, "b height width d"]) -> WindowSelfAttention2d:
    """Build rectangular windows with fused multi-head attention."""
    return WindowSelfAttention2d(8, (2, 3), 1).to(spatial_input)


@pytest.mark.parametrize("packed", [False, True])
def test_window_reference(
    attention: WindowSelfAttention2d, spatial_input: Float[Tensor, "b height width d"], packed: bool
) -> None:
    """Each spatial window matches the existing 1D implementation without cross-window mixing."""
    source = PaddedTensor2d.from_list(list(spatial_input.unbind()))
    result = attention(source.to_packed()).to_padded() if packed else attention(source)
    expected = torch.empty_like(spatial_input)
    for y in range(0, spatial_input.shape[1], 2):
        for x in range(0, spatial_input.shape[2], 3):
            tile = spatial_input[:, y : y + 2, x : x + 3]
            tokens = tile.reshape(2, -1, 8)
            valid = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
            rows, cols = torch.meshgrid(
                torch.arange(tile.shape[1], device=tokens.device),
                torch.arange(tile.shape[2], device=tokens.device),
                indexing="ij",
            )
            positions = torch.stack((rows, cols), dim=-1).reshape(1, -1, 2).float()
            positions = (positions - positions.mean(dim=1, keepdim=True)).expand(2, -1, -1)
            output = attention.attention(PaddedTensor(tokens, valid, positions))
            expected[:, y : y + 2, x : x + 3] = output.reshape_as(tile)
    torch.testing.assert_close(
        result.x, expected, atol=atol(result.x.dtype), rtol=atol(result.x.dtype)
    )


@pytest.mark.parametrize("packed", [False, True])
def test_holes_and_coordinates(
    attention: WindowSelfAttention2d,
    grids: list[Float[Tensor, "height width d"]],
    nonuniform_positions: list[Float[Tensor, "height width 2"]],
    packed: bool,
) -> None:
    """Validity and physical positions survive masks, topology holes, and layout conversion."""
    masks = [torch.ones(grid.shape[:2], device=grid.device, dtype=torch.bool) for grid in grids]
    masks[0][:2] = False
    masks[-1][::2, ::2] = False
    source = PaddedTensor2d.from_list(grids, masks=masks, abs_positions=nonuniform_positions)
    expected = attention(source)
    if packed:
        record = source.to_packed()
        result = attention(record)
        assert isinstance(result, PackedTensor2d)
        assert result.abs_positions is record.abs_positions
        assert result.grid_indices is record.grid_indices
        actual = result.to_padded()
    else:
        actual = expected
        assert actual.abs_positions is source.abs_positions
        assert actual.mask is source.mask
    torch.testing.assert_close(
        actual.x, expected.x, atol=atol(actual.x.dtype), rtol=atol(actual.x.dtype)
    )
    valid = materialize_spatial_mask(source)
    torch.testing.assert_close(actual.abs_positions[valid], source.abs_positions[valid])
    assert torch.equal(actual.x[~valid], torch.zeros_like(actual.x[~valid]))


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
    source = PaddedTensor2d.from_list(grids)
    with pytest.warns(UserWarning, match="unsupported GPU architecture.*Falling back"):
        actual = attention(source.to_packed()).to_padded()
    expected = attention(source)
    torch.testing.assert_close(
        actual.x, expected.x, atol=atol(actual.x.dtype), rtol=atol(actual.x.dtype)
    )


@pytest.mark.parametrize("packed", [False, True])
def test_gradients(device: torch.device, packed: bool) -> None:
    """Both layout adapters preserve finite nonzero gradients through fused attention."""
    layer = WindowSelfAttention2d(8, (2, 3), 1).to(device)
    grid = torch.randn(3, 5, 8, device=device, requires_grad=True)
    source = PaddedTensor2d.from_list([grid])
    result = layer(source.to_packed()).to_padded() if packed else layer(source)
    result.x.square().sum().backward()
    assert grid.grad is not None and torch.isfinite(grid.grad).all() and grid.grad.abs().sum() > 0
    for parameter in layer.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("dim,heads", [(0, 2), (8, 0), (7, 2)])
def test_geometry(dim: int, heads: int) -> None:
    """Invalid head geometry fails before any layer computation."""
    with pytest.raises(ValueError):
        WindowSelfAttention2d(dim, (2, 3), heads)


@pytest.mark.parametrize("packed", [False, True])
def test_fully_masked(
    attention: WindowSelfAttention2d, spatial_input: Float[Tensor, "b height width d"], packed: bool
) -> None:
    """Fully masked dense windows and empty packed sequences produce finite zero values."""
    grids = list(spatial_input.unbind())
    masks = [torch.zeros(grid.shape[:2], device=grid.device, dtype=torch.bool) for grid in grids]
    source = PaddedTensor2d.from_list(grids, masks=masks)
    output = attention(source.to_packed()).to_padded() if packed else attention(source)
    assert torch.equal(output.x, torch.zeros_like(output.x))
    assert not materialize_spatial_mask(output).any()
