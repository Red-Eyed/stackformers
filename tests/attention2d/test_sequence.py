"""Spatial padded/packed records preserve validity, topology, and nonuniform coordinates."""

import pytest
import torch
from jaxtyping import Float
from torch import Tensor

from stackformers import AllValid, PackedTensor2d, PaddedTensor2d
from stackformers.attention2d.sequence import materialize_spatial_mask


@pytest.mark.parametrize("factory", [PaddedTensor2d, PackedTensor2d])
def test_roundtrip(
    factory: type[PaddedTensor2d] | type[PackedTensor2d],
    grids: list[Float[Tensor, "height width d"]],
) -> None:
    """Ragged grids round-trip through either layout and share the conversion API."""
    source = factory.from_list(grids)
    for actual, expected in zip(source.to_list(), grids, strict=True):
        torch.testing.assert_close(actual, expected)
    dense = source.to_padded()
    packed = dense.to_packed()
    assert packed.x.shape == (98, 8)
    assert packed.cu_seqlens.tolist() == [0, 35, 41, 50, 98]
    assert packed.max_spatial_shape == (8, 9)
    assert packed.to_packed() is packed
    assert dense.to_padded() is dense


def test_holes_and_nonuniform_positions(
    grids: list[Float[Tensor, "height width d"]],
    nonuniform_positions: list[Float[Tensor, "height width 2"]],
) -> None:
    """Packing keeps integer topology holes distinct from nonuniform physical positions."""
    masks = [torch.ones(grid.shape[:2], device=grid.device, dtype=torch.bool) for grid in grids]
    masks[0][::2, ::2] = False
    masks[1][:] = False
    packed = PackedTensor2d.from_list(grids, masks=masks, abs_positions=nonuniform_positions)
    assert packed.x.shape[0] == sum(int(mask.sum()) for mask in masks)
    assert packed.cu_seqlens[1] == packed.cu_seqlens[2]
    dense = packed.to_padded()
    for index, (grid, mask, positions) in enumerate(
        zip(grids, masks, nonuniform_positions, strict=True)
    ):
        h, w = grid.shape[:2]
        torch.testing.assert_close(dense.x[index, :h, :w][mask], grid[mask])
        torch.testing.assert_close(dense.abs_positions[index, :h, :w][mask], positions[mask])
        torch.testing.assert_close(materialize_spatial_mask(dense)[index, :h, :w], mask)
    restored = dense.to_packed()
    torch.testing.assert_close(restored.x, packed.x)
    torch.testing.assert_close(restored.grid_indices, packed.grid_indices)
    torch.testing.assert_close(restored.abs_positions, packed.abs_positions)


def test_default_validity(grids: list[Float[Tensor, "height width d"]]) -> None:
    """Zero features are valid by default and omitted positions use only an explicit fallback."""
    packed = PackedTensor2d.from_list([torch.zeros_like(grid) for grid in grids])
    assert packed.x.shape[0] == 98
    torch.testing.assert_close(packed.abs_positions, packed.grid_indices.float())


def test_all_valid(grids: list[Float[Tensor, "height width d"]]) -> None:
    """The marker has the same meaning as in the existing one-dimensional API."""
    source = PaddedTensor2d.from_list([grids[0]])
    source = source._replace(mask=AllValid())
    assert materialize_spatial_mask(source).all()
    assert source.to_packed().x.shape[0] == 35


@pytest.mark.parametrize("factory", [PaddedTensor2d, PackedTensor2d])
@pytest.mark.parametrize("case", ["empty", "rank", "channels", "mask-shape", "position-shape"])
def test_validation(
    factory: type[PaddedTensor2d] | type[PackedTensor2d],
    grids: list[Float[Tensor, "height width d"]],
    case: str,
) -> None:
    """Both factory boundaries validate grids and optional metadata before packing."""
    with pytest.raises(ValueError):
        match case:
            case "empty":
                factory.from_list([])
            case "rank":
                factory.from_list([grids[0][0]])
            case "channels":
                factory.from_list([grids[0], grids[1][..., :4]])
            case "mask-shape":
                factory.from_list(
                    [grids[0]], masks=[torch.ones(1, dtype=torch.bool, device=grids[0].device)]
                )
            case "position-shape":
                factory.from_list([grids[0]], abs_positions=[grids[0]])
            case _:
                raise AssertionError("unknown validation case")


def test_conversion_gradient(device: torch.device) -> None:
    """Scatter, mask selection, and cropping preserve gradients on valid tokens."""
    grid = torch.randn(3, 5, 8, device=device, requires_grad=True)
    valid = torch.ones(3, 5, device=device, dtype=torch.bool)
    valid[1, 2] = False
    packed = PackedTensor2d.from_list([grid], masks=[valid])
    packed.to_padded().to_packed().x.sum().backward()
    assert grid.grad is not None
    torch.testing.assert_close(grid.grad, valid[..., None].expand_as(grid).to(grid.dtype))
