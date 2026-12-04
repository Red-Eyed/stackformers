"""Packed spatial records preserve rectangular extents, positions, and gradients."""

import pytest
import torch
from jaxtyping import Float
from torch import Tensor

from stackformers import PackedTensor2d


def test_roundtrip(grids: list[Float[Tensor, "height width d"]]) -> None:
    """Packed list views and optional dense output retain every input grid."""
    source = PackedTensor2d.from_list(grids)
    assert source.x.shape == (98, 8)
    assert source.cu_seqlens.tolist() == [0, 35, 41, 50, 98]
    assert source.to_packed() is source
    dense = source.to_padded()
    for index, (actual, expected) in enumerate(zip(source.to_list(), grids, strict=True)):
        torch.testing.assert_close(actual, expected)
        height, width = expected.shape[:2]
        torch.testing.assert_close(dense[index, :height, :width], expected)


def test_nonuniform_positions(
    grids: list[Float[Tensor, "height width d"]],
    nonuniform_positions: list[Float[Tensor, "height width 2"]],
) -> None:
    """Absolute positions remain distinct from integer grid topology."""
    source = PackedTensor2d.from_list(grids, abs_positions=nonuniform_positions)
    torch.testing.assert_close(
        source.abs_positions, torch.cat([p.flatten(0, 1) for p in nonuniform_positions])
    )


@pytest.mark.parametrize("case", ["empty", "rank", "channels", "positions"])
def test_validation(grids: list[Float[Tensor, "height width d"]], case: str) -> None:
    """Reject incompatible rectangular grids and positions at construction."""
    with pytest.raises(ValueError):
        match case:
            case "empty":
                PackedTensor2d.from_list([])
            case "rank":
                PackedTensor2d.from_list([grids[0][0]])
            case "channels":
                PackedTensor2d.from_list([grids[0], grids[1][..., :4]])
            case "positions":
                PackedTensor2d.from_list([grids[0]], abs_positions=[grids[0]])


def test_gradients(device: torch.device) -> None:
    """Packing and dense output conversion preserve every input gradient."""
    grid = torch.randn(3, 5, 8, device=device, requires_grad=True)
    PackedTensor2d.from_list([grid]).to_padded().sum().backward()
    torch.testing.assert_close(grid.grad, torch.ones_like(grid))
