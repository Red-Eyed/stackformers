"""Synthetic spatial inputs shared by window attention tests."""

import pytest
import torch
from jaxtyping import Float
from torch import Tensor


@pytest.fixture
def spatial_input(
    device_dtype: tuple[torch.device, torch.dtype],
) -> Float[Tensor, "b height width d"]:
    """Include multiple batches and partially filled boundary windows."""
    device, dtype = device_dtype
    return torch.randn(2, 5, 7, 8, device=device, dtype=dtype)


@pytest.fixture
def grids(device_dtype: tuple[torch.device, torch.dtype]) -> list[Float[Tensor, "height width d"]]:
    """Ragged grids include singleton axes, rectangular boundaries, and multiple windows."""
    device, dtype = device_dtype
    return [
        torch.randn(h, w, 8, device=device, dtype=dtype)
        for h, w in [(5, 7), (3, 2), (1, 9), (8, 6)]
    ]


@pytest.fixture
def nonuniform_positions(
    grids: list[Float[Tensor, "height width d"]],
) -> list[Float[Tensor, "height width 2"]]:
    """Coordinate spacing varies independently of spatial topology and feature dtype."""
    positions: list[Float[Tensor, "height width 2"]] = []
    for grid in grids:
        y, x = torch.meshgrid(
            torch.arange(grid.shape[0], device=grid.device),
            torch.arange(grid.shape[1], device=grid.device),
            indexing="ij",
        )
        positions.append(torch.stack((y.square(), x.square() * 3 + 10), dim=-1).float())
    return positions
