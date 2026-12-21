"""Synthetic spatial inputs shared by window attention tests."""

import pytest
import torch
from einops import rearrange
from jaxtyping import Float
from torch import Tensor


@pytest.fixture
def varlen_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Tensor, Tensor, int, int]]:
    """Observe successful shared varlen dispatch through a CPU reference kernel."""
    from stackformers.attention import varlen_backend
    from stackformers.result import Ok

    calls: list[tuple[Tensor, Tensor, int, int]] = []

    def eligible(query: Tensor) -> bool:
        """Exercise varlen routing independently of local GPU availability."""
        return True

    def kernel(
        *,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        cu_seq_q: Tensor,
        cu_seq_k: Tensor,
        max_q: int,
        max_k: int,
        window_size: tuple[int, int],
    ) -> Tensor:
        """Evaluate complete independent windows using a reference attention operation."""
        calls.append((cu_seq_q, cu_seq_k, max_q, max_k))
        assert window_size == (-1, -1)
        q = rearrange(query, "(b n) h d -> b h n d", n=max_q)
        k = rearrange(key, "(b s) h d -> b h s d", s=max_k)
        v = rearrange(value, "(b s) h d -> b h s d", s=max_k)
        output = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        return rearrange(output, "b h n d -> (b n) h d")

    monkeypatch.setattr(varlen_backend, "_eligible", eligible)
    monkeypatch.setattr(varlen_backend, "_kernel", Ok(varlen_backend._checked_kernel(kernel)))
    return calls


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
