"""Packed spatial windows retain original source slots and a precise inverse."""

import pytest
import torch
from jaxtyping import Float
from torch import Tensor

from stackformers import PackedTensor2d
from stackformers.attention2d.packed_windows import partition_packed_windows


@pytest.fixture
def differentiable_grid(device: torch.device) -> Float[Tensor, "height width d"]:
    """Use multiple partial windows so restoring token order affects weighted gradients."""
    return torch.randn(5, 7, 8, device=device, requires_grad=True)


def test_roundtrip_gradients(differentiable_grid: Float[Tensor, "height width d"]) -> None:
    """The inverse permutation restores distinct per-slot feature gradients."""
    packed = PackedTensor2d.from_list([differentiable_grid])
    windows = partition_packed_windows(packed, (2, 3), (2, 3), crop=True)
    restored = windows.merge(windows.tokens._replace(x=windows.tokens.x * 2))
    weights = torch.arange(
        packed.x.numel(), device=packed.x.device, dtype=packed.x.dtype
    ).reshape_as(packed.x)
    (restored.x * weights).sum().backward()
    torch.testing.assert_close(
        differentiable_grid.grad, weights.reshape_as(differentiable_grid) * 2
    )


def test_roundtrip(grids: list[Float[Tensor, "height width d"]]) -> None:
    """Window-major packing is inverted without any shared padded spatial canvas."""
    packed = PackedTensor2d.from_list(grids)
    windows = partition_packed_windows(packed, (2, 3), (2, 3), crop=True)
    restored = windows.merge(windows.tokens)
    torch.testing.assert_close(restored.x, packed.x)
    assert windows.tokens.cu_seqlens.shape[0] == 23
    assert windows.tokens.x.shape[0] == 22 * 6
    assert windows.tokens.max_seqlen == 6


def test_alignment_zeros(grids: list[Float[Tensor, "height width d"]]) -> None:
    """Alignment slots participate as zeros, without a validity mask or token sorting."""
    grid = grids[0][:2, :2]
    packed = PackedTensor2d.from_list([grid])
    windows = partition_packed_windows(packed, (2, 3), (1, 2), crop=False)
    assert windows.tokens.cu_seqlens.tolist() == [0, 6]
    expected = torch.nn.functional.pad(grid, (0, 0, 0, 1)).reshape(6, 8)
    torch.testing.assert_close(windows.tokens.x, expected)
