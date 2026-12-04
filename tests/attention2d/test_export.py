"""Packed spatial adapters remain compatible with PyTorch graph capture."""

import pytest
import torch
from torch import nn

from stackformers import CrossAttnPooling2d, PackedTensor2d, WindowSelfAttention2d


@pytest.fixture(params=["self", "pool"])
def layer(request: pytest.FixtureRequest) -> nn.Module:
    """Exercise both packed adapters through the compiler's eager graph backend."""
    return (
        WindowSelfAttention2d(8, (2, 3), 1).eval()
        if request.param == "self"
        else CrossAttnPooling2d(8, (2, 3), (1, 2)).eval()
    )


@pytest.fixture
def source() -> PackedTensor2d:
    """Use a rectangular input that requires zero alignment on both axes."""
    return PackedTensor2d.from_list([torch.randn(5, 7, 8)])


def test_graph_capture(layer: nn.Module, source: PackedTensor2d) -> None:
    """Graph capture preserves packed features and output positions."""
    with torch.no_grad():
        expected = layer(source)
        actual = torch.compile(layer, backend="eager")(source)
    torch.testing.assert_close(actual.x, expected.x)
    torch.testing.assert_close(actual.abs_positions, expected.abs_positions)
    torch.testing.assert_close(actual.cu_seqlens, expected.cu_seqlens)
