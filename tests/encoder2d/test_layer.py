"""Spatial residual behavior, extents, and gradients across both storage layouts."""

import pytest
import torch
from torch import nn

from stackformers import (
    PackedTensor2d,
    SwiGLU,
    SwiGLUConfig,
    TransformerLayer2d,
    WindowSelfAttention2d,
)


def test_zero_branches_preserve_residual(block: TransformerLayer2d, source: PackedTensor2d) -> None:
    """Zero branch weights leave input values and position metadata untouched."""
    with torch.no_grad():
        for parameter in block.parameters():
            parameter.zero_()
    input = source
    result = block(input)
    assert type(result) is type(input)
    assert result.abs_positions is input.abs_positions
    output = result
    torch.testing.assert_close(output.x, source.x)


def test_metadata(block: TransformerLayer2d, source: PackedTensor2d) -> None:
    """Residual computation preserves token layout and absolute position metadata."""
    result = block(source)
    assert result.x.shape == source.x.shape
    assert result.abs_positions is source.abs_positions
    assert result.spatial_shapes is source.spatial_shapes
    assert torch.isfinite(result.x).all()


@pytest.fixture
def gradient_block(device: torch.device) -> TransformerLayer2d:
    """Use float32 for input and parameter gradient checks."""
    return TransformerLayer2d(
        WindowSelfAttention2d(8, (2, 3), 1),
        SwiGLU(SwiGLUConfig(dim=8)),
        nn.RMSNorm(8),
        nn.RMSNorm(8),
    ).to(device)


def test_gradients(gradient_block: TransformerLayer2d, device: torch.device) -> None:
    """Both residual branches receive gradients without severing the input path."""
    values = torch.randn(3, 5, 8, device=device, requires_grad=True)
    input = PackedTensor2d.from_list([values])
    output = gradient_block(input)
    output.x.square().mean().backward()
    assert values.grad is not None and torch.isfinite(values.grad).all()
    for parameter in gradient_block.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
