"""Spatial residual behavior, validity, and gradients across both storage layouts."""

import pytest
import torch
from torch import nn

from stackformers import (
    PaddedTensor2d,
    SwiGLU,
    SwiGLUConfig,
    TransformerLayer2d,
    WindowSelfAttention2d,
)
from stackformers.attention2d.sequence import materialize_spatial_mask
from tests.conftest import atol


@pytest.mark.parametrize("packed", [False, True])
def test_zero_branches_preserve_residual(
    block: TransformerLayer2d, source: PaddedTensor2d, packed: bool
) -> None:
    """Zero branch weights leave valid input values and physical metadata untouched."""
    with torch.no_grad():
        for parameter in block.parameters():
            parameter.zero_()
    input = source.to_packed() if packed else source
    result = block(input)
    assert type(result) is type(input)
    assert result.abs_positions is input.abs_positions
    valid = materialize_spatial_mask(source)
    output = result.to_padded()
    torch.testing.assert_close(output.x[valid], source.x[valid])
    assert torch.equal(output.x[~valid], torch.zeros_like(output.x[~valid]))


def test_layout_parity(block: TransformerLayer2d, source: PaddedTensor2d) -> None:
    """Packed execution retains hole topology and agrees with the dense residual block."""
    padded = block(source)
    packed = block(source.to_packed()).to_padded()
    tol = atol(source.x.dtype)
    torch.testing.assert_close(padded.x, packed.x, atol=tol, rtol=tol)
    valid = materialize_spatial_mask(source)
    torch.testing.assert_close(padded.abs_positions[valid], packed.abs_positions[valid])
    assert padded.mask is source.mask
    assert padded.spatial_shapes is source.spatial_shapes


@pytest.fixture
def gradient_block(device: torch.device) -> TransformerLayer2d:
    """Use float32 for input and parameter gradient checks."""
    return TransformerLayer2d(
        WindowSelfAttention2d(8, (2, 3), 1),
        SwiGLU(SwiGLUConfig(dim=8)),
        nn.RMSNorm(8),
        nn.RMSNorm(8),
    ).to(device)


@pytest.mark.parametrize("packed", [False, True])
def test_gradients(gradient_block: TransformerLayer2d, device: torch.device, packed: bool) -> None:
    """Both residual branches receive gradients without severing the input path."""
    values = torch.randn(3, 5, 8, device=device, requires_grad=True)
    input = PaddedTensor2d.from_list([values])
    output = gradient_block(input.to_packed()) if packed else gradient_block(input)
    output.x.square().mean().backward()
    assert values.grad is not None and torch.isfinite(values.grad).all()
    for parameter in gradient_block.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
