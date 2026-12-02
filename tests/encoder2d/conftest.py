"""Shared spatial encoder construction and ragged records."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from torch import Tensor, nn

from stackformers import (
    CrossAttnPooling2d,
    Encoder2d,
    PaddedTensor2d,
    SwiGLU,
    SwiGLUConfig,
    TransformerLayer2d,
    WindowSelfAttention2d,
)

if TYPE_CHECKING:
    from jaxtyping import Float


@pytest.fixture
def block(device_dtype: tuple[torch.device, torch.dtype]) -> TransformerLayer2d:
    """Use existing tokenwise modules and fused spatial attention on every device/dtype."""
    device, dtype = device_dtype
    return TransformerLayer2d(
        WindowSelfAttention2d(8, (2, 3), 1),
        SwiGLU(SwiGLUConfig(dim=8)),
        nn.RMSNorm(8),
        nn.RMSNorm(8),
    ).to(device=device, dtype=dtype)


@pytest.fixture
def source(device_dtype: tuple[torch.device, torch.dtype]) -> PaddedTensor2d:
    """Include an interior hole, NaN padding, and nonuniform physical coordinates."""
    device, dtype = device_dtype
    grids: list[Float[Tensor, "height width d"]] = [
        torch.randn(h, w, 8, device=device, dtype=dtype) for h, w in ((5, 7), (3, 4))
    ]
    masks = [torch.ones(grid.shape[:2], device=device, dtype=torch.bool) for grid in grids]
    masks[0][0, 0] = False
    positions: list[Float[Tensor, "height width 2"]] = []
    for grid in grids:
        y, x = torch.meshgrid(
            torch.arange(grid.shape[0], device=device),
            torch.arange(grid.shape[1], device=device),
            indexing="ij",
        )
        positions.append(torch.stack((y.square(), x.square() * 2), dim=-1).float())
    return PaddedTensor2d.from_list(
        grids, masks=masks, abs_positions=positions, padding_value=float("nan")
    )


@pytest.fixture
def encoder(block: TransformerLayer2d) -> Encoder2d:
    """Place one rectangular pooling transition after a shape-preserving residual block."""
    model = Encoder2d([block, CrossAttnPooling2d(8, (2, 3), (1, 2))], nn.RMSNorm(8))
    parameter = next(block.parameters())
    return model.to(device=parameter.device, dtype=parameter.dtype)
