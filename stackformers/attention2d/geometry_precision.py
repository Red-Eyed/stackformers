"""Choose accumulation precision for physical coordinate arithmetic."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from jaxtyping import Float
    from torch import Tensor


def accumulation_positions(positions: Float[Tensor, "... c"]) -> Float[Tensor, "... c"]:
    """Promote half precision while retaining supplied float64 coordinate information."""
    dtype = torch.float64 if positions.dtype == torch.float64 else torch.float32
    return positions.to(dtype=dtype)
