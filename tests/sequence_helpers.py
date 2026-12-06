"""Build tensor fixtures with sequential one-dimensional coordinates."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from einops import rearrange, repeat
from torch import Tensor

from stackformers.sequence import (
    AllValid,
    PackedTensor,
    PaddedTensor,
)

if TYPE_CHECKING:
    from jaxtyping import Bool, Float, Int


def make_padded_input(
    x: Float[Tensor, "b n d"], mask: Bool[Tensor, "b n"] | AllValid
) -> PaddedTensor:
    """Preserve dense fixture values and validity while supplying local positions."""
    positions = torch.arange(x.shape[1], device=x.device, dtype=torch.float32)
    positions = repeat(positions, "n -> b n 1", b=x.shape[0])
    return PaddedTensor(x=x, mask=mask, abs_positions=positions)


def make_packed_input(
    x: Float[Tensor, "nt d"], cu_seqlens: Int[Tensor, "bp1"], max_seqlen: int
) -> PackedTensor:
    """Preserve packed fixture boundaries while supplying local positions."""
    starts = torch.repeat_interleave(cu_seqlens[:-1], cu_seqlens.diff())
    positions = torch.arange(x.shape[0], device=x.device) - starts
    positions = rearrange(positions.to(torch.float32), "nt -> nt 1")
    return PackedTensor(x=x, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, abs_positions=positions)
