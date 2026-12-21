"""Directional rotary encoding using explicit spatial frequency vectors."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from einops import einsum
from torch import Tensor

from stackformers.positional.config import DirectionalRoPEConfig
from stackformers.positional.rope1d import _apply_rope

if TYPE_CHECKING:
    from jaxtyping import Float

    from stackformers.positional.config import UniformDirectionalRoPE2DConfig


def uniform_2d_frequencies(config: UniformDirectionalRoPE2DConfig) -> DirectionalRoPEConfig:
    """Create a fixed angular grid with identical frequency bands per direction.

    A half-circle suffices: reversing a direction only reverses its rotary phase.
    This is a deliberately simple directional baseline, not the learned Compass-RoPE
    DFT parameterization.
    """
    fast = math.pi / config.r_min
    slow = math.pi / (2 * config.r_max)
    frequencies = (
        math.exp(math.log(fast) + i * (math.log(slow) - math.log(fast)) / (config.bands - 1))
        for i in range(config.bands)
    )
    vectors = tuple(
        (omega * math.cos(angle), omega * math.sin(angle))
        for omega in frequencies
        for angle in (math.pi * i / config.directions for i in range(config.directions))
    )
    return DirectionalRoPEConfig(dim_head=config.dim_head, coords=2, frequency_vectors=vectors)


class DirectionalRotaryEmbedding(nn.Module):
    """Rotate Q/K pairs using the dot product of positions and frequency vectors."""

    frequencies: Tensor

    def __init__(self, config: DirectionalRoPEConfig) -> None:
        super().__init__()
        self.register_buffer(
            "frequencies",
            torch.tensor(config.frequency_vectors, dtype=torch.float32),
            persistent=False,
        )

    @torch.no_grad()
    def _freqs_from_positions(self, positions: Tensor) -> Tensor:
        phase = einsum(positions.float(), self.frequencies.float(), "... c, f c -> ... f")
        return torch.cat((phase, phase), dim=-1)

    def _encode(
        self, q: Tensor, k: Tensor, q_positions: Tensor, k_positions: Tensor
    ) -> tuple[Tensor, Tensor]:
        return (
            _apply_rope(q, self._freqs_from_positions(q_positions)),
            _apply_rope(k, self._freqs_from_positions(k_positions)),
        )

    def forward_padded(
        self,
        q: Float[Tensor, "b h n dh"],
        k: Float[Tensor, "b h s dh"],
        q_positions: Float[Tensor, "b n c"],
        k_positions: Float[Tensor, "b s c"],
    ) -> tuple[Float[Tensor, "b h n dh"], Float[Tensor, "b h s dh"]]:
        return self._encode(q, k, q_positions, k_positions)

    def forward_packed(
        self,
        q: Float[Tensor, "nt h dh"],
        k: Float[Tensor, "nt h dh"],
        q_positions: Float[Tensor, "nt c"],
        k_positions: Float[Tensor, "nt c"],
    ) -> tuple[Float[Tensor, "nt h dh"], Float[Tensor, "nt h dh"]]:
        return self._encode(q, k, q_positions, k_positions)
