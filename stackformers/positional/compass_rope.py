"""Learnable two-coordinate rotary embeddings with intra-head DFT mixing.

See Min, Wang, and Zhao (ICML 2026), Sections 5.1–5.2 and Appendix F.
https://proceedings.mlr.press/v306/min26f.html
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from einops import einsum, rearrange
from torch import nn

from stackformers.positional.rope_nd import _axis_frequency_ladder

if TYPE_CHECKING:
    from jaxtyping import Float
    from torch import Tensor

    from stackformers.positional.config import RoPENDConfig


class CompassRotaryEmbedding2D(nn.Module):
    """Rotate each head using its own learned 2D frequencies and a shared Q/K frame."""

    dft_cos: Float[Tensor, "pairs pairs"]
    dft_sin: Float[Tensor, "pairs pairs"]

    def __init__(self, config: RoPENDConfig, *, heads: int) -> None:
        """Initialize a geometric radial ladder and sample one angle per bin and head."""
        super().__init__()
        self.heads = heads
        self.dim_head = config.dim_head
        pairs = config.dim_head // 2
        indices = torch.arange(pairs, dtype=torch.float32)
        minimum, maximum = config.axis_ranges[0]
        radii = _axis_frequency_ladder(minimum, maximum, pairs)
        radial_noise = torch.empty(heads, pairs).uniform_(0.99, 1.01)
        angle_offsets = torch.rand(heads, pairs)
        self.radii = nn.Parameter(radii * radial_noise)
        self.angles = nn.Parameter((indices + angle_offsets) * (math.tau / pairs))

        # Store the unitary DFT as real buffers so export uses ordinary real tensor ops.
        phase = torch.outer(indices, indices) * (-math.tau / pairs)
        norm = math.sqrt(pairs)
        self.register_buffer("dft_cos", phase.cos() / norm, persistent=False)
        self.register_buffer("dft_sin", phase.sin() / norm, persistent=False)

    def _frequency_vectors(self) -> Float[Tensor, "h pairs 2"]:
        """Take the unitary DFT of the complex polar frequencies along each head's pairs."""
        radii, angles = self.radii.float(), self.angles.float()
        x, y = radii * angles.cos(), radii * angles.sin()
        cos, sin = self.dft_cos.float(), self.dft_sin.float()
        mixed_x = x @ cos - y @ sin
        mixed_y = x @ sin + y @ cos
        return torch.stack((mixed_x, mixed_y), dim=-1)

    def _rotate(
        self,
        tensor: Float[Tensor, "... h dh"],
        positions: Float[Tensor, "... 2"],
        frequencies: Float[Tensor, "h pairs 2"],
    ) -> Float[Tensor, "... h dh"]:
        """Use the Cartesian dot product of each position and mixed frequency."""
        if tensor.shape[-2:] != (self.heads, self.dim_head):
            raise ValueError(
                "Compass RoPE requires the configured heads and dim_head for both Q and K"
            )
        if positions.shape[-1] != 2:
            raise ValueError("Compass RoPE requires two position coordinates")
        phase = einsum(positions.float(), frequencies, "... c, h p c -> ... h p")
        cos, sin = phase.cos().to(tensor.dtype), phase.sin().to(tensor.dtype)
        first, second = tensor.chunk(2, dim=-1)
        return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)

    def _encode(
        self,
        q: Float[Tensor, "... h dh"],
        k: Float[Tensor, "... h dh"],
        q_positions: Float[Tensor, "... 2"],
        k_positions: Float[Tensor, "... 2"],
    ) -> tuple[Float[Tensor, "... h dh"], Float[Tensor, "... h dh"]]:
        """Compute frequencies once and preserve float32 phase math under autocast."""
        with torch.autocast(device_type=q.device.type, enabled=False):
            frequencies = self._frequency_vectors()
            q = self._rotate(q, q_positions, frequencies)
            k = self._rotate(k, k_positions, frequencies)
        return q, k

    def forward_padded(
        self,
        q: Float[Tensor, "b h n dh"],
        k: Float[Tensor, "b h s dh"],
        q_positions: Float[Tensor, "b n 2"],
        k_positions: Float[Tensor, "b s 2"],
    ) -> tuple[Float[Tensor, "b h n dh"], Float[Tensor, "b h s dh"]]:
        """Rotate padded query and key tensors at their own positions."""
        q = rearrange(q, "b h n dh -> b n h dh")
        k = rearrange(k, "b h s dh -> b s h dh")
        q, k = self._encode(q, k, q_positions, k_positions)
        return rearrange(q, "b n h dh -> b h n dh"), rearrange(k, "b s h dh -> b h s dh")

    def forward_packed(
        self,
        q: Float[Tensor, "nt h dh"],
        k: Float[Tensor, "nt h dh"],
        q_positions: Float[Tensor, "nt 2"],
        k_positions: Float[Tensor, "nt 2"],
    ) -> tuple[Float[Tensor, "nt h dh"], Float[Tensor, "nt h dh"]]:
        """Rotate each packed stream without inspecting sequence boundaries."""
        return self._encode(q, k, q_positions, k_positions)
