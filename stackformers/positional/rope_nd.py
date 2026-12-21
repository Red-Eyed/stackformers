"""Calibrated rotary embeddings over independent continuous coordinate axes."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from einops import rearrange

from stackformers.positional.config import RoPENDConfig
from stackformers.positional.rope1d import _apply_rope

if TYPE_CHECKING:
    from jaxtyping import Float
    from torch import Tensor

    from stackformers.positional.config import RoPE2DConfig


def _axis_frequency_ladder(minimum: float, maximum: float, bands: int) -> Float[Tensor, "bands"]:
    """Span half-periods from minimum to twice maximum in one axis's physical units."""
    omega_hi = math.pi / minimum
    omega_lo = math.pi / (2.0 * maximum)
    steps = torch.linspace(math.log(omega_hi), math.log(omega_lo), bands)
    return torch.exp(steps)


def _frequency_ladder(config: RoPENDConfig | RoPE2DConfig) -> Float[Tensor, "c bands"]:
    """Calibrate each axis once, broadcasting scalar bounds through the config contract."""
    return torch.stack(
        [
            _axis_frequency_ladder(minimum, maximum, config.bands_per_axis)
            for minimum, maximum in config.axis_ranges
        ]
    )


class RotaryEmbeddingND(nn.Module):
    """Rotate projected queries and keys using their supplied physical coordinates.

    Coordinate spacing can be nonuniform and each axis has its own calibrated
    frequency range. No coordinates are reconstructed, centered, or normalized
    internally. Query and key positions must use the same coordinate frame and
    units. In exact arithmetic scores depend on relative coordinate offsets;
    choose a shared origin near the data to limit floating point phase error.
    """

    inv_freq: Float[Tensor, "c bands"]

    def __init__(self, config: RoPENDConfig | RoPE2DConfig) -> None:
        """Build one frequency ladder per axis, outside the attention forward path."""
        super().__init__()
        if isinstance(config, RoPENDConfig) and config.frequencies.kind != "axial":
            raise ValueError("Use build_pos_encoding to construct Compass RoPE")
        self.coords = config.coords
        self.inv_freq = nn.Buffer(_frequency_ladder(config), persistent=False)

    @torch.no_grad()
    def _freqs_from_positions(self, positions: Float[Tensor, "... c"]) -> Float[Tensor, "... dh"]:
        """Pair matching axis angles across rotary halves without assuming grid spacing."""
        coordinates = rearrange(positions.float(), "... c -> ... c 1")
        angles = coordinates * self.inv_freq.float()
        half = rearrange(angles, "... c bands -> ... (c bands)")
        # Rotation pairs channel i with i + dh/2; both need the same axis angle.
        return torch.cat((half, half), dim=-1)

    def _encode(
        self,
        q: Float[Tensor, "... dh"],
        k: Float[Tensor, "... dh"],
        q_positions: Float[Tensor, "... c"],
        k_positions: Float[Tensor, "... c"],
    ) -> tuple[Float[Tensor, "... dh"], Float[Tensor, "... dh"]]:
        """Rotate queries and keys at independently supplied positions in a shared frame."""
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
        """Apply the same per-token rotary operation to padded query and context layouts."""
        return self._encode(q, k, q_positions, k_positions)

    def forward_packed(
        self,
        q: Float[Tensor, "nt h dh"],
        k: Float[Tensor, "nt h dh"],
        q_positions: Float[Tensor, "nt c"],
        k_positions: Float[Tensor, "nt c"],
    ) -> tuple[Float[Tensor, "nt h dh"], Float[Tensor, "nt h dh"]]:
        """Apply the same rotary operation to packed streams without inspecting boundaries."""
        return self._encode(q, k, q_positions, k_positions)
