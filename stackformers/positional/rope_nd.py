from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from einops import rearrange
from torch import Tensor

from stackformers.positional.rope1d import _apply_rope

if TYPE_CHECKING:
    from jaxtyping import Float

    from stackformers.positional.config import RoPENDConfig


def _axis_frequency_ladder(minimum: float, maximum: float, bands: int) -> Float[Tensor, "bands"]:
    """Span half-periods from the finest gap to twice the maximum offset."""
    omega_hi = math.pi / minimum
    omega_lo = math.pi / (2.0 * maximum)
    steps = torch.linspace(math.log(omega_hi), math.log(omega_lo), bands)
    return torch.exp(steps)


def _frequency_ladder(config: RoPENDConfig) -> Tensor:
    """Store a single ladder for shared bounds or one ladder per axis."""
    ranges = config.axis_ranges
    first, *rest = ranges
    bands = config.bands_per_axis
    if all(bounds == first for bounds in rest):
        return _axis_frequency_ladder(*first, bands)
    return torch.stack([_axis_frequency_ladder(lo, hi, bands) for lo, hi in ranges])


class RotaryEmbeddingND(nn.Module):
    """Rotary position embedding over c spatial dimensions, for continuous coordinates.

    Generalises RotaryEmbedding1D (c=1) and RotaryEmbedding2D (c=2) to any c: ``dim_head`` is
    split into c equal blocks, one per axis, and each block is rotated by that axis'
    coordinate. Attention therefore depends only on the relative offset p_i − p_j — exactly,
    and in every dimension — so it is translation invariant by construction, with no centring
    step and no bias tensor. It is *not* rotation invariant: it encodes direction as well as
    distance. Where the global frame is arbitrary, train with rotation augmentation; buying
    exact rotation invariance in the architecture costs either an O(n²) attention bias or a
    discontinuous canonicalisation of the input frame.

    Unlike RoPE1DConfig/RoPE2DConfig this takes no ``base`` — see :func:`_frequency_ladder`.
    """

    inv_freq: Tensor

    def __init__(self, config: RoPENDConfig) -> None:
        super().__init__()
        if config.frequencies.kind != "axial":
            raise ValueError("Use build_pos_encoding to construct Compass RoPE")
        self.coords = config.coords
        self.register_buffer("inv_freq", _frequency_ladder(config), persistent=False)

    @torch.no_grad()
    def _freqs_from_positions(self, positions: Tensor) -> Tensor:
        """positions: (..., c) → freqs: (..., dh), laid out as [axis_0 | … | axis_c-1] twice.

        _rotate_half pairs channel i with channel i + dh/2, so both members of a pair must
        carry the same angle for the map to be a rotation. Duplicating the *concatenated*
        per-axis block satisfies that; duplicating each axis block in place would pair one
        axis' angle against another's and yield a squeeze rather than a rotation — not
        orthogonal, and not a function of relative position.

        float32 keeps half-precision coordinates from losing the outer product's precision.
        """
        coordinates = rearrange(positions.float(), "... c -> ... c 1")
        angles = coordinates * self.inv_freq.float()
        half = rearrange(angles, "... c bands -> ... (c bands)")
        return torch.cat([half, half], dim=-1)  # (..., dh)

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
