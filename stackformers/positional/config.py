"""Positional settings with pure Result checks behind Pydantic validation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Literal, assert_never

from pydantic import BaseModel, Field, model_validator

from stackformers._result import unwrap_or_raise
from stackformers.result import Err, Ok, Result

if TYPE_CHECKING:
    from stackformers.positional.protocols import PosEncoding

PositiveScale = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
AxisScale = PositiveScale | tuple[PositiveScale, ...]


class YaRNConfig(BaseModel):
    """NTK-by-parts RoPE frequency scaling (Peng et al., 2023).

    Extends RoPE to longer contexts by scaling low-frequency dimensions
    linearly while leaving high-frequency dimensions unchanged.  The
    inv_freq buffer is modified once at construction time so forward()
    stays export-traceable.

    scale:               target_max_seq_len / original_max_seq_len
    original_max_seq_len: context length the base model was trained on
    beta_fast:            high-freq threshold (wavelength = original / beta_fast)
    beta_slow:            low-freq threshold  (wavelength = original / beta_slow)
    """

    scale: float = Field(gt=1.0)
    original_max_seq_len: int = Field(gt=0)
    beta_fast: float = Field(default=32.0, gt=0.0)
    beta_slow: float = Field(default=1.0, gt=0.0)

    @model_validator(mode="after")
    def _check_beta_ordering(self) -> YaRNConfig:
        """Preserve Pydantic validation behavior at the public configuration boundary."""
        return unwrap_or_raise(self._beta_ordering_result())

    def _beta_ordering_result(self) -> Result[YaRNConfig, ValueError]:
        """Return an inverted frequency partition as data for boundary validation."""
        if self.beta_slow >= self.beta_fast:
            return Err(
                ValueError(
                    f"beta_slow ({self.beta_slow}) must be less than beta_fast ({self.beta_fast})."
                    " Swapped values invert the high/low-frequency partition and silently"
                    " break scaling."
                )
            )
        return Ok(self)


class RoPE1DConfig(BaseModel):
    kind: Literal["rope1d"] = "rope1d"
    dim_head: int = Field(gt=0)
    base: int = Field(default=10_000, gt=0)
    yarn: YaRNConfig | None = None

    def build(self) -> PosEncoding:
        """Build a one-dimensional rotary encoding."""
        from stackformers.positional.rope1d import RotaryEmbedding1D

        return RotaryEmbedding1D(self)


class RoPE2DConfig(BaseModel):
    kind: Literal["rope2d"] = "rope2d"
    dim_head: int = Field(gt=0)
    base: int = Field(default=10_000, gt=0)

    def build(self) -> PosEncoding:
        """Build a two-dimensional rotary encoding for grid coordinates."""
        from stackformers.positional.rope2d import RotaryEmbedding2D

        return RotaryEmbedding2D(self)


class AxialFrequencies(BaseModel, extra="forbid"):
    """Use a calibrated frequency ladder independently on each coordinate axis."""

    kind: Literal["axial"] = "axial"

    def _build_encoding(self, config: RoPENDConfig) -> PosEncoding:
        """Build the rotary encoding with independent per-axis frequencies."""
        from stackformers.positional.rope_nd import RotaryEmbeddingND

        return RotaryEmbeddingND(config)


class CompassFrequencies(BaseModel, extra="forbid"):
    """Learn polar frequencies with unitary DFT mixing in each attention head."""

    kind: Literal["compass"] = "compass"
    heads: int = Field(gt=0)

    def _build_encoding(self, config: RoPENDConfig) -> PosEncoding:
        """Build the rotary encoding with learnable Compass frequencies."""
        from stackformers.positional.compass_rope import CompassRotaryEmbedding2D

        return CompassRotaryEmbedding2D(config, heads=self.heads)


class RoPENDConfig(BaseModel):
    """Rotary encoding over continuous spatial coordinates.

    Scalars share a range across axes. Tuples specify each axis in abs_positions order.
    The default axial frequencies remain fixed. Compass initializes its radial ladder
    from a shared range and learns the resulting frequencies during training.
    """

    kind: Literal["rope_nd"] = "rope_nd"
    dim_head: int = Field(gt=0)
    coords: int = Field(
        default=2, gt=0, description="Number of spatial dimensions (c) in abs_positions."
    )
    r_min: AxisScale = Field(
        description=(
            "Finest separation between two nodes that the model must tell apart. Gets a half"
            " turn on the fastest band, so the shortest wavelength is 2*r_min — the Nyquist"
            " limit, below which distinct offsets alias onto the same rotation. Measure it as a"
            " low percentile of the nearest-neighbour distance, not the minimum, which is noise."
        ),
    )
    r_max: AxisScale = Field(
        description=(
            "Diameter of the domain — the largest offset that must stay distinguishable."
            " Attention sees signed offsets spanning [-r_max, +r_max], so the slowest band is"
            " given a half turn over that full width of 2*r_max: it never wraps, which leaves it"
            " monotone in the offset. Measure it as a high percentile of the pairwise distance"
            " distribution, not the maximum, which is an outlier."
        ),
    )
    frequencies: Annotated[AxialFrequencies | CompassFrequencies, Field(discriminator="kind")] = (
        Field(default_factory=AxialFrequencies)
    )

    def build(self) -> PosEncoding:
        """Build a continuous-coordinate encoding with the selected frequencies."""
        return self.frequencies._build_encoding(self)

    @model_validator(mode="after")
    def _check(self) -> RoPENDConfig:
        """Preserve Pydantic validation behavior at the public configuration boundary."""
        return unwrap_or_raise(self._geometry_result())

    def _geometry_result(self) -> Result[RoPENDConfig, ValueError]:
        """Validate the coordinate ranges and the selected frequency geometry."""
        ranges = self._ranges_result()
        if isinstance(ranges, Err):
            return ranges
        frequencies = self.frequencies
        match frequencies:
            case AxialFrequencies():
                return self._axial_geometry_result()
            case CompassFrequencies():
                if self.coords != 2:
                    return Err(ValueError("Compass frequencies require two coordinate axes"))
                if self.dim_head < 4 or self.dim_head % 2:
                    return Err(
                        ValueError("Compass frequencies require an even dim_head of at least 4")
                    )
                first, second = self.axis_ranges
                if first != second:
                    return Err(
                        ValueError("Compass frequencies require matching bounds on both axes")
                    )
                return Ok(self)
            case _:
                assert_never(frequencies)

    def _axial_geometry_result(self) -> Result[RoPENDConfig, ValueError]:
        """Require at least two rotary pairs for each coordinate axis."""
        pairs = 2 * self.coords
        if self.dim_head % pairs != 0:
            return Err(
                ValueError(
                    f"dim_head ({self.dim_head}) must be divisible by 2 * coords ({pairs}):"
                    f" dim_head is split into {self.coords} per-axis blocks, and each block"
                    " is rotated in pairs of channels."
                )
            )
        if self.bands_per_axis < 2:
            return Err(
                ValueError(
                    f"dim_head ({self.dim_head}) leaves {self.bands_per_axis} band per axis;"
                    f" at least 2 bands are needed, so dim_head must be at least {4 * self.coords}."
                    " A lone band lands on the fast end of the ladder and r_max is never reached,"
                    " leaving the encoding periodic with period 2 * r_min across the whole domain:"
                    " every offset an integer number of periods apart becomes indistinguishable."
                )
            )
        return Ok(self)

    def _ranges_result(self) -> Result[RoPENDConfig, ValueError]:
        """Validate tuple lengths and compare the bounds along each axis."""
        for name, value in (("r_min", self.r_min), ("r_max", self.r_max)):
            if isinstance(value, tuple) and len(value) != self.coords:
                return Err(
                    ValueError(f"{name} must contain {self.coords} values, got {len(value)}")
                )
        for axis, (minimum, maximum) in enumerate(self.axis_ranges):
            if maximum <= minimum:
                return Err(
                    ValueError(f"r_max[{axis}] ({maximum}) must exceed r_min[{axis}] ({minimum})")
                )
        return Ok(self)

    @property
    def axis_ranges(self) -> tuple[tuple[float, float], ...]:
        """Resolve scalar bounds to ordered axis ranges while preserving stored values."""
        minima = self.r_min if isinstance(self.r_min, tuple) else (self.r_min,) * self.coords
        maxima = self.r_max if isinstance(self.r_max, tuple) else (self.r_max,) * self.coords
        return tuple(zip(minima, maxima, strict=True))

    @property
    def bands_per_axis(self) -> int:
        return self.dim_head // (2 * self.coords)


class NoPosEncodingConfig(BaseModel):
    kind: Literal["none"] = "none"

    def build(self) -> PosEncoding:
        """Build the identity positional encoding."""
        from stackformers.positional.none import NoPosEncoding

        return NoPosEncoding(self)


class LearnedPosEncodingConfig(BaseModel):
    """Config for learned absolute position embeddings (Vaswani et al., 2017)."""

    kind: Literal["learned"] = "learned"
    dim_head: int = Field(gt=0)
    max_seq_len: int = Field(gt=0)

    def build(self) -> PosEncoding:
        """Build a learned absolute positional encoding."""
        from stackformers.positional.learned import LearnedPosEncoding

        return LearnedPosEncoding(self)


PosEncodingConfig = Annotated[
    RoPE1DConfig | RoPE2DConfig | RoPENDConfig | NoPosEncodingConfig | LearnedPosEncodingConfig,
    Field(discriminator="kind"),
]
