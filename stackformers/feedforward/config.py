"""Validated configuration types that build feed-forward modules."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, Field, model_validator
from typing_extensions import override

from stackformers._result import unwrap_or_raise
from stackformers.alignment import AlignmentConfig

if TYPE_CHECKING:
    from stackformers.feedforward.protocols import FeedForward


class _FFBase(BaseModel):
    """Provide shared geometry and alignment checks for feed-forward variants."""

    dim: int = Field(gt=0)
    mult: float = Field(default=4.0, gt=0.0)
    alignment: AlignmentConfig | None = None
    dropout: float = Field(default=0.0, ge=0.0, le=1.0)

    _ALIGN = 64  # tensor-core alignment for FP16/BF16

    @model_validator(mode="after")
    def _check_inner_dim_alignment(self) -> _FFBase:
        d = self.inner_dim
        if d % self._ALIGN != 0:
            warnings.warn(
                f"inner_dim={d} is not a multiple of {self._ALIGN}. "
                "Unaligned dimensions reduce GPU throughput on tensor-core hardware. "
                f"Nearest aligned values: {(d // self._ALIGN) * self._ALIGN} or "
                f"{(d // self._ALIGN + 1) * self._ALIGN}. "
                f"Adjust dim or mult so that inner_dim is a multiple of {self._ALIGN}.",
                UserWarning,
                stacklevel=2,
            )
        return self

    @property
    def inner_dim(self) -> int:
        """Return the effective hidden width, applying optional rounding after GLU scaling."""
        dimension = self._unrounded_inner_dim
        match self.alignment:
            case AlignmentConfig() as rounding:
                return unwrap_or_raise(rounding.round_dimension(dimension))
            case None:
                return dimension

    @property
    def _unrounded_inner_dim(self) -> int:
        """Return the parameter-matched hidden width for gated variants."""
        # Two gate matrices → scale inner dim down to match param count with GELU-4x FFN.
        return int(self.dim * self.mult * 2 / 3)


class SwiGLUConfig(_FFBase):
    """Config for the SwiGLU feed-forward network (Noam Shazeer, 2020)."""

    kind: Literal["swiglu"] = "swiglu"

    def build(self) -> FeedForward:
        """Build a SwiGLU module."""
        from stackformers.feedforward.swiglu import SwiGLU

        return SwiGLU(self)


class PackedSwiGLUConfig(_FFBase):
    """SwiGLU with one packed gate/value projection and packed checkpoint names."""

    kind: Literal["packed_swiglu"] = "packed_swiglu"

    def build(self) -> FeedForward:
        """Build a packed SwiGLU module."""
        from stackformers.feedforward.packed_swiglu import PackedSwiGLU

        return PackedSwiGLU(self)


class HardSwishGLUConfig(_FFBase):
    """Config for a parameter-matched GLU with a HardSwish gate."""

    kind: Literal["hardswish_glu"] = "hardswish_glu"

    def build(self) -> FeedForward:
        """Build a HardSwish GLU module."""
        from stackformers.feedforward.hardswish_glu import HardSwishGLU

        return HardSwishGLU(self)


class GEGLUConfig(_FFBase):
    """Config for the GEGLU feed-forward network (Noam Shazeer, 2020)."""

    kind: Literal["geglu"] = "geglu"

    def build(self) -> FeedForward:
        """Build a GEGLU module."""
        from stackformers.feedforward.geglu import GEGLU

        return GEGLU(self)


class PackedGEGLUConfig(_FFBase):
    """GEGLU with one packed gate/value projection and packed checkpoint names."""

    kind: Literal["packed_geglu"] = "packed_geglu"

    def build(self) -> FeedForward:
        """Build a packed GEGLU module."""
        from stackformers.feedforward.packed_geglu import PackedGEGLU

        return PackedGEGLU(self)


class PackedHardSwishGLUConfig(_FFBase):
    """HardSwish GLU with one packed gate/value projection and packed checkpoint names."""

    kind: Literal["packed_hardswish_glu"] = "packed_hardswish_glu"

    def build(self) -> FeedForward:
        """Build a packed HardSwish GLU module."""
        from stackformers.feedforward.packed_hardswish_glu import PackedHardSwishGLU

        return PackedHardSwishGLU(self)


class GELUConfig(_FFBase):
    """Config for the standard GELU feed-forward network."""

    kind: Literal["gelu"] = "gelu"

    def build(self) -> FeedForward:
        """Build a GELU feed-forward module."""
        from stackformers.feedforward.gelu import GELUFFN

        return GELUFFN(self)

    @property
    @override
    def _unrounded_inner_dim(self) -> int:
        """Return the hidden width for the non-gated network."""
        return int(self.dim * self.mult)


class ReluSquaredConfig(_FFBase):
    """Config for the ReLU² feed-forward network.

    Non-gated: inner_dim = dim * mult (no 2/3 factor).
    Paper: "Primer: Searching for Efficient Transformers" — https://arxiv.org/abs/2109.08668
    """

    kind: Literal["relu_squared"] = "relu_squared"

    def build(self) -> FeedForward:
        """Build a squared ReLU feed-forward module."""
        from stackformers.feedforward.relu_squared import ReluSquaredFF

        return ReluSquaredFF(self)

    @property
    @override
    def _unrounded_inner_dim(self) -> int:
        """Return the hidden width for the non-gated network."""
        return int(self.dim * self.mult)


FeedForwardConfig = Annotated[
    SwiGLUConfig
    | PackedSwiGLUConfig
    | HardSwishGLUConfig
    | PackedHardSwishGLUConfig
    | GEGLUConfig
    | PackedGEGLUConfig
    | GELUConfig
    | ReluSquaredConfig,
    Field(discriminator="kind"),
]
