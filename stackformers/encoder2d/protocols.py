"""Contracts for composable spatial encoder stages."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, overload, runtime_checkable

if TYPE_CHECKING:
    from stackformers.attention2d.sequence import PackedTensor2d, PaddedTensor2d


class SpatialTransform2d(Protocol):
    """Transform spatial records while preserving their padded or packed representation.

    A stage may change resolution, but must return consistent validity, topology,
    physical coordinates, and feature values. Stateful stages must be nn.Modules
    so their parameters and buffers participate in device moves and checkpoints.
    """

    @overload
    def __call__(self, input: PaddedTensor2d) -> PaddedTensor2d:
        """Transform a dense spatial record without changing its representation."""
        ...

    @overload
    def __call__(self, input: PackedTensor2d) -> PackedTensor2d:
        """Transform valid packed tokens and update their spatial metadata."""
        ...


@runtime_checkable
class Encoder2dLike(SpatialTransform2d, Protocol):
    """Any spatial encoder returning embeddings with their spatial record metadata.

    Encoder consumers use this contract instead of depending on Encoder2d or a
    concrete backbone. Encoders may reduce resolution but preserve the padded or
    packed representation, keeping physical coordinates and validity consistent.
    """
