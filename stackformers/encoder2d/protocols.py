"""Contracts for composable spatial encoder stages."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from stackformers.attention2d.sequence import PackedTensor2d


class SpatialTransform2d(Protocol):
    """Transform packed spatial records while retaining consistent metadata.

    A stage may change resolution, but must return consistent topology,
    absolute coordinates, and feature values. Stateful stages must be nn.Modules
    so their parameters and buffers participate in device moves and checkpoints.
    """

    def __call__(self, input: PackedTensor2d) -> PackedTensor2d:
        """Transform rectangular packed grids and update their spatial metadata."""
        ...


@runtime_checkable
class Encoder2dLike(SpatialTransform2d, Protocol):
    """Any spatial encoder returning embeddings with their spatial record metadata.

    Encoder consumers use this contract instead of depending on Encoder2d or a
    concrete backbone. Encoders may reduce resolution while preserving packed
    features and consistent absolute positions and extents.
    """
