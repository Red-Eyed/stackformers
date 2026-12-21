"""Substitution contracts for window geometry and pooling query placement."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable

    from jaxtyping import Float
    from torch import Tensor

    from stackformers.attention2d.sequence import PackedTensor2d
    from stackformers.sequence import PackedTensor


class SelfAttn2d(Protocol):
    """Attend without changing spatial layout, token order, extents, or positions."""

    def __call__(self, input: PackedTensor2d) -> PackedTensor2d:
        """Preserve packed token order and spatial metadata."""
        ...


class WindowCoordinates(Protocol):
    """Prepare a window frame and bind the same transformation for its queries.

    Preserve values, sequence boundaries, and token order. The returned
    query transform must accept a different sequence length in the same windows.
    Neither operation may mutate its input. Output position metadata is owned by
    the spatial adapter, independently of the attention coordinate frame.
    """

    def packed(
        self, context: PackedTensor
    ) -> tuple[PackedTensor, Callable[[PackedTensor], PackedTensor]]:
        """Prepare complete packed source windows and their corresponding query tiles."""
        ...


class QueryPositions(Protocol):
    """Place one complete row-major output query tile per aligned source window.

    Repeat the learned feature bank without changing source records. Zero alignment
    slots participate in both geometry and attention. Implementations must support
    packed windows of equal aligned source length.
    """

    def packed(
        self,
        context: PackedTensor,
        features: Float[Tensor, "n d"],
    ) -> PackedTensor:
        """Return packed row-major queries with source-matching window boundaries."""
        ...
