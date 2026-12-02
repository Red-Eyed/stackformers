"""Substitution contracts for window geometry and pooling query placement."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, overload

if TYPE_CHECKING:
    from collections.abc import Callable

    from jaxtyping import Float, Int
    from torch import Tensor

    from stackformers.attention2d.sequence import PackedTensor2d, PaddedTensor2d
    from stackformers.sequence import PackedTensor, PaddedTensor


class SelfAttn2d(Protocol):
    """Attend without changing spatial layout, token order, validity, or coordinates."""

    @overload
    def __call__(self, input: PaddedTensor2d) -> PaddedTensor2d:
        """Preserve dense spatial metadata and return query-shaped features."""
        ...

    @overload
    def __call__(self, input: PackedTensor2d) -> PackedTensor2d:
        """Preserve packed token order and spatial metadata."""
        ...


class WindowCoordinates(Protocol):
    """Prepare a window frame and bind the same transformation for its queries.

    Preserve values, validity, sequence boundaries, and token order. The returned
    query transform must accept a different sequence length in the same windows.
    Neither operation may mutate its input. Physical output metadata is owned by
    the spatial adapter, independently of the attention coordinate frame.
    """

    def padded(
        self, context: PaddedTensor
    ) -> tuple[PaddedTensor, Callable[[PaddedTensor], PaddedTensor]]:
        """Prepare dense sources and an exact bound transformation for dense queries."""
        ...

    def packed(
        self, context: PackedTensor, slots: Int[Tensor, "nt"]
    ) -> tuple[PackedTensor, Callable[[PackedTensor], PackedTensor]]:
        """Prepare packed sources and queries with matching window counts, including empties."""
        ...


class QueryPositions(Protocol):
    """Place row-major output queries using physical source coordinates.

    Repeat the supplied learned feature bank for every nonempty window. Each
    nonempty window emits the full output tile; empty windows have all-invalid
    padded queries or zero packed queries. Return physical query positions without
    changing source records. Implementations must support both sequence layouts.
    """

    def padded(self, context: PaddedTensor, features: Float[Tensor, "n d"]) -> PaddedTensor:
        """Return dense query features, validity, and physical output coordinates."""
        ...

    def packed(
        self,
        context: PackedTensor,
        slots: Int[Tensor, "nt"],
        features: Float[Tensor, "n d"],
    ) -> PackedTensor:
        """Return packed row-major queries with source-matching window boundaries."""
        ...
