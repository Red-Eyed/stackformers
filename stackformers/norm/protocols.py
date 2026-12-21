from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from jaxtyping import Float
    from torch import Tensor


@runtime_checkable
class Norm(Protocol):
    """Apply layer normalisation to (b, n, d) tensors."""

    def __call__(self, x: Float[Tensor, "b n d"]) -> Float[Tensor, "b n d"]: ...


class NormSpec(Protocol):
    """Tagged configuration that builds a normalization module."""

    @property
    def kind(self) -> str: ...

    def build(self) -> Norm: ...
