"""Adapt existing tokenwise normalization and feed-forward contracts to spatial records."""

from __future__ import annotations

from typing import TYPE_CHECKING

from einops import rearrange

from stackformers.attention2d.sequence import (
    PackedTensor2d,
    PaddedTensor2d,
    materialize_spatial_mask,
)

if TYPE_CHECKING:
    from jaxtyping import Float
    from torch import Tensor

    from stackformers.feedforward.protocols import FeedForward
    from stackformers.norm.protocols import Norm


def with_features(
    input: PaddedTensor2d | PackedTensor2d, x: Float[Tensor, "*tokens d"]
) -> PaddedTensor2d | PackedTensor2d:
    """Replace features while zeroing invalid dense slots, including NaN padding."""
    match input:
        case PaddedTensor2d():
            valid = rearrange(materialize_spatial_mask(input), "b y x -> b y x 1")
            return input._replace(x=x.masked_fill(~valid, 0))
        case PackedTensor2d():
            return input._replace(x=x)


def apply_tokenwise(
    input: PaddedTensor2d | PackedTensor2d, operation: Norm | FeedForward
) -> PaddedTensor2d | PackedTensor2d:
    """Apply a 3D tokenwise collaborator without changing metadata or densifying packed tokens."""
    match input:
        case PaddedTensor2d():
            valid = rearrange(materialize_spatial_mask(input), "b y x -> b y x 1")
            values = input.x.masked_fill(~valid, 0)
            tokens = rearrange(values, "b y x d -> b (y x) d")
            transformed = operation(tokens)
            output = rearrange(
                transformed, "b (y x) d -> b y x d", y=input.x.shape[1], x=input.x.shape[2]
            )
            return with_features(input, output)
        case PackedTensor2d():
            tokens = rearrange(input.x, "nt d -> 1 nt d")
            transformed = operation(tokens)
            output = rearrange(transformed, "1 nt d -> nt d")
            return input._replace(x=output)
