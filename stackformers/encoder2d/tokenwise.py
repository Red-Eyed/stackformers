"""Adapt existing tokenwise normalization and feed-forward contracts to spatial records."""

from __future__ import annotations

from typing import TYPE_CHECKING

from einops import rearrange

if TYPE_CHECKING:
    from stackformers.attention2d.sequence import PackedTensor2d
    from stackformers.feedforward.protocols import FeedForward
    from stackformers.norm.protocols import Norm


def apply_tokenwise(input: PackedTensor2d, operation: Norm | FeedForward) -> PackedTensor2d:
    """Apply a 3D tokenwise collaborator without changing metadata or densifying packed tokens."""
    tokens = rearrange(input.x, "nt d -> 1 nt d")
    transformed = operation(tokens)
    output = rearrange(transformed, "1 nt d -> nt d")
    return input.with_features(output)
