"""Construct feed-forward modules from tagged configuration values."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from stackformers.feedforward.protocols import FeedForward, FeedForwardSpec


def build_ff(config: FeedForwardSpec) -> FeedForward:
    """Build the feed-forward module described by the config."""
    return config.build()
