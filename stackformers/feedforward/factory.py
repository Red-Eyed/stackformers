"""Construct feed-forward modules from discriminated configuration values."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from stackformers.feedforward.config import FeedForwardConfig
    from stackformers.feedforward.protocols import FeedForward


def build_ff(config: FeedForwardConfig) -> FeedForward:
    """Build the feed-forward module described by the config."""
    return config.build()
