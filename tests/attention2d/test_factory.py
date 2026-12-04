"""Default spatial attention passes absolute positions through without normalization."""

import pytest

from stackformers import (
    AbsolutePositions,
    CrossAttnPooling2d,
    NormalizedWindowCoordinates,
    WindowSelfAttention2d,
)
from stackformers.attention2d.factory import build_window_coordinates


@pytest.fixture(params=["self", "pool"])
def layer(request: pytest.FixtureRequest) -> WindowSelfAttention2d | CrossAttnPooling2d:
    """Exercise the position policy selected by both public spatial adapters."""
    if request.param == "self":
        return WindowSelfAttention2d(8, (2, 3), 1)
    return CrossAttnPooling2d(8, (2, 3), (1, 2))


def test_absolute_positions_default(layer: WindowSelfAttention2d | CrossAttnPooling2d) -> None:
    """Default construction never instantiates the optional window normalizer."""
    assert isinstance(layer.coordinates, AbsolutePositions)


@pytest.fixture
def normalized() -> NormalizedWindowCoordinates:
    """Construct the explicitly selected position transformation."""
    return NormalizedWindowCoordinates((2, 3))


def test_explicit_normalization(normalized: NormalizedWindowCoordinates) -> None:
    """Factory composition preserves an injected normalization policy."""
    assert build_window_coordinates(normalized) is normalized
