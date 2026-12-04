"""Window partition ordering and bound spatial inversion."""

import pytest

from stackformers.attention2d.windows import validate_window


@pytest.mark.parametrize("window", [(0, 2), (2, -1)])
def test_invalid_window(window: tuple[int, int]) -> None:
    """Reject empty or negative geometry at construction."""
    with pytest.raises(ValueError):
        validate_window(window)
