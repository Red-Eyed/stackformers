"""Window partition ordering and bound spatial inversion."""

import pytest
import torch
from jaxtyping import Float
from torch import Tensor

from stackformers.attention2d.windows import partition_windows, validate_window


def test_partition_roundtrip(spatial_input: Float[Tensor, "b height width d"]) -> None:
    """Padding followed by a bound merge preserves every input position."""
    windows, valid, merge = partition_windows(spatial_input, (2, 3), None, (2, 3), crop=True)
    torch.testing.assert_close(merge(windows), spatial_input)
    assert valid.sum() == 2 * 5 * 7
    torch.testing.assert_close(windows[0, :3], spatial_input[0, 0, :3])
    torch.testing.assert_close(windows[1, :3], spatial_input[0, 0, 3:6])


@pytest.mark.parametrize("window", [(0, 2), (2, -1)])
def test_invalid_window(window: tuple[int, int]) -> None:
    """Reject empty or negative geometry at construction."""
    with pytest.raises(ValueError):
        validate_window(window)
