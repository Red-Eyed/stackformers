"""Validate spatial window sizes before constructing packed adapters."""


def validate_window(window: tuple[int, int]) -> None:
    """Reject nonpositive spatial extents before constructing a layer."""
    if len(window) != 2 or any(
        isinstance(size, bool) or not isinstance(size, int) or size <= 0 for size in window
    ):
        raise ValueError("window sizes must contain two positive integers")
