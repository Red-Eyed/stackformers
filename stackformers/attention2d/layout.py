"""Generalized Morton order for nested rectangular window partitions."""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING

from einops import rearrange

if TYPE_CHECKING:
    from jaxtyping import Shaped
    from torch import Tensor


def validate_window(window: tuple[int, int]) -> None:
    """Reject nonpositive spatial extents before constructing a layer."""
    if len(window) != 2 or any(
        isinstance(size, bool) or not isinstance(size, int) or size <= 0 for size in window
    ):
        raise ValueError("window sizes must contain two positive integers")


def pack_grid(
    grid: Shaped[Tensor, "height width d"], window: tuple[int, int]
) -> Shaped[Tensor, "nt d"]:
    """Place complete rectangular windows consecutively, preserving slots within each window."""
    return rearrange(
        grid,
        "(rows wh) (cols ww) d -> (rows cols wh ww) d",
        wh=window[0],
        ww=window[1],
    )


def unpack_grid(
    values: Shaped[Tensor, "nt d"], shape: tuple[int, int], window: tuple[int, int]
) -> Shaped[Tensor, "height width d"]:
    """Restore a grid from its declared window order, including during shape capture."""
    return rearrange(
        values,
        "(rows cols wh ww) d -> (rows wh) (cols ww) d",
        rows=shape[0] // window[0],
        cols=shape[1] // window[1],
        wh=window[0],
        ww=window[1],
    )


class MortonOrder2d:
    """Generalized Morton order for origin-aligned windows, outermost first.

    Interleave row and column digits at each subdivision so every tile occupies
    one contiguous interval. Rectangular subdivisions can use different radices
    on each axis. Bisecting square tiles on both axes gives ordinary Morton order
    within the outer tile.
    """

    def __init__(self, levels: tuple[tuple[int, int], ...]) -> None:
        """Validate nesting and precompute the rearrangement at the layout boundary."""
        if not levels:
            raise ValueError("a tile order requires at least one level")
        for level in levels:
            validate_window(level)
        levels = tuple((height, width) for height, width in levels)
        for parent, child in pairwise(levels):
            if parent == child or parent[0] % child[0] or parent[1] % child[1]:
                raise ValueError(
                    f"tile {child} must strictly divide its parent {parent} on both axes"
                )

        self._levels = levels
        cell = (1, 1)
        factors = levels if levels[-1] == cell else (*levels, cell)
        row_axes = ["rows"]
        col_axes = ["cols"]
        packed_axes = ["rows", "cols"]
        self._axis_lengths: dict[str, int] = {}
        for index, (parent, child) in enumerate(pairwise(factors)):
            row, col = f"rh{index}", f"cw{index}"
            row_axes.append(row)
            col_axes.append(col)
            packed_axes.extend((row, col))
            self._axis_lengths[row] = parent[0] // child[0]
            self._axis_lengths[col] = parent[1] // child[1]
        grid = f"... ({' '.join(row_axes)}) ({' '.join(col_axes)}) c"
        packed = f"... ({' '.join(packed_axes)}) c"
        self._pack = f"{grid} -> {packed}"
        self._unpack = f"{packed} -> {grid}"

    @property
    def levels(self) -> tuple[tuple[int, int], ...]:
        """Return the validated window sizes, outermost first."""
        return self._levels

    def pack(self, grid: Shaped[Tensor, "... height width c"]) -> Shaped[Tensor, "... nt c"]:
        """Arrange aligned grids directly in Morton order."""
        return rearrange(grid, self._pack, **self._axis_lengths)

    def unpack(
        self, values: Shaped[Tensor, "... nt c"], shape: tuple[int, int]
    ) -> Shaped[Tensor, "... height width c"]:
        """Restore grid order from this layout and the known aligned extent."""
        wh, ww = self.levels[0]
        rows, cols = shape[0] // wh, shape[1] // ww
        return rearrange(values, self._unpack, rows=rows, cols=cols, **self._axis_lengths)
