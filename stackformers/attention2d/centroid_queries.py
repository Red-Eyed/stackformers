"""Place pooling queries at region centroids with an empty-region window fallback."""

from __future__ import annotations

from typing import TYPE_CHECKING

from stackformers.attention2d._geometry_module import GeometryModule
from stackformers.attention2d.query_anchors import packed_queries, query_regions
from stackformers.attention2d.windows import validate_window

if TYPE_CHECKING:
    from jaxtyping import Float, Int
    from torch import Tensor

    from stackformers.sequence import PackedTensor


class CentroidQueryPositions(GeometryModule):
    """Use integer regions to anchor queries while retaining whole-window attention."""

    regions: Int[Tensor, "s"]

    def __init__(self, window: tuple[int, int], output: tuple[int, int]) -> None:
        """Bind one output-region index per source slot as a registered module buffer."""
        validate_window(window)
        validate_window(output)
        super().__init__(3, 2, window + output)
        self.register_buffer("regions", query_regions(window, output), persistent=False)

    def packed(
        self,
        context: PackedTensor,
        features: Float[Tensor, "n d"],
    ) -> PackedTensor:
        """Emit one complete query tile for every aligned packed source window."""
        return packed_queries(context, features, self.regions)
