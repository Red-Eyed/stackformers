"""Place pooling queries at region centroids with an empty-region window fallback."""

from __future__ import annotations

from typing import TYPE_CHECKING

from stackformers.attention2d._geometry_module import GeometryModule
from stackformers.attention2d.query_anchors import packed_queries, padded_queries, query_regions
from stackformers.attention2d.windows import validate_window

if TYPE_CHECKING:
    from jaxtyping import Bool, Float, Int
    from torch import Tensor

    from stackformers.sequence import PackedTensor, PaddedTensor


class CentroidQueryPositions(GeometryModule):
    """Use integer regions to anchor queries while retaining whole-window attention."""

    regions: Bool[Tensor, "n s"]

    def __init__(self, window: tuple[int, int], output: tuple[int, int]) -> None:
        """Bind row-major source-to-query membership as a registered module buffer."""
        validate_window(window)
        validate_window(output)
        super().__init__(3, 1, window + output)
        self.register_buffer("regions", query_regions(window, output), persistent=False)

    def padded(self, context: PaddedTensor, features: Float[Tensor, "n d"]) -> PaddedTensor:
        """Repeat learned features with valid-region physical centroids."""
        return padded_queries(context, features, self.regions)

    def packed(
        self,
        context: PackedTensor,
        slots: Int[Tensor, "nt"],
        features: Float[Tensor, "n d"],
    ) -> PackedTensor:
        """Emit full packed tiles for nonempty windows and no tokens for empty ones."""
        return packed_queries(context, slots, features, self.regions)
