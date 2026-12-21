"""Build pooling queries from learned features and nonuniform absolute source geometry."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from einops import rearrange, repeat

from stackformers.attention2d.coordinates import accumulation_positions
from stackformers.attention2d.windows import sequence_boundaries, validate_window
from stackformers.sequence import PackedTensor

if TYPE_CHECKING:
    from jaxtyping import Float, Int
    from torch import Tensor


def query_regions(window: tuple[int, int], output: tuple[int, int]) -> Int[Tensor, "s"]:
    """Assign integer source slots to output regions, independently of absolute coordinates."""
    slots = torch.arange(window[0] * window[1])
    rows = (slots // window[1]) * output[0] // window[0]
    cols = (slots % window[1]) * output[1] // window[1]
    return rows * output[1] + cols


def _centroids(
    sums: Float[Tensor, "b n c"],
    counts: Float[Tensor, "b n"],
    window_sums: Float[Tensor, "b c"],
    window_counts: Float[Tensor, "b"],
) -> Float[Tensor, "b n c"]:
    """Use each region's geometry centroid, falling back to its window when the region is empty."""
    region_counts = rearrange(counts, "b n -> b n 1")
    centers = sums / region_counts.clamp_min(1)
    fallback = window_sums / rearrange(window_counts, "b -> b 1").clamp_min(1)
    return torch.where(region_counts > 0, centers, rearrange(fallback, "b c -> b 1 c"))


def packed_queries(
    context: PackedTensor,
    features: Float[Tensor, "n d"],
    regions: Int[Tensor, "s"],
) -> PackedTensor:
    """Build complete packed query tiles directly from aligned source positions."""
    batch = context.cu_seqlens.shape[0] - 1
    count = features.shape[0]
    with torch.autocast(device_type=context.x.device.type, enabled=False):
        positions = accumulation_positions(context.abs_positions)
        positions = rearrange(positions, "(b s) c -> b s c", b=batch, s=context.max_seqlen)
        counts = positions.new_zeros((batch, count)).index_add(
            1, regions, positions.new_ones((batch, context.max_seqlen))
        )
        sums = positions.new_zeros((batch, count, positions.shape[-1])).index_add(
            1, regions, positions
        )
        window_counts = positions.new_full((batch,), context.max_seqlen)
        anchors = _centroids(sums, counts, positions.sum(dim=1), window_counts)
        anchors = anchors.to(dtype=context.abs_positions.dtype)
    values = repeat(features, "n d -> (b n) d", b=batch)
    boundaries = sequence_boundaries(batch, count, context.x.device)
    return PackedTensor(values, boundaries, count, rearrange(anchors, "b n c -> (b n) c"))


class CentroidQueryPositions(nn.Module):
    """Use integer regions to anchor queries while retaining whole-window attention."""

    regions: Int[Tensor, "s"]

    def __init__(self, window: tuple[int, int], output: tuple[int, int]) -> None:
        """Bind one output-region index per source slot as a registered module buffer."""
        validate_window(window)
        validate_window(output)
        super().__init__()
        self.register_buffer("regions", query_regions(window, output), persistent=False)

    def packed(
        self,
        context: PackedTensor,
        features: Float[Tensor, "n d"],
    ) -> PackedTensor:
        """Emit one complete query tile for every aligned packed source window."""
        return packed_queries(context, features, self.regions)
