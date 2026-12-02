"""Build pooling queries from learned features and nonuniform physical source geometry."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from einops import rearrange, repeat

from stackformers.attention2d.geometry_precision import accumulation_positions
from stackformers.sequence import (
    PackedTensor,
    PaddedTensor,
    lengths_to_cu_seqlens,
    materialize_padding_mask,
)

if TYPE_CHECKING:
    from jaxtyping import Bool, Float, Int
    from torch import Tensor


def query_regions(window: tuple[int, int], output: tuple[int, int]) -> Bool[Tensor, "n s"]:
    """Assign integer source slots to output regions, independently of physical coordinates."""
    slots = torch.arange(window[0] * window[1])
    rows = (slots // window[1]) * output[0] // window[0]
    cols = (slots % window[1]) * output[1] // window[1]
    region_ids = rows * output[1] + cols
    queries = torch.arange(output[0] * output[1])
    return rearrange(queries, "n -> n 1") == rearrange(region_ids, "s -> 1 s")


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


def padded_queries(
    context: PaddedTensor,
    features: Float[Tensor, "n d"],
    regions: Bool[Tensor, "n s"],
) -> PaddedTensor:
    """Build query anchors from valid supplied coordinates before attention."""
    valid = materialize_padding_mask(context)
    with torch.autocast(device_type=context.x.device.type, enabled=False):
        positions = accumulation_positions(context.abs_positions)
        positions = positions.masked_fill(~rearrange(valid, "b s -> b s 1"), 0)
        selected = rearrange(valid, "b s -> b 1 s") & rearrange(regions, "n s -> 1 n s")
        membership = selected.to(positions.dtype)
        counts = membership.sum(dim=-1)
        sums = membership @ positions
        window_counts = valid.sum(dim=-1).to(positions.dtype)
        anchors = _centroids(sums, counts, positions.sum(dim=1), window_counts)
        anchors = anchors.to(dtype=context.abs_positions.dtype)
    query_valid = repeat(valid.any(dim=-1), "b -> b n", n=features.shape[0])
    values = repeat(features, "n d -> b n d", b=context.x.shape[0])
    return PaddedTensor(values, query_valid, anchors)


def packed_queries(
    context: PackedTensor,
    source_slots: Int[Tensor, "nt"],
    features: Float[Tensor, "n d"],
    regions: Bool[Tensor, "n s"],
) -> PackedTensor:
    """Build packed query sequences with geometry-derived anchors and empty-window boundaries."""
    lengths = context.cu_seqlens.diff()
    owners = torch.repeat_interleave(
        torch.arange(lengths.shape[0], device=context.x.device),
        lengths,
        output_size=context.x.shape[0],
    )
    batch, queries = lengths.shape[0], features.shape[0]
    with torch.autocast(device_type=context.x.device.type, enabled=False):
        positions = accumulation_positions(context.abs_positions)
        membership = rearrange(regions[:, source_slots], "n nt -> nt n").to(positions.dtype)
        weighted_positions = rearrange(membership, "nt n -> nt n 1") * rearrange(
            positions, "nt c -> nt 1 c"
        )
        sums = positions.new_zeros((batch, queries, positions.shape[-1])).index_add(
            0, owners, weighted_positions
        )
        counts = positions.new_zeros((batch, queries)).index_add(0, owners, membership)
        window_sums = positions.new_zeros((batch, positions.shape[-1])).index_add(
            0, owners, positions
        )
        anchors = _centroids(sums, counts, window_sums, lengths.to(positions.dtype))
        anchors = anchors.to(dtype=context.abs_positions.dtype)
    valid = repeat(lengths > 0, "b -> b n", n=queries)
    values = repeat(features, "n d -> b n d", b=batch)
    query_lengths = (lengths > 0).to(torch.int64) * queries
    return PackedTensor(
        values[valid], lengths_to_cu_seqlens(query_lengths), queries, anchors[valid]
    )
