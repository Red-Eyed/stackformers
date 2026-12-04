"""Normalize window coordinates independently of attention and preserve physical metadata."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from einops import rearrange

from stackformers.attention2d._geometry_module import GeometryModule
from stackformers.attention2d.geometry_precision import accumulation_positions
from stackformers.attention2d.windows import validate_window
from stackformers.sequence import PackedTensor, PaddedTensor, materialize_padding_mask

if TYPE_CHECKING:
    from collections.abc import Callable

    from jaxtyping import Float, Int
    from torch import Tensor


class PhysicalCoordinates(GeometryModule):
    """Keep supplied physical coordinates for an injected positional encoding."""

    def __init__(self) -> None:
        """Version the identity physical-coordinate policy for checkpoint loading."""
        super().__init__(1, 1, ())

    def padded(
        self, context: PaddedTensor
    ) -> tuple[PaddedTensor, Callable[[PaddedTensor], PaddedTensor]]:
        """Preserve source and query coordinates exactly."""
        return context, _physical_padded

    def packed(
        self, context: PackedTensor, slots: Int[Tensor, "nt"]
    ) -> tuple[PackedTensor, Callable[[PackedTensor], PackedTensor]]:
        """Preserve packed source and query coordinates exactly."""
        return context, _physical_packed


def _physical_padded(queries: PaddedTensor) -> PaddedTensor:
    """Borrow physical padded queries without coordinate transformation."""
    return queries


def _physical_packed(queries: PackedTensor) -> PackedTensor:
    """Borrow physical packed queries without coordinate transformation."""
    return queries


def _owners(context: PackedTensor) -> Int[Tensor, "nt"]:
    """Associate stored tokens with their window, including repeated empty boundaries."""
    lengths = context.cu_seqlens.diff()
    return torch.repeat_interleave(
        torch.arange(lengths.shape[0], device=context.x.device),
        lengths,
        output_size=context.x.shape[0],
    )


def _spacing(
    total: Float[Tensor, "*shape"], count: Float[Tensor, "*shape"]
) -> Float[Tensor, "*shape"]:
    """Use unit scale when no positive adjacent separation is available."""
    mean = total / count.clamp_min(1)
    return torch.where(mean > 0, mean, torch.ones_like(mean))


class NormalizedWindowCoordinates(GeometryModule):
    """Center each window and normalize each axis by valid adjacent-slot spacing."""

    def __init__(self, window: tuple[int, int]) -> None:
        """Bind integer window topology, independently of physical spacing."""
        validate_window(window)
        super().__init__(2, 1, window)
        self.window = window

    def padded(
        self, context: PaddedTensor
    ) -> tuple[PaddedTensor, Callable[[PaddedTensor], PaddedTensor]]:
        """Normalize dense window geometry without data-dependent token selection."""
        valid = materialize_padding_mask(context)
        with torch.autocast(device_type=context.x.device.type, enabled=False):
            positions = accumulation_positions(context.abs_positions)
            safe = positions.masked_fill(~rearrange(valid, "b s -> b s 1"), 0)
            first = valid.to(torch.int64).argmax(dim=1)
            first_indices = rearrange(first, "b -> b 1 1").expand(-1, 1, 2)
            origin = safe.gather(1, first_indices)
            relative = (safe - origin).masked_fill(~rearrange(valid, "b s -> b s 1"), 0)
            count = valid.sum(dim=1).clamp_min(1)
            center = relative.sum(dim=1) / rearrange(count, "b -> b 1")
            grid = rearrange(relative, "b (h w) c -> b h w c", h=self.window[0])
            mask = rearrange(valid, "b (h w) -> b h w", h=self.window[0])
            vertical = mask[:, 1:, :] & mask[:, :-1, :]
            horizontal = mask[:, :, 1:] & mask[:, :, :-1]
            dy = (grid[:, 1:, :, 0] - grid[:, :-1, :, 0]).abs()
            dx = (grid[:, :, 1:, 1] - grid[:, :, :-1, 1]).abs()
            sy = _spacing(dy.masked_fill(~vertical, 0).sum((1, 2)), vertical.sum((1, 2)))
            sx = _spacing(dx.masked_fill(~horizontal, 0).sum((1, 2)), horizontal.sum((1, 2)))
            scale = torch.stack((sy, sx), dim=-1)

        def transform(queries: PaddedTensor) -> PaddedTensor:
            """Reuse the source frame rather than recalibrating on query geometry."""
            with torch.autocast(device_type=queries.x.device.type, enabled=False):
                positions = accumulation_positions(queries.abs_positions)
                relative = positions - origin
                normalized = (relative - rearrange(center, "b c -> b 1 c")) / rearrange(
                    scale, "b c -> b 1 c"
                )
                valid = materialize_padding_mask(queries)
                normalized = normalized.masked_fill(~rearrange(valid, "b n -> b n 1"), 0)
            return queries._replace(abs_positions=normalized.float())

        return transform(context), transform

    def packed(
        self, context: PackedTensor, slots: Int[Tensor, "nt"]
    ) -> tuple[PackedTensor, Callable[[PackedTensor], PackedTensor]]:
        """Find adjacent stored slots without constructing a padded coordinate canvas."""
        lengths = context.cu_seqlens.diff()
        owners = _owners(context)
        with torch.autocast(device_type=context.x.device.type, enabled=False):
            positions = accumulation_positions(context.abs_positions)
            padded_positions = torch.cat((positions, positions.new_zeros((1, 2))))
            origins = padded_positions[context.cu_seqlens[:-1].to(torch.int64)]
            origins = origins.masked_fill(rearrange(lengths == 0, "b -> b 1"), 0)
            relative = positions - origins[owners]
            sums = positions.new_zeros((lengths.shape[0], 2)).index_add(0, owners, relative)
            centers = sums / rearrange(lengths.clamp_min(1), "b -> b 1")
            scales = self._packed_scales(relative, owners, slots, lengths)
            normalized_context = ((relative - centers[owners]) / scales[owners]).float()

        def transform(queries: PackedTensor) -> PackedTensor:
            """Transform independently sized packed queries in their corresponding source frames."""
            query_owners = _owners(queries)
            with torch.autocast(device_type=queries.x.device.type, enabled=False):
                positions = accumulation_positions(queries.abs_positions)
                relative = positions - origins[query_owners]
                normalized = (relative - centers[query_owners]) / scales[query_owners]
            return queries._replace(abs_positions=normalized.float())

        return context._replace(abs_positions=normalized_context), transform

    def _packed_scales(
        self,
        positions: Float[Tensor, "nt 2"],
        owners: Int[Tensor, "nt"],
        slots: Int[Tensor, "nt"],
        lengths: Int[Tensor, "b"],
    ) -> Float[Tensor, "b 2"]:
        """Share sorted topology and sentinel storage across both neighbour axes."""
        wh, ww = self.window
        area = wh * ww
        keys = owners * area + slots
        offsets = keys.new_tensor([ww, 1])
        inside = torch.stack((slots // ww < wh - 1, slots % ww < ww - 1), dim=-1)
        target = rearrange(keys, "nt -> nt 1") + offsets
        indices = torch.searchsorted(keys, target)
        # A sentinel keeps empty packs and missing neighbours safe to gather.
        padded_keys = torch.cat((keys, keys.new_full((1,), -1)))
        padded_positions = torch.cat((positions, positions.new_zeros((1, 2))))
        valid = inside & (padded_keys[indices] == target)
        axes = torch.arange(2, device=positions.device)
        distances = (padded_positions[indices, axes] - positions).abs()
        total = positions.new_zeros((lengths.shape[0], 2)).index_add(
            0, owners, distances.masked_fill(~valid, 0)
        )
        counts = positions.new_zeros((lengths.shape[0], 2)).index_add(
            0, owners, valid.to(positions.dtype)
        )
        return _spacing(total, counts)
