"""Spatial pooling adapters over existing one-dimensional cross-attention and RoPEND."""

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor
from typing_extensions import override

from stackformers.attention.protocols import CrossAttn
from stackformers.attention2d.coordinates import prepare_window_coordinates
from stackformers.attention2d.factory import (
    build_query_positions,
    build_window_coordinates,
    build_window_cross_attention,
)
from stackformers.attention2d.protocols import QueryPositions, WindowCoordinates
from stackformers.attention2d.sequence import PackedTensor2d
from stackformers.attention2d.windows import partition_windows, validate_window
from stackformers.positional.protocols import PosEncoding


class CrossAttnPooling2d(nn.Module):
    """Pool each spatial window through the existing 1D cross-attention implementation.

    Learned query features are shared across windows. Query placement, coordinate
    preparation, and 1D attention are independent injected collaborators. Defaults
    use region centroids, absolute-position RoPEND, and existing fused cross-attention.
    Returned positions stay in the frame selected by the query policy.
    """

    queries: Float[Tensor, "n d"]

    def __init__(
        self,
        dim: int,
        window_size: tuple[int, int],
        output_window_size: tuple[int, int],
        *,
        rope: PosEncoding | None = None,
        attention: CrossAttn | None = None,
        coordinates: WindowCoordinates | None = None,
        query_positions: QueryPositions | None = None,
    ) -> None:
        """Compose learned queries with replaceable attention and geometry collaborators."""
        super().__init__()
        if dim <= 0:
            raise ValueError("dim must be positive")
        validate_window(window_size)
        validate_window(output_window_size)
        self.dim = dim
        self.window_size = window_size
        self.output_window_size = output_window_size
        queries = output_window_size[0] * output_window_size[1]
        self.queries = nn.Parameter(torch.empty(queries, dim))
        nn.init.normal_(self.queries, std=0.02)
        self.coordinates = build_window_coordinates(coordinates)
        self.query_positions = build_query_positions(
            window_size, output_window_size, query_positions
        )
        self.attention = build_window_cross_attention(dim, window_size, attention, rope)

    @override
    def forward(self, input: PackedTensor2d) -> PackedTensor2d:
        """Prepare aligned packed windows, delegate attention, and restore the grid layout."""
        if input.x.shape[-1] != self.dim:
            raise ValueError("input channel dimension must equal dim")
        windows = partition_windows(input, self.window_size, self.output_window_size, crop=False)
        queries = self.query_positions.packed(windows.tokens, self.queries)
        context, transform_queries = prepare_window_coordinates(
            self.coordinates, input, windows.tokens, self.window_size
        )
        attention_queries = transform_queries(queries)
        attended = self.attention(attention_queries, context)
        return windows.merge(queries._replace(x=attended))

    if TYPE_CHECKING:
        __call__ = forward
