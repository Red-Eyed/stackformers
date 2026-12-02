"""Spatial records, window adapters, and replaceable geometry policies."""

from stackformers.attention2d.centroid_queries import CentroidQueryPositions
from stackformers.attention2d.coordinates import NormalizedWindowCoordinates, PhysicalCoordinates
from stackformers.attention2d.cross_attn_pooling import CrossAttnPooling2d
from stackformers.attention2d.protocols import QueryPositions, SelfAttn2d, WindowCoordinates
from stackformers.attention2d.self_attn import WindowSelfAttention2d
from stackformers.attention2d.sequence import PackedTensor2d, PaddedTensor2d

__all__ = [
    "CentroidQueryPositions",
    "CrossAttnPooling2d",
    "NormalizedWindowCoordinates",
    "PackedTensor2d",
    "PaddedTensor2d",
    "PhysicalCoordinates",
    "QueryPositions",
    "SelfAttn2d",
    "WindowCoordinates",
    "WindowSelfAttention2d",
]
