"""Preserve legacy custom position-encoding behavior during compact GQA."""

from __future__ import annotations

from typing import TYPE_CHECKING

from stackformers.positional.learned import LearnedPosEncoding
from stackformers.positional.none import NoPosEncoding
from stackformers.positional.rope1d import RotaryEmbedding1D
from stackformers.positional.rope2d import RotaryEmbedding2D
from stackformers.positional.rope_nd import RotaryEmbeddingND

if TYPE_CHECKING:
    from stackformers.positional.protocols import PosEncoding


def supports_compact_kv(pos_encoding: PosEncoding) -> bool:
    """Only known head-independent encodings can safely receive unequal head counts.

    A subclass or custom protocol implementation may depend on the historical expanded
    heads. Keep its original execution contract rather than assuming it is head-independent.
    """
    return type(pos_encoding) in (
        NoPosEncoding,
        LearnedPosEncoding,
        RotaryEmbedding1D,
        RotaryEmbedding2D,
        RotaryEmbeddingND,
    )
