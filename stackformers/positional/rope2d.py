"""Two-coordinate specialization of calibrated continuous rotary embeddings."""

from __future__ import annotations

from typing import TYPE_CHECKING

from stackformers.positional.rope_nd import RotaryEmbeddingND

if TYPE_CHECKING:
    from stackformers.positional.config import RoPE2DConfig


class RotaryEmbedding2D(RotaryEmbeddingND):
    """Use independent physical scales for two arbitrary coordinate axes.

    Coordinate order follows the supplied abs_positions. The implementation is
    shared with ND; no uniform grid or common per-axis scale is assumed.
    """

    def __init__(self, config: RoPE2DConfig) -> None:
        """Construct the common per-axis frequency buffer using two-coordinate validation."""
        super().__init__(config)
