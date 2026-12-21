from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from stackformers.positional.protocols import PosEncoding, PosEncodingSpec


def build_pos_encoding(config: PosEncodingSpec) -> PosEncoding:
    """Build the positional encoding described by the config."""
    return config.build()
