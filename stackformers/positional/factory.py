from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from stackformers.positional.config import PosEncodingConfig
    from stackformers.positional.protocols import PosEncoding


def build_pos_encoding(config: PosEncodingConfig) -> PosEncoding:
    """Build the positional encoding described by the config."""
    return config.build()
