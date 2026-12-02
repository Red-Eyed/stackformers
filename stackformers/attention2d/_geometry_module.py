"""Guard checkpoint loading against incompatible built-in geometry construction."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from collections.abc import Mapping

    from jaxtyping import Int
    from torch import Tensor


class GeometryModule(nn.Module):
    """Persist policy identity as a tensor without adding operations to forward graphs."""

    _geometry_signature: Int[Tensor, "fields"]

    def __init__(self, kind: int, revision: int, topology: tuple[int, ...]) -> None:
        """Bind a permanent policy identifier, behavior revision, and construction topology."""
        super().__init__()
        self._geometry_identity = (kind, revision, *topology)
        signature = torch.tensor(self._geometry_identity, dtype=torch.int64)
        self.register_buffer("_geometry_signature", signature)
        self.register_load_state_dict_pre_hook(self._validate_policy)

    def _validate_policy(
        self,
        module: nn.Module,
        state_dict: Mapping[str, Tensor],
        prefix: str,
        local_metadata: object,
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Reject geometry mismatches at checkpoint loading, outside traced computation."""
        key = prefix + "_geometry_signature"
        if key not in state_dict:
            return
        saved = state_dict[key]
        expected = saved.new_tensor(self._geometry_identity, dtype=torch.int64)
        matches = saved.dtype == expected.dtype and torch.equal(saved, expected)
        if not matches:
            error_msgs.append(
                f"{prefix}geometry differs from the checkpoint; reconstruct the original "
                "policy or migrate its state explicitly"
            )
