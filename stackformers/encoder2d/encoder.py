"""Sequence spatial encoder stages and apply an injected final tokenwise normalization."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, overload

import torch.nn as nn
from typing_extensions import override

from stackformers.attention2d.sequence import PackedTensor2d, PaddedTensor2d
from stackformers.encoder2d._callable_stage import CallableStage
from stackformers.encoder2d.protocols import SpatialTransform2d
from stackformers.encoder2d.tokenwise import apply_tokenwise
from stackformers.norm.protocols import Norm


class Encoder2d(nn.Module):
    """Compose residual blocks and resolution-changing stages while preserving record layout."""

    def __init__(self, layers: Sequence[SpatialTransform2d], final_norm: Norm) -> None:
        """Register module stages while allowing stateless structural implementations."""
        super().__init__()
        self._layer_names = tuple(f"layer_{index}" for index in range(len(layers)))
        for name, layer in zip(self._layer_names, layers, strict=True):
            module = layer if isinstance(layer, nn.Module) else CallableStage(layer)
            self.add_module(name, module)
        self.final_norm = final_norm

    @property
    def layers(self) -> tuple[nn.Module, ...]:
        """Resolve the current registered stages so module replacement changes execution too."""
        return tuple(self.get_submodule(name) for name in self._layer_names)

    @overload
    def forward(self, input: PaddedTensor2d) -> PaddedTensor2d:
        """Return dense features with validity, coordinates, and extents from the final stage."""
        ...

    @overload
    def forward(self, input: PackedTensor2d) -> PackedTensor2d:
        """Return packed features and updated spatial metadata without densification."""
        ...

    @override
    def forward(self, input: PaddedTensor2d | PackedTensor2d) -> PaddedTensor2d | PackedTensor2d:
        """Run every stage in order and normalize the final valid token features."""
        for layer in self.layers:
            input = layer(input)
        return apply_tokenwise(input, self.final_norm)

    if TYPE_CHECKING:
        __call__ = forward
