"""Sequence spatial encoder stages and apply an injected final tokenwise normalization."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch.nn as nn
from typing_extensions import override

from stackformers.attention2d.sequence import PackedTensor2d
from stackformers.encoder2d._callable_stage import CallableStage
from stackformers.encoder2d.morton import encoder_morton_order
from stackformers.encoder2d.protocols import SpatialTransform2d
from stackformers.encoder2d.tokenwise import apply_tokenwise
from stackformers.norm.protocols import Norm


class Encoder2d(nn.Module):
    """Compose spatial stages, deriving generalized Morton order for compatible windows."""

    def __init__(
        self,
        layers: Sequence[SpatialTransform2d | nn.Linear],
        final_norm: Norm,
    ) -> None:
        """Register module stages while allowing stateless structural implementations."""
        super().__init__()
        self._layer_names = tuple(f"layer_{index}" for index in range(len(layers)))
        for name, layer in zip(self._layer_names, layers, strict=True):
            module = layer if isinstance(layer, nn.Module) else CallableStage(layer)
            self.add_module(name, module)
        self.final_norm = final_norm
        self._morton_order = encoder_morton_order(self.layers)

    @override
    def set_submodule(self, target: str, module: nn.Module, strict: bool = False) -> None:
        """Refresh the static geometry after replacing a registered stage or collaborator."""
        super().set_submodule(target, module, strict=strict)
        self._morton_order = encoder_morton_order(self.layers)

    @property
    def layers(self) -> tuple[nn.Module, ...]:
        """Resolve the current registered stages so module replacement changes execution too."""
        return tuple(self.get_submodule(name) for name in self._layer_names)

    @override
    def forward(self, input: PackedTensor2d) -> PackedTensor2d:
        """Pack compatible stages once, then restore their logical output extents."""
        if self._morton_order is not None:
            input = input._for_morton_order(self._morton_order)
        for layer in self.layers:
            input = apply_tokenwise(input, layer) if isinstance(layer, nn.Linear) else layer(input)
        output = apply_tokenwise(input, self.final_norm)
        return output._restore_morton_grids()

    if TYPE_CHECKING:
        __call__ = forward
