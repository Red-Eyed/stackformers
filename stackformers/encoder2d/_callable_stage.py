"""Register stateless spatial callables in the same module tree as ordinary encoder stages."""

from typing import TYPE_CHECKING, overload

import torch.nn as nn
from typing_extensions import override

from stackformers.attention2d.sequence import PackedTensor2d, PaddedTensor2d
from stackformers.encoder2d.protocols import SpatialTransform2d


class CallableStage(nn.Module):
    """Give a structural callable a replaceable registered stage slot."""

    def __init__(self, operation: SpatialTransform2d) -> None:
        """Borrow the stateless operation without introducing parameters or model choices."""
        super().__init__()
        self.operation = operation

    @overload
    def forward(self, input: PaddedTensor2d) -> PaddedTensor2d:
        """Keep the padded representation through the wrapped operation."""
        ...

    @overload
    def forward(self, input: PackedTensor2d) -> PackedTensor2d:
        """Keep the packed representation through the wrapped operation."""
        ...

    @override
    def forward(self, input: PaddedTensor2d | PackedTensor2d) -> PaddedTensor2d | PackedTensor2d:
        """Execute the operation currently registered at this stage slot."""
        return self.operation(input)

    if TYPE_CHECKING:
        __call__ = forward
