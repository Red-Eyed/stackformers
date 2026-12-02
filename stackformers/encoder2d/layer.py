"""Pre-norm spatial transformer blocks with shape-preserving residual branches."""

from typing import TYPE_CHECKING, overload

import torch.nn as nn
from typing_extensions import override

from stackformers.attention2d.protocols import SelfAttn2d
from stackformers.attention2d.sequence import PackedTensor2d, PaddedTensor2d
from stackformers.encoder2d.tokenwise import apply_tokenwise, with_features
from stackformers.feedforward.protocols import FeedForward
from stackformers.norm.protocols import Norm


class TransformerLayer2d(nn.Module):
    """Compose injected spatial attention, feed-forward computation, and independent norms.

    Both branches preserve spatial topology so residuals add corresponding tokens.
    Downsampling belongs in a separate encoder stage. Invalid padded slots stay
    zero after each branch; physical coordinates and validity are borrowed unchanged.
    """

    def __init__(
        self, self_attn: SelfAttn2d, ff: FeedForward, norm_attn: Norm, norm_ff: Norm
    ) -> None:
        """Register collaborators without selecting their implementations or configurations."""
        super().__init__()
        self.self_attn = self_attn
        self.ff = ff
        self.norm_attn = norm_attn
        self.norm_ff = norm_ff

    @overload
    def forward(self, input: PaddedTensor2d) -> PaddedTensor2d:
        """Apply two residual branches while retaining dense spatial metadata."""
        ...

    @overload
    def forward(self, input: PackedTensor2d) -> PackedTensor2d:
        """Apply residuals in the original packed token order without densification."""
        ...

    @override
    def forward(self, input: PaddedTensor2d | PackedTensor2d) -> PaddedTensor2d | PackedTensor2d:
        """Normalize each branch input and add its output to the corresponding residual."""
        normalized_attn = apply_tokenwise(input, self.norm_attn)
        attended = self.self_attn(normalized_attn)
        after_attn = with_features(input, input.x + attended.x)

        normalized_ff = apply_tokenwise(after_attn, self.norm_ff)
        ff_output = apply_tokenwise(normalized_ff, self.ff)
        return with_features(after_attn, after_attn.x + ff_output.x)

    if TYPE_CHECKING:
        __call__ = forward
