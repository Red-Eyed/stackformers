# Spatial transformer encoders

`TransformerLayer2d` applies two pre-norm residual branches to a spatial record:
attention followed by a tokenwise feed-forward module. Attention, feed-forward
computation, and both norms are injected through their owning protocols. The block
selects no implementations or configuration values.

`Encoder2d` sequences independently constructed spatial transforms, then applies an
injected final norm. A transform can be a residual block, a pooling transition, or
another implementation of `SpatialTransform2d`. Input and output use the same
`PaddedTensor2d` or `PackedTensor2d` representation. Final normalization returns the
whole record so validity, physical positions, and extents remain available.

```python
import torch.nn as nn

from stackformers import (
    CrossAttnPooling2d,
    Encoder2d,
    PaddedTensor2d,
    SwiGLU,
    SwiGLUConfig,
    TransformerLayer2d,
    WindowSelfAttention2d,
)


def block() -> TransformerLayer2d:
    """Construct independent modules for one spatial residual block."""
    return TransformerLayer2d(
        self_attn=WindowSelfAttention2d(96, window_size=(4, 4), num_heads=4),
        ff=SwiGLU(SwiGLUConfig(dim=96)),
        norm_attn=nn.RMSNorm(96),
        norm_ff=nn.RMSNorm(96),
    )


encoder = Encoder2d(
    layers=[
        block(),
        CrossAttnPooling2d(96, window_size=(4, 4), output_window_size=(1, 2)),
        block(),
    ],
    final_norm=nn.RMSNorm(96),
)
source = PaddedTensor2d.from_list(grids, abs_positions=positions)
output = encoder(source)
packed_output = encoder(source.to_packed())
```

## Residual and metadata contracts

Each block computes `x + attention(norm_attn(x))`, followed by
`x + ff(norm_ff(x))`. `SelfAttn2d` requires feature-shape and metadata preservation;
resolution-changing pooling does not satisfy that contract. A pooling transition
stands between blocks without an implicit shortcut. A future pooling residual
would need a separate component whose branches share output topology and positions.

Norms and feed-forward modules use the existing `[b,n,d]` protocols. The tokenwise
adapter flattens dense spatial axes and restores them after computation. Packed
features use `[1,nt,d]` without padding or joining tokens through attention. These
collaborators must operate independently per token, as their existing contracts
require; batch or sequence-wide operations would change packed/padded semantics.

Invalid dense input values are cleared before tokenwise computation and invalid
outputs are zeroed after each branch and the final norm. This handles biased
collaborators and NaN padding. Blocks borrow the original validity, coordinates,
and topology. Pooling updates them through its own contract. No mask argument is
separate from the records.

## Extension and registration

Add another normalization topology as a separate `SpatialTransform2d`; the encoder
needs no changes. Replace attention through `SelfAttn2d`, and its internal 1D
attention or geometry through the attention layer's independent collaborators.
Existing 1D attention remains responsible for kernel selection and GPU fallbacks.
Repeated blocks with fixed non-overlapping windows do not communicate across window
boundaries until a later stage regroups those windows.

The encoder stores a fixed tuple of stages and registers module stages under
`layer_0`, `layer_1`, etc. Stateless callables can implement the same protocol;
stateful collaborators must be `nn.Module` instances. Parameters and buffers of
module stages participate in optimization, device moves, and state dictionaries.
Construct separate block instances unless intentional parameter sharing is desired.
Use an identity module when final normalization is unwanted.

Save the construction recipe alongside the state dictionary, including stage
ordering and injected collaborators. Geometry policy signatures protect built-in
coordinate/query policies against incompatible loads; they do not reconstruct a
model or encode arbitrary custom policy configuration.

## Readiness

This release candidate has static checks only. Compute, gradient, checkpoint, and
ONNX Runtime tests have not been run for this revision. The padded-record path is
intended for dynamic spatial export; custom collaborators must also support export.
