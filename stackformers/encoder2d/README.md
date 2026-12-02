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

For consecutive blocks with the same windows, use `WindowEncoderStage2d`. It
partitions the spatial record once per forward call, prepares its coordinate frame
once, runs an injected 1D encoder, and merges once. Packed sorting, gathering, and
restoration therefore happen per stage rather than per block. The stage reuses the
existing `EncoderLike` protocol; no new 1D block contract is introduced.

The deployment composition preserves sandwich normalization, explicit Q/K
normalization, and HardSwishGLU. These choices live outside the stage adapter:

```python
import torch.nn as nn
from stackformers import (
    Encoder,
    HardSwishGLUConfig,
    NormalizedWindowCoordinates,
    PackedSelfAttentionConfig,
    RoPENDConfig,
    SandwichNormTransformerLayer,
    WindowEncoderStage2d,
    build_ff,
    build_pos_encoding,
    build_self_attn,
)

blocks = [
    SandwichNormTransformerLayer(
        self_attn=build_self_attn(
            PackedSelfAttentionConfig(dim=96, heads=4, dim_head=24, qk_norm=True),
            build_pos_encoding(RoPENDConfig(dim_head=24, r_min=1.0, r_max=3.0)),
        ),
        ff=build_ff(HardSwishGLUConfig(dim=96)),
        norm_attn_pre=nn.RMSNorm(96),
        norm_attn_post=nn.RMSNorm(96),
        norm_ff_pre=nn.RMSNorm(96),
        norm_ff_post=nn.RMSNorm(96),
    )
    for _ in range(2)
]
stage = WindowEncoderStage2d(
    encoder=Encoder(blocks, final_norm=nn.Identity()),
    window_size=(4, 4),
    coordinates=NormalizedWindowCoordinates((4, 4)),
)
```

The complete [spatial encoder example](../../examples/spatial_encoder.py) places
pure cross-attention pooling between two such stages, with Q/K normalization
explicitly enabled in pooling too. It supports padded and packed records and
nonuniform supplied coordinates. Head counts, rotary calibration, feed-forward
choice, and all norms remain caller-owned. The generic pre-norm
`TransformerLayer2d` remains available as a separate topology.

## Shared partition contract

A stage's injected 1D encoder must preserve feature width, token count, and ordering,
respect source validity and sequence boundaries, and use the supplied coordinates.
Its blocks must operate in the same prepared window partition; internal shifts or
resolution changes require a new spatial stage. A changed feature shape is rejected
before spatial reassembly. The existing attention modules continue to select packed
kernels and hardware fallbacks. The adapter does not reimplement residuals or norms.

Window preparation and its bound inverse exist only within the current forward
call. Different widths, masks, topology, and physical coordinates are prepared
again on the next call. No persistent topology or autograd cache is introduced.
Original physical positions and validity remain in the returned record. Invalid
padded outputs are zeroed before merging, even if injected norms or FFNs have bias.
Actual latency savings and dynamic-width export require measurement; they have
not been validated for this revision.

## Encoder consumers

`Encoder2dLike` is the structural, runtime-checkable protocol for components that
consume an entire spatial encoder. It inherits the layout-preserving signatures
of `SpatialTransform2d`, allowing alternative backbones without duplicating their
padded/packed interface. Unlike the 1D `EncoderLike`, it returns the complete 2D
record rather than only feature values. Resolution may change, with all output
metadata kept consistent. `Encoder2d` and `WindowEncoderStage2d` satisfy it
structurally; neither imports or inherits the protocol.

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

Reuse other existing 1D normalization topologies inside `WindowEncoderStage2d`
without changing the adapter, or add another `SpatialTransform2d` implementation. Replace attention through `SelfAttn2d`, and its internal 1D
attention or geometry through the attention layer's independent collaborators.
Existing 1D attention remains responsible for kernel selection and GPU fallbacks.
Repeated blocks with fixed non-overlapping windows do not communicate across window
boundaries until a later stage regroups those windows.

The encoder stores a fixed order of registered stage names, `layer_0`, `layer_1`,
etc. Its `layers` property resolves the current modules from that registry; it
does not retain a second set of execution references. Replacing a stage through
`set_submodule` changes execution, parameter discovery, and checkpoint state
together. Existing checkpoint parameter names are preserved. Stateless callables
use a module adapter in the same registered slots; stateful collaborators must
be `nn.Module` instances. Parameters and buffers participate in optimization,
device moves, and state dictionaries.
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

Shared spatial preparation removes per-block partitioning, not all layout work.
The existing packed attention fallback still pads projected Q/K/V and gathers its
output on each attention call. Packed and directly padded execution therefore need
separate target-device measurements; partition reuse does not establish a speedup.
