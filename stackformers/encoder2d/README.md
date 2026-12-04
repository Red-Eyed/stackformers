# Packed spatial transformer encoders

`TransformerLayer2d` applies pre-norm attention and feed-forward residual branches
to `PackedTensor2d`. Its injected attention, feed-forward module, and norms own
model behavior. The block preserves absolute positions, grid topology, and extents.
Resolution-changing pooling belongs between residual blocks.

`Encoder2d` sequences spatial transforms and applies an injected final tokenwise
norm. It accepts and returns a packed spatial record, so consumers retain both
features and position metadata. `Encoder2dLike` and `SpatialTransform2d` provide
structural contracts for alternate encoders and stages.

## Shared window preparation

`WindowEncoderStage2d` aligns and partitions once, invokes an existing 1D encoder,
and restores the original grid slots once. Existing 1D blocks own residuals,
normalization topology, attention kernels, and fallback behavior. For example:

```python
from stackformers import AbsolutePositions, WindowEncoderStage2d

stage = WindowEncoderStage2d(
    encoder=existing_encoder,
    window_size=(4, 4),
    coordinates=AbsolutePositions(),
)
```

The [complete example](../../examples/spatial_encoder.py) composes sandwich norms,
Q/K normalization, HardSwishGLU, and a pooling transition using existing modules.
Those choices remain in composition rather than flags inside the stage adapter.
Construct independent block instances unless parameter sharing is intentional.

The injected 1D encoder must preserve feature width, token count, and window
boundaries. A shape change is rejected before reassembly. Windows are zero-aligned;
added slots participate in attention. Preparation and its inverse are local to each
forward call; no persistent topology or autograd cache is introduced.
Each window is an actual rectangular spatial tile stored contiguously. When the
input's stored `window_size` matches the stage, partitioning only creates cumulative
lengths and borrows features and positions unchanged. All blocks in the stage reuse
that layout. Constructor `alignment=` or `PackedTensor2d.align(...)` prepares reusable
window-order storage outside the encoder. Matching prepared residual blocks,
pooling, and final normalization do not repack feature or position buffers.

An unprepared input or a different window shape triggers packing in the preparation
helper. Pooling stores its output in query-tile order; a following stage with a
different window shape may need repacking. `Encoder2d` itself only invokes its stages
and final norm. It does not independently pack, unpack, or reorder tokens.

## Tokenwise operations and registration

Norm and feed-forward collaborators operate independently on each token. Packed
features are viewed as `[1,nt,d]` for these existing contracts, then restored to
`[nt,d]`. No validity masks, sanitizing copies, or intermediate sequence records
are needed. Attention receives the existing 1D `PackedTensor` representation.

The encoder registers ordered stages as `layer_0`, `layer_1`, and so on. Its
`layers` property resolves the live module registry so `set_submodule` changes
execution and checkpoint state together. Stateless callables use a thin registered
adapter; stateful collaborators must be modules. Identity modules disable unwanted
final normalization.

To extend the encoder, inject another spatial transform or compose another
existing 1D encoder inside a window stage. Each transform must return consistent
packed features, absolute positions, extents, and topology. Save the construction
recipe alongside weights; state dictionaries do not reconstruct an architecture.

## Compatibility and measurement

Spatial execution is packed-only. Any hardware-specific SDPA fallback remains
inside the unchanged existing 1D backend. Window alignment is ordinary zero
padding, without attention masks. Tensor I/O export adapters preserve packed
execution inside the model. Static and dynamic spatial ONNX Runtime parity is
tested at opsets 18–25, including arbitrary supplied positions. Use
`prefer_deferred_runtime_asserts_over_guards=True` for capture and `optimize=False`
for ONNX conversion with the installed exporter, as described in the
[spatial attention export guide](../attention2d/README.md#onnx-export).
Partition reuse removes repeated preparation, but real speed depends on the target
kernel and workload. CPU fallback costs must be included in Mac measurements.
