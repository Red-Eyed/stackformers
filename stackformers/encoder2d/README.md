# Packed spatial transformer encoders

`TransformerLayer2d` applies pre-norm attention and feed-forward residual branches
to `PackedTensor2d`. Its injected attention, feed-forward module, and norms own
model behavior. The block preserves absolute positions, grid topology, and extents.
Resolution-changing pooling belongs between residual blocks.

`Encoder2d` sequences spatial transforms and applies an injected final tokenwise
norm. It accepts and returns a packed spatial record, so consumers retain both
features and position metadata. `Encoder2dLike` and `SpatialTransform2d` provide
structural contracts for alternate encoders and stages.

## Shared Morton order

`Encoder2d` derives a generalized Morton order from its attention windows and
single-query pooling stages. A compatible schedule has origin-aligned rectangular
windows that nest after converting their dimensions to the input grid scale.
The encoder pads and packs once to the outer tile. Attention reads contiguous
windows at every level, and pooling emits its queries directly in the order needed
by subsequent stages. The encoder crops temporary padding at the output.

Use `PackedTensor2d.from_list` or `from_tensor` to supply the grids. Window sizes
belong on the layers. Use `nn.Linear` directly as an encoder stage for a tokenwise
channel projection. Standalone layers and schedules with crossing windows,
multi-query pooling, or custom spatial transforms prepare windows locally.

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
boundaries. Its output must follow any permutation of its inputs within a window
so the same stage works in Morton order. A shape change is rejected before
reassembly. Boundary windows include zero-valued padding. The shared layout keeps
that padding in place and restores its zeros where needed between stages.

## Tokenwise operations and registration

Norm and feed-forward collaborators operate independently on each token. Packed
features are viewed as `[1,nt,d]` for these existing contracts, then restored to
`[nt,d]`. Attention receives the existing 1D `PackedTensor` representation.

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
tested at opsets 18–25, including arbitrary supplied positions. Export the tensor
adapter directly with `torch.onnx.export(..., optimize=True)` so the internal
symbolic lowerings run during capture, as described in the
[spatial attention export guide](../attention2d/README.md#onnx-export).
Partition reuse removes repeated preparation, but real speed depends on the target
kernel and workload. CPU fallback costs must be included in Mac measurements.
