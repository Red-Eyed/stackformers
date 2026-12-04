# Packed spatial attention

The 2D adapters prepare existing `PackedTensor` inputs, call existing 1D attention,
and restore spatial layout. There is one execution path. Kernel selection,
`varlen_attn`, and the SDPA compatibility fallback belong to `attention/`.

```python
from stackformers import PackedTensor2d, WindowSelfAttention2d, CrossAttnPooling2d

source = PackedTensor2d.from_list(grids, abs_positions=positions)
attention = WindowSelfAttention2d(96, window_size=(4, 4), num_heads=4)
pooling = CrossAttnPooling2d(96, window_size=(4, 4), output_window_size=(2, 2))
output = pooling(attention(source))
```

## Rectangles and alignment

Every input sample is a complete rectangle. `PackedTensor2d` concatenates features
and absolute positions with per-sample `cu_seqlens`, `spatial_shapes`, integer
`grid_indices`, and `max_spatial_shape`. Supplied `abs_positions` can be nonuniform;
only grid indices determine window membership. Omitted positions default to
regular row/column coordinates. Constructors validate external inputs; direct
record construction trusts metadata.

Preparation zero-aligns each rectangle to complete windows, like convolution
padding. Synthetic feature and position slots are zero and participate in
attention. There are no spatial masks, excluded slots, neighbor searches, or sorts.
Scatter builds window-major storage and arithmetic sequence boundaries.
Self-attention gathers the original slots; pooling scatters complete output tiles.
The pooled extent is `ceil(H/wh)*oh` by `ceil(W/ww)*ow`.

`to_list()` returns rectangular feature views. `to_padded()` is an optional output
adapter returning a raw dense feature tensor, never a separate spatial record or
an execution path. Spatial layers accept and return `PackedTensor2d` only.
Conversions retain gradients. Reading shapes for list conversion is eager-only.

## Positions and queries

`AbsolutePositions` passes `abs_positions` through unchanged. It is the default.
`NormalizedWindowCoordinates` is an explicit alternative that centers complete
windows and scales each axis by mean adjacent-slot spacing. Singleton axes and
zero spacing use scale one. Its source frame is bound into the query transform.
Neither policy constructs an intermediate sequence representation.

Default RoPEND uses unit minimum separation and maximum separation
`(max(2,wh-1), max(2,ww-1))`. Inject `rope` with calibration appropriate for other
position scales. Injected attention owns its encoding; do not supply both.
The existing default RoPEND does not differentiate through rotary positions.

Pooling repeats learned query features per window. `CentroidQueryPositions`
assigns source slots to output regions using `floor(row*oh/wh)` and
`floor(col*ow/ww)`. Indexed reductions compute region centroids, including zero
alignment positions. Regions with no assigned source slots use the whole-window
centroid. Queries attend to the entire source window; regions determine positions
only. Accumulation promotes half precision to float32 and preserves float64.

## Extension and compatibility

Implement `SelfAttn`, `CrossAttn`, `WindowCoordinates`, or `QueryPositions`
structurally in a separate file and inject it. Position and query policies accept
complete packed windows. Stateful collaborators must be modules so device moves,
optimizers, and checkpoints include their state.

Geometry signatures record policy identity, revision, and topology. Save the model
construction recipe alongside weights. Automatic normalization, spatial source
masks, and the separate dense spatial API have been removed. This changes border
attention and checkpoint recipes. Normalization and centroid signatures reflect
complete-window semantics.

Graph capture is tested through PyTorch's eager compiler backend. Packed dynamic
ONNX export is not established; there is no separate dense export implementation.
Real GPU throughput and model quality require target-workload measurement.

See [spatial encoders](../encoder2d/README.md) for partition reuse across 1D blocks.

![Window self-attention](figures/window_self_attention_2d.svg)
![Cross-attention pooling](figures/window_cross_attention_2d.svg)
