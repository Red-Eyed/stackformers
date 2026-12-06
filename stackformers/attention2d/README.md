# Packed spatial attention

The 2D adapters prepare existing `PackedTensor` inputs, call existing 1D attention,
and restore spatial layout. There is one execution path. Kernel selection,
`varlen_attn`, and the SDPA compatibility fallback belong to `attention/`.

```python
from stackformers import PackedTensor2d, WindowSelfAttention2d, CrossAttnPooling2d

source = PackedTensor2d.from_list(grids, abs_positions=positions, alignment=4)
attention = WindowSelfAttention2d(96, window_size=(4, 4), num_heads=4)
pooling = CrossAttnPooling2d(96, window_size=(4, 4), output_window_size=(2, 2))
output = pooling(attention(source))
```

## Rectangles and alignment

Every input sample is a complete rectangle. `PackedTensor2d` concatenates features
and absolute positions with known `grid_shapes`, per-sample `cu_seqlens`,
`spatial_shapes`, integer `grid_indices`, and `max_spatial_shape`. `window_size`
records its rectangular storage order; `(1,1)` is ordinary row-major storage.
Supplied `abs_positions` can be nonuniform. Logical grid rows and columns determine
window membership independently of position values. Omitted positions default to
regular row/column coordinates. Constructors validate external inputs; direct
record construction trusts metadata, including storage order.

Preparation zero-aligns each rectangle to complete windows, like convolution
padding. Synthetic feature and position slots are zero and participate in
attention. There are no spatial masks, excluded slots, neighbor searches, or sorts.
`source.align(n)` rounds both grid axes up to multiples of `n` and packs each `n×n`
window contiguously; a tuple selects rectangular window dimensions. Both
constructors accept the same `alignment=` option. Features, positions, and integer
grid indices follow the same window order. Matching prepared records are returned
unchanged. The default alignment of one retains row-major storage.

Partitioning returns an existing 1D `PackedTensor` and a bound merge operation.
Each sequence contains the `wh*ww` tokens of an actual rectangular tile. For matching
prepared storage, partitioning borrows the exact feature and position tensors and
creates device-side int32 boundaries, matching native `varlen_attn`. For example,
two 8×8 samples prepared for 4×4 windows use sample boundaries `[0,64,128]` and
attention boundaries `[0,16,32,48,64,80,96,112,128]` over the same buffers.

Initial packing may move data. Changing the window shape may require repacking,
even when the new window has the same area. Layers automatically prepare other
layouts; use constructor `alignment=` or call `align(...)` once before repeated
matching-window layers to keep that preparation outside their execution.

The bound inverse restores each grid without discovering its topology from device
tensors. Self-attention retains matching prepared storage; for other inputs it
restores the original storage order and crops temporary padding. Pooling retains
attention output and query-position buffers directly, recording the output tile's
window order without a spatial rearrangement.
The pooled extent is `ceil(H/wh)*oh` by `ceil(W/ww)*ow`.

`to_list()` restores rectangular feature grids; undoing window order may copy.
`to_padded()` is an optional output
adapter returning a raw dense feature tensor, never a separate spatial record or
an execution path. Spatial layers accept and return `PackedTensor2d` only.
Conversions retain gradients. `to_list()` uses known `grid_shapes` without reading
device values. `PackedTensor2d.from_tensor(data, abs_positions=positions)` packs
`[b,H,W,d]` data and `[b,H,W,2]` supplied positions. Shapes are retained from tensor
dimensions, independently of position values. Direct record construction now also
requires consistent `grid_shapes` and `window_size`; prefer the factories to keep
metadata consistent. Omitting `window_size` in direct construction means row-major.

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
views each rectangular window as `[wh,ww]` and assigns its slots to output regions
using `floor(row*oh/wh)` and
`floor(col*ow/ww)`. Indexed reductions compute region centroids, including zero
alignment positions. Regions with no assigned source slots use the whole-window
centroid. Queries attend to the entire source window; regions determine positions
only. Accumulation promotes half precision to float32 and preserves float64.

## Extension and compatibility

Implement `SelfAttn`, `CrossAttn`, `WindowCoordinates`, or `QueryPositions`
structurally in a separate file and inject it. Position and query policies accept
complete packed windows. Stateful collaborators must be modules so device moves,
optimizers, and checkpoints include their state.

Built-in position and query policies are ordinary modules. Save their construction
recipe alongside weights; there is no custom checkpoint-policy signature or loading
hook. For older checkpoints, remove `_geometry_signature` entries before loading
and explicitly reconstruct the original policies. Learned parameter names remain
unchanged. `CentroidQueryPositions` and its arithmetic live together in
`query_anchors.py`; coordinate policies own their accumulation-precision helper.

Automatic normalization, spatial source masks, and the separate dense spatial API
have been removed. Zero alignment slots participate in boundary attention.

## ONNX export

ONNX Runtime parity is tested at opsets 18 through 25 for self-attention, pooling,
shared 1D encoder stages, and a composed spatial encoder. Tests cover static and
dynamic spatial dimensions, singleton axes, aligned and unaligned boundaries, and
arbitrary absolute positions supplied as graph inputs. Existing attention code is
unchanged.

During export, preparation creates int64 boundaries to avoid a type mismatch in the
installed exporter's `repeat_interleave` lowering. Eager and compiled execution
retain the native int32 contract.

Use a tensor I/O export adapter: accept data and absolute-position tensors, construct
`PackedTensor2d.from_tensor(...)` inside `forward`, call the existing spatial model,
and expose output data and positions as tensors. The model itself still consumes
and returns `PackedTensor2d`. Python layout tuples are metadata, not ONNX outputs;
exporting the mixed Python/tensor record directly is not supported by the installed
exporter. See the complete adapter and regression cases in
[`tests/attention2d/test_export.py`](../../tests/attention2d/test_export.py).

For dynamic spatial dimensions, export with the tested settings:

```python
program = torch.onnx.export(
    adapter,
    (data, abs_positions),
    dynamic_shapes=dynamic_shapes,
    opset_version=18,
    optimize=True,
)
```

Exporter optimization remains enabled alongside ONNX Runtime's own graph
optimizations. During direct ONNX capture, an internal decorator selects a standard
ONNX subgraph for packed token indices, avoiding the broken `repeat_interleave`
lowering. No custom operators or export registration are required. Eager execution,
`torch.compile`, and ordinary `torch.export` keep the native PyTorch implementation.
Export the adapter directly: converting an already captured `ExportedProgram`
bypasses this Python dispatch and can still hit the upstream optimizer bug.
The number of packed grids remains static per exported graph;
spatial dimensions and supplied positions can vary. Real GPU throughput and model
quality require target-workload measurement.

See [spatial encoders](../encoder2d/README.md) for partition reuse across 1D blocks.

![Window self-attention](figures/window_self_attention_2d.svg)
![Cross-attention pooling](figures/window_cross_attention_2d.svg)
