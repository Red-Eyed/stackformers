# Spatial window attention

The public API uses `PaddedTensor2d` and `PackedTensor2d`, mirroring the existing
one-dimensional padded/packed API. Both layers return the same layout they receive.
Validity, physical coordinates, and spatial topology travel with feature values;
there is no separate public tensor or mask argument.

```python
from stackformers import (
    CrossAttnPooling2d,
    PackedTensor2d,
    PaddedTensor2d,
    WindowSelfAttention2d,
)

padded = PaddedTensor2d.from_list(grids, abs_positions=positions)
packed = PackedTensor2d.from_list(grids, abs_positions=positions)

attention = WindowSelfAttention2d(
    96,
    window_size=(4, 4),
    num_heads=4,
)
pooling = CrossAttnPooling2d(
    96,
    window_size=(4, 4),
    output_window_size=(2, 2),
)

padded_output = pooling(attention(padded))  # PaddedTensor2d
packed_output = pooling(attention(packed))  # PackedTensor2d
```

## Layer illustrations

![Window self-attention](figures/window_self_attention_2d.svg)

![Cross-attention pooling](figures/window_cross_attention_2d.svg)

See [spatial encoders](../encoder2d/README.md) for residual blocks and staged pooling.

## Topology and physical coordinates

`abs_positions` are floating point coordinate pairs. They may be nonuniform,
translated, or otherwise unrelated to integer row/column indices. Supplied
coordinates are preserved rather than inferred from tensor shape. Omitted
coordinates use regular row/column positions as a factory default only.

`PaddedTensor2d` stores `x: [b,H,W,d]`, `mask: [b,H,W] | AllValid`,
`abs_positions: [b,H,W,2]`, and `spatial_shapes: [b,2]`. True means a valid slot.
Ragged grids are padded on the right and bottom with their extents retained.

`PackedTensor2d` stores only valid tokens: `x: [nt,d]`, `cu_seqlens: [b+1]`,
`abs_positions: [nt,2]`, and `grid_indices: [nt,2]`, together with per-grid
`spatial_shapes` and `max_spatial_shape` for dense conversion. Integer indices
retain holes left by excluded tokens and never substitute for physical positions.
Every stored packed token is valid; empty grids have repeated boundaries.

Both records provide `from_list`, `to_padded`, `to_packed`, and `to_list`.
Factories infer validity from extents unless optional boolean masks exclude
interior slots. Zero feature values are valid. Packing removes invalid values
and coordinates; dense conversion fills those slots with padding values and
zero coordinates. Conversions preserve valid-token gradients. List adapters are
eager-only; direct record construction trusts metadata.

## Existing 1D attention and RoPEND

By default, `WindowSelfAttention2d` calls the fused-QKV `PackedSelfAttention` module.
By default, `CrossAttnPooling2d` calls the fused-KV `PackedCrossAttention` module,
with one attention head. Their padded/packed dispatch, optimized kernels, and
CPU/unsupported-GPU fallbacks remain in the existing 1D implementations. The
spatial adapters contain no attention-score, softmax, or attention-weighted
reduction implementation. Cross-attention uses standard Q/K/V projections;
there is no separate compact scorer or learned positional-bias matrix.

`rope` accepts an optional positional-encoding module through the existing
`PosEncoding` protocol, rather than a config or concrete implementation type.
The intended injected encoding is `RotaryEmbeddingND`. It receives original physical
coordinates by default; the caller selects matching head dimensions and two coordinate axes.

With `rope=None`, a construction-time factory supplies RoPEND and a separate
window-coordinate normalizer. The attention adapters depend on their protocols.
The default uses unit minimum separation and maximum separation
`(max(2, wh-1), max(2, ww-1))`, with head dimension derived from the layer.

For default attention only, each window is centered at its valid-coordinate
centroid. Each coordinate axis is divided by its mean absolute separation between
immediate valid topology neighbours: row neighbours for the first coordinate and
column neighbours for the second. Missing neighbours are excluded; an axis with
no pairs or zero mean separation uses scale one. Nonuniform spacing remains
nonuniform. Packed geometry uses stored tokens without a padded canvas.

Packed window preparation sorts valid tokens once and constructs the inverse by
scattering that permutation. Both coordinate axes share one neighbour lookup and
sentinel storage; holes and empty windows remain part of the topology contract.
Window boundaries still round up to complete tiles. Synthetic alignment slots
are omitted from packed storage. Packed execution uses the existing 1D variable-length
attention path when eligible; padded SDPA remains its compatibility fallback.

Coordinate arithmetic promotes float16 and bfloat16 to float32 and retains supplied
float64 precision. Normalization subtracts a valid local source origin before
computing its centered offsets; only the final normalized attention coordinates
are converted to float32. Query transforms reuse that same source origin and frame.
This preserves small representable separations around a large float64 origin.

Spacing estimates depend on valid adjacent pairs. Removing tokens can change the
estimated scale or select the unit fallback, even for the remaining physical
positions. Use an explicit physical-coordinate policy and calibrated RoPEND when
remaining source positions must retain the same coordinate scale after masking.
This data-dependent normalization policy remains a research choice, not a claim
of invariance to token removal.

This removes overall per-window translation and axis scale from default attention.
For example, source coordinates `[0, 1, 2, 3]` and pooled coordinates
`[0.5, 2.5, 4.5, 6.5]` have the same normalized offsets. Successive pooling stages
therefore do not need explicit accumulated-spacing metadata. All returned physical
coordinates stay in their original units, including the pooling query anchors.

For physical-scale-sensitive attention, inject a calibrated module explicitly:

```python
from stackformers import RoPENDConfig, RotaryEmbeddingND

attention = WindowSelfAttention2d(
    96,
    window_size=(4, 4),
    num_heads=4,
    rope=RotaryEmbeddingND(
        RoPENDConfig(dim_head=24, coords=2, r_min=(0.5, 2.0), r_max=(32.0, 2048.0))
    ),
)
```

The minimum bounds describe the finest meaningful physical separation on each
axis; maximum bounds cover expected within-window offsets across the stages
using that calibration. Cross-pooling is single-head and needs `dim_head=dim`.
An injected encoding defaults to physical coordinates; an explicit `coordinates`
policy can independently select normalization. The encoding is registered inside
the existing attention module so device moves include its buffers.

## Pooling query anchors

The default `CentroidQueryPositions` policy places learned query features shared
across windows. Each output query
is anchored at the mean of valid physical source coordinates in its corresponding
integer output region. For a `4x4 -> 2x2` window, the four anchors come from the
four `2x2` source regions. Irregular sizes assign source row `r` to output row
`floor(r*oh/wh)`, and likewise for columns. Each query still attends to every valid
source token in the whole window: region membership determines only its anchor.

An empty region uses the window's valid-coordinate centroid. A fully empty window
has invalid queries, yielding zero padded output tiles or no packed output tokens.
Anchors are computed before attention from geometry alone and remain the output
`abs_positions`. They are not recomputed using feature-dependent attention weights.
Coordinates retain their floating point dtype under AMP. The integer output tile
is row-major, with extents `ceil(H/wh)*oh` by `ceil(W/ww)*ow` and unchanged channels.

Centroid sums and counts use at least float32 accumulation, preserving float64 when
supplied. Physical anchors are cast back to the input coordinate dtype only after
the mean is computed, avoiding float16 overflow from otherwise finite centroids.

Default RoPEND computes rotary phases without coordinate autograd. A trainable
coordinate or query-position strategy requires an injected positional encoding
that differentiates through its coordinates to learn from the feature loss.
Returning differentiable physical output positions alone does not establish that
attention propagates gradients to geometry.

## Independent extension points

Both layers accept `attention` and `coordinates`; pooling additionally accepts
`query_positions`. Constructor collaborators are typed against protocols:

| Dependency | Contract | Default implementation |
| --- | --- | --- |
| Self-attention | Existing `SelfAttn` | Existing fused-QKV 1D attention |
| Cross-attention | Existing `CrossAttn` | Existing fused-KV single-head 1D attention |
| Coordinate preparation | `WindowCoordinates` | `NormalizedWindowCoordinates` |
| Pooling query placement | `QueryPositions` | `CentroidQueryPositions` |

Default construction belongs to `factory.py`. The adapters do not import concrete
attention implementations, RoPEND configs, or centroid computation functions.
No optional dependency checks occur in `forward()`.

Each coordinate policy returns prepared sources and a closure bound to the same
coordinate transformation for queries. Pooling constructs physical output queries
once, transforms them for attention, then merges the attended features with the
original physical query positions. Custom nonlinear anchor rules therefore run
once in their intended physical frame, independently of normalization.

```python
from stackformers import NormalizedWindowCoordinates

pooling = CrossAttnPooling2d(
    96,
    window_size=(4, 4),
    output_window_size=(2, 2),
    attention=custom_cross_attention,
    coordinates=NormalizedWindowCoordinates((4, 4)),
    query_positions=custom_query_positions,
)
```

An injected attention module owns its positional encoding; passing both
`attention` and `rope` is rejected rather than silently ignoring either one.
Custom attention defaults to `PhysicalCoordinates` unless `coordinates` is explicit.
An injected module can use another head count while retaining the same model width.
For reproducibility, explicitly supply all collaborators when experimenting with
alternative geometry or attention.

Implementations must honor the protocol contracts: preserve window ordering and
source validity, support padded and packed layouts, emit row-major full output
tiles for nonempty windows, and keep fully empty windows finite. Coordinate
policies preserve features and boundaries. Packed source slots are sorted within
each window. Attention returns feature tensors in query order with model width
unchanged. Use `nn.Module` for collaborators with parameters or buffers so PyTorch
registers them for optimization, device moves, and checkpoints. Custom strategies
remain responsible for compile/export compatibility of their operators.

To add a variant, implement the owning protocol in a separate file and inject it;
no edits to the adapters or their dispatch are needed. The default normalizer's
axis-aligned spacing assumption is a replaceable policy, not a tensor invariant.
Shifted or overlapping window topology would require a separate partition/merge
implementation; arbitrary window topology is not a supported injection point here.

## Checkpoint compatibility

Built-in geometry modules store a persistent integer signature containing policy
identity, behavior revision, and relevant window/tile topology. Loading a different
policy or topology rejects the checkpoint rather than silently changing geometry.
Future behavior changes must retain the previous implementation as an injectable
variant or provide an explicit checkpoint migration and increment its revision.
Signature checks execute only during checkpoint loading.

A `state_dict` does not reconstruct an architecture. Save the construction recipe
alongside weights, including layer dimensions, explicit RoPEND calibration, and
custom collaborator configurations. RoPEND frequency buffers are nonpersistent;
geometry signatures do not encode an injected encoding's calibration or backend.
Custom modules own their state and compatibility checks. This guard protects the
built-in geometry policies, not arbitrary injected implementations.

## Export and readiness

Padded records are the intended dynamic-width ONNX path. Values, validity,
coordinates, and extents are graph inputs and outputs. Packed token counts depend
on validity and metadata; packed export is not currently supported.

The API and rotary integration are being revised. Previous export results do not
validate this revision. Tests will be run only after the user declares the
implementation ready. Test sources and vector figures describe the projected cross-attention and
query-anchor contract; compute and export behavior still require validation.
