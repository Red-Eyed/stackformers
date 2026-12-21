# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/): MAJOR for breaking public API changes,
MINOR for backwards-compatible features, PATCH for bug fixes and internal changes.

## [6.0.0rc11]

### Improvements

- Warn during `Encoder2d` construction or stage replacement when multiple window
  stages fall back to per-layer preparation. The warning names the incompatible
  window geometry or stage setting.

## [6.0.0rc10]

### Backwards Incompatible Changes

- Remove `PackedTensor2d.align()` and the constructors' `alignment=` argument.
  Pass logical grids to `PackedTensor2d.from_list()` or `from_tensor()` and
  configure window sizes on the spatial layers. Layers derive the required padding.
- Require 1D encoders inside `WindowEncoderStage2d` to preserve token correspondence
  under permutations within a window. Use position encodings based on supplied
  coordinates when stages share a Morton layout.

### Improvements

- Pack compatible nested rectangular windows once in generalized Morton order.
  `Encoder2d` shares that order through attention and single-query pooling and
  restores the logical output grids with a batched gather.
- Accept `nn.Linear` directly as a tokenwise channel projection in `Encoder2d`.
- Verify optimized ONNX export and ONNX Runtime parity for the shared layout
  at opsets 18–25 with dynamic height and width and arbitrary absolute positions.

## [6.0.0rc9]

### Backwards Incompatible Changes

- Remove deprecated sequence metadata records, input aliases, and compatibility
  helpers. Use `PaddedTensor` and `PackedTensor`, their factory and conversion
  methods, and their stored validity, boundaries, and positions instead.
- Carry the original context tensor record in decoder cross-attention caches
  instead of separate legacy sequence metadata.

### Bug Fixes

- Enable optimized direct spatial ONNX export by emitting a standard ONNX subgraph
  for packed token indices, avoiding the exporter's invalid `repeat_interleave`
  rewrite. Native PyTorch execution is unchanged. Export tensor adapters directly;
  conversion of pre-captured `ExportedProgram` graphs bypasses this lowering and
  can still encounter the upstream optimizer failure.

## [6.0.0rc8]

### Backwards Incompatible Changes

- Restore actual rectangular `window_size=(height,width)` membership. This changes
  attention groups and pooled placement from rc6's consecutive row-major chunks.
- Make constructor `alignment=` and `PackedTensor2d.align(...)` prepare rectangular
  window-order storage as well as zero padding. `PackedTensor2d.window_size` records
  this order; direct construction defaults to `(1,1)` for row-major storage.
  Use the factories for consistent feature, position, and integer-grid ordering.

### Improvements

- Partition matching prepared storage by creating cumulative sequence lengths and
  borrowing the exact feature and position tensors. Self-attention retains the
  prepared output order; pooling attaches output-window metadata without copying
  attention output or query-position buffers.
- Pack other layouts during preparation and restore the original layout for
  self-attention. Window-shape changes may require repacking; initial construction
  and dense output conversion are separate from metadata-only partitioning.
- Show batch, sample, window, and pixel grouping in both spatial diagrams, including
  the shared buffers and sample/window cumulative sequence boundaries.
- Verify rectangular membership, storage identity, compiled preparation, and encoder
  execution without feature repacking. Extend ONNX Runtime checks to prepared and
  row-major inputs with one or two samples at opsets 18–25.

## [6.0.0rc6]

### Backwards Incompatible Changes

- Group consecutive stored tokens into attention sequences instead of rearranging
  rectangular tiles. A window contains `wh*ww` tokens in existing storage order;
  this changes attention membership and pooled output placement versus rc5.
- Consolidate partitioning into `attention2d.windows.partition_windows`, which returns
  a 1D `PackedTensor` and its bound merge operation. Remove `packed_windows.py`.

### Improvements

- Add `PackedTensor2d.align(n)` and `alignment=` to both constructors. Accept a shared
  positive axis multiple or a `(height, width)` pair, padding data and positions
  with zeros. Already aligned records retain their storage.
- Borrow aligned features and positions when partitioning. Generate device-side
  int32 sequence boundaries for existing native variable-length attention; ONNX
  export uses int64 boundaries for compatibility with the installed exporter.
- Avoid feature and position concatenation for a single grid. Preserve packed
  execution, mask-free alignment, and existing attention backend code.

## [6.0.0rc5]

### Backwards Incompatible Changes

- Remove custom geometry-policy signature buffers and checkpoint hooks. Built-in
  position and query policies are ordinary modules. When loading an older state
  dictionary, remove its `_geometry_signature` entries and reconstruct the original
  policies explicitly; learned parameter names and tensor shapes are unchanged.
- Move `CentroidQueryPositions` into `attention2d.query_anchors` and the position
  precision helper into `attention2d.coordinates`. Root package imports remain the
  same; update imports that referenced the retired internal modules.

### Improvements

- Remove three spatial wrapper/helper modules while preserving coordinate and
  centroid arithmetic, packed execution, and the existing attention backend.

## [6.0.0rc4]

### Backwards Incompatible Changes

- Retain shape-derived per-grid dimensions in `PackedTensor2d.grid_shapes`. Direct
  record construction must provide this tuple consistently with existing metadata;
  prefer `from_list` or the new `from_tensor` constructor.

### Improvements

- Replace data-dependent window topology discovery with reshape, zero alignment,
  window rearrangement, and a bound inverse. Preserve arbitrary supplied absolute
  positions and the existing packed spatial model API.
- Add `PackedTensor2d.from_tensor(data, abs_positions=positions)` for batched 2D
  structures. List views and dense output conversion use known grid dimensions
  without reading device metadata.

### Bug Fixes

- Restore verified ONNX export through tensor I/O adapters that retain packed model
  execution. Runtime parity covers static and dynamic spatial dimensions at opsets
  18–25 for attention, pooling, shared encoder stages, and composed encoders.
  With the installed exporter, use deferred runtime shape assertions during capture
  and `optimize=False` during conversion to avoid an invalid optimized graph.
  Python layout metadata must stay outside ONNX graph outputs.

## [6.0.0rc3]

### Backwards Incompatible Changes

- Make 2D attention and encoders packed-only. Replace `PaddedTensor2d` construction
  with `PackedTensor2d.from_list(...)`; spatial layers accept and return packed records.
  Remove spatial `masks=` arguments and support for excluded interior slots.
- Return a raw dense feature tensor from `PackedTensor2d.to_padded()`, rather than a
  spatial record. Use the packed record for positions and shape metadata. Remove the
  separate dense spatial ONNX path; packed dynamic ONNX export remains unverified.
- Include zero alignment slots in attention and pooling centroids instead of masking
  them out. This changes results at partially filled window boundaries.
- Rename `PhysicalCoordinates` to `AbsolutePositions` and pass `abs_positions` through
  by default. Select `NormalizedWindowCoordinates` explicitly to normalize complete
  windows. Updated normalization and centroid checkpoint signatures require an
  explicit migration for older geometry policies.
- Simplify injected geometry protocols to packed inputs: implement
  `WindowCoordinates.packed(context)` and `QueryPositions.packed(context, features)`
  without source-slot arguments or dense methods.

### Improvements

- Prepare aligned windows by direct scatter and restore their layout without sorting.
  Compute query centroids with indexed reductions instead of token-by-query expansion.
- Remove spatial masking copies from encoder normalization and feed-forward adapters.
  Preserve the existing 1D attention backend and its variable-length kernel dispatch.

## [6.0.0rc2]

### Bug Fixes

- Resolve `Encoder2d` stages through their registered module slots so replacement
  changes forward execution and checkpoint state together, preserving parameter names.
- Accumulate pooling centroids in at least float32 while retaining float64 geometry,
  avoiding float16 overflow for finite physical coordinate means.
- Remove a local coordinate origin before reducing normalization precision so small
  float64 separations survive around large physical offsets.

## [6.0.0rc1]

### Backwards Incompatible Changes

- Replace base-based `RoPE2DConfig` with calibrated physical `r_min`/`r_max`
  bounds. Supply positive finite bounds explicitly; obsolete `base` arguments
  are rejected. RoPE2D and RoPEND now share one continuous-coordinate implementation.
- Store rotary frequencies as `[coords, bands]`, including when scalar bounds
  broadcast across axes. The frequency buffer remains nonpersistent.

### New Features

- Add `WindowEncoderStage2d` to share one partition and coordinate preparation
  across injected 1D encoder blocks, and `Encoder2dLike` for spatial encoder consumers.
  The composition example preserves sandwich normalization, explicit Q/K
  normalization, and HardSwishGLU.

- Add `TransformerLayer2d` pre-norm residual blocks and `Encoder2d` for composable
  spatial stages. Reuse injected feed-forward and normalization modules, preserve
  padded/packed spatial records, and place pooling between residual blocks.

- Support independent `r_min` and `r_max` tuples per coordinate axis in RoPEND
  and RoPE2D. Scalar bounds explicitly share a scale across axes. Supplied
  physical coordinates may be nonuniform and are never reconstructed from indices.
- Add `WindowSelfAttention2d` and `CrossAttnPooling2d` for channels-last spatial
  windows, with automatic boundary padding, boolean validity masks, and learned
  rectangular output tiles that preserve channel width.
- Add `PackedTensor2d` and `PaddedTensor2d` for variable-sized spatial feature grids. Both window layers
  preserve packed layouts without allocating a shared padded spatial canvas.
  Padded records carry validity; packed records store only valid tokens with
  integer grid indices distinct from nonuniform absolute coordinates. Cross-pooling
  preserves its query anchors as output coordinates.
- Adapt 2D windows to the existing fused 1D self-/cross-attention modules,
  preserving padded/packed backend dispatch and unsupported-GPU fallbacks.
  Cross-pooling uses learned query features with geometry-derived RoPEND anchors.
- Accept injected positional-encoding modules in 2D layers. Omitted encodings use
  window-calibrated RoPEND with per-window coordinate normalization, preserving
  physical output coordinates across composed stages.
- Make 2D attention, coordinate preparation, and pooling query placement independently
  injectable through protocols. Bind source/query coordinate frames with closures
  and preserve versioned built-in geometry signatures in checkpoints.

## [5.3.0]

### Backwards Incompatible Changes

- Raise the minimum PyTorch version from 2.2 to 2.5 for typed rotary buffers. Upgrade
  PyTorch before installing this version in an environment pinned to PyTorch 2.2–2.4.
  [#3](https://github.com/Red-Eyed/stackformers/pull/3)

### New Features

- Select learnable 2D Compass frequencies through `RoPENDConfig` and `CompassFrequencies`.
  Compass learns per-head polar frequencies with DFT mixing and requires shared coordinate
  bounds and matching query and key head counts. [#3](https://github.com/Red-Eyed/stackformers/pull/3)
- Set `r_min` and `r_max` in `RoPENDConfig` as shared scalars or per-axis tuples. Tuple entries
  follow `abs_positions` order, and scalar values broadcast across the axes.
  [#3](https://github.com/Red-Eyed/stackformers/pull/3)
- Build attention, attention bias, feed-forward, normalization, and positional modules directly
  with `config.build()`. The factory functions also accept application-defined configs that
  satisfy the corresponding construction protocol. [#16](https://github.com/Red-Eyed/stackformers/pull/16)

## [5.1.1]

### Improvements

- Rename `DimensionRoundingConfig` to `AlignmentConfig` and the attention/feed-forward
  config field `dimension_rounding` to `alignment`. Import the shared type from
  `stackformers` or `stackformers.alignment`; update existing configuration payloads to
  use `alignment`. Rounding behavior and defaults are unchanged.

## [5.1.0]

### New Features

- Add optional `DimensionRoundingConfig(multiple_of=..., rounding_mode="floor" | "ceil")`
  to all attention and feed-forward variants through `dimension_rounding`. Round attention
  head widths and feed-forward hidden widths without changing the external model dimension.
  Defaults preserve existing geometry; opting in may change parameter counts and checkpoint
  shapes. Zero-width rounding results fail config validation.

## [5.0.0]

### Highlights

- Release the 5.0 candidate series as stable, with canonical tensor batches, composable
  architecture variants, and cached deployment adapters. Library runtime behavior is unchanged
  from `5.0.0rc22`; the sections below summarize migration from 4.x and earlier candidates.

### Backwards Incompatible Changes

- Attention configurations are immutable. Construct a new configuration and model instead of
  assigning architecture fields on an existing `SelfAttentionConfig` or `CrossAttentionConfig`.
- Cross-attention requires matching padded/packed query and context layouts. Convert both inputs
  to the same layout before calling it; mixed layouts raise `ValueError`.
- Custom reconstruction heads must return a differentiable zero loss when no tokens are selected.
  For an empty prediction tensor, return `prediction.sum()`.
- Custom layers and attention implementations must accept and forward the runtime visibility
  keywords they support (`self_attn_mask` and `cross_attn_mask`).
- Consumers of core outcomes from early candidates must replace the external `returns` API with
  `stackformers.result.Ok` / `Err` keyword matching. Earlier `AllValidInput` callers must use
  `PaddedTensor(x, AllValid(), positions)`.

### Deprecations

- Prefer `PaddedTensor` and `PackedTensor` to the retained `PaddedInput` and `PackedInput` aliases.
  Use their constructors and conversion methods instead of deprecated sequence helpers. No
  removal version is assigned; see `5.0.0rc21` for the full compatibility list.

### New Features

- Add list/nested-tensor adapters and padded/packed conversions preserving valid tokens,
  gradients, and custom coordinates where documented.
- Add variable-width encoders, per-call attention visibility, and the HardSwishGLU variant.
- Add opt-in projection packing and unpacking for attention and gated feed-forward modules.
  Convert before constructing an optimizer and save the resulting configuration with weights.
- Add cached encoder-decoder deployment adapters, including separate all-valid and preallocated
  cache strategies. Their supported classes, opsets, and ownership contracts are documented in
  `docs/inference.md`; custom forwards require their own deployment integration.

### Bug Fixes

- Return finite zero losses for empty built-in MLM selections and zero attention contributions
  when every key is excluded.
- Fix attention-mask and dynamic GQA export paths covered by the PyTorch/ONNX Runtime tests.

### Documentation

- Lead installation with PyPI commands for pip and uv. Document opt-in prerelease upgrades with
  `--pre` or `--prerelease allow`; keep repository cloning in contributor instructions.
- Add research reproducibility, compatibility, and citation guidance alongside runnable examples.

## [5.0.0rc22]

### Documentation

- Lead the README with research use cases and current tensor examples; preserve detailed
  API, migration, and configuration contracts in a dedicated guide.
- Add software citation metadata, research reproducibility guidance, compatibility scope,
  and contributor onboarding. Update runnable examples to use `PaddedTensor` rather than
  deprecated aliases and constructors.

### Developers

- Add a Python 3.11/3.12 CPU CI matrix running the existing `just check` quality gate.

## [5.0.0rc21]

### Deprecations

- Deprecate `PackedInput` and `PaddedInput` in favor of the exact aliases `PackedTensor`
  and `PaddedTensor`; importing or accessing old names emits `DeprecationWarning`.
  Existing constructors and model calls remain supported. Mark metadata-only sequence
  records and legacy constructors/conversion helpers deprecated with static PEP 702
  guidance; use the tensor records and their methods instead. Decoder cache output
  structures remain compatible, and cached calls accept `PaddedTensor` directly.

### New Features

- Add pure `from_list`, `from_nested`, `to_list`, `to_nested`, `to_packed`, and `to_padded`
  APIs to `PackedTensor` and `PaddedTensor`. Preserve gradients, devices, dtypes, empty
  documents, and custom coordinates across layout conversions. Jagged/list exports
  contain values only; constructors generate sequential positions unless supplied.

## [5.0.0rc20]

### Backwards Incompatible Changes

- Replace prerelease `AllValidInput(x, positions)` with
  `PaddedInput(x, AllValid(), positions)`. The required `mask` field accepts a boolean tensor
  or an explicit static marker; `SequenceInput` again has only padded and packed variants.
  Consumers requiring tensor masks can call `materialize_padding_mask`.

### Improvements

- Add `AllValidCachedDecoderWrapper.empty_cache(dtype=...)`, deriving each self-cache's
  geometry/device from the actual layer rather than assuming matching cross-attention heads.
  Share allocation with the separate preallocated strategy.
- Consolidate dense mask dispatch and isolate opset-24 cache lowerings from decoder
  orchestration, preserving numerical behavior, packed projections and buffer ownership.

## [5.0.0rc19]

### Backwards Incompatible Changes

- Extend the closed `SequenceInput` union with `AllValidInput`. Custom exhaustive dispatchers
  must handle this record. Existing padded and packed call behavior is unchanged.

### New Features

- Add `AllValidInput` for global dense attention without padding masks or fully masked-row
  guards, preserving ordinary and packed projections.
- Add `AllValidCrossAttentionCacheBuilder` and `AllValidCachedDecoderWrapper` for explicit
  batch-one, single-token decoding with functional per-layer K/V caches at ONNX opsets 23/24.
- Add inference-only `PreallocatedCachedDecoderWrapper` with fixed-capacity, exclusively owned
  buffers and explicit valid length. Its opset-24 export uses `TensorScatter` and valid-length
  `Attention`; ORT CPU buffer reuse requires matching cache input/output bindings. Exported
  and compiled callers must check overflow before executing. Existing functional APIs remain
  unchanged. No target-device latency improvement is claimed.

## [5.0.0rc18]

### Improvements

- Share decoder normalization and residual equations between ordinary and cached execution
  while preserving public call signatures, checkpoint names, and cache tensor layouts.

### Bug Fixes

- Reject unsupported attention, decoder-stack, and decoder-layer subclasses in cache
  adapters instead of silently bypassing their custom forward behavior. Cached self-attention
  also requires the exact `NoAttnBias` implementation. Custom implementations remain supported
  by ordinary execution; use built-in classes for the existing cached adapters.
- Raise `ValueError` when a direct cached-layer call supplies only one of cross cache and
  context. Previously this silently skipped cross-attention. Supply both arguments or omit both.

## [5.0.0rc17]

### New Features

- Support packed self- and cross-attention in existing KV-cache wrappers and cached decoder
  ONNX export without changing wrapper calls, cache records, or cache tensor layouts.
- Allow `to_packed()` on existing cache executors. Converting a containing module preserves
  shared attention references between the original model and its registered cache wrappers;
  `to_unpacked()` restores the separate projection layout.

## [5.0.0rc16]

### Bug Fixes

- Fix dynamic GQA export on PyTorch 2.11 for ordinary and packed self-/cross-attention.
  Repeat KV heads in token-major layout to avoid symbolic reshape stride guards while
  preserving head order, projection weights, and checkpoint layouts.

### Developers

- Require ONNX opsets 20–25 execution parity for ordinary and packed MHA/GQA/MQA attention,
  packed SwiGLU/GEGLU/HardSwishGLU, and packed variable-width encoders. Cover static and
  dynamic inputs, including singleton attention queries and feed-forward token axes.
- Remove the expected-failure exemption for packed attention dynamic export.

## [5.0.0rc15]

### Improvements

- Complete the `import stackformers as sf` API with sequence conversion helpers,
  preset base classes, and cached decoder layer classes. Existing module imports remain valid.
- Use the `sf` namespace throughout the README examples and construct normalization through
  `sf.build_norm()` instead of the unavailable `RMSNorm` import.

## [5.0.0rc14]

### New Features

- Add recursive `to_packed(nn.Module)` and `to_unpacked(nn.Module)` helpers for supported
  attention and gated feed-forward layers. Replace registered children in place and return
  the root, preserving weights, training flags, and shared layer references.
- Synchronize built-in preset configs with converted checkpoint layouts without mutating
  caller-owned configs. Check incompatible trainability and cache wrappers before mutation.

## [5.0.0rc13]

### New Features

- Add `PackedGEGLU` and `PackedHardSwishGLU` with matching concrete configs, factory and
  preset selection, and JSON discriminators. Existing GEGLU and HardSwishGLU checkpoints
  load normally before `to_packed()`; `unpack()` restores the original layout.

## [5.0.0rc12]

### New Features

- Select packed projections directly with `PackedSelfAttentionConfig`,
  `PackedCrossAttentionConfig`, and `PackedSwiGLUConfig` through factories and presets.
  JSON discriminators reconstruct the matching layout before loading packed checkpoints.
- Keep legacy untagged attention configs loading as ordinary projections. Conversion and
  unpacking produce matching concrete config types; each constructor accepts its own config.

## [5.0.0rc11]

### New Features

- Add `to_packed()` to self-attention, cross-attention and SwiGLU for opt-in packed
  QKV, context KV, and gate/value projections. GQA/MQA retain explicit Q/KV widths.
- Preserve ordinary forward paths and checkpoint names. Load old checkpoints normally,
  then convert; `packed.unpack()` restores an independently owned ordinary module.
  Convert before creating an optimizer; optimizer state and parameter aliases are not migrated.

## [5.0.0rc10]

### Developers

- Expand normalization, attention, feed-forward, and residual branches into named intermediate
  values across transformer layers, decoders, cross-attenders, and cached decoder executors.
  Preserve operation order while making intermediate values easier to inspect when debugging.
- Record the preference for named transformation steps in repository guidance.

## [5.0.0rc9]

### New Features

- Add per-call `self_attn_mask` to encoders and decoders: select initialization defaults,
  global causal or bidirectional attention, or explicit boolean `(n, n)` visibility.
- Add boolean `(n, s)` `cross_attn_mask` to decoders and cross-attenders. Runtime masks
  preserve padding and packed document isolation; arbitrary masks use padded SDPA fallback.

### Developers

- Extend attention protocols and layer forward contracts with keyword-only visibility
  arguments. Custom layers must forward these keywords; custom attention implementations
  need to accept them when an override is requested. Existing built-in configs and checkpoints
  remain compatible. Cached generation retains its existing causal API.

## [5.0.0rc8]

### New Features

- Allow decoder context to be omitted or passed as `None`, skipping cross-attention and
  its normalization across all four layer topologies. Cached decoding accepts a `None`
  cross cache without requiring context projections. Existing configs and checkpoints
  remain compatible.

## [5.0.0rc7] — 2026-09-28

### Developers

- Tighten cached attention admission to the existing attention protocols and retain vendor
  callable parameter/return types during response validation. Give fake kernel requests an
  explicit TypedDict schema instead of broad `object` annotations.

## [5.0.0rc6] — 2026-09-26

### Backwards Incompatible Changes

#### Core Result values

Core outcomes now use `stackformers.result.Result[T, E]`, the union of generic NamedTuples
`Ok[T]` and `Err[E]`, instead of `returns.result.Result`. Consumers of core outcomes must
match `Ok(value=value)` / `Err(error=error)` and access the narrowed payload; `unwrap`,
`failure`, and `map` methods are no longer available. Public tensor/configuration returns,
validation exceptions, and backend fallback warnings remain compatible. Remove any reliance
on Stackformers installing `returns` as a transitive dependency.

### Developers

- Validate cached decoder attention admission before constructing executors, returning
  expected failures as data instead of raising and catching constructor exceptions.

## [5.0.0rc5] — 2026-09-26

### Developers

- Consolidate repository guidance in `AGENTS.md` and remove `CLAUDE.md`.
- Reduce the Justfile to eight recipes. Replace `fmt-check`, `lint-fix`, `test-only`, and
  `test-cov` with arguments to `fmt`, `lint`, and `test`; remove `fix` and `clean`.
  Keep `check` as the full quality gate and preserve argument boundaries when forwarding flags.

## [5.0.0rc4] — 2026-09-26

### Developers

- Require kernels injected into the experimental attention core to return
  `Result[Tensor, VarlenFallback]`. Normalize PyTorch responses and expected exceptions
  in the vendor adapter, preserving public tensor-or-None returns, warnings, and error causes.

## [5.0.0rc3] — 2026-09-26

### New Features

- Accept shared or per-layer `dim_heads`, `heads`, `causal`, `ff_mult`, `dropout`, and
  `norm_placement` in the variable-width encoder factory. Explicit `heads` allows independent
  model and attention widths; omitting it retains exact `d_model // dim_head` inference.

### Bug Fixes

- Allow model widths that are not divisible by the query-head count in self- and
  cross-attention configs. Internal query width remains `heads * dim_head`; grouped
  attention still requires `heads` divisible by `kv_heads`.

## [5.0.0rc1] — 2026-09-26

### Backwards Incompatible Changes

#### Immutable attention configuration

`SelfAttentionConfig` and `CrossAttentionConfig` previously allowed field assignment after
construction. They are now immutable, preventing a shared config from reinterpreting an
existing model's projections. Construct a new config and model for different architecture
settings instead of assigning config fields.

#### Matching cross-attention layouts

Cross-attention previously accepted mixed padded/packed layouts in its annotations and failed
during tensor reshaping. Its type contract now requires matching layouts, and mixed layouts
raise `ValueError` at runtime. Narrow both inputs together when calling through the `CrossAttn`
protocol, or convert them to the same layout before calling.

#### Empty reconstruction selections

Custom reconstruction heads must now return a differentiable zero loss for zero selected
tokens; earlier head contracts left empty-input behavior unspecified. Add an empty-input guard
that returns `prediction.sum()` to custom heads. Independent sampling is unchanged, so callers
must continue to support batches in which no tokens are selected.

### Bug Fixes

- Return finite zero losses from both built-in MLM heads when no tokens are selected.
- Exclude masked keys completely and return zero attention contributions and gradients when
  padding, windows, or additive bias exclude every key, including exported ONNX execution.
- Fix ONNX Runtime attention-mask shape errors for opsets 23–25 by explicitly expanding
  the query dimension, including dynamic batch and sequence lengths.

### Performance

- Avoid repadding input features on the packed self-attention path when using `NoAttnBias`.

### Developers

- Include the `py.typed` marker so type checkers recognize annotations in installed wheels.
- Use shared `returns` Result values for core layout, geometry, cache, and backend checks.
  Preserve public tensor/configuration returns, validation exceptions, and fallback warnings;
  retain original backend failure detail for callers that handle outcomes directly.
- Apply rustic-python's strict Pyrefly and Ruff profile to the library, tests, and examples;
  require Pyrefly 1.3.1 and Ruff 0.16.9 or newer and check Python 3.11 compatibility.
- Expose typed module-call signatures without replacing PyTorch's runtime hook dispatch,
  type the experimental attention-kernel boundary, and replace stale type suppressions.
- Require ONNX Runtime parity at opsets 23–25 instead of accepting opset-23 failures or
  excluding newer dynamo exports using PyTorch's legacy exporter limit.

## [4.7.0b6] — 2026-08-31

### Documentation

- Add runnable, CPU-friendly examples for equivalent padded and packed batches, causal language
  modeling, image patches with RoPE-2D, continuous point coordinates with RoPE-ND, and both
  focused and fully user-owned encoder subclassing.

## [4.7.0b5] — 2026-08-28

### Highlights

- Add an export-oriented decoder path that reuses cross-attention K/V projections and grows a
  self-attention K/V cache one token at a time, while leaving existing encoder, decoder, and
  attention APIs unchanged.

### New Features

- Add composition-only `CachedSelfAttentionWrapper`, `CachedCrossAttentionWrapper`,
  `DecoderCrossAttentionCacheBuilder`, and `CachedDecoderWrapper` APIs. The wrappers share the
  existing model's parameters and support every built-in positional encoding and decoder
  normalization topology.
- Define a C++/ONNX Runtime-friendly tensor boundary with required, non-optional cross and self
  caches, a required `step_i` tensor, dynamically shaped batch/source/history axes, and a returned
  self cache for the next decoder session run. Cached self-attention currently requires global
  causal attention with `NoAttnBias`.

### Documentation

- Add an encoder-decoder example that exports separate encoder, cross-cache builder, and cached
  one-token decoder ONNX graphs, then verifies their autoregressive outputs with ONNX Runtime.
- Document cache layouts, tensor names, ownership, lifecycle, dynamic axes, and the initial
  zero-length self-cache contract for C++ integration.

### Developers

- Add eager parity, gradient, export, ONNX Runtime, positional-encoding, and stable `4.6.0` public
  API regression coverage for the cached path.
- Standardize export-facing structured records on `NamedTuple` or `TypedDict` and enforce the
  repository's no-dataclass policy with Ruff.

## [4.7.0b4] — 2026-08-19

### Backwards Incompatible Changes

#### Variable-width encoder configuration

`VariableWidthTransformerEncoderConfig` again stores `layers: list[VariableWidthEncoderLayerConfig]`
instead of the `d_models`/`dim_heads` representation introduced in `4.7.0b3`. Each layer record
keeps its attention, feed-forward, norm, positional-encoding, and attention-bias choices explicit
and validates their dimensions together. Migrate direct `4.7.0b3` constructors to complete layer
records. The convenience config factory now requires explicit keyword arguments; replace
`variable_width_encoder_config(d_models, dim_heads)` with
`variable_width_encoder_config(d_models=d_models, dim_heads=dim_heads)`.

### New Features

- Export all concrete feed-forward configs and implementations, learned/ND positional encodings,
  attention-bias configs, `VariableWidthEncoderLayerConfig`, and `node_encoder_config` from the
  package root. Variable-width layers can select any public component config without subclassing.

### Developers

- Add static and dynamic PyTorch/ONNX export coverage with ONNX Runtime parity for every public
  feed-forward variant and the existing Transformer configuration paths.

## [4.7.0b3] — 2026-08-19

### Backwards Incompatible Changes

#### Variable-width encoder configuration

`VariableWidthTransformerEncoderConfig` now represents variable block geometry as parallel
`d_models` and `dim_heads` arrays, with `causal`, `ff_mult`, `dropout`, and `norm_placement` stored
once as shared settings. Earlier beta configs stored an array of
`VariableWidthEncoderLayerConfig` objects under `layers`; that class and its public export are
removed. Explicit constructors and serialized beta configs must migrate from values such as
`config.layers[index].attn.dim` to `config.d_models[index]`. The preset continues to construct
global attention with RoPE, RMSNorm, SwiGLU, and no attention bias. Callers of
`variable_width_encoder_config` are unchanged.

## [4.7.0b2] — 2026-08-19

### Added

- **`HardSwishGLU`** — a bias-free, parameter-matched gated feed-forward variant using
  `nn.Hardswish` instead of SwiGLU's `nn.SiLU`. Select it with
  `HardSwishGLUConfig(kind="hardswish_glu")`; serialized configurations preserve the distinction
  between the exact SwiGLU operation and its piecewise-linear HardSwish alternative.

### Compatibility

- Existing feed-forward classes, config discriminators, presets, and defaults are unchanged.
  `HardSwishGLU` is opt-in and uses the same input/output shape and hidden-width rule as SwiGLU.

## [4.7.0b1] — 2026-08-18

### Added

- **Variable-width Transformer encoder preset** through `VariableWidthTransformerEncoder` and
  `variable_width_encoder_config`. Callers provide one model width and head dimension per block;
  the preset derives head counts and inserts a bias-free learned projection only where adjacent
  model widths differ. Expanded layer configs retain explicit attention, feed-forward, norm,
  positional-encoding, and attention-bias collaborators and support JSON round trips.

### Compatibility

- Existing uniform-width encoder classes, configs, serialized payloads, checkpoints, and defaults
  are unchanged. Variable-width models use their own preset and state-dict structure.

## [4.6.0] — 2026-08-14

### Added

- **Configurable normalization placement** for encoder, decoder, and cross-attender presets through
  `NormPlacement = Literal["pre", "post", "sandwich", "reordered"]`. Each topology has a focused
  layer class while the existing `TransformerLayer`, `DecoderLayer`, and `CrossAttenderLayer`
  remain the pre-norm implementations. `"reordered"` implements the OLMo 2 residual layout
  (`x + norm(branch(x))`), while sandwich uses distinct norms before and after every residual
  branch—four per encoder/cross-attender layer and six per decoder layer.

### Compatibility

- **The default remains `"pre"`.** Omitting `norm_placement` preserves the previous operation
  order, exact outputs and gradients, positional `TransformerLayer` constructor, parameter names,
  and state-dict shapes across encoder, decoder, and cross-attender layers. Config payloads without
  the new field deserialize as pre-norm. The three legacy layer classes retain their original
  constructors and module attributes.
- Serialized preset-config `model_dump()` output now includes
  `"norm_placement": "pre"` unless callers request default-value exclusion. Sandwich is the only
  mode that adds parameters because its post-branch norms must be independent.

## [4.5.0] — 2026-08-14

### Added

- **`GELUFFN`** — a standard bias-free, two-projection Transformer feed-forward network using
  `nn.GELU(approximate="tanh")`. Select it with `GELUConfig(kind="gelu")`; its hidden width is
  `int(dim * mult)`, matching other non-gated FFNs.

## [4.4.0] — 2026-07-17

### Added

- **`CosineHead`** (`stackformers/mlm/head_cosine.py`) — a `ReconstructionHead` that scores
  a linear projection of the encoder's masked-position output against the target via
  `1 - cosine_similarity`, instead of `RegressionHead`'s MSE.

### Changed

- **`MLMWrapper`'s default `head` is now `CosineHead`, not `RegressionHead`.**
  `mlm_loss`'s target is `input.x`, and nothing constrains its scale: once the tokenizer
  trains purely under the main task (`mlm_loss` has zero gradient into it, per 4.3.1),
  its output distribution is free to drift arbitrarily over training. MSE is sensitive
  to that drift — matching magnitude is part of what it scores — while cosine
  similarity scores direction only, so it stays meaningful regardless of where the
  target's scale currently sits. `RegressionHead` is unaffected and still available;
  pass `MLMWrapper(..., head=RegressionHead(dim))` to keep the previous behaviour.

## [4.3.1] — 2026-07-17

### Fixed

- **`MLMWrapper`'s masked pass leaked gradient to whatever produced `input.x`, despite
  the target being detached.** `corrupted_x` was built from the live (undetached)
  `input.x` at unmasked positions; self-attention mixes those into the masked
  positions' predictions, so `mlm_loss` still reached back through every unmasked
  position — confirmed empirically at 432/512 nonzero gradient entries under a
  realistic 15% mask ratio. The existing test only covered 100% masking, which zeroes
  that path as a side effect of `torch.where`'s backward and never exercised the
  realistic partial-masking case.

  Fixed by detaching `input.x` once, up front
  (`input = input._replace(x=input.x.detach())`), so both `corrupted_x` and `target`
  are built from the same severed copy. `mlm_loss` now trains only `mask_token`,
  `encoder`, and `head` — never whatever produced `input.x` — regardless of mask
  ratio. Added a regression test at the realistic mask ratio
  (`test_wrapper_severs_gradient_to_upstream_input_under_partial_masking`) alongside
  the existing full-masking one.

## [4.3.0] — 2026-07-17

### Added

- **`MLMWrapper`** (`stackformers/mlm/`) — a masked-token-reconstruction auxiliary loss over any
  encoder satisfying `EncoderLike`, domain-agnostic about what a token represents. Takes the
  encoder at call time (`forward(input, encoder)`) rather than owning it, so nothing is
  registered as a submodule and `mlm_wrapper.parameters()` never includes the encoder's weights.
- `MLMWrapperConfig`, `MaskingStrategy`/`RandomMasking`, `ReconstructionHead`/`RegressionHead`,
  and `MLMOutput` (`out`, `mlm_loss`).

### Notes

- **`out` is always the encoder's clean, unmasked output; only `mlm_loss` ever reflects
  masking.** In training, `forward` runs the encoder twice — once clean (returned as `out`) and
  once on a separately-masked copy (used only to compute `mlm_loss`) — so the main pipeline sees
  byte-identical output whether or not this loss is being trained alongside it. In eval, only the
  clean pass runs and `mlm_loss` is a constant zero, gated on `self.training` the same way
  `nn.Dropout` and `nn.BatchNorm` already are — so callers can invoke it unconditionally in both
  modes with no `if training` branch of their own.

- **The reconstruction target is always `input.x.detach()`.** This severs the gradient path from
  the loss back to whatever produced `input.x`, removing the collapse shortcut a trainable
  tokenizer would otherwise have (drive every token toward one constant vector to make
  reconstruction trivial).

- **`RandomMasking` needs no packed-sequence boundary awareness** — each token's masking decision
  is independent of every other's, so document identity (`cu_seqlens`) never enters it. That only
  becomes necessary for a contiguous-span (blockwise) strategy, which could otherwise straddle
  two packed documents.

## [4.2.1] — 2026-07-14

### Removed

- **`RoPENDConfig.headroom`.** It was redundant with `r_max`: the ladder only ever depended on
  the product `headroom · r_max`, so the two knobs shared one degree of freedom, and anyone
  wanting more reach at the slow end could get it by raising `r_max` — the parameter that has a
  measurement procedure attached. It was also the last *tuned* number in a module whose premise
  is that the band range is measured, not tuned.

  Its default has a derivation, so it need not be a parameter at all. Attention sees *signed*
  offsets spanning `[−r_max, +r_max]`, a width of `2·r_max`; asking that the slowest band turn
  through at most half a circle across that width gives `ω_lo = π / (2·r_max)` directly. That is
  bit-identical to the old `headroom=4.0` default at every `r_max`, so callers on the default —
  which is to say every caller, since the field shipped in 4.2.0 — see no change in behaviour.

  Both ends of the ladder are now the same rule, `ω = π / scale`: a half turn over `r_min` at
  the fast end (Nyquist), and a half turn over `2·r_max` at the slow end (no wrap).

  Treated as a PATCH rather than a MAJOR bump because `headroom` existed for exactly one
  release, is not known to be set anywhere, and its removal cannot change the behaviour of a
  caller that did not set it. Note that pydantic's default `extra="ignore"` means a leftover
  `RoPENDConfig(headroom=...)` is *dropped silently* rather than raising — a caller who had set
  it to something other than 4.0 will now get different frequencies without being told.

### Fixed

- **`RoPENDConfig` now requires `dim_head >= 4 * coords`** (at least two bands per axis).
  `dim_head == 2 * coords` divides cleanly and passed validation, but leaves a one-band ladder
  with nowhere to descend: `torch.linspace(hi, lo, 1)` returns `[hi]`, so the lone band lands on
  the fast end, `r_max` is discarded entirely, and the encoding becomes periodic with period
  `2 · r_min` across the whole domain — offsets of `0`, `2·r_min`, `4·r_min` … all produce an
  identical attention logit. It failed silently; it is now rejected at construction.

## [4.2.0] — 2026-07-14

### Added

- **`RotaryEmbeddingND`** (`positional/rope_nd.py`) — rotary position encoding over `c` spatial
  dimensions, splitting `dim_head` into `c` per-axis blocks. `c=1` and `c=2` reduce to the
  existing 1-D and 2-D encodings; 3-D and beyond now work with the same class.
- `RoPENDConfig`, parameterised by **`r_min` / `r_max` instead of `base`**.

### Notes

- **`base` is wrong for continuous coordinates**, and `RoPENDConfig` therefore does not have
  it. RoPE's fastest band is pinned at `ω = 1` — a wavelength of exactly 2π *coordinate units* —
  whatever the base; `base` can only stretch the slow end. So the ladder lands correctly only
  when tokens happen to sit one unit apart. That is true of text and of a patch grid, and of
  nothing else: `base=10000` on a 14×14 patch grid leaves 14 of its 16 bands frozen, and
  coordinates normalised to `[0, 1]` leave every band longer than the whole domain.

  The ladder is built from the data instead — `ω_hi = π / r_min` (Nyquist on the finest
  separation the model must resolve) down to `ω_lo = 2π / (headroom · r_max)` (the longest
  wavelength spans the domain). It then depends only on the *dynamic range* `r_max / r_min`, so
  metres, pixels and millimetres give the identical encoding — the property `base` never had,
  and the one that makes the setting measurable from the data rather than tuned.

- `RoPE1DConfig` and `RoPE2DConfig` keep `base` and are unchanged. Use them for text and grids.

- **Centre your coordinates.** Not for invariance — RoPE is translation-invariant exactly, since
  the rotations cancel into `ω·(pᵢ − pⱼ)`. For float32: the angle is `ω·p`, and coordinates far
  from the origin push it into the hundreds of radians and spend the mantissa before the cosine
  is taken. A 1e5 offset costs three orders of magnitude of accuracy.

- **It encodes direction, not just distance**, so it is not rotation invariant — by design, as
  the relative offset is strictly more information than the distance. Where the global frame is
  arbitrary, train with rotation augmentation. Exact rotation invariance in the architecture
  costs either an O(n²) bias (`RelativeDistanceBias`, above) or a canonicalisation of the input
  frame, which is inherently discontinuous: a near-isotropic point set flips frames under a 1%
  perturbation, measured on 1–2% of samples.

## [4.1.0] — 2026-07-14

### Added

- **`RelativeDistanceBias`** (`attention/distance_bias.py`) — an additive attention bias read
  off the Euclidean distance between node positions: pairwise distance → Gaussian radial
  shells → a learned per-head profile. Only `‖pᵢ − pⱼ‖` enters the logit, so attention is
  invariant to any global translation *or rotation* of the node set. For 2-D/N-D node sets
  whose coordinate frame is arbitrary.
- `DistanceBiasConfig`, `NoAttnBiasConfig`, and the `AttnBiasConfig` discriminated union;
  `attention/factory.py` with `build_attn_bias`; a `node_encoder_config` preset pairing the
  bias with `NoPosEncoding`.

### Notes

- **A rotary encoding cannot express this.** RoPE rotates by `ω·p`, which is linear in position
  by construction — and that linearity is exactly what makes the query and key rotations cancel
  into a relative offset. Distance is not linear in position, so it can only enter as a bias.
  Concretely, RoPE-2D scores two neighbours *the same distance away* 2.7× differently depending
  on whether the offset is axis-aligned or diagonal, and rotating a node set by 30° moves its
  attention logits by 83%.
- **Opt-in, and it has a ceiling.** `NoAttnBias` remains the default and returns `None`, which
  keeps `varlen_attn` available, so the bias costs nothing when unused. When used it costs a
  great deal: a bias has no varlen slot, so it forces padded SDPA and an O(n²) tensor, and the
  `(b, n, s, num_rbf)` shell intermediate — retained for backward, and `num_rbf/h` times larger
  than the bias itself — dominates activation memory. Measured OOM past roughly 2 000 nodes on
  16 GiB with 4 layers. Where that does not fit, `RotaryEmbeddingND` plus rotation augmentation
  is the cheaper trade.

## [4.0.1] — 2026-07-14

### Fixed

- **Causal and windowed attention crashed on CUDA in half precision.** `window_mask` built its
  mask at `torch.float` while `padding_mask` used the query's dtype; adding them promoted the
  sum to float32, and CUDA's SDPA rejects a mask whose dtype differs from the query
  (`RuntimeError: invalid dtype for bias`). Every causal or sliding-window call in
  `float16`/`bfloat16` was affected — that is, the configuration a model actually trains in.
  `window_mask` now takes an explicit `dtype` and `padded_sdpa` passes `q.dtype`.

  It went unnoticed because CPU's SDPA math backend tolerates the mismatch, and the suite had
  only ever run on CPU — half precision exists solely in the CUDA half of the device matrix.
  Running the untouched tree on a GPU fails 30 tests that pass locally.

## [4.0.0] — 2026-07-14

### Removed

- **Breaking: the 2-D vision modules.** The `spatial` package (`WindowAttention2D`,
  `SpatialReductionAttention`, `ConvKVReduction`/`NoKVReduction`, `PatchMerging`,
  `SpatialInput`, `SpatialTransformerLayer`) and the `PyramidVisionBackbone` preset with
  `pyramid_vision_config` are gone. The library returns to sequence models only.
- `RotaryEmbedding2D` and `RoPE2DConfig` are **kept** — they are independent of `spatial` and
  encode any two-coordinate position (grid row/col, or point x/y).

### Notes

- A coordinate-frame bug in `ConvKVReduction` (pooled keys were positioned in the reduced
  grid's index space while queries used full-grid coordinates, so a relative encoding saw an
  offset that grew with absolute position) was found but not fixed, as the module is removed
  here. Anyone reviving this code from history must fix it first: pooled tokens belong at their
  block centre, `i·r + (r − 1)/2`, in the original grid's frame.

## [3.9.2] — 2026-07-14

### Fixed

- **`RotaryEmbedding2D` was not computing a rotation.** The frequency vector was laid out as
  `[row | row | col | col]`, but `_rotate_half` pairs channel `i` with channel `i + dh/2`, so a
  row angle was paired against a column angle. The resulting 2×2 map had
  `det = cos((row − col) · ωᵢ)` and singular values `√(1 ± |sin D|)` — a squeeze, not a rotation.
  It was therefore non-orthogonal, annihilated high-frequency channels wherever the determinant
  reached zero, and produced attention scores that leaked absolute position instead of depending
  only on relative offset. Frequencies are now built as `[row | col | row | col]`.
- `RotaryEmbedding2D` now casts positions and `inv_freq` to float32 for the outer product,
  matching `RotaryEmbedding1D`. A `.half()`-ed module previously lost position precision.

### Changed

- **Numerics of `RotaryEmbedding2D` change.** Any checkpoint trained against the previous
  encoding is tuned to the broken position code and requires retraining or finetuning.

### Added

- Math tests for `RotaryEmbedding2D` on a genuine row-major grid: a definition-first reference
  oracle, orthogonality (norms and inner products), relative-offset invariance, per-axis
  sensitivity, distinct-offset separation, and packed/padded agreement. The previous test used a
  `row == col` position grid — the main diagonal, the one locus where the row and column angles
  coincide and the broken layout is indistinguishable from a correct one.

## [3.9.1] — 2026-06-30

### Fixed

- Make the experimental `varlen_attn` import and call robust across PyTorch versions.

## [3.9.0] — 2026-06-17

### Added

- 2-D grid attention (`spatial`) and the pyramid vision backbone preset.

## [3.8.2] — 2026-05-29

### Fixed

- Force absolute positions to float32 in `sequence`.

## [3.8.1] — 2026-05-29

### Fixed

- Keep batch size as a `SymInt` in the packed attention fallback, preserving `torch.export`
  compatibility.

## [3.8.0] — 2026-05-27

### Fixed

- Replace `.tolist()` loops in `sequence` and `ops` with tensor operations, making them
  `torch.export`-compatible.

### Added

- PyPI publish metadata in `pyproject.toml`.

## [3.7.0] — 2026-05-21

### Changed

- Introduce abstract generic base classes for all presets.

## [3.6.0] — 2026-05-21

### Added

- `AttnBias` protocol and the `NoAttnBias` null object on `SelfAttention`.

## [3.5.2] — 2026-05-21

### Fixed

- Warn and fall back to SDPA when `varlen_attn` raises.

## [3.5.1] — 2026-05-18

### Changed

- Move attention dropout to the output projection.

## [3.5.0] — 2026-05-18

### Added

- Packed→padded SDPA fallback; extract `ops.py`.

## [3.4.2] — 2026-05-18

### Added

- `padded_to_packed` and `packed_to_padded` helpers.

## [3.4.1] — 2026-05-18

### Removed

- Packed-attention CPU fallback; warn on dropout instead.

## [3.4.0] — 2026-05-17

### Added

- ReLU² feed-forward network.

## [3.3.0] — 2026-05-17

### Added

- QK-norm in attention; all config fields documented.

## [3.2.0] — 2026-05-17

### Changed

- Eliminate layout-specific duplicates in positional encoding implementations.

## [3.1.0] — 2026-05-17

### Changed

- Replace `forward()` on positional encodings with `forward_padded` / `forward_packed`, so
  callers pick the path for the layout they already know.

## [3.0.1] — 2026-05-17

### Fixed

- Use the GELU tanh approximation in GEGLU.

## [3.0.0] — 2026-05-16

### Changed

- **Breaking:** remove the kernel abstraction; padded and packed dispatch are unified.

## [2.0.2] — 2026-05-16

### Removed

- The unused local-attention package.

## [2.0.1] — 2026-05-16

### Changed

- Store feed-forward activations as `nn.Module` attributes.

## [2.0.0] — 2026-05-16

### Removed

- **Breaking:** the `attn_bias` / ALiBi system.

## [1.1.0] — 2026-05-16

### Added

- `LearnedPosEncoding` with absolute position embeddings.

## [1.0.1] — 2026-05-16

### Added

- `LayerNorm` wrapper.

## [1.0.0] — 2026-05-16

### Added

- GEGLU feed-forward variant.

### Changed

- **Breaking:** feed-forward config becomes a discriminated union.

## [0.5.0] — 2026-05-16

### Added

- Unfold mode for the windowed SDPA kernel.

## [0.4.0] — 2026-05-15

### Added

- `RotaryEmbedding2D` and the packed cross-attender.

## [0.3.0] — 2026-05-14

### Changed

- Establish the semantic versioning convention.

## [0.2.0] — 2026-05-13

### Changed

- Remove the `v1` namespace; add the `presets` package.

## [0.1.0] — 2026-05-13

### Added

- Initial library scaffold.
