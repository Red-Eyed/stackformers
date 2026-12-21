# attention

Multi-head self-attention and cross-attention.

## Design

**Explicit dense validity.** `PaddedTensor(x, AllValid(), abs_positions)` asserts that every
position is valid without allocating a mask tensor. The mask field is required; a tensor
retains generic padded semantics. Ordinary and packed projection modules
reuse their existing math with mask-free SDPA. Only global attention without learned bias
or pair masks is admitted for the marker; use a tensor mask for those restrictions and fully
excluded rows.
Full-prefix self-attention retains configured causal visibility. Single-token cached
attention appends the current key before attending and uses `is_causal=False`, so every
past/current key remains visible. The generic padded path and its empty-row guards are
unchanged. Adding another dense validity contract belongs in the shared `padded_sdpa`
dispatcher, rather than another implementation of projection, QK normalization or RoPE.

**Two explicit all-valid cache strategies.** `AllValidCachedDecoderWrapper` returns separate
growing K/V tensors per layer; `empty_cache(dtype=...)` allocates using each self-attention
module's actual geometry/device. Both strategies reuse that allocation helper. `PreallocatedCachedDecoderWrapper` uses exclusively owned
fixed-capacity buffers and requires ONNX opset 24 for its `TensorScatter`/valid-length
`Attention` export. Both reuse existing decoder residual equations and positioned projection
helpers; both accept ordinary and packed weights. Opset-24 update/attention lowerings and their
eager equivalents live in `onnx_backend.py`, separate from decoder orchestration. The original padded functional API remains
available. See [the inference contract](../../docs/inference.md) for ownership, overflow,
buffer sharing, and export requirements before selecting the mutable strategy.

**Two configs, two modules.** `SelfAttentionConfig` and `CrossAttentionConfig` are separate types because their parameter sets differ: self-attention has `causal` and `window_size`; cross-attention has neither.

**Defaults vs per-call visibility.** `SelfAttentionConfig.causal` and `window_size` set
initialization defaults. `self_attn_mask="default"` preserves both; `"causal"` selects global
causal attention and `"bidirectional"` selects global bidirectional attention. A boolean
`(n, n)` tensor supplies the full visibility pattern instead. All explicit choices replace
configured causal/window restrictions without mutating config or parameters. Additive learned
attention biases still apply. The backend remains a runtime layout decision: padded inputs
use SDPA and packed inputs try varlen attention.

**Mask ownership.** `masking.py` owns the public mask types, validation, and mode resolution;
layers, stacks, and presets only forward the keyword arguments. `SelfAttention` accepts
`self_attn_mask`; `CrossAttention` accepts an optional boolean `cross_attn_mask` of shape
`(n, s)`. True means allowed. Pair masks are shared across batch entries and heads, must be
on the input device, and combine with key validity. Fully excluded attention rows return
zero. Padding and document isolation cannot be overridden. With packed inputs, `n` and `s`
are the query/context `max_seqlen` values and masks apply independently in local document
coordinates. Arbitrary pair masks deliberately bypass varlen and use padded SDPA; symbolic
causal/bidirectional choices retain the varlen route. This keeps common training modes from
allocating a dense pair mask on the packed fast path.

**Kernel ops in `ops.py`.** All low-level attention math lives in `attention/ops.py`: mask builders, `padded_sdpa`, the packed↔padded scatter/gather helpers, and `packed_attn_or_fallback`. The modules stay thin dispatchers.

**Experimental kernel behind one interface function.** `torch.nn.attention.varlen` is an experimental API — the symbol is absent in some torch builds and its signature is not stable. Everything that touches it lives in `varlen_backend.py` behind a single function, `try_varlen_attn(...) -> Tensor | None`: the guarded import, the eligibility/bias checks, and the call itself. The rest of the package depends only on that function and never on the volatile import path, so an absent or renamed symbol degrades to the fallback instead of breaking the whole package at import time.

**Packed attention with automatic fallback.** `PackedTensor` normally routes to `varlen_attn`, which requires CUDA and `float16`/`bfloat16`. `packed_attn_or_fallback` calls `try_varlen_attn`; a `None` result means take the padded path — scatter q/k/v to padded layout, run `F.scaled_dot_product_attention`, and gather the result back to packed (same weights, same output shape `(nt, h, d)`). The fallback runs **silently** for the expected CPU/float32/`torch.export` route, and **with a `UserWarning` explaining why** when the kernel was eligible but unusable: it failed to import, an attention bias is present (no bias slot), or the call raised a runtime/signature error (unsupported GPU or a changed experimental API). Dropout works on the fallback path; it is silently skipped only when `varlen_attn` is used (which does not accept a dropout argument).

**`torch.export` and `torch.compile` compatibility.** All scatter/gather helpers in `ops.py` (`_cu_to_indices`, `_packed_heads_to_padded`, `_padded_heads_to_packed`) are fully export-compatible. The key design constraint is that per-document length iteration must never use Python-side loops over data-dependent values (i.e., no `.tolist()` followed by a list comprehension). Instead, `_cu_to_indices` uses `torch.repeat_interleave` to produce `batch_idx` and derives `pos_idx` via the identity `arange(nt) - cu[batch_idx]`. This keeps the computation graph purely symbolic even when `nt` (total tokens) is a data-dependent unbacked symbol.

**GQA / MQA.** Set `kv_heads < heads` in either config. Key and value heads are repeated via
`einops.repeat` before the dot-product. For padded inputs, repeat in token-major layout before
returning to head-major attention layout. This keeps symbolic sequence strides out of the
head-flattening reshape and allows dynamic export on PyTorch 2.11, including singleton inputs.
Ordinary and packed projections use the same helper in `ops.py` for this layout rule.
Mandatory ONNX Runtime tests cover
opsets 20–25 with static and dynamic padded inputs for MHA, GQA, and MQA.

**Exportable decoder K/V caches.** `CachedCrossAttentionWrapper` composes an existing cross-attention
module and projects one fixed padded context at the configured `kv_heads` width.
`CachedSelfAttentionWrapper` composes an existing self-attention module, consumes one target token and a
required cache tensor whose sequence length equals `step_i`, then returns a cache extended by one
position. `DecoderCrossAttentionCacheBuilder` stacks every decoder layer into one dense
`(layers, 2, batch, kv_heads, source, dim_head)` tensor and retains the shared context mask;
`CachedDecoderWrapper` uses the same normalization/residual equations as ordinary decoding.
The wrappers position
K before storage and Q on each step through the existing joint positional API. Ordinary attention,
decoder, preset, and positional classes contain no cache-specific methods.
The wrappers accept a closed union of ordinary and packed attention classes. Exhaustive projection
dispatch reuses separate Q/K/V matrices or a single packed QKV/KV matrix without copying weights.
Cache records, head widths, and wrapper calls are independent of projection layout. Cached
self-attention still requires global causal attention, `NoAttnBias`, and one token per call.
Add a supported projection variant to the union, admission checks, and projection dispatch together;
keep the shared normalization, positioning, and cache update equation outside that dispatch.
Admission requires exact built-in attention classes and the exact `NoAttnBias` implementation;
subclasses may override the equation and are rejected rather than silently bypassed. The decoder
adapter likewise requires the built-in stack and layer topologies. A new cached implementation
must have explicit admission, projection/topology handling, and independent parity/export tests.
Public cached-layer calls retain their separate cache/context arguments, but a half-present pair
raises `ValueError` before attention runs. Internally, `NoContext | WithContext[...]` represents
absence or a complete cache/mask pair, so the shared equations cannot silently skip invalid state.

**Geometry a rotary encoding cannot carry.** `RelativeDistanceBias` adds a learned function of the Euclidean distance between node positions to the logits, making attention invariant to any global translation or rotation of the input. It lives here rather than in `positional/` because it *cannot* live there: RoPE rotates by `ω·p`, which is linear in position by construction — and that linearity is exactly what makes the query and key rotations cancel into a relative offset. Distance is not linear in position, so no rotary encoding, axial or otherwise, can express it; a bias is the only route. Pair it with `NoPosEncoding` — a rotary encoding alongside it would reintroduce the preferred frame it exists to remove. Use it when node coordinates have no meaningful axes; when up and right *do* mean something, RoPE-2D keeps direction and stays varlen-compatible.

**The bias costs the varlen path, by construction.** `varlen_attn` has no bias slot, so any non-`None` `AttnBias` forces the padded SDPA path and materialises a `(b, h, n, s)` tensor. The `(b, n, s, num_rbf)` shell intermediate is retained for backward and is `num_rbf/h` times larger still — it, not the bias, dominates activation memory. `NoAttnBias` returns `None` precisely so the common case keeps the kernel. `TransformerEncoder` shares one bias *module* across layers, but each layer still *calls* it, so the tensor is recomputed and retained per layer; at large node counts the levers are a smaller `num_rbf`, checkpointing the bias, or hoisting the call out of the layer loop.

**Why not `flex_attention`.** It fuses the bias into the kernel and would make it O(n) instead of O(n²) — attempted, and parked on the `flex-attention` branch. It needs `dim_head >= 16`; its `score_mod` must lower as a *pointwise* subgraph, which forbids both a `vector_norm` over coordinates and a sum over shells; a captured tensor requiring grad may be indexed exactly once, which forbids unrolling that sum instead; called eagerly it is unfused and catastrophic (measured 64 s/step at n=2048, OOM at n=4096, against ~40 ms for SDPA), so it is viable only inside `torch.compile`; and under `torch.compile` with *dynamic* shapes it bails back to SDPA anyway. With node counts that vary per batch, the fused kernel would rarely be the one that runs.

## Packed projection experiments

Ordinary attention keeps its original forward path and checkpoint names. Call
`attention.to_packed()` to create an independent `PackedSelfAttention` or
`PackedCrossAttention`. These optional modules combine Q/K/V or context K/V with
`nn.Linear` and explicit splits; GQA/MQA retain unequal query and KV widths.
They support both padded and packed sequence inputs. No new protocol or base class is required.

```python
attention.load_state_dict(old_checkpoint)
packed = attention.to_packed()
output = packed(sequence)
ordinary = packed.unpack()
ordinary_checkpoint = ordinary.state_dict()
```

Convert after loading ordinary weights and before creating an optimizer. Conversion owns
new parameters, preserves dtype/device, frozen parameters and training modes, and leaves
the source untouched. Packing requires all projections in a group to share `requires_grad`.
Optimizer state, existing gradients, hooks and parameter aliases are not migrated.
`unpack()` restores ordinary checkpoint names; packed checkpoints load into their matching
packed class. Use `PackedSelfAttentionConfig` or `PackedCrossAttentionConfig` to construct
packed projections directly through `build_self_attn` or `build_cross_attn`. Each constructor
accepts its own concrete config; only factory inputs use the discriminated variant union.
The `kind` field survives JSON serialization so presets reconstruct the checkpoint layout.
Legacy attention JSON without `kind` selects ordinary attention. Conversion also changes the
module's config to the destination variant. Both layouts work with the existing cache wrappers.
Recursive conversion can visit an already-wrapped attention module. Convert the complete registered
tree when the model and multiple cache executors share attention children; external references are
not rewritten. Packed self-attention projects QKV once per token; packed cross-attention projects KV
once when building the context cache and reuses it on subsequent calls.

Keep another experimental projection layout in its own module, with explicit conversion
and parity tests against ordinary attention. Measure complete blocks before selecting a
layout: fewer projections do not guarantee faster FP32 or integer inference. Quantization
and workload-dependent precision selection belong in deployment tooling.

## Extending

To add a new attention variant, create a new `nn.Module` that satisfies the `SelfAttn` or
`CrossAttn` protocol, including its keyword-only visibility argument. For config-based construction,
add a discriminated config variant and a matching factory arm. Default calls preserve legacy
attention collaborator calls; using an override requires the collaborator to implement the
updated protocol.

To add a new attention bias, write an `nn.Module` satisfying `AttnBias` (take `PaddedTensor`, return a broadcastable `(b, h, n, s)` tensor or `None`), give it a config with a `kind` discriminator, join it to the `AttnBiasConfig` union, and add one `match` arm to `build_attn_bias`.

Packed execution takes `PackedTensor` directly, including at the varlen/fallback boundary;
callers do not construct a second metadata record. Legacy `PackedSequence` arguments remain
accepted by the low-level helpers. Cached cross-attention accepts `PaddedTensor` directly
as context validity as well as the deprecated `PaddedSequence` record. Cache builder outputs
retain mask-only metadata for compatibility with existing exported cache structures.

## Optional dimension rounding

Every variant accepts `alignment: AlignmentConfig | None`, imported from
`stackformers`. The default `None` preserves existing widths and warnings. For example:

```python
from stackformers import AlignmentConfig

rounding = AlignmentConfig(multiple_of=64, rounding_mode="ceil")
```

Pass `alignment=rounding` to the config to round `dim_head`.
`"floor"` rounds down; `"ceil"` rounds up and is the default. Exact multiples stay unchanged;
a result of zero is rejected during config validation. The external model width stays unchanged.
This selects actual parameter shapes rather than padding tensors, so enabling it can change
parameter counts and checkpoint compatibility. Positional encodings must use the effective
attention head width. Rounding does not guarantee faster execution; alignment warnings still
apply if the effective width is not a multiple of 64. New variants should reuse the shared
config behavior so factories and modules consume the same effective width.


## Profile-driven backend selection (experimental)

The standalone `examples/benchmark_packed_backends.py` compares direct native varlen
and compiled FlexAttention on identical equal-head packed self-attention workloads.
Supply realistic length distributions and the intended hardware and dtype. The example
checks forward (and optional backward) agreement before collecting warmed timings,
separately reports first-call metadata and block-mask preparation, and emits a
machine-readable exact workload key and median latency in microseconds.

Example: `uv run python -m examples.benchmark_packed_backends --lengths 32 80 128 --repeat 32 --heads 4 --dim-head 64 --training`.

`select_measured_backend` is a pure preliminary selection policy: it only prefers Flex
when both backends have comparable measurements for the exact workload, with ties,
missing evidence, or changed workloads selecting varlen. No unmeasured cutoff is
hardcoded. Stock packed attention retains existing dispatch while profiles are gathered.
This first benchmark covers pure document isolation and optional causal visibility;
arbitrary pair masks, GQA, cross-attention, CUDA graphs, mask amortization, backend
verification via profiling and total-model speedup remain future validation work.

Reference: [PyTorch DevLog, December 17, 2026](https://docs.pytorch.org/devlogs/distributed/2026-12-17-cuda-graphable-ragged-attention-and-causal-numerics/).
