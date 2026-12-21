# KV caching

During generation, a new target token needs to read K and V for all prior valid
tokens and itself. A cache stores those projected values by layer. On step 2
with zero-based indexing, the query attends over slots 0, 1, and 2 after the
write at slot 2.

<script setup lang="ts">
import CacheDemo from './components/CacheDemo.vue'
</script>

<CacheDemo />

Decode twice, then switch between fixed capacity and growing. Both views have
two valid slots. Fixed capacity reserves the remaining three.

A growing cache returns an extended valid buffer each step. A fixed-capacity
cache reuses its buffers and tracks a separate valid length. The diagram shows
one layer. The fixed shape is `(1, kv_heads, capacity, dim_head)` per K or V tensor.
For decoder cross-attention, fixed source K and V can be built once and
reused while the target grows.

```python
import torch
import stackformers as sf

config = sf.plain_decoder_config(dim=64, heads=1, num_layers=1, ff_mult=3.0)
decoder = sf.TransformerDecoder(config).eval()
decode = sf.PreallocatedCachedDecoderWrapper(decoder).eval()
cache = decode.allocate_cache(5, dtype=torch.float32)
token = sf.PaddedTensor(torch.randn(1, 1, 64), sf.AllValid(), torch.zeros(1, 1, 1))

result = decode(token, None, cache)
assert result.self_cache.valid_length.item() == 1
```

The fixed wrapper requires exclusive buffer ownership and batch size one. Carry
the returned length forward and verify capacity before appending in a captured
runtime. The [inference contract](../inference.md#fixed-capacity-strategy-at-opset-24)
covers all-valid markers, buffer aliasing, and ONNX behavior.

## Verify incremental decoding

Use one set of decoder weights and compare every step's output against an eager
full-prefix call. Test the empty cache, subsequent appends, and a capacity
boundary. Separate cache creation and prefill from decode timing, and report
allocated versus valid slots. [Growing-cache tests](../../tests/test_decoder_cache.py) ·
[Fixed-capacity tests](../../tests/test_preallocated_decoder.py)
