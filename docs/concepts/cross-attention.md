# Cross-attention

Cross-attention projects Q from one sequence and K/V from another. With two
target queries and three source tokens, each head computes a `2 × 3` score matrix
and returns two output vectors. Source length changes the number of keys each
query can read. Output length follows the queries.

<script setup lang="ts">
import AttentionWeights from './components/AttentionWeights.vue'
</script>

<AttentionWeights kind="cross" />

The controls show the first target query reading three source values.
A second query can assign different weights to those same source values.

```python
import torch
import stackformers as sf

attention = sf.CrossAttention(
    sf.CrossAttentionConfig(dim=64, heads=1, dim_head=64),
    sf.NoPosEncoding(),
)
queries = sf.PaddedTensor.from_list([torch.randn(2, 64)])
context = sf.PaddedTensor.from_list([torch.randn(3, 64)])
allowed = torch.tensor([[True, True, False], [False, True, True]])

assert attention(queries, context, cross_attn_mask=allowed).shape == (1, 2, 64)
```

Both inputs must use the same layout. Packed inputs pair samples by their sample
indices, even when query and source lengths differ. An explicit boolean
`cross_attn_mask` has shape `(n, s)` and combines with context validity.
[Cached cross-attention](./kv-cache.md) can project an unchanged encoder context once.

## Control the source and target axes

Report query lengths and context lengths separately. Cross-attention uses a
rectangular score matrix per head, so two workloads with the same number of
query tokens can have different context costs. Keep the context features and
validity fixed when measuring changes to query grouping or source projection packing.
[Cross-attention tests](../../tests/attention/test_cross_attn.py) ·
[Packed projection parity](../../tests/attention/test_packed_cross_attn.py)
