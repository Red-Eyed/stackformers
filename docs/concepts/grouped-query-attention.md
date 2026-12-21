# MHA, GQA, and MQA

Multi-head attention (MHA) gives each query head its own K/V head. Grouped-query
attention (GQA) gives several queries a shared K/V head. Multi-query attention
(MQA) shares just one K/V head across the query heads.

<script setup lang="ts">
import GroupedHeads from './components/GroupedHeads.vue'
</script>

<GroupedHeads />

Keep eight queries and switch K/V heads from eight to two and then one to see
MHA, GQA, and MQA on the same query axis.

Eight query heads and two K/V heads create two groups of four. The K/V projection
and an unexpanded cache hold one quarter as many heads as MHA at the same head
width. Backend execution may expand K/V during attention, so this ratio alone
does not predict memory use or runtime.

```python
import torch
import stackformers as sf

config = sf.SelfAttentionConfig(dim=512, heads=8, kv_heads=2, dim_head=64)
attention = sf.SelfAttention(config, sf.NoPosEncoding())
batch = sf.PaddedTensor.from_list([torch.randn(3, 512)])

assert attention(batch).shape == (1, 3, 512)
assert config.effective_kv_heads == 2
```

`kv_heads` must divide `heads`. Leave it unset for MHA and set it to 1 for MQA.
The PR that proposes native packed GQA is tracked separately in
[#2](https://github.com/Red-Eyed/stackformers/pull/2).

## Report model and cache geometry

Keep query heads and head width fixed to isolate changes in K/V grouping. Report
K/V projection parameter count, stored cache bytes, and any head expansion performed
by the selected kernel. These measure different costs. Compare task metrics over
matched runs if training separate models. [Attention kernel tests](../../tests/attention/test_kernels.py)
