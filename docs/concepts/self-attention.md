# Self-attention

Each token produces a query, key, and value. One query scores every visible key
in its sequence using a scaled dot product. Softmax turns those scores into
weights, and their weighted sum of values becomes that query's output.
An output projection combines the heads back into model width.

<script setup lang="ts">
import AttentionWeights from './components/AttentionWeights.vue'
</script>

<AttentionWeights kind="self" />

This is one query from a three-token sequence with scalar values 2, 4, and 8.
Raise the score for C. More weight goes to its value, so the result moves toward 8.
The controls are the scaled logits after the query-key dot product.

```python
import torch
import stackformers as sf

attention = sf.SelfAttention(
    sf.SelfAttentionConfig(dim=64, heads=1, dim_head=64),
    sf.NoPosEncoding(),
)
batch = sf.PaddedTensor.from_list([torch.randn(3, 64)])
assert attention(batch).shape == (1, 3, 64)
```

Padded inputs have features `(b, n, d)` and packed inputs have `(nt, d)`.
The attention module returns features on the same sequence axis.
[Visibility](./attention-masks.md), [position](./positional-encoding.md), and
[K/V sharing](./grouped-query-attention.md) affect different steps of this operation.

## Ablation controls

Keep sample boundaries and attention visibility fixed when testing a different
position rule or Q/K normalization. Record the dtype, number of heads, and width
per head. If the change affects dispatch, verify padded or packed numerical parity
before attributing a runtime difference to the operator.
[Self-attention tests](../../tests/attention/test_self_attn.py)
