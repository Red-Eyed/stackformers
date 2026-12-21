# Normalization placement

Let `x` be a residual stream, `F` the attention or feed-forward branch, and
`N` a norm. In pre-norm, the norm sees `x` before the branch. In post-norm,
the norm sees the sum of the branch result and `x`.

<script setup lang="ts">
import FlowDiagram from './components/FlowDiagram.vue'
</script>

<FlowDiagram label="Pre-norm" :steps="['Normalize x', 'Run F', 'Add the original x']" />
<FlowDiagram label="Post-norm" :steps="['Run F on x', 'Add the original x', 'Normalize the sum']" />
<FlowDiagram label="Sandwich norm" :steps="['Normalize x', 'Run F', 'Normalize the branch result', 'Add the original x']" />
<FlowDiagram label="Reordered norm" :steps="['Run F on x', 'Normalize the branch result', 'Add the original x']" />

The arrows trace one branch. An encoder repeats the selected placement for its
self-attention and feed-forward branches. Shape stays the same while the
normalization input changes.

```python
import torch
import stackformers as sf

config = sf.plain_encoder_config(
    dim=64, heads=1, num_layers=1, norm_placement="sandwich", ff_mult=3.0
)
model = sf.TransformerEncoder(config)
batch = sf.PaddedTensor.from_list([torch.randn(3, 64)])
assert model(batch).shape == (1, 3, 64)
```

The [API guide](../api-guide.md#explicit-config) shows which configuration values
select each topology and how to serialize them.

## Ablation controls

Keep the normalization kind, attention, feed-forward operator, and final norm
policy explicit. Report affine parameter counts because sandwich placement adds
normalization sites. A shape or equation check establishes topology. Training
runs on matched budgets are needed to compare optimization behavior.
[Layer topology tests](../../tests/test_layers.py)
