# Attention across depth

::: info Research preview
[PR #7](https://github.com/Red-Eyed/stackformers/pull/7) proposes full attention residuals for encoders.
:::

Ordinary residual blocks add a branch result to the current stream. A depth
readout can learn to weight the original input and previous branch results.
Here each candidate is a single scalar at the same token position. With equal
logits the output is the mean of −1, 0.5, and 2, or 0.5.

<script setup lang="ts">
import DepthReadout from './components/DepthReadout.vue'
</script>

<DepthReadout />

The weights sum to one across candidates from different depths. Token-axis
attention and across-depth readout answer different questions about which
information each token should use.

```python
import torch

values = torch.tensor([-1.0, 0.5, 2.0])
weights = torch.zeros_like(values).softmax(dim=0)
torch.testing.assert_close(weights @ values, torch.tensor(0.5))
```

## Ablation controls

Use a residual-addition baseline and report which intermediate branches enter
the depth readout. Match layer depth and width for the model comparison and
account for any extra projections and retained activations. Evaluate activation
memory with the actual sequence lengths and depths of interest.
[Depth readout proposal](https://github.com/Red-Eyed/stackformers/pull/7)
