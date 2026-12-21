# Attention output gates

::: info Research preview
[PR #5](https://github.com/Red-Eyed/stackformers/pull/5) proposes gated attention.
:::

An output gate multiplies the attention result by an input-dependent factor.
The visualization follows one scalar entry through a sigmoid gate. At logit
zero, a value of 8 becomes 4. Positive logits pass more of the original value.

<script setup lang="ts">
import OutputModulation from './components/OutputModulation.vue'
</script>

<OutputModulation kind="gate" />

The gate acts on attended values. The [zero-value sink](./attention-sinks.md)
instead changes how much softmax mass is assigned to real keys.

```python
import torch

value, logit = torch.tensor(8.0), torch.tensor(0.0)
torch.testing.assert_close(value * logit.sigmoid(), torch.tensor(4.0))
```
