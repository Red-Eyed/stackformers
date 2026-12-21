# Zero-value attention sinks

::: info Research preview
[PR #4](https://github.com/Red-Eyed/stackformers/pull/4) proposes learnable sinks.
:::

A zero-value sink adds a softmax destination with a learned logit and value
zero. It can absorb probability mass from real keys. If its logit equals the
log-sum-exp of the real-key logits, real keys keep exactly half the probability
mass, and the same weighted average of their values is scaled by 0.5.

<script setup lang="ts">
import OutputModulation from './components/OutputModulation.vue'
</script>

<OutputModulation kind="sink" />

The operation rescales real-token contributions within a query/head row. Their
relative weights stay in the same proportions. The attention output shape stays
the same.

```python
import torch

logits = torch.tensor([1.0, 2.0, 3.0])
sink = torch.logsumexp(logits, dim=0)
weights = torch.cat((logits, sink[None])).softmax(dim=0)
torch.testing.assert_close(weights[:-1].sum(), torch.tensor(0.5))
```

## Verify the sink in isolation

Use identical Q/K/V and the same visibility to compare a sink formulation against
an explicit reference with a zero-value destination. Track the mass assigned to
real keys and the magnitude of the attended output. Report where the sink logit
is learned and whether it varies by head.
[Proposal and SDPA reference](https://github.com/Red-Eyed/stackformers/pull/4)
