# Explicit token validity

A padded record carries a validity contract as well as values and positions.
Two sequences of length three can use either an all-true boolean mask or
`AllValid()`. A sequence with a missing token needs a tensor mask to mark that slot.

<script setup lang="ts">
import FlowDiagram from './components/FlowDiagram.vue'
</script>

<FlowDiagram label="Explicit all-valid batch" :steps="[
  'A A A · B B B', 'AllValid() marker', 'Global attention can skip padding-mask construction'
]" />

<FlowDiagram label="Batch with padding" :steps="[
  'A A A · B B pad', 'Valid keys [T, T, T] and [T, T, F]',
  'Attention excludes the last key in B'
]" />

`AllValid()` is a promise from the caller. An all-true tensor still uses the
tensor-mask contract. Use a tensor validity mask for a pair mask, a sliding
window, or additive distance bias. Call `materialize_padding_mask` when another
consumer needs a concrete `(b, n)` boolean tensor.

```python
import torch
import stackformers as sf

x = torch.randn(2, 3, 64)
positions = torch.arange(3, dtype=torch.float32).reshape(1, 3, 1).expand(2, -1, -1)
batch = sf.PaddedTensor(x, sf.AllValid(), positions)
mask = sf.materialize_padding_mask(batch)
assert mask.shape == (2, 3) and bool(mask.all())
```

[Inference](../inference.md#explicit-validity) describes cache adapters that
require the marker.

## Compare validity contracts

Use a fully valid batch and global, bias-free attention when comparing
`AllValid()` to an explicit all-true mask. Keep positions and weights identical.
With ragged inputs the tensor mask defines the reference result. Check whether
the workload pays for mask materialization or conversion before measuring latency.
[Validity and mask admission tests](../../tests/attention/test_all_valid.py)
