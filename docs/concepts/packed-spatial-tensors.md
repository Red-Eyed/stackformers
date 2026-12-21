# Packed 2D tensors

::: info Spatial release candidate
This page uses the spatial API on the [6.0.0rc11 branch](https://github.com/Red-Eyed/stackformers/blob/1f3c4565207cdaecbd1ffc0318dec08bc64b307c/pyproject.toml).
:::

Pack a `2 × 3` grid and a `1 × 2` grid. The result contains eight token
vectors, sample boundaries `[0, 6, 8]`, and grid extents `[(2, 3), (1, 2)]`.
The feature buffer has shape `(8, d)`, while the topology records how to interpret it.

<script setup lang="ts">
import FlowDiagram from './components/FlowDiagram.vue'
</script>

<FlowDiagram label="Packing and restoring rectangles" :steps="[
  '2 × 3 grid + 1 × 2 grid', 'Flatten each grid in row-major order',
  'Concatenate six A tokens then two B tokens', 'Restore grids using extents and offsets'
]" />

Logical grid indices determine neighborhood membership. Absolute positions travel
with the values and can be nonuniform. Changing positions alone does not change
which window owns a logical row and column.

```python
import torch
import stackformers as sf

batch = sf.PackedTensor2d.from_list([torch.randn(2, 3, 64), torch.randn(1, 2, 64)])
assert batch.x.shape == (8, 64)
assert batch.cu_seqlens.tolist() == [0, 6, 8]
assert [grid.shape[:2] for grid in batch.to_list()] == [(2, 3), (1, 2)]
```

Use `to_list()` to recover rectangles or `to_padded()` for a raw dense tensor.
[Window attention](./spatial-window-attention.md) prepares the layout for attention.

## Compare layouts at fixed topology

Compare a restored grid against the original logical row and column order.
Keep feature values and absolute positions paired even when they are stored in
a different order. Report per-sample extents when measuring the cost of converting
to a dense output. [Spatial sequence tests](https://github.com/Red-Eyed/stackformers/blob/1f3c4565207cdaecbd1ffc0318dec08bc64b307c/tests/attention2d/test_sequence.py)
