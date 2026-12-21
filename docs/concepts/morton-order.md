# Morton order and contiguous windows

::: info Spatial release candidate
This page uses the [6.0.0rc11 spatial API](https://github.com/Red-Eyed/stackformers/blob/1f3c4565207cdaecbd1ffc0318dec08bc64b307c/stackformers/encoder2d/README.md).
:::

In a `4 × 4` row-major grid, the upper-left `2 × 2` window occupies flat offsets
0, 1, 4, and 5. In a Morton-ordered grid it occupies 0, 1, 2, and 3. The logical
cells stay in the same place, while their positions in the flat buffer change.

<script setup lang="ts">
import MortonOrder from './components/MortonOrder.vue'
</script>

<MortonOrder />

`Encoder2d` can derive a generalized order for compatible nested rectangular
windows, including certain single-query pooling schedules. It prepares the grid
once and supplies different window boundaries over contiguous features as
layers change window size. Incompatible schedules prepare windows locally.

```python
import torch
from torch import nn
import stackformers as sf

model = sf.Encoder2d(
    [
        sf.WindowSelfAttention2d(64, window_size=(2, 2), num_heads=1),
        sf.WindowSelfAttention2d(64, window_size=(4, 4), num_heads=1),
    ],
    final_norm=nn.Identity(),
)
batch = sf.PackedTensor2d.from_list([torch.randn(4, 4, 64)])
assert model(batch).to_list()[0].shape == (4, 4, 64)
```

This example draws the square special case. Rectangular schedules generalize the
tile order. [The spatial encoder guide](https://github.com/Red-Eyed/stackformers/blob/1f3c4565207cdaecbd1ffc0318dec08bc64b307c/stackformers/encoder2d/README.md)
documents schedule constraints and pooling behavior.

## Verify before measuring

Use the same window schedule, parameters, and source grids for local window
preparation and the shared layout. Compare outputs in logical grid order. Time
layout preparation and the full encoder path separately, and record the schedules
that actually use the shared order.
[Morton order tests](https://github.com/Red-Eyed/stackformers/blob/1f3c4565207cdaecbd1ffc0318dec08bc64b307c/tests/encoder2d/test_morton.py)
