# Spatial cross-attention pooling

::: info Spatial release candidate
This page uses the [6.0.0rc11 spatial API](https://github.com/Red-Eyed/stackformers/blob/1f3c4565207cdaecbd1ffc0318dec08bc64b307c/stackformers/attention2d/README.md).
:::

Give each source window a small grid of learned queries. A `3 × 5` input with
`2 × 3` windows has four aligned windows. With one query per window, the result
has shape `2 × 2`. With two query columns per window it has shape `2 × 4`.

<script setup lang="ts">
import SpatialWindows from './components/SpatialWindows.vue'
</script>

<SpatialWindows kind="pooling" />

Increase the query columns to two. The output gains two columns while the
number and size of source windows stay fixed.

Every query attends across its full source window. The default placement policy
uses region centroids to give those queries coordinates. Regions affect the
coordinates, while the entire window supplies keys and values.

```python
import torch
import stackformers as sf

grid = sf.PackedTensor2d.from_list([torch.randn(3, 5, 64)])
pool = sf.CrossAttnPooling2d(64, window_size=(2, 3), output_window_size=(1, 2))
assert pool(grid).to_list()[0].shape == (2, 4, 64)
```

The output extent is `ceil(H / wh) × oh` by `ceil(W / ww) × ow`.
Place this resolution-changing transform between residual blocks so both
branches of each residual addition have the same logical grid.

## Ablation controls

Record both source and query window shapes and the query coordinate policy.
For a comparison against another pooling operator, match the output extent and
model width and report what each output token can read. Measure the resulting
downstream resolution and compute budget.
[Pooling tests](https://github.com/Red-Eyed/stackformers/blob/1f3c4565207cdaecbd1ffc0318dec08bc64b307c/tests/attention2d/test_cross_attn_pooling.py) ·
[Spatial export tests](https://github.com/Red-Eyed/stackformers/blob/1f3c4565207cdaecbd1ffc0318dec08bc64b307c/tests/attention2d/test_export.py)
