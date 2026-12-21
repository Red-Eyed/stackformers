# Spatial window attention

::: info Spatial release candidate
This page uses the [6.0.0rc11 spatial API](https://github.com/Red-Eyed/stackformers/blob/1f3c4565207cdaecbd1ffc0318dec08bc64b307c/stackformers/attention2d/README.md).
:::

A `3 × 5` grid with `2 × 3` windows aligns to `4 × 6` and makes four
six-slot windows. Every query reads keys within its window. Synthetic alignment
slots carry zero-valued features and positions and participate in boundary attention.

<script setup lang="ts">
import SpatialWindows from './components/SpatialWindows.vue'
</script>

<SpatialWindows kind="windows" />

The layout adapter exposes the windows as independent 1D packed sequences.
After attention, the output maps back to its original grid. A compatible shared
layout can expose windows through new boundaries over the same features.

```python
import torch
import stackformers as sf

grid = sf.PackedTensor2d.from_list([torch.randn(3, 5, 64)])
attention = sf.WindowSelfAttention2d(64, window_size=(2, 3), num_heads=1)
assert attention(grid).to_list()[0].shape == (3, 5, 64)
```

Logical rows and columns determine membership. The default coordinate policy
passes absolute positions to RoPE. A window-normalized policy instead centers
and rescales coordinates in each window. It still uses the same windows.

## Report the boundary conditions

Include at least one sample with a nondivisible extent. Record the input and aligned
shapes, window shape, and coordinate policy. Test numerical agreement in grid order
when comparing two storage layouts for the same window pattern.
[Window layout tests](https://github.com/Red-Eyed/stackformers/blob/1f3c4565207cdaecbd1ffc0318dec08bc64b307c/tests/attention2d/test_windows.py) ·
[Spatial attention tests](https://github.com/Red-Eyed/stackformers/blob/1f3c4565207cdaecbd1ffc0318dec08bc64b307c/tests/attention2d/test_self_attn.py)
