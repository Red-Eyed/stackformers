# LayerNorm and RMSNorm

LayerNorm centers each token vector and scales it by its standard deviation.
RMSNorm scales by root mean square. Add the same offset to every channel of
`[-2, -1, 1, 2]`. Centering cancels that offset, so LayerNorm's result holds
steady. RMSNorm sees the changed magnitudes.

<script setup lang="ts">
import NormalizationDemo from './components/NormalizationDemo.vue'
</script>

<NormalizationDemo />

Both operations reduce over the last axis. A batch of shape `(b, n, d)` returns
the same shape. Learned weights apply after the normalization calculation.
The example fixes those weights at one and the LayerNorm bias at zero.

```python
import torch
import stackformers as sf

x = torch.tensor([-2.0, -1.0, 1.0, 2.0])
layer = sf.build_norm(sf.LayerNormConfig(dim=4))
rms = sf.build_norm(sf.RMSNormConfig(dim=4))
torch.testing.assert_close(layer(x), layer(x + 2))
assert not torch.allclose(rms(x), rms(x + 2))
```

[Normalization placement](./norm-placement.md) controls where the norm sits
within a block. Attention Q/K normalization is another use of RMSNorm: it
acts on head channels before the dot product.

## Ablation controls

Keep placement and affine initialization fixed when testing the normalization
equation. The default epsilons are `1e-5` for LayerNorm and `1e-6` for RMSNorm.
Set and report the same epsilon when you want to control that difference.
[Normalization tests](../../tests/test_norm.py)
