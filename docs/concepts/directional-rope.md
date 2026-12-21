# Directional RoPE

::: info Stackformers 5.2.0
Select learnable Compass frequencies inside `RoPENDConfig`. [PR #3](https://github.com/Red-Eyed/stackformers/pull/3)
:::

Axial RoPE uses phase vectors aligned with coordinate axes. A directional
variant can also project an offset onto diagonal directions before computing
the phase. At offset `(1, 1)` the 45-degree unit direction sees a displacement
of `√2`, while the X axis sees 1.

<script setup lang="ts">
import PositionField from './components/PositionField.vue'
</script>

<PositionField comparison="directional" />

The plots use a common frequency and four direction vectors. Select the
origin to see both relative kernels return 1. This is an illustration of
direction assignment and independent coordinate scales.

```python
import math

dx, dy, frequency = 1.0, 1.0, 1.0
angle = math.pi / 4
phase = frequency * (dx * math.cos(angle) + dy * math.sin(angle))
print(math.cos(phase))
```

## Use Compass frequencies

Compass learns a radius and an angle for each rotary pair in each head and mixes
the frequencies with a unitary DFT. Supply two coordinates in a shared physical
frame. Both axes need the same bounds, and the query and key head counts must
match `CompassFrequencies.heads`. [Compass-RoPE paper](https://proceedings.mlr.press/v306/min26f.html)

```python
import torch
import stackformers as sf

positions = [torch.tensor([[0.0, 0.0], [1.0, 1.0]])]
batch = sf.PaddedTensor.from_list([torch.randn(2, 128)], abs_positions=positions)
rotary = sf.build_pos_encoding(
    sf.RoPENDConfig(
        dim_head=64,
        coords=2,
        r_min=1.0,
        r_max=16.0,
        frequencies=sf.CompassFrequencies(heads=2),
    )
)
attention = sf.SelfAttention(sf.SelfAttentionConfig(dim=128, heads=2), rotary)
assert attention(batch).shape == (1, 2, 128)
```

To train independent frequencies across layers, build a separate encoding for each
layer. [Phase and DFT derivation](../../stackformers/positional/README.md#equations-and-verification) ·
[Numerical reference tests](../../tests/positional/test_compass_rope.py)

## Ablation controls

Hold the head width, positions, coordinate scales, and frequency range fixed
when comparing directional and axial variants. If the hypothesis concerns a
geometric invariance, evaluate paired transformed inputs and report the output
error or downstream metric. The field illustrates a single-frequency response.
