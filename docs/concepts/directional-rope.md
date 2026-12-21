# Directional RoPE

::: info Research preview
[PR #3](https://github.com/Red-Eyed/stackformers/pull/3) proposes directional frequency vectors.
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

## Ablation controls

Hold the head width, positions, coordinate scales, and frequency range fixed
when comparing directional and axial variants. If the hypothesis concerns a
geometric invariance, evaluate paired transformed inputs and report the output
error or downstream metric. The field illustrates a single-frequency response.
[Proposal and reference baselines](https://github.com/Red-Eyed/stackformers/pull/3)
