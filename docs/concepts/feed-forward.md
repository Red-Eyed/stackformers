# Feed-forward blocks

A feed-forward block expands one token's feature vector to a hidden width,
transforms it, and projects it back to width `d`. Every token uses the same
weights. With `d = 64` and `mult = 3`, a GELU block has 192 hidden channels and a
gated block has 128 before any configured alignment.

<script setup lang="ts">
import ActivationDemo from './components/ActivationDemo.vue'
import FlowDiagram from './components/FlowDiagram.vue'
</script>

<ActivationDemo kind="ffn" />

<FlowDiagram label="Gated block" :steps="[
  'Project the same input twice', 'Apply the gate activation', 'Multiply gate and value channel by channel',
  'Project back to model width'
]" />

| Variant | Hidden transformation |
| --- | --- |
| SwiGLU | SiLU(gate) × value |
| GEGLU | GELU(gate) × value |
| HardSwishGLU | HardSwish(gate) × value |
| GELU | GELU of one projection |
| ReLU squared | Square of the positive part of one projection |

```python
import torch
import stackformers as sf

block = sf.build_ff(sf.SwiGLUConfig(dim=64, mult=3.0))
tokens = torch.randn(2, 3, 64)
assert block(tokens).shape == tokens.shape
```

Gated variants can [pack their input projections](./projection-packing.md).
`AlignmentConfig` can round internal width independently of the external shape.

## Ablation controls

Report the actual hidden width, parameter count, and forward/backward runtime for
each variant. Hold the external width and the rest of the residual block fixed.
Gated and ungated variants can match parameter count with different widths.
[Matched-parameter example](../research.md#design-an-operator-ablation) ·
[Feed-forward factory tests](../../tests/feedforward/test_factory.py)
