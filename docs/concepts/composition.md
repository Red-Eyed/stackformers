# Model composition

A Stackformers layer combines attention, a feed-forward block, normalization,
and residual additions. Attention is the step that mixes positions. The
feed-forward block transforms each token independently. The sequence layout and
coordinates travel with the features through the stack.

<script setup lang="ts">
import FlowDiagram from './components/FlowDiagram.vue'
</script>

<FlowDiagram label="Pre-norm encoder layer" :steps="[
  'Input token features', 'Normalize → self-attention', 'Add the input residual',
  'Normalize → feed-forward', 'Add the new residual'
]" />

An encoder uses self-attention over its input. A decoder uses causal target
self-attention and can read a separate context through [cross-attention](./cross-attention.md).
A cross-attender stack takes independent query and context sequences. Presets
build these collaborators from typed config values. For direct wiring, use the
builders and layer classes in the [API guide](../api-guide.md#custom-wiring).

```python
import torch
import stackformers as sf

config = sf.plain_encoder_config(dim=64, heads=1, num_layers=2, ff_mult=3.0)
model = sf.TransformerEncoder(config).eval()
batch = sf.PaddedTensor.from_list([torch.randn(3, 64), torch.randn(2, 64)])

with torch.no_grad():
    output = model(batch)
    packed_output = model(batch.to_packed())

assert output.shape == (2, 3, 64)
assert packed_output.shape == (5, 64)
```

Width-changing presets place a projection between layers. The external input and
output contracts come from the selected preset. See [variable-width encoders](../api-guide.md#zero-boilerplate).

## Ablation controls

Compare stacks with the same number of layers, external width, attention visibility,
and input representation when changing one collaborator. Save both resolved configs.
For a width-changing preset, also report the per-layer widths and projection
dimensions. A state dict stores weights, and the config or reconstruction code
specifies how to assemble the stack. [Encoder tests](../../tests/test_encoder.py) ·
[Variable-width preset tests](../../tests/presets/test_variable_width_encoder.py)
