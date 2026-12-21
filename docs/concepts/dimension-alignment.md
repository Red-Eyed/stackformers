# Dimension alignment

Alignment rounds an internal parameter dimension to a multiple chosen for a
particular model. For input width 96 and FFN multiplier 2, a SwiGLU block
starts with `int(96 × 2 × 2/3) = 128` hidden channels. A target multiple of
64 keeps that width unchanged. If the block starts at 160 channels instead,
the same alignment rounds down to 128 or up to 192.

<script setup lang="ts">
import FlowDiagram from './components/FlowDiagram.vue'
</script>

<FlowDiagram label="Round up to a multiple of 64" :steps="[
  'Input width 96', 'SwiGLU calculates 160 hidden channels',
  'Construct parameters with 192 hidden channels', 'Output width 96'
]" />

The chosen size changes actual parameter shapes and checkpoint compatibility.
The output feature width stays at 96 in this example. Whether an aligned
dimension runs faster depends on the target backend and workload.

```python
import stackformers as sf

config = sf.SwiGLUConfig(
    dim=96,
    mult=2.5,
    alignment=sf.AlignmentConfig(multiple_of=64, rounding_mode="ceil"),
)
assert config.inner_dim == 192
```

The same config can round attention's head width. Leave alignment unset to use
the width selected by the ordinary config rules.

## Report the effective dimensions

Record the effective `inner_dim` or `dim_head` and count parameters from the
constructed modules. A timing change can reflect both hardware alignment and
different tensor sizes. Treat alignment as a model-size change in an ablation
whenever the effective dimension changes. [Dimension rounding tests](../../tests/test_alignment.py)
