# Attention backend selection

Packed layout says how tokens and boundaries arrive at an attention call.
The backend decides how to compute attention on those inputs. On supported
CUDA devices with eligible settings, the packed call tries the PyTorch
variable-length kernel. CPU is a simple example of an input using the fallback.

<script setup lang="ts">
import FlowDiagram from './components/FlowDiagram.vue'
</script>

<FlowDiagram label="Eligible variable-length path" :steps="[
  'Packed Q/K/V', 'Pass tokens and boundaries to varlen', 'Packed output'
]" />

<FlowDiagram label="Packed compatibility path" :steps="[
  'Packed Q/K/V', 'Scatter to padded rows', 'Run masked SDPA', 'Gather packed output'
]" />

A three-token and one-token pair yields four packed outputs on either path.
Fallback may allocate padded intermediates. A layout diagram counts tokens or
score positions, while performance depends on the device, dtype, lengths, and kernel.

```python
import torch
import stackformers as sf

config = sf.plain_encoder_config(dim=64, heads=1, num_layers=1, ff_mult=3.0)
model = sf.TransformerEncoder(config)
cpu_batch = sf.PackedTensor.from_list([torch.randn(3, 64), torch.randn(1, 64)])
assert model(cpu_batch).shape == (4, 64)
```

Explicit pair masks and additive distance bias use the padded fallback.
See [Compatibility and evidence](../compatibility.md#backend-selection) for the
conditions tested in this repository. [PR #6](https://github.com/Red-Eyed/stackformers/pull/6)
tracks backend policy and benchmark work.

## Measure the path that actually ran

Use the same batch, visibility, and weights for numerical checks. Use evaluation
mode to remove dropout from a backend comparison. When timing, record the
profiled kernel and note where conversion happens. Compare end-to-end latency
as well as the kernel when scattering or gathering contributes to workload cost.
[Attention kernel tests](../../tests/attention/test_kernels.py) ·
[Measurement protocol](../research.md#measure-execution)
