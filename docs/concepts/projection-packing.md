# Projection packing

A self-attention block can store separate Q, K, and V weight matrices or stack
them into one weight matrix. With eight query heads, two K/V heads, and a head
width of 64, the packed projection has `512 + 128 + 128 = 768` output channels.
The split restores each original width.

<script setup lang="ts">
import FlowDiagram from './components/FlowDiagram.vue'
</script>

<FlowDiagram label="Separate projections" :steps="['One input', 'Three projections', 'Q 512 · K 128 · V 128']" />
<FlowDiagram label="Packed projections" :steps="['One input', 'One 768-channel projection', 'Split into 512 · 128 · 128']" />

Cross-attention can pack K and V because both read the same context. A gated
feed-forward layer can pack its independent gate and value projections.
Projection packing also works with padded token batches. [Sequence packing](./sequence-packing.md)
controls token storage independently.

```python
import torch
import stackformers as sf

config = sf.SelfAttentionConfig(dim=64, heads=1, dim_head=64)
ordinary = sf.SelfAttention(config, sf.NoPosEncoding()).eval()
packed = ordinary.to_packed()
batch = sf.PaddedTensor.from_list([torch.randn(3, 64)])

with torch.no_grad():
    torch.testing.assert_close(ordinary(batch), packed(batch))
```

Load weights in the layout that the checkpoint uses. Convert before creating an
optimizer. [Projection conversion](../api-guide.md#convert-projection-layouts) covers model-wide
conversion and the saved configuration.

## Compare projection layouts

Change projection layout with the same parameter values, token layout, and
evaluation mode. Compare output and gradient tolerances separately, then measure
the resulting operators. Check the checkpoint round trip in the format you intend
to load. [Self-attention parity and gradients](../../tests/attention/test_packed_self_attn.py) ·
[Model conversion tests](../../tests/test_packing.py)
