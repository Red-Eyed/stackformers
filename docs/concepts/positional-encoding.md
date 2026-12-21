# Positional encodings

Learned position embeddings use a table with a fixed extent. Rotary position
embedding (RoPE) rotates pairs of query and key channels by a coordinate-dependent
angle. A relative displacement changes the angle between them and can change their
dot product. `NoPosEncoding` passes the pair through unchanged.

<script setup lang="ts">
import PositionField from './components/PositionField.vue'
</script>

<PositionField />

The grid shows an axial toy kernel with equal reference vectors and one
frequency. At zero displacement its score is 1. Increasing the X scale
stretches the pattern horizontally. Model scores also depend on learned query
and key vectors and the frequencies of their channels.

| Variant | Example coordinates |
| --- | --- |
| 1D RoPE | Token positions in a sequence, with optional YaRN frequency scaling |
| 2D RoPE | Image rows and columns |
| ND RoPE | Continuous point coordinates, such as 3D positions |
| Learned | Discrete positions indexing a learned embedding table |

```python
import torch
import stackformers as sf

positions = [torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]])]
batch = sf.PaddedTensor.from_list([torch.randn(3, 64)], abs_positions=positions)
rotary = sf.RoPE2DConfig(dim_head=64, r_min=1.0, r_max=2.0).build()
attention = sf.SelfAttention(sf.SelfAttentionConfig(dim=64, heads=1), rotary)
assert attention(batch).shape == (1, 3, 64)
```

See the [continuous-coordinate example](https://github.com/Red-Eyed/stackformers/blob/main/examples/point_cloud_encoder.py)
for supplied 3D positions. The [directional comparison](./directional-rope.md) covers a research proposal.

## Define the geometry you expect

Specify coordinate units, scaling, and axis order. For a translation test, keep the
input features fixed and shift query and key coordinates together. If your pipeline
centers coordinates first, report that step so it can be evaluated independently
of the positional operator. [Rotary position tests](../../tests/positional/test_rope.py) ·
[ND coordinate tests](../../tests/positional/test_rope_nd.py)
