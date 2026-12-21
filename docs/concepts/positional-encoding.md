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
| ND RoPE | Continuous point coordinates, including 2D Compass frequencies and 3D axial positions |
| Learned | Discrete positions indexing a learned embedding table |

```python
import torch
import stackformers as sf

positions = [torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]])]
batch = sf.PaddedTensor.from_list([torch.randn(3, 64)], abs_positions=positions)
rotary = sf.build_pos_encoding(sf.RoPE2DConfig(dim_head=64))
attention = sf.SelfAttention(sf.SelfAttentionConfig(dim=64, heads=1), rotary)
assert attention(batch).shape == (1, 3, 64)
```

For `RoPENDConfig`, scalar `r_min` and `r_max` apply to every coordinate axis.
Use tuples with exactly `coords` entries to calibrate axial frequencies per axis
in `abs_positions` order. [Continuous-coordinate example](../../examples/point_cloud_encoder.py) ·
[Configure Compass frequencies](./directional-rope.md#use-compass-frequencies)

## Define the geometry you expect

Specify coordinate units, scaling, and axis order. For a translation test, keep the
input features fixed and shift query and key coordinates together. If your pipeline
centers coordinates first, report that step so it can be evaluated independently
of the positional operator. [Rotary position tests](../../tests/positional/test_rope.py) ·
[ND coordinate tests](../../tests/positional/test_rope_nd.py)
