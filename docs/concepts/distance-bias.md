# Relative distance bias

A displacement records direction and length. Euclidean distance keeps only
length. Rotating a key from `(2, 0)` to `(0, 2)` around the query changes the
displacement while preserving distance 2.

<script setup lang="ts">
import DistanceDemo from './components/DistanceDemo.vue'
</script>

<DistanceDemo />

`RelativeDistanceBias` evaluates learned radial-basis features of pairwise
distance and adds a per-head bias to the attention logits. The bias has shape
`(b, h, n, s)`. The plot shows the distance input to those features. The learned
bias values depend on the model. Pairing with `NoPosEncoding` preserves the
distance-only positional signal.

```python
import torch
import stackformers as sf

positions = [torch.tensor([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])]
batch = sf.PaddedTensor.from_list([torch.randn(3, 64)], abs_positions=positions)
bias = sf.RelativeDistanceBias(sf.DistanceBiasConfig(heads=1, r_max=4.0))
assert bias(batch).shape == (1, 1, 3, 3)
```

Choose the radial range using distances in the data. The current variable-length
backend has no slot for additive bias, so packed attention uses the
[compatibility path](./attention-backends.md) when a distance bias is present.

## Isolate the geometric signal

Keep node features, head geometry, and attention masks fixed when testing a
rigid coordinate transform. Use `NoPosEncoding` to isolate the distance signal.
Profile additive-bias execution separately because bias materialization can change
the backend. [Distance bias tests](../../tests/attention/test_distance_bias.py)
