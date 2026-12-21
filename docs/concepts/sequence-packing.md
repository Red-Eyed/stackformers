# Padded and packed sequences

Take three sequences of lengths 3, 1, and 2 with feature width `d`. A padded batch
uses shape `(3, 3, d)` and a validity mask. A packed batch has shape `(6, d)`.
Its boundaries `[0, 3, 4, 6]` make the second sequence the slice `x[3:4]`.

<script setup lang="ts">
import PackingDemo from './components/PackingDemo.vue'
</script>

<PackingDemo />

Increase B to three tokens. The second boundary moves right, and the start of C
moves with it. Making all lengths equal removes padding from this example.
The pair counts illustrate shape arithmetic and depend on the chosen visibility.

```python
import torch
import stackformers as sf

rows = [torch.randn(n, 4) for n in (3, 1, 2)]
padded = sf.PaddedTensor.from_list(rows)
packed = padded.to_packed()

assert padded.x.shape == (3, 3, 4)
assert packed.x.shape == (6, 4)
assert packed.cu_seqlens.tolist() == [0, 3, 4, 6]
assert torch.equal(packed.to_padded().x, padded.x)
```

Packing gathers valid values and their supplied absolute positions. The packed
representation stores `max_seqlen` alongside the boundaries, and
`to_padded()` can reconstruct a right-padded batch of the logical sequences.
For nested tensors, `AllValid()`, and conversion constraints, see
[Tensor batches and conversions](../api-guide.md#tensor-batches-and-conversions).

## Layout parity

Start with one model in evaluation mode. Compare the packed output to the padded
output gathered with `materialize_padding_mask`, using the same coordinates and
sample order. This validates valid-token parity for the tested dtype and backend.
Time the gather or scatter separately if your input pipeline pays that cost.
[Runnable parity example](../../examples/padded_and_packed.py) ·
[Sequence and gradient tests](../../tests/test_sequence.py)
