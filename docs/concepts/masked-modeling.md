# Masked modeling

Mask token B in a sequence A–B–C. The clean encoder pass still sees A–B–C.
The reconstruction pass sees A–MASK–C and uses the original B as its target.
Padding does not become a target.

<script setup lang="ts">
import MaskedTokens from './components/MaskedTokens.vue'
</script>

<MaskedTokens />

`MLMWrapper` adds this second pass during training. The default
`RandomMasking` samples token positions independently. The reconstruction head
scores the selected vectors, whose shape is `(m, d)`. `CosineHead` is the
default, and `RegressionHead` uses squared error. The auxiliary pass detaches
upstream input features while training the encoder, head, and learned mask token.

```python
import torch
import stackformers as sf

config = sf.plain_encoder_config(dim=64, heads=1, num_layers=1, ff_mult=3.0)
encoder = sf.TransformerEncoder(config)
wrapper = sf.MLMWrapper(sf.MLMWrapperConfig(dim=64, mask_ratio=0.5))
batch = sf.PaddedTensor.from_list([torch.randn(5, 64)])
result = wrapper(batch, encoder)

assert result.out.shape == (1, 5, 64)
assert result.mlm_loss.ndim == 0
```

During evaluation, the wrapper returns the clean pass and a zero auxiliary loss.
If the wrapper and encoder are separate modules, put both in the intended mode.

## Ablation controls

When comparing reconstruction heads, hold the mask realization, target vectors,
and auxiliary loss weight fixed. Report the distribution of selected tokens and
the extra encoder pass when comparing training budgets. Include batches in which
the mask selects no tokens. [Wrapper tests](../../tests/mlm/test_wrapper.py) ·
[Empty-selection tests](../../tests/mlm/test_empty_selection.py)
