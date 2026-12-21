# Attention masks and windows

Visibility answers which query-key pairs participate in softmax. For four
tokens, global bidirectional attention allows 16 pairs and global causal
attention allows 10. Padding can rule out keys in either mode.

<script setup lang="ts">
import AttentionMask from './components/AttentionMask.vue'
</script>

<AttentionMask />

Select causal visibility to reveal the lower triangle. A local window keeps only
nearby columns. This visualization exposes radius directly. In the padded
implementation, a configured causal `window_size` limits how far back a query
can read, and a noncausal width uses `window_size // 2` on either side.

```python
import torch
import stackformers as sf

attention = sf.SelfAttention(
    sf.SelfAttentionConfig(dim=64, heads=1, dim_head=64, window_size=2),
    sf.NoPosEncoding(),
)
batch = sf.PaddedTensor.from_list([torch.randn(4, 64)])
causal = attention(batch, self_attn_mask="causal")
custom = torch.eye(4, dtype=torch.bool)
diagonal_only = attention(batch, self_attn_mask=custom)
assert diagonal_only.shape == causal.shape == (1, 4, 64)
```

`"default"` preserves the configured causal/window settings. The symbolic modes
`"causal"` and `"bidirectional"` select global visibility, and a boolean tensor
sets the complete local pair pattern. True means allowed. Padding and packed
sample boundaries still apply. Fully excluded rows produce zero attention output.
Use tensor validity for custom masks or local windows. See
[Explicit validity](../inference.md#explicit-validity).

## Compare visibility independently of dispatch

A native symbolic causal mode and an explicit boolean triangle express the same
visible pairs on a fully valid sequence. They can dispatch differently on packed
inputs. Compare their outputs before comparing latency, and report the backend for
each run. For a locality ablation, record the exact causal or bidirectional
window convention. [Mask resolution tests](../../tests/attention/test_masking.py) ·
[Kernel window tests](../../tests/attention/test_kernels.py)
