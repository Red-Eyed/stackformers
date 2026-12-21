# Dynamic tanh and Derf

::: info Research preview
[PR #1](https://github.com/Red-Eyed/stackformers/pull/1) proposes these operators.
:::

Dynamic tanh (DyT) and Derf apply a nonlinear transformation to each element
independently. With output scale one and output offset zero, the curves are
`tanh(αx)` and `erf(αx + β)` respectively. For `x = 0`, DyT gives zero.
In the Derf illustration, changing `β` moves the zero crossing.

<script setup lang="ts">
import ActivationDemo from './components/ActivationDemo.vue'
</script>

<ActivationDemo kind="dyt-derf" />

Unlike [LayerNorm and RMSNorm](./normalization.md), the activation curves require
no statistic over a token's feature vector. Input and output shapes match.
To reproduce the illustrated scalar calculations:

```python
import math

x, alpha, beta = 1.0, 0.5, 0.25
print(math.tanh(alpha * x), math.erf(alpha * x + beta))
```

## Evaluate a replacement

Replace the same normalization sites in each model and report the placement and
learned affine parameters. Use matched training runs to evaluate task quality and
optimization. The curves demonstrate a scalar response with fixed parameters.
[Proposal and numerical checks](https://github.com/Red-Eyed/stackformers/pull/1)
