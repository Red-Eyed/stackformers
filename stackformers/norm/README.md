# norm

Normalisation layers behind the `Norm` protocol: `(x: b n d) → b n d`.

`RMSNorm` is the default — no mean subtraction, no bias, numerically stable on fp16. `LayerNorm` is available for compatibility.

## Pointwise alternatives

`DynamicTanhConfig` (CVPR 2025) and `DynamicErfConfig` (CVPR 2026) replace
activation-statistic reductions with learned pointwise transformations. They operate on
the final channel axis in both packed and padded layouts and can be used wherever a
standard norm configuration is accepted. Neither changes the existing default.

Their learned scalar input scales and per-channel output affine parameters require
training; they are not weight-compatible replacements for pretrained RMSNorm.
Measure latency on the target device, especially for the Erf operator, rather than
assuming that removing reductions guarantees a speedup.

References: [Transformers without Normalization](https://arxiv.org/abs/2503.10622)
and [Stronger Normalization-Free Transformers](https://arxiv.org/abs/2512.10938).

## Adding a new norm

1. Add a config class with a `kind: Literal[...]` discriminator to `config.py` and include it in the `NormConfig` union.
2. Implement the class satisfying `Norm` structurally — do not import the protocol.
3. Add a `case` branch in `factory.py::build_norm`.
