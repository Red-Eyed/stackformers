# norm

Normalisation layers behind the `Norm` protocol: `(x: b n d) → b n d`.

`RMSNorm` is the default — no mean subtraction, no bias, numerically stable on fp16. `LayerNorm` is available for compatibility.

## Adding a new norm

Implement the `Norm` protocol structurally. Add a config with a `kind` discriminator and a
`build()` method that constructs the module, then include the config in `NormConfig`.
`build_norm(config)` delegates to that method.
