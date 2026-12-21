# feedforward

Token-wise feed-forward sublayers behind the `FeedForward` protocol: `(x: b n d) → b n d`.

Gated variants (`SwiGLU` and `GEGLU`) use `int(dim * mult * 2/3)` hidden units so
their three projections have roughly the same parameter count as the two-projection `GELUFFN`
and `ReluSquaredFF`, which use `int(dim * mult)`.

## Packed gated projections

`SwiGLU`, `GEGLU`, and `HardSwishGLU` expose `to_packed()` returning their corresponding
`Packed*` module. One `nn.Linear` projects gate
and value together, then a split restores the original activation, multiplication, dropout,
and output-projection order. GEGLU retains tanh-approximate GELU; HardSwishGLU retains
`nn.Hardswish`. The ordinary forward paths remain unchanged.
No new protocol or base class is required.

Load ordinary weights before converting. `packed.unpack()` restores the ordinary class
and checkpoint names. Conversion preserves dtype/device, trainability and training modes,
and owns new parameters. Convert before creating an optimizer: optimizer state, gradients,
hooks and parameter aliases are not transferred. Gate and value projections must share
`requires_grad`. Select `PackedSwiGLUConfig`, `PackedGEGLUConfig`, or
`PackedHardSwishGLUConfig` in `build_ff` or a preset to construct packed projections directly.
Their `kind` values are `packed_swiglu`, `packed_geglu`, and `packed_hardswish_glu` and survive
JSON serialization. Ordinary configs keep the original layout. Each constructor accepts only
its matching concrete config, and conversion updates the destination config accordingly. Measure complete
blocks before selecting this variant for deployment.

Each packed variant owns its activation and forward equation in a separate module. The
state-conversion helpers handle weight ownership and trainability.
No shared GLU behavior hierarchy is needed. Sequential projections in `GELUFFN` and
`ReluSquaredFF` cannot be packed this way because the second projection consumes the activated
result of the first.

## Construction and extension

Pydantic uses `kind` to validate JSON against a concrete config. Each config's `build()` method
constructs its module. `build_ff(config)` accepts any config that satisfies `FeedForwardSpec`
and delegates to its `build()` method, including when called by a preset.

To add a built-in variant, implement the `FeedForward` protocol structurally, define a config
with its own `kind` and `build()` method, and include the config in `FeedForwardConfig`. An
application can include a custom config in its own discriminated union and pass the validated
config to `build_ff`.

## Optional dimension rounding

Every variant accepts `alignment: AlignmentConfig | None`, imported from
`stackformers`. The default `None` preserves existing widths and warnings. For example:

```python
from stackformers import AlignmentConfig

rounding = AlignmentConfig(multiple_of=64, rounding_mode="ceil")
```

Pass `alignment=rounding` to the config to round `inner_dim` after the gated or
non-gated width formula.
`"floor"` rounds down; `"ceil"` rounds up and is the default. Exact multiples stay unchanged;
a result of zero is rejected during config validation. The external model width stays unchanged.
This selects actual parameter shapes rather than padding tensors, so enabling it can change
parameter counts and checkpoint compatibility. Rounding does not guarantee faster execution; alignment warnings still
apply if the effective width is not a multiple of 64. New variants should reuse the shared
config behavior so factories and modules consume the same effective width.
