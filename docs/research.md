# Using Stackformers in research

Start by defining the unit of comparison. An **architecture ablation** changes
the equation or training objective and measures a task outcome. An **execution
comparison** keeps the model and examples fixed, establishes numerical agreement,
and measures throughput or memory under stated runtime conditions. The bundled
programs use synthetic data to test integration, shapes, and numerical properties.

## Establish numerical parity

Run the [layout parity example](../examples/padded_and_packed.py) from a repository
checkout with the locked development dependencies. It feeds the same tokens and
positions into one encoder in padded and packed form and compares valid outputs.

```bash
uv run examples/padded_and_packed.py
```

For lengths 4 and 2 with width 64, the padded output is `(2, 4, 64)` and the packed
output is `(6, 64)`. The two padded positions are excluded from the comparison.
Record the error and the acceptance tolerance for your dtype and task. For training
parity, compare gradients from the same loss reduction and valid tokens. Turn off
dropout for the parity check, then test the stochastic training configuration separately.
[Tensor layouts](./concepts/sequence-packing.md) · [Projection layouts](./concepts/projection-packing.md)

## Design an operator ablation

Start with a specific hypothesis and a baseline architecture. For example, when
comparing SwiGLU and GELU, match model width and parameter budget, then report the
actual hidden widths. This example changes the feed-forward operator while keeping
the encoder configuration and parameter count fixed.

```python
import stackformers as sf

baseline = sf.plain_encoder_config(dim=64, heads=1, num_layers=2, ff_mult=3.0)
variant = baseline.model_copy(update={"ff": sf.GELUConfig(dim=64, mult=3.0)})

baseline_model = sf.TransformerEncoder(baseline)
variant_model = sf.TransformerEncoder(variant)

assert baseline.ff.inner_dim == 128
assert variant.ff.inner_dim == 192
assert sum(p.numel() for p in baseline_model.parameters()) == sum(
    p.numel() for p in variant_model.parameters()
)
```

Train and evaluate both configurations on the same splits, with the same token
budget, optimizer schedule, and evaluation protocol. Report the seed set,
variance, and any policy for selecting checkpoints. Parameter matching controls
one variable. Report runtime and task metrics separately.
[Feed-forward operators](./concepts/feed-forward.md)

For a geometric hypothesis, define the transformation and what should stay
invariant. The [3D point encoder example](../examples/point_cloud_encoder.py) holds
point features fixed, translates coordinates, and measures maximum output error.
The [attention and position guide](./concepts/positional-encoding.md) describes the
coordinate inputs.

## Measure execution

Use representative sequence lengths, batch sizes, and padding fractions. Warm up
the path being measured, synchronize accelerator work before reading the timer,
and collect repeated measurements. Report hardware, dtype, backend, input shapes,
and whether results include compilation, layout conversion, or data transfer.
For sequence throughput, use valid tokens as the numerator and report padding or
allocation separately. For generation, report prefill and decode separately and
name the cache and export strategies.
[Backend and runtime evidence](./compatibility.md) · [Cache contracts](./inference.md)

## Record the implementation

For each experiment, retain:

- The exact Stackformers version and, for an unreleased checkout, Git commit and local patch.
- The serialized model configuration and the application code that reconstructs the model.
- Model weights, optimizer/scheduler state for resumed training, and random-number state.
- Dataset versions, splits, preprocessing, coordinate units, and augmentation settings.
- Python, PyTorch, accelerator/runtime versions, device, dtype, seeds, and determinism settings.
- The application dependency lockfile and the command used to run training and evaluation.

Use `uv add "stackformers==<validated-version>"` in the consuming project, substituting
the actual version you tested. Commit that project's `uv.lock`; reproduce its environment
with `uv sync --locked`. A repository checkout can use `uv sync --locked --group dev`.
The library's lockfile alone does not describe your application's full environment.

Stable installations use the published stable release by default. To evaluate a newer
prerelease, use `pip install --upgrade --pre stackformers` or
`uv add --upgrade --prerelease allow stackformers`, then pin the exact version you validate.
Consult the [release history](../CHANGELOG.md) before upgrading and rerun your experiment's
parity checks; prereleases can change interfaces before the corresponding stable release.

## Save configuration and weights together

For the built-in encoder preset:

```python
from pathlib import Path

import torch
import stackformers as sf

config = sf.plain_encoder_config(dim=64, heads=1, num_layers=2, ff_mult=3.0)
model = sf.TransformerEncoder(config)
Path("encoder.json").write_text(config.model_dump_json(indent=2))
torch.save(model.state_dict(), "encoder.pt")

restored_config = sf.TransformerEncoderConfig.model_validate_json(
    Path("encoder.json").read_text()
)
restored = sf.TransformerEncoder(restored_config)
restored.load_state_dict(torch.load("encoder.pt", weights_only=True))
restored.eval()
```

Custom collaborators require their own reconstruction code. A state dict does not encode
arbitrary Python implementations. If you pack projection layouts, save the resulting model's
configuration after conversion; see the [API guide](api-guide.md#convert-projection-layouts).

## Report what changed in an ablation

Keep data splits, training budget, evaluation, and unrelated architecture settings fixed.
Save a full configuration for each run and describe parameter-count or compute changes
introduced by a substituted component. Serializable configuration helps document an
experiment; it does not guarantee deterministic results across environments.

For coordinate-based models, record coordinate centering, scaling, units, and positional
encoding parameters. Follow the [positional encoding guide](../stackformers/positional/README.md).

## Cite the software

[CITATION.cff](../CITATION.cff) provides software citation metadata. Report the exact version
or commit alongside that citation. No DOI or associated Stackformers research paper is
currently declared in this repository. Cite the original methods separately when relevant;
a software citation does not replace attribution to their authors.

If a paper uses Stackformers as an implementation dependency, describe that relationship
accurately. Use in a paper does not establish the library as a scientific contribution or
validate its performance. Follow the venue's current anonymity and artifact rules for
submission materials; keep paper-specific publicity coordinated with the paper's release.
