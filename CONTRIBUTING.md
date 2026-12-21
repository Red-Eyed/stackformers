# Contributing

Bug reports should include the Stackformers version or commit, Python/PyTorch versions,
device and dtype, a minimal reproducer, and the expected and observed behavior.
Open reports and proposals in the [issue tracker](https://github.com/Red-Eyed/stackformers/issues).

## Development

Install `uv` and `just`. From a fresh checkout, set up the development environment and run
the full local gate.

```bash
git clone https://github.com/Red-Eyed/stackformers.git
cd stackformers
just sync
just check
```

### Verify a change

Run the smallest relevant test while iterating. `just test` forwards paths, node IDs, and flags
to pytest. For example, either run the sequence test file or select one test and show skip reasons.

```bash
just test tests/test_sequence.py
just test tests/test_sequence.py::test_padded_to_packed_to_padded_roundtrip -rs
```

Use `just fmt` to apply formatting. `just check` runs `just fmt --check`, `just lint`,
`just types`, and `just test`. Formatting, lint, and type checks cover the library, tests,
and examples. The [Justfile](Justfile) defines the commands and `just --list` lists the recipes.

The shared fixtures collect CPU cases and add CUDA cases when PyTorch detects CUDA. Inspect
skip reasons with `-rs` and report which device and dtype cases ran. For export changes, use the
tests for the affected export path. ONNX Runtime parity requires running the exported graph and
checking its outputs with the targeted shapes and opset. See [compatibility and evidence](docs/compatibility.md).

Use the ignored `work_dir/` for temporary reproductions, graphs, and logs. Pytest already runs
from that directory and resolves explicit test paths and node IDs from the repo root. See
[repository guidance](AGENTS.md) for design rules and starting points by task.

`just check-fast` runs the same gate as GitHub Actions. Use `just test-fast` to run the
CI test selection locally and `just test` for the full suite. Mark extended cases with
`pytest.mark.slow` and keep representative cases in CI. The shared ONNX matrices keep the
lowest required and highest tested opsets in CI. Run `just check` locally when validating
the full matrix.

## Proposing a component

Explain the research use case and why existing composition cannot express it. Keep each
variant focused, define its configuration next to its implementation, and follow the owning
module's README for construction. Implement protocols structurally. Include numerical and shape
coverage appropriate to the behavior, with compile/export checks when claiming those paths.

For public API changes, follow the [compatibility rule](AGENTS.md#public-compatibility) and
describe the caller impact in the change. For performance claims, provide
reproducible measurements with hardware, versions, dtype, shapes, and timing methodology.
Do not add performance or accuracy claims based only on a synthetic smoke example.
