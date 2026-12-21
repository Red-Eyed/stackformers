# Compatibility and evidence

Package metadata declares Python >=3.11 and PyTorch >=2.5. Those lower bounds are
installation constraints, not a claim that every optional export or experimental kernel
path works on every allowed version. The development environment may be substantially newer.

## Where to find evidence

| Capability | Evidence in this repository | Limit |
| --- | --- | --- |
| CPU eager examples | [Example tests](../tests/test_examples.py) and [runnable programs](../examples/README.md) | Synthetic inputs and integration checks |
| Padded/packed agreement | [Layout parity example](../examples/padded_and_packed.py) and [attention kernel tests](../tests/attention/test_kernels.py) | Numerical tolerance depends on dtype and backend |
| Compass-RoPE | [Polar rotation and relative-score reference tests](../tests/positional/test_compass_rope.py) | Covers numerical agreement and gradient flow on available devices |
| Device and dtype coverage | [Shared device fixture](../tests/conftest.py) | CUDA cases are collected when CUDA is available |
| Compilation and export | [Sequence](../tests/test_sequence.py) and [attention export](../tests/attention/test_sdpa_export.py) tests | Coverage applies to exercised paths and shapes |
| Cached ONNX Runtime decoding | [Growing-cache integration](../tests/test_encoder_decoder_example.py) and [fixed-capacity tests](../tests/test_preallocated_decoder.py) | Opset and provider depend on the cache strategy |

Run `just check` to evaluate the available local environment. Passing CPU checks does not
establish CUDA support. The [CI workflow](../.github/workflows/check.yml) configures
Python 3.11/3.12 on Linux CPU with locked dependencies. Workflow configuration is not a passing result; consult the
[Actions runs](https://github.com/Red-Eyed/stackformers/actions) for executed evidence.
This matrix does not establish minimum-PyTorch or GPU compatibility.

## Backend selection

Packed inputs avoid representing padding in their public token buffer. Execution can still
use a padded fallback. PyTorch's experimental variable-length attention is attempted for
eligible CUDA fp16/bf16 inputs; import availability, attention bias, and kernel failures can
cause fallback. CPU and float32 packed execution use the fallback path.

Use [the measurement protocol](research.md#measure-execution) for performance claims.
The layout diagrams count tokens and candidate score pairs. Runtime numbers require a
measured workload and a recorded backend.

## Export boundaries

List and nested-tensor constructors are eager adapters. Perform those conversions outside
the graph unless a specific path is documented as exportable. Custom modules need their own
compile/export validation. Cached adapters accept supported built-in implementations;
they cannot infer the behavior of arbitrary overridden forwards.

See [inference contracts](inference.md) for ONNX opsets, dynamic axes, cache ownership, and
runtime binding requirements. Declaring a minimum PyTorch version does not supply the ONNX
and ONNX Runtime APIs required by newer deployment strategies.
