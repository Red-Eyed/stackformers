# Attention guidance

- Keep mask admission and visibility semantics in `masking.py` and attention execution in
  `ops.py`. Preserve key validity, packed document isolation, and zero output for fully
  excluded rows when changing either path.
- Keep PyTorch's experimental variable-length kernel behind `varlen_backend.py`. Preserve
  the padded scaled dot-product attention fallback and its warning behavior across routine
  ineligibility and eligible kernel failures. Arbitrary pair masks use the fallback.
- Keep direct ONNX capture lowering in `onnx_backend.py`. A change there should exercise
  the affected export graph and the native path that shares its calling contract.

Use `just test tests/attention/`. For backend dispatch or export, start with
`test_varlen_backend.py`, `test_kernels.py`, `test_onnx_backend.py`, and `test_sdpa_export.py`
in that directory. Read the [attention design guide](README.md#design) for mask and cache details.
