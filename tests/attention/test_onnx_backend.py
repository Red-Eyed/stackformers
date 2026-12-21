"""Export dispatch and eager equivalents of the batch-one ONNX cache kernels."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from typing_extensions import override

from stackformers.attention.onnx_backend import (
    onnx_lowering,
    update_buffer,
    valid_length_attention,
)
from tests.conftest import atol


def _export_marker(x: Tensor) -> Tensor:
    """Use a distinct result to identify export dispatch independently of operator fusion."""
    return torch.onnx.ops.symbolic(
        "::Add", (x, torch.tensor(2.0)), dtype=x.dtype, shape=x.shape, version=18
    )


@onnx_lowering(_export_marker)
def _native_marker(x: Tensor) -> Tensor:
    """Identify calls that should retain the native implementation."""
    return x + 1


class _ExportDispatchModel(nn.Module):
    """Expose the decorated function to both capture entry points."""

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Return the marker selected by the active execution context."""
        return _native_marker(x)


@pytest.fixture
def dispatch_model() -> _ExportDispatchModel:
    """Use a parameter-free model so dispatch tests need no device-specific setup."""
    return _ExportDispatchModel()


@pytest.fixture
def dispatch_input() -> Tensor:
    """Provide deterministic nonzero values for each execution path."""
    return torch.arange(4, dtype=torch.float32)


@pytest.mark.parametrize("compiled", [False, True])
def test_onnx_lowering_retains_native_calls(
    dispatch_model: _ExportDispatchModel, dispatch_input: Tensor, compiled: bool
) -> None:
    """Eager and ordinary full-graph compilation do not select the export lowering."""
    model = (
        torch.compile(dispatch_model, backend="eager", fullgraph=True)
        if compiled
        else dispatch_model
    )
    torch.testing.assert_close(model(dispatch_input), dispatch_input + 1, rtol=0, atol=0)


@pytest.mark.parametrize("pre_capture", [False, True])
def test_onnx_lowering_only_runs_during_onnx_capture(
    dispatch_model: _ExportDispatchModel, dispatch_input: Tensor, pre_capture: bool
) -> None:
    """Direct ONNX capture selects symbolic nodes; torch.export retains native behavior."""
    if pre_capture:
        exported = torch.export.export(dispatch_model, (dispatch_input,))
        torch.testing.assert_close(exported.module()(dispatch_input), dispatch_input + 1)
        program = torch.onnx.export(exported, opset_version=18, optimize=True)
    else:
        program = torch.onnx.export(
            dispatch_model, (dispatch_input,), opset_version=18, optimize=True
        )
    assert isinstance(program, torch.onnx.ONNXProgram)
    actual = program(dispatch_input)[0]
    offset = 1 if pre_capture else 2
    torch.testing.assert_close(actual, dispatch_input + offset, rtol=0, atol=0)
    torch.testing.assert_close(dispatch_model(dispatch_input), dispatch_input + 1, rtol=0, atol=0)


@pytest.fixture
def qkv(device_dtype: tuple[torch.device, torch.dtype]) -> tuple[torch.Tensor, ...]:
    """Use GQA queries and finite nonzero unused cache slots to expose length mistakes."""
    device, dtype = device_dtype
    q = torch.linspace(-1, 1, 8, device=device, dtype=dtype).reshape(1, 2, 1, 4)
    k = torch.linspace(-0.5, 0.5, 20, device=device, dtype=dtype).reshape(1, 1, 5, 4)
    v = torch.linspace(1, 2, 20, device=device, dtype=dtype).reshape(1, 1, 5, 4)
    return q, k, v


def test_valid_length_ignores_unused_capacity(qkv: tuple[torch.Tensor, ...]) -> None:
    """Finite unused slots contribute neither attention probabilities nor output values."""
    q, k, v = qkv
    length = torch.tensor([3], device=q.device, dtype=torch.int64)
    expected = F.scaled_dot_product_attention(q, k[:, :, :3], v[:, :, :3], enable_gqa=True)
    actual = valid_length_attention(q, k, v, length)
    torch.testing.assert_close(actual, expected, atol=atol(q.dtype), rtol=atol(q.dtype))


def test_update_retains_owned_storage(qkv: tuple[torch.Tensor, ...]) -> None:
    """Only the new token slot changes while the caller's allocated buffer remains owned."""
    _, k, _ = qkv
    before = k.clone()
    index = torch.tensor([2], device=k.device, dtype=torch.int64)
    update = torch.full_like(k[:, :, :1], 7)
    result = update_buffer(k, update, index)
    assert result.data_ptr() == k.data_ptr()
    torch.testing.assert_close(k[:, :, :2], before[:, :, :2], rtol=0, atol=0)
    torch.testing.assert_close(k[:, :, 2:3], update, rtol=0, atol=0)
    torch.testing.assert_close(k[:, :, 3:], before[:, :, 3:], rtol=0, atol=0)
