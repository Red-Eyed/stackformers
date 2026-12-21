"""Tests for stackformers/attention/ops.py.

Covers:
- Correctness of _cu_to_indices (batch_idx and pos_idx values).
- Correctness of _packed_heads_to_padded / _padded_heads_to_packed round-trip.
- torch.export compatibility: both _cu_to_indices and _packed_heads_to_padded must be
  traceable with dynamic batch size *and* dynamic total token count (nt).
"""

from __future__ import annotations

import pytest
import torch
import torch.export
import torch.nn as nn
from einops import rearrange
from typing_extensions import override

from stackformers.attention.ops import (
    _cu_to_indices,
    _packed_heads_to_padded,
    _padded_heads_to_packed,
    _repeat_padded_kv_heads,
)
from tests.export_utils import ONNX_OPSET_CASES, ExportShapeMode, export_and_run

B = 3
H = 2
DH = 8


@pytest.fixture(params=[1, 3], ids=["singleton", "multiple-tokens"])
def kv_heads(
    request: pytest.FixtureRequest, device_dtype: tuple[torch.device, torch.dtype]
) -> torch.Tensor:
    """Keep every head distinct in a noncontiguous, token-major backing allocation."""
    device, dtype = device_dtype
    tokens: int = request.param
    values = torch.arange(2 * tokens * H * DH, device=device, dtype=dtype)
    return rearrange(values, "(b n h dh) -> b h n dh", b=2, n=tokens, h=H, dh=DH)


@pytest.mark.parametrize("groups", [1, 2, 4])
def test_repeat_padded_kv_heads_order(kv_heads: torch.Tensor, groups: int) -> None:
    """Each KV head occupies consecutive query-head slots without reordering tokens."""
    indices = torch.arange(H, device=kv_heads.device).repeat_interleave(groups)
    expected = kv_heads.index_select(1, indices)
    actual = _repeat_padded_kv_heads(kv_heads, groups)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.fixture
def trainable_kv_heads(device: torch.device) -> torch.Tensor:
    """Use float32 leaf values to measure accumulation from repeated heads."""
    return torch.randn(2, H, 3, DH, device=device, requires_grad=True)


@pytest.mark.parametrize("groups", [1, 2, 4])
def test_repeat_padded_kv_heads_gradients(trainable_kv_heads: torch.Tensor, groups: int) -> None:
    """Every original element receives one gradient contribution per head replica."""
    actual = _repeat_padded_kv_heads(trainable_kv_heads, groups)
    actual.sum().backward()
    expected = torch.full_like(trainable_kv_heads, groups)
    torch.testing.assert_close(trainable_kv_heads.grad, expected, rtol=0, atol=0)


# --- _cu_to_indices correctness ---


def test_cu_to_indices_batch_idx() -> None:
    """batch_idx[i] must be the index of the document containing flat token i."""
    cu = torch.tensor([0, 3, 5, 9], dtype=torch.long)
    batch_idx, _ = _cu_to_indices(cu, b=3)
    assert batch_idx.tolist() == [0, 0, 0, 1, 1, 2, 2, 2, 2]


def test_cu_to_indices_pos_idx() -> None:
    """pos_idx[i] must be the within-document offset (restarting at 0 per document)."""
    cu = torch.tensor([0, 3, 5, 9], dtype=torch.long)
    _, pos_idx = _cu_to_indices(cu, b=3)
    assert pos_idx.tolist() == [0, 1, 2, 0, 1, 0, 1, 2, 3]


def test_cu_to_indices_single_doc() -> None:
    """Single document: batch_idx is all zeros, pos_idx is arange(nt)."""
    cu = torch.tensor([0, 6], dtype=torch.long)
    batch_idx, pos_idx = _cu_to_indices(cu, b=1)
    assert batch_idx.tolist() == [0, 0, 0, 0, 0, 0]
    assert pos_idx.tolist() == [0, 1, 2, 3, 4, 5]


def test_cu_to_indices_equal_lengths() -> None:
    """Uniform-length sequences: indices are fully regular."""
    cu = torch.tensor([0, 4, 8, 12], dtype=torch.long)
    batch_idx, pos_idx = _cu_to_indices(cu, b=3)
    expected_batch = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]
    expected_pos = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]
    assert batch_idx.tolist() == expected_batch
    assert pos_idx.tolist() == expected_pos


# --- _packed_heads_to_padded / _padded_heads_to_packed round-trip ---


def test_packed_to_padded_to_packed_roundtrip() -> None:
    """Valid tokens survive a packed→padded→packed scatter/gather round-trip."""
    cu = torch.tensor([0, 3, 5], dtype=torch.long)
    nt = 5
    x = torch.randn(nt, H, DH)
    x_pad, mask = _packed_heads_to_padded(x, cu, b=2, n=3)
    assert x_pad.shape == (2, H, 3, DH)
    assert mask.shape == (2, 3)
    x_back = _padded_heads_to_packed(x_pad, mask)
    assert torch.allclose(x_back, x)


def test_packed_to_padded_padding_is_zero() -> None:
    """Padding positions in the padded tensor must be zero-filled."""
    # Two seqs: lengths 2 and 3; padded to max_seqlen=3 → seq 0 has one padding slot.
    cu = torch.tensor([0, 2, 5], dtype=torch.long)
    x = torch.randn(5, H, DH)
    x_pad, mask = _packed_heads_to_padded(x, cu, b=2, n=3)
    # mask[0, 2] should be False (padding); x_pad[0, :, 2, :] should be zero.
    assert not mask[0, 2].item()
    assert torch.all(x_pad[0, :, 2, :] == 0)


# --- torch.export compatibility ---


class _CuToIndicesWrapper(nn.Module):
    """Wraps _cu_to_indices as an nn.Module for torch.export tracing.

    ``b`` is derived from ``cu.shape[0] - 1`` rather than passed as a plain int
    argument, so it remains a symbolic expression during export and the batch
    dimension stays fully dynamic.
    """

    @override
    def forward(self, cu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = cu.shape[0] - 1  # SymInt when traced; avoids specialising the batch size
        return _cu_to_indices(cu, b)


def _export_cu_to_indices(
    shape_mode: ExportShapeMode,
    opset_version: int,
    runtime_cu: torch.Tensor | None = None,
    max_batch: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Export and run _CuToIndicesWrapper with a concrete or symbolic batch dimension.

    nt (total tokens) is data-dependent (derived from cu values) and varies
    independently of bp1, exercising the unbacked-symbol path in torch.export.
    """
    wrapper = _CuToIndicesWrapper()
    cu = torch.tensor([0, 3, 5], dtype=torch.long)  # 2 sequences, nt=5
    bp1_dim = torch.export.Dim("bp1", min=3, max=max_batch + 1)
    batch_indices, position_indices = export_and_run(
        wrapper,
        (cu,),
        shape_mode,
        opset_version,
        dynamic_shapes=({0: bp1_dim},),
        runtime_args=(runtime_cu,) if runtime_cu is not None else None,
    )
    return batch_indices, position_indices


@pytest.mark.parametrize("shape_mode", tuple(ExportShapeMode), ids=lambda mode: mode.value)
@pytest.mark.parametrize("opset_version", ONNX_OPSET_CASES)
def test_cu_to_indices_export_succeeds(
    shape_mode: ExportShapeMode,
    opset_version: int,
) -> None:
    """Packed indices export with concrete and symbolic batch dimensions."""
    batch_idx, pos_idx = _export_cu_to_indices(shape_mode, opset_version)
    assert batch_idx.tolist() == [0, 0, 0, 1, 1]
    assert pos_idx.tolist() == [0, 1, 2, 0, 1]


@pytest.mark.parametrize("opset_version", ONNX_OPSET_CASES)
def test_cu_to_indices_export_new_batch_and_seqlens(opset_version: int) -> None:
    """Dynamic exports produce correct indices for a different batch and token count."""
    cu = torch.tensor([0, 4, 7, 10], dtype=torch.long)  # 3 sequences, nt=10
    batch_idx, pos_idx = _export_cu_to_indices(ExportShapeMode.DYNAMIC, opset_version, cu)
    assert batch_idx.tolist() == [0, 0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert pos_idx.tolist() == [0, 1, 2, 3, 0, 1, 2, 0, 1, 2]


@pytest.mark.parametrize("opset_version", ONNX_OPSET_CASES)
def test_cu_to_indices_export_same_batch_different_seqlens(opset_version: int) -> None:
    """Dynamic exports run when token count changes but batch size stays fixed."""
    # Same batch=2 as trace, different lengths → different nt
    cu = torch.tensor([0, 6, 11], dtype=torch.long)  # lengths 6/5, nt=11
    batch_idx, pos_idx = _export_cu_to_indices(ExportShapeMode.DYNAMIC, opset_version, cu)
    assert batch_idx.tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    assert pos_idx.tolist() == [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4]


@pytest.mark.parametrize("custom_mask", [False, True])
def test_packed_mask_kernel_routing(monkeypatch: pytest.MonkeyPatch, custom_mask: bool) -> None:
    """Explicit pair visibility bypasses varlen; ordinary modes retain its fast path."""
    from stackformers.attention import ops
    from stackformers.sequence import PackedSequence

    calls: list[tuple[bool, int | None]] = []

    def fake_varlen(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_seq: PackedSequence,
        k_seq: PackedSequence,
        causal: bool,
        window_size: int | None,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        """Record routing without requiring a supported GPU kernel."""
        calls.append((causal, window_size))
        return v

    monkeypatch.setattr(ops, "try_varlen_attn", fake_varlen)
    q = torch.ones(5, 1, 4)
    seq = PackedSequence(torch.tensor([0, 3, 5]), 3)
    allowed = torch.ones(3, 3, dtype=torch.bool) if custom_mask else None
    output = ops.packed_attn_or_fallback(q, q, q, seq, seq, True, None, None, allowed)
    assert calls == ([] if custom_mask else [(True, None)])
    torch.testing.assert_close(output, q)


def test_compact_gqa_packed_fallback_matches_explicit_repeat(
    device_dtype: tuple[torch.device, torch.dtype], monkeypatch: pytest.MonkeyPatch
) -> None:
    from einops import repeat

    from stackformers.attention import ops
    from stackformers.sequence import PackedSequence

    device, dtype = device_dtype
    seq = PackedSequence(
        cu_seqlens=torch.tensor([0, 3, 5], dtype=torch.long, device=device),
        max_seqlen=3,
    )
    q = torch.randn(5, 4, 8, device=device, dtype=dtype)
    k = torch.randn(5, 2, 8, device=device, dtype=dtype)
    v = torch.randn_like(k)
    monkeypatch.setattr(ops, "try_varlen_attn", lambda *args: None)
    compact = ops.packed_attn_or_fallback(q, k, v, seq, seq, False, None, None)
    expanded = ops.packed_attn_or_fallback(
        q,
        repeat(k, "nt h d -> nt (h g) d", g=2),
        repeat(v, "nt h d -> nt (h g) d", g=2),
        seq,
        seq,
        False,
        None,
        None,
    )
    torch.testing.assert_close(compact, expanded)
