"""Export-specific attention lowerings with native PyTorch equivalents."""

from __future__ import annotations

from collections.abc import Sequence
from functools import wraps
from typing import TYPE_CHECKING, ParamSpec, TypeVar, cast

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

if TYPE_CHECKING:
    from collections.abc import Callable

    from jaxtyping import Float, Int


_P = ParamSpec("_P")
_R = TypeVar("_R")
_OnnxAttribute = (
    int | float | str | bool | Sequence[int] | Sequence[float] | Sequence[str] | Sequence[bool]
)


def onnx_lowering(lowering: Callable[_P, _R]) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Select a symbolic ONNX subgraph during direct ONNX capture.

    Native eager, compiled, and torch.export calls retain the decorated function.
    Converting an already captured ExportedProgram cannot reselect Python branches.
    """

    def decorate(native: Callable[_P, _R]) -> Callable[_P, _R]:
        """Bind the equivalent implementations without changing their call contract."""

        @wraps(native)
        def dispatch(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            """Emit symbolic nodes only while the ONNX exporter captures the model."""
            if torch.onnx.is_in_onnx_export():
                return lowering(*args, **kwargs)
            return native(*args, **kwargs)

        return dispatch

    return decorate


def _int64_node(
    op_type: str,
    inputs: tuple[Tensor, ...],
    shape: tuple[int | torch.SymInt, ...],
    **attributes: _OnnxAttribute,
) -> Tensor:
    """Emit one standard ONNX node with an explicit integer output shape."""
    return torch.onnx.ops.symbolic(
        f"::{op_type}", inputs, attributes, dtype=torch.long, shape=shape, version=18
    )


def packed_token_indices(cu: Int[Tensor, "bp1"], b: int) -> tuple[Tensor, Tensor]:
    """Emit a standard ONNX subgraph for packed labels without repeat_interleave."""
    # Data-dependent extents describe symbolic output shapes, not eager computations.
    nt = cast("int", cu[-1].item())
    active = cast("int", torch.count_nonzero(cu[1:] - cu[:-1]).item())
    torch._check_is_size(nt)
    torch._check_is_size(active)

    zero = _int64_node("Constant", (), (), value_int=0)
    one = _int64_node("Constant", (), (), value_int=1)
    zero_vector = _int64_node("Constant", (), (1,), value_ints=[0])
    minus_vector = _int64_node("Constant", (), (1,), value_ints=[-1])
    one_vector = _int64_node("Constant", (), (1,), value_ints=[1])
    end_vector = _int64_node("Constant", (), (1,), value_ints=[torch.iinfo(torch.int64).max])
    boundaries = _int64_node("Cast", (cu,), cu.shape, to=7)
    left = _int64_node("Slice", (boundaries, zero_vector, minus_vector), (b,))
    right = _int64_node("Slice", (boundaries, one_vector, end_vector), (b,))
    counts = _int64_node("Sub", (right, left), (b,))
    ends = _int64_node("CumSum", (counts, zero), (b,))
    starts = _int64_node("Concat", (zero_vector, ends), (b + 1,), axis=0)
    nonempty = _int64_node("NonZero", (counts,), (1, active))
    nonempty = _int64_node("Squeeze", (nonempty, zero_vector), (active,))
    previous = _int64_node("Concat", (minus_vector, nonempty), (active + 1,), axis=0)
    previous = _int64_node("Slice", (previous, zero_vector, minus_vector), (active,))
    jumps = _int64_node("Sub", (nonempty, previous), (active,))
    total = _int64_node("ReduceSum", (counts,), (), keepdims=0)
    capacity = _int64_node("Add", (total, one), ())
    capacity = _int64_node("Unsqueeze", (capacity, zero_vector), (1,))
    zeroes = _int64_node("Expand", (zero, capacity), (nt + 1,))
    destinations = _int64_node("Gather", (starts, nonempty), (active,))
    # Nonempty starts are unique; label jumps preserve gaps from empty sequences.
    changes = _int64_node("ScatterElements", (zeroes, destinations, jumps), (nt + 1,), axis=0)
    labels = _int64_node("CumSum", (changes, zero), (nt + 1,))
    labels = _int64_node("Sub", (labels, one), (nt + 1,))
    labels = _int64_node("Slice", (labels, zero_vector, minus_vector), (nt,))
    tokens = _int64_node("Range", (zero, total, one), (nt,))
    offsets = _int64_node("Gather", (boundaries, labels), (nt,))
    positions = _int64_node("Sub", (tokens, offsets), (nt,))
    return labels, positions


def update_buffer(
    cache: Float[Tensor, "b h capacity dh"],
    update: Float[Tensor, "b h n dh"],
    index: Int[Tensor, "b"],
) -> Tensor:
    """Expose TensorScatter to ONNX; eager execution writes into the owned buffer."""
    if torch.onnx.is_in_onnx_export():
        return torch.onnx.ops.symbolic(
            "::TensorScatter",
            (cache, update, index),
            {"axis": 2},
            dtype=cache.dtype,
            shape=cache.shape,
            version=24,
        )
    return cache.index_copy_(2, index, update)


def valid_length_attention(
    q: Float[Tensor, "b h n dh"],
    k: Float[Tensor, "b kv_h capacity dh"],
    v: Float[Tensor, "b kv_h capacity dh"],
    valid_length: Int[Tensor, "b"],
) -> Tensor:
    """Exclude unused capacity using Attention-24's valid-length input during export."""
    if torch.onnx.is_in_onnx_export():
        return torch.onnx.ops.symbolic(
            "::Attention",
            (q, k, v, None, None, None, valid_length),
            {"is_causal": 0},
            dtype=q.dtype,
            shape=q.shape,
            version=24,
        )
    positions = torch.arange(k.shape[2], device=k.device)
    valid = rearrange(positions < valid_length, "s -> 1 s")
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=valid, is_causal=False, enable_gqa=q.shape[1] != k.shape[1]
    )
