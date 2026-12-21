"""Measure native varlen versus compiled FlexAttention on packed self-attention."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from typing import TYPE_CHECKING

import torch
from einops import rearrange
from torch import Tensor

from stackformers.attention.backend_policy import (
    BackendMeasurement,
    PackedWorkload,
    select_measured_backend,
)

if TYPE_CHECKING:
    from collections.abc import Callable


def timed_us(operation: Callable[[], object], warmup: int, iterations: int) -> float:
    """Warm up before timing synchronized GPU work; report median wall latency."""
    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iterations):
        start = time.perf_counter()
        operation()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1e6)
    return statistics.median(samples)


def make_packed_metadata(lengths: tuple[int, ...], device: torch.device) -> tuple[Tensor, Tensor]:
    """Build cumulative offsets and a per-token document ID vector."""
    size = torch.tensor(lengths, device=device, dtype=torch.int32)
    cumulative = torch.cat((size.new_zeros(1), size.cumsum(0, dtype=torch.int32)))
    ids = torch.repeat_interleave(
        torch.arange(len(lengths), device=device), size.long(), output_size=sum(lengths)
    )
    return cumulative, ids


def document_visibility(
    ids: Tensor, query: Tensor, key: Tensor, *, causal: bool
) -> Tensor:
    """Exclude block-padding indices and cross-document attention."""
    total = ids.shape[0]
    valid = (query < total) & (key < total)
    same = ids[query.clamp(max=total - 1)] == ids[key.clamp(max=total - 1)]
    allowed = valid & same
    return allowed & (key <= query) if causal else allowed


def evaluate(
    attention: Callable[[], Tensor],
    inputs: tuple[Tensor, Tensor, Tensor],
    training: bool,
) -> tuple[Tensor, ...]:
    output = attention()
    if not training:
        return (output,)
    gradients = torch.autograd.grad(output.float().sum(), inputs)
    return (output, *gradients)


def run(
    *,
    lengths: tuple[int, ...],
    heads: int,
    dim_head: int,
    dtype: torch.dtype,
    device: torch.device,
    causal: bool,
    training: bool,
    warmup: int,
    iterations: int,
    seed: int,
    flex_backend: str,
) -> dict[str, object]:
    """Compare equal-head packed self-attention, separately reporting metadata cost."""
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    from torch.nn.attention.varlen import varlen_attn

    torch.cuda.set_device(device)
    total = sum(lengths)
    max_len = max(lengths)
    start = time.perf_counter()
    cu, ids = make_packed_metadata(lengths, device)
    torch.cuda.synchronize()
    metadata_us = (time.perf_counter() - start) * 1e6

    def mask_mod(batch: Tensor, head: Tensor, query: Tensor, key: Tensor) -> Tensor:
        return document_visibility(ids, query, key, causal=causal)

    start = time.perf_counter()
    block_mask = create_block_mask(
        mask_mod, B=1, H=None, Q_LEN=total, KV_LEN=total, device=str(device)
    )
    torch.cuda.synchronize()
    block_mask_us = (time.perf_counter() - start) * 1e6
    generator = torch.Generator(device=device).manual_seed(seed)

    def sample() -> Tensor:
        return torch.randn(
            total, heads, dim_head, device=device, dtype=dtype, generator=generator
        ).requires_grad_(training)

    q, k, v = sample(), sample(), sample()
    inputs = (q, k, v)
    compiled_flex = torch.compile(flex_attention, dynamic=False)
    window = (-1, 0) if causal else (-1, -1)

    def call_varlen() -> Tensor:
        output = varlen_attn(q, k, v, cu, cu, max_len, max_len, window_size=window)
        assert isinstance(output, Tensor)
        return output

    def call_flex() -> Tensor:
        fq, fk, fv = (rearrange(x, "nt h dh -> 1 h nt dh") for x in inputs)
        if flex_backend == "FLASH":
            output = compiled_flex(
                fq, fk, fv, block_mask=block_mask, kernel_options={"BACKEND": "FLASH"}
            )
        elif flex_backend == "TRITON":
            output = compiled_flex(
                fq, fk, fv, block_mask=block_mask, kernel_options={"BACKEND": "TRITON"}
            )
        else:
            output = compiled_flex(fq, fk, fv, block_mask=block_mask)
        assert isinstance(output, Tensor)
        return rearrange(output, "1 h nt dh -> nt h dh")

    def varlen_step() -> tuple[Tensor, ...]:
        return evaluate(call_varlen, inputs, training)

    def flex_step() -> tuple[Tensor, ...]:
        return evaluate(call_flex, inputs, training)

    # Fail rather than publish performance for inequivalent kernels.
    expected, actual = varlen_step(), flex_step()
    errors = [
        float((a.float() - b.float()).abs().max())
        for a, b in zip(expected, actual, strict=True)
    ]
    tolerance = 8e-2 if dtype == torch.bfloat16 else 2e-2
    for a, b in zip(expected, actual, strict=True):
        torch.testing.assert_close(a, b, atol=tolerance, rtol=tolerance)

    workload = PackedWorkload(
        lengths,
        heads,
        dim_head,
        str(dtype),
        torch.cuda.get_device_name(device),
        str(torch.__version__),
        causal,
        training,
        flex_backend,
    )
    measurements = [
        BackendMeasurement(workload, "varlen", timed_us(varlen_step, warmup, iterations)),
        BackendMeasurement(workload, "flex", timed_us(flex_step, warmup, iterations)),
    ]
    return {
        "workload": workload._asdict(),
        "cuda_version": torch.version.cuda,
        "warmup": warmup,
        "iterations": iterations,
        "seed": seed,
        "dtype_tolerance": tolerance,
        "max_abs_errors": errors,
        "packed_metadata_us_first_call": metadata_us,
        "flex_block_mask_us_first_call": block_mask_us,
        "median_us": {measurement.backend: measurement.median_us for measurement in measurements},
        "measured_preference": select_measured_backend(workload, measurements),
        "scope": "forward+backward" if training else "forward",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--heads", type=int, required=True)
    parser.add_argument("--dim-head", type=int, required=True)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--training", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--flex-backend", choices=("default", "FLASH", "TRITON"), default="default")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the packed-kernel benchmark")
    if min(*args.lengths, args.repeat, args.heads, args.dim_head, args.iterations) <= 0:
        parser.error("lengths, repeat, heads, dim-head, and iterations must be positive")
    if args.warmup < 0:
        parser.error("warmup must not be negative")
    report = run(
        lengths=tuple(args.lengths) * args.repeat,
        heads=args.heads,
        dim_head=args.dim_head,
        dtype=torch.float16 if args.dtype == "float16" else torch.bfloat16,
        device=torch.device(args.device),
        causal=args.causal,
        training=args.training,
        warmup=args.warmup,
        iterations=args.iterations,
        seed=args.seed,
        flex_backend=args.flex_backend,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
