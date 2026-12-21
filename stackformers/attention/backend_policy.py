"""Select packed attention backends from comparable measured workloads."""

from __future__ import annotations

import math
from statistics import median
from typing import TYPE_CHECKING, Literal, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Sequence

PackedBackend = Literal["varlen", "flex"]


class PackedWorkload(NamedTuple):
    """An exact profile key; do not extrapolate timings to unmeasured workloads."""

    lengths: tuple[int, ...]
    heads: int
    dim_head: int
    dtype: str
    device: str
    torch_version: str
    causal: bool
    training: bool
    flex_backend: str


class BackendMeasurement(NamedTuple):
    workload: PackedWorkload
    backend: PackedBackend
    median_us: float


def select_measured_backend(
    workload: PackedWorkload, measurements: Sequence[BackendMeasurement]
) -> PackedBackend:
    """Choose the lower measured median, retaining varlen for ties or missing evidence.

    Measurements must represent the same timing scope and exact workload. Invalid
    timings and unrelated workload profiles are ignored. Only choose Flex when both
    backends have comparable measurements.
    """
    varlen = [
        measurement.median_us
        for measurement in measurements
        if measurement.workload == workload
        and measurement.backend == "varlen"
        and math.isfinite(measurement.median_us)
        and measurement.median_us > 0
    ]
    flex = [
        measurement.median_us
        for measurement in measurements
        if measurement.workload == workload
        and measurement.backend == "flex"
        and math.isfinite(measurement.median_us)
        and measurement.median_us > 0
    ]
    if varlen and flex and median(flex) < median(varlen):
        return "flex"
    return "varlen"
