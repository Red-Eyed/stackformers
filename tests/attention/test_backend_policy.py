from __future__ import annotations

import pytest

from stackformers.attention.backend_policy import (
    BackendMeasurement,
    PackedWorkload,
    select_measured_backend,
)


@pytest.fixture
def workload() -> PackedWorkload:
    return PackedWorkload((32, 64), 4, 64, "float16", "test GPU", "2.16", True, True, "FLASH")


def test_measurement_required_for_flex(workload: PackedWorkload) -> None:
    assert select_measured_backend(workload, []) == "varlen"
    assert select_measured_backend(workload, [BackendMeasurement(workload, "flex", 1)]) == "varlen"


def test_selection_uses_measured_latency(workload: PackedWorkload) -> None:
    measurements = [
        BackendMeasurement(workload, "varlen", 100),
        BackendMeasurement(workload, "flex", 80),
    ]
    assert select_measured_backend(workload, measurements) == "flex"
    assert select_measured_backend(workload._replace(lengths=(4, 5)), measurements) == "varlen"


def test_invalid_measurements_and_ties_retain_varlen(workload: PackedWorkload) -> None:
    measurements = [
        BackendMeasurement(workload, "varlen", 100),
        BackendMeasurement(workload, "flex", float("nan")),
        BackendMeasurement(workload, "flex", 100),
        BackendMeasurement(workload, "flex", -1),
    ]
    assert select_measured_backend(workload, measurements) == "varlen"
