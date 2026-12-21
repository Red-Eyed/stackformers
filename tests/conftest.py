from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
from loky import cpu_count

_ORIGINAL_WORKING_DIRECTORY = Path.cwd()

_DEVICE_DTYPE: list[tuple[str, torch.dtype]] = [
    ("cpu", torch.float32),
    ("cpu", torch.float16),
]
if torch.cuda.is_available():
    _DEVICE_DTYPE += [
        ("cuda", torch.float32),
        ("cuda", torch.float16),
        ("cuda", torch.bfloat16),
    ]

_DEVICES = list(dict.fromkeys(d for d, _ in _DEVICE_DTYPE))  # deduplicated, ordered


def _absolute_collection_argument(rootpath: Path, argument: str) -> str:
    """Preserve a pytest path or node ID after the session changes directories."""
    path, *selectors = argument.split("::")
    absolute_path = Path(path)
    if not absolute_path.is_absolute():
        absolute_path = rootpath / absolute_path
    return "::".join((str(absolute_path), *selectors))


def pytest_configure(config: pytest.Config) -> None:
    """Resolve collection paths before xdist starts workers from the test work directory."""
    config.args = [
        _absolute_collection_argument(config.rootpath, argument) for argument in config.args
    ]


@pytest.hookimpl(tryfirst=True)
def pytest_xdist_auto_num_workers(config: pytest.Config) -> int | None:
    """Size the worker pool within the available CPU allocation."""
    if os.environ.get("PYTEST_XDIST_AUTO_NUM_WORKERS"):
        return None

    available_cpus = cpu_count(only_physical_cores=config.option.numprocesses == "auto")
    try:
        slurm_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "0"))
    except ValueError:
        slurm_cpus = 0
    return min(available_cpus, slurm_cpus) if slurm_cpus > 0 else available_cpus


def pytest_sessionstart(session: pytest.Session) -> None:
    """Run tests from the repository's ignored work directory."""
    worker_count = session.config.getoption("numprocesses", default=None)
    is_xdist_controller = not hasattr(session.config, "workerinput") and worker_count not in (
        None,
        0,
    )
    if is_xdist_controller:
        return
    work_dir = session.config.rootpath / "work_dir"
    work_dir.mkdir(exist_ok=True)
    # ONNX Runtime writes telemetry state to the process working directory during import.
    os.chdir(work_dir)


def pytest_sessionfinish(session: pytest.Session, exitstatus: pytest.ExitCode) -> None:
    """Restore the caller's working directory after the test session."""
    os.chdir(_ORIGINAL_WORKING_DIRECTORY)


def _dd_id(pair: tuple[str, torch.dtype]) -> str:
    device, dtype = pair
    return f"{device}-{str(dtype).split('.')[-1]}"


@pytest.fixture(params=_DEVICE_DTYPE, ids=_dd_id)
def device_dtype(request: pytest.FixtureRequest) -> tuple[torch.device, torch.dtype]:
    """All (device, dtype) combinations available on this machine."""
    device_str, dtype = request.param
    return torch.device(device_str), dtype


@pytest.fixture(params=_DEVICES)
def device(request: pytest.FixtureRequest) -> torch.device:
    """Devices available on this machine; float32 only — used for gradient tests."""
    return torch.device(request.param)


def atol(dtype: torch.dtype) -> float:
    """Absolute tolerance appropriate for dtype in numerical assertions.

    Calibrated per dtype rather than per width. bfloat16 trades mantissa for exponent, leaving
    8 explicit bits against float16's 11, so it is ~8x coarser — sharing one tolerance between
    them looked fine for as long as the suite only ran on CPU (whose matrix has no bfloat16 at
    all) and produced five failures the first time it ran on a GPU.

    float16's bound is 2e-2, not 1e-2: these assertions compare values that accumulate over
    dim_head, so the per-element error compounds. At 1e-2 the RoPE norm and relative-distance
    tests sat right on the edge and failed perhaps one run in five, on CPU and CUDA alike.
    """
    if dtype is torch.bfloat16:
        return 8e-2
    if dtype is torch.float16:
        return 2e-2
    return 1e-5
