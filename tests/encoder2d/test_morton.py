"""Warnings for window schedules that fall back from a shared Morton layout."""

import warnings

import pytest
from torch import nn

from stackformers import CrossAttnPooling2d, Encoder2d, WindowSelfAttention2d


@pytest.fixture
def fine_window() -> WindowSelfAttention2d:
    """Build an 8-by-4 attention window with the standard geometry policies."""
    return WindowSelfAttention2d(64, (8, 4), 1)


@pytest.fixture
def single_query_pool() -> CrossAttnPooling2d:
    """Reduce each 2-by-2 source group to one token."""
    return CrossAttnPooling2d(64, (2, 2), (1, 1))


def test_multi_query_pool_warning(fine_window: WindowSelfAttention2d) -> None:
    """Name the output tile when pooling requires local window preparation."""
    pool = CrossAttnPooling2d(64, (8, 4), (2, 2))
    with pytest.warns(UserWarning, match=r"Morton fast path.*output_window_size=\(2, 2\)"):
        encoder = Encoder2d([fine_window, pool], nn.Identity())
    assert encoder._morton_order is None


def test_window_replacement_warning(
    fine_window: WindowSelfAttention2d,
    single_query_pool: CrossAttnPooling2d,
) -> None:
    """Report crossing windows at their input-grid sizes after replacing a stage."""
    coarse = WindowSelfAttention2d(64, (4, 2), 1)
    encoder = Encoder2d([fine_window, single_query_pool, coarse], nn.Identity())
    assert encoder._morton_order is not None
    with pytest.warns(UserWarning, match=r"window \(8, 4\) must divide \(8, 6\)"):
        encoder.set_submodule("layer_2", WindowSelfAttention2d(64, (4, 3), 1))
    assert encoder._morton_order is None


def test_compatible_and_single_stage_are_quiet(
    fine_window: WindowSelfAttention2d,
    single_query_pool: CrossAttnPooling2d,
    recwarn: pytest.WarningsRecorder,
) -> None:
    """Warn only when an encoder could benefit from sharing window preparation."""
    single = Encoder2d([fine_window], nn.Identity())
    nested = Encoder2d([fine_window, single_query_pool], nn.Identity())
    assert single._morton_order is None
    assert nested._morton_order is not None
    assert not recwarn


def test_warning_as_error_clears_old_layout(
    fine_window: WindowSelfAttention2d,
    single_query_pool: CrossAttnPooling2d,
) -> None:
    """Keep the registered stages and cached layout consistent if warning filters raise."""
    encoder = Encoder2d([fine_window, single_query_pool], nn.Identity())
    assert encoder._morton_order is not None
    replacement = CrossAttnPooling2d(64, (8, 4), (2, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(UserWarning, match="Morton fast path"):
            encoder.set_submodule("layer_1", replacement)
    assert encoder.layers[1] is replacement
    assert encoder._morton_order is None
