"""Packed spatial windows retain original source slots and a precise inverse."""

import pytest
import torch
from jaxtyping import Float
from torch import Tensor

from stackformers import PackedTensor2d
from stackformers.attention2d.windows import partition_windows, sequence_boundaries, validate_window
from stackformers.sequence import PackedTensor


@pytest.fixture
def differentiable_grid(device: torch.device) -> Float[Tensor, "height width d"]:
    """Use multiple partial windows so restoring token order affects weighted gradients."""
    return torch.randn(5, 7, 8, device=device, requires_grad=True)


def test_roundtrip_gradients(differentiable_grid: Float[Tensor, "height width d"]) -> None:
    """Cropping alignment restores distinct per-slot feature gradients."""
    packed = PackedTensor2d.from_list([differentiable_grid])
    windows = partition_windows(packed, (2, 3), (2, 3), crop=True)
    restored = windows.merge(windows.tokens._replace(x=windows.tokens.x * 2))
    weights = torch.arange(
        packed.x.numel(), device=packed.x.device, dtype=packed.x.dtype
    ).reshape_as(packed.x)
    (restored.x * weights).sum().backward()
    torch.testing.assert_close(
        differentiable_grid.grad, weights.reshape_as(differentiable_grid) * 2
    )


def test_roundtrip(grids: list[Float[Tensor, "height width d"]]) -> None:
    """Rectangular windows restore each original grid without changing token order."""
    packed = PackedTensor2d.from_list(grids)
    windows = partition_windows(packed, (2, 3), (2, 3), crop=True)
    restored = windows.merge(windows.tokens)
    torch.testing.assert_close(restored.x, packed.x)
    assert windows.tokens.cu_seqlens.shape[0] == 23
    assert windows.tokens.x.shape[0] == 22 * 6
    assert windows.tokens.max_seqlen == 6


def test_alignment_zeros(grids: list[Float[Tensor, "height width d"]]) -> None:
    """Alignment slots participate as zeros, without a validity mask or token sorting."""
    grid = grids[0][:2, :2]
    packed = PackedTensor2d.from_list([grid])
    windows = partition_windows(packed, (2, 3), (1, 2), crop=False)
    assert windows.tokens.cu_seqlens.tolist() == [0, 6]
    expected = torch.nn.functional.pad(grid, (0, 0, 0, 1)).reshape(6, 8)
    torch.testing.assert_close(windows.tokens.x, expected)


@pytest.mark.parametrize("window", [(0, 2), (2, -1)])
def test_invalid_window(window: tuple[int, int]) -> None:
    """Reject empty or negative geometry at construction."""
    with pytest.raises(ValueError):
        validate_window(window)


def test_pre_aligned_storage_is_borrowed(grids: list[Float[Tensor, "height width d"]]) -> None:
    """Native packed partitioning changes only boundaries when alignment is already satisfied."""
    source = PackedTensor2d.from_list(grids)._for_window((2, 3))
    windows, merge = partition_windows(source, (2, 3), (2, 3), crop=True)
    assert windows.x is source.x
    assert windows.abs_positions is source.abs_positions
    assert windows.cu_seqlens.dtype == torch.int32
    assert source._for_window((2, 3)) is source
    assert merge(windows).x is source.x


def test_compiled_boundary_dtype(device: torch.device) -> None:
    """Compilation must retain native int32 boundaries despite Dynamo's export-state folding."""
    compiled = torch.compile(sequence_boundaries, backend="eager", fullgraph=True)
    boundaries = compiled(4, 16, device)
    assert boundaries.dtype == torch.int32
    assert boundaries.tolist() == [0, 16, 32, 48, 64]


@pytest.fixture
def indexed_input(
    device_dtype: tuple[torch.device, torch.dtype],
) -> Float[Tensor, "b height width d"]:
    """Distinct token values identify both sample and spatial membership exactly."""
    device, dtype = device_dtype
    return torch.arange(128, device=device, dtype=dtype).reshape(2, 8, 8, 1)


@pytest.mark.parametrize("window", [(4, 4), (2, 4), (4, 2), (1, 8)])
def test_rectangular_membership(
    indexed_input: Float[Tensor, "b height width d"], window: tuple[int, int]
) -> None:
    """Prepared windows borrow buffers and contain the exact spatial slices of their own sample."""
    positions = torch.cat((indexed_input * 3, indexed_input * -2 + 11), dim=-1).float()
    source = PackedTensor2d.from_tensor(indexed_input, abs_positions=positions)._for_window(window)
    windows, _ = partition_windows(source, window, window, crop=True)
    assert source.cu_seqlens.tolist() == [0, 64, 128]
    assert windows.x is source.x
    assert windows.abs_positions is source.abs_positions
    wh, ww = window
    area = wh * ww
    assert windows.cu_seqlens.tolist() == list(range(0, 129, area))
    index = 0
    for sample in range(2):
        for row in range(0, 8, wh):
            for col in range(0, 8, ww):
                expected = indexed_input[sample, row : row + wh, col : col + ww].flatten(0, 1)
                points = positions[sample, row : row + wh, col : col + ww].flatten(0, 1)
                torch.testing.assert_close(windows.x[index : index + area], expected)
                torch.testing.assert_close(windows.abs_positions[index : index + area], points)
                index += area


def test_pool_merge_borrows_query_buffers(indexed_input: Float[Tensor, "b height width d"]) -> None:
    """Pooling attaches output layout metadata without rearranging attention output or positions."""
    source = PackedTensor2d.from_tensor(indexed_input)._for_window((4, 4))
    _, merge = partition_windows(source, (4, 4), (2, 2), crop=False)
    values = indexed_input.flatten(0, 2)[:32]
    positions = torch.cat((values, values + 10), dim=-1).float()
    queries = PackedTensor(values, sequence_boundaries(8, 4, values.device), 4, positions)
    output = merge(queries)
    assert output.x is queries.x
    assert output.abs_positions is queries.abs_positions
    assert output.window_size == (2, 2)
    assert output.grid_shapes == ((4, 4), (4, 4))


def test_compiled_prepared_storage(indexed_input: Float[Tensor, "b height width d"]) -> None:
    """Compiled partitioning also borrows prepared feature and position buffers unchanged."""
    source = PackedTensor2d.from_tensor(indexed_input)._for_window((4, 4))

    def partition(input: PackedTensor2d) -> PackedTensor:
        """Expose the attention sequences without returning their Python inverse closure."""
        windows, _ = partition_windows(input, (4, 4), (4, 4), crop=True)
        return windows

    compiled = torch.compile(partition, backend="eager", fullgraph=True)
    windows = compiled(source)
    assert windows.x is source.x
    assert windows.abs_positions is source.abs_positions
    assert windows.cu_seqlens.dtype == torch.int32
    assert windows.cu_seqlens.tolist() == list(range(0, 129, 16))
