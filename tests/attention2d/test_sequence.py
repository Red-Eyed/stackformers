"""Packed spatial records preserve rectangular extents, positions, and gradients."""

import pytest
import torch
from jaxtyping import Float
from torch import Tensor

from stackformers import PackedTensor2d


def test_roundtrip(grids: list[Float[Tensor, "height width d"]]) -> None:
    """Packed list views and optional dense output retain every input grid."""
    source = PackedTensor2d.from_list(grids)
    assert source.x.shape == (98, 8)
    assert source.cu_seqlens.tolist() == [0, 35, 41, 50, 98]
    assert source.to_packed() is source
    dense = source.to_padded()
    for index, (actual, expected) in enumerate(zip(source.to_list(), grids, strict=True)):
        torch.testing.assert_close(actual, expected)
        height, width = expected.shape[:2]
        torch.testing.assert_close(dense[index, :height, :width], expected)


def test_nonuniform_positions(
    grids: list[Float[Tensor, "height width d"]],
    nonuniform_positions: list[Float[Tensor, "height width 2"]],
) -> None:
    """Absolute positions remain distinct from integer grid topology."""
    source = PackedTensor2d.from_list(grids, abs_positions=nonuniform_positions)
    torch.testing.assert_close(
        source.abs_positions, torch.cat([p.flatten(0, 1) for p in nonuniform_positions])
    )


@pytest.mark.parametrize("case", ["empty", "rank", "channels", "positions"])
def test_validation(grids: list[Float[Tensor, "height width d"]], case: str) -> None:
    """Reject incompatible rectangular grids and positions at construction."""
    with pytest.raises(ValueError):
        match case:
            case "empty":
                PackedTensor2d.from_list([])
            case "rank":
                PackedTensor2d.from_list([grids[0][0]])
            case "channels":
                PackedTensor2d.from_list([grids[0], grids[1][..., :4]])
            case "positions":
                PackedTensor2d.from_list([grids[0]], abs_positions=[grids[0]])


def test_gradients(device: torch.device) -> None:
    """Packing and dense output conversion preserve every input gradient."""
    grid = torch.randn(3, 5, 8, device=device, requires_grad=True)
    PackedTensor2d.from_list([grid]).to_padded().sum().backward()
    torch.testing.assert_close(grid.grad, torch.ones_like(grid))


@pytest.fixture(params=[2, (2, 3)])
def alignment(request: pytest.FixtureRequest) -> int | tuple[int, int]:
    """Exercise shared and independent per-axis alignment multiples."""
    value: int | tuple[int, int] = request.param
    return value


def test_align(
    grids: list[Float[Tensor, "height width d"]],
    nonuniform_positions: list[Float[Tensor, "height width 2"]],
    alignment: int | tuple[int, int],
) -> None:
    """Alignment preserves original values and arbitrary positions and pads both with zeros."""
    source = PackedTensor2d.from_list(grids, abs_positions=nonuniform_positions)
    actual = source.align(alignment)
    wh, ww = (alignment, alignment) if isinstance(alignment, int) else alignment
    positions = actual.with_features(actual.abs_positions).to_list()
    for data, points, grid, original_points in zip(
        actual.to_list(), positions, grids, nonuniform_positions, strict=True
    ):
        height, width = grid.shape[:2]
        padding = (0, 0, 0, (-width) % ww, 0, (-height) % wh)
        torch.testing.assert_close(data, torch.nn.functional.pad(grid, padding))
        torch.testing.assert_close(points, torch.nn.functional.pad(original_points, padding))
    assert actual.align(alignment) is actual


def test_constructor_alignment(
    spatial_input: Float[Tensor, "b height width d"], alignment: int | tuple[int, int]
) -> None:
    """Both constructors expose the same alignment contract as the explicit helper."""
    expected = PackedTensor2d.from_list(list(spatial_input.unbind())).align(alignment)
    tensor = PackedTensor2d.from_tensor(spatial_input, alignment=alignment)
    listed = PackedTensor2d.from_list(list(spatial_input.unbind()), alignment=alignment)
    for actual in (tensor, listed):
        torch.testing.assert_close(actual.x, expected.x)
        torch.testing.assert_close(actual.abs_positions, expected.abs_positions)
        assert actual.grid_shapes == expected.grid_shapes
        torch.testing.assert_close(actual.cu_seqlens, expected.cu_seqlens)


def test_single_grid_borrows_input(spatial_input: Float[Tensor, "b height width d"]) -> None:
    """A single contiguous input grid needs no feature copy when no padding is requested."""
    source = PackedTensor2d.from_tensor(spatial_input[:1])
    assert source.x.data_ptr() == spatial_input.data_ptr()


@pytest.mark.parametrize("invalid", [0, -1])
def test_invalid_alignment(spatial_input: Float[Tensor, "b height width d"], invalid: int) -> None:
    """Reject invalid multiples at every public alignment boundary."""
    with pytest.raises(ValueError):
        PackedTensor2d.from_tensor(spatial_input, alignment=invalid)
    with pytest.raises(ValueError):
        PackedTensor2d.from_list(list(spatial_input.unbind()), alignment=invalid)
    with pytest.raises(ValueError):
        PackedTensor2d.from_tensor(spatial_input).align(invalid)


def test_change_window_shape(grids: list[Float[Tensor, "height width d"]]) -> None:
    """Equal-area window shapes still repack the correct spatial members and retain grid values."""
    source = PackedTensor2d.from_list(grids, alignment=(2, 6))
    changed = source.align((3, 4))
    assert source.window_size == (2, 6)
    assert changed.window_size == (3, 4)
    assert changed.x is not source.x
    for original, actual in zip(source.to_list(), changed.to_list(), strict=True):
        height, width = original.shape[:2]
        expected = torch.nn.functional.pad(original, (0, 0, 0, (-width) % 4, 0, (-height) % 3))
        torch.testing.assert_close(actual, expected)
    assert changed.align((3, 4)) is changed
