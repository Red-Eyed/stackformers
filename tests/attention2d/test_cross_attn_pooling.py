"""Spatial pooling against independent feature and nonuniform-coordinate references."""

import math

import pytest
import torch
from einops import rearrange
from jaxtyping import Float, Int
from torch import Tensor

from stackformers import CrossAttnPooling2d, PackedTensor2d
from stackformers.attention.packed_cross_attn import PackedCrossAttention
from tests.conftest import atol


@pytest.fixture(params=[((2, 3), (1, 2)), ((4, 4), (2, 2)), ((3, 2), (2, 1))])
def pool(
    request: pytest.FixtureRequest, spatial_input: Float[Tensor, "b height width d"]
) -> CrossAttnPooling2d:
    """Cover square and rectangular sources and output tiles on each device and dtype."""
    window, output = request.param
    return CrossAttnPooling2d(8, window, output).to(spatial_input)


def reference_anchors(
    positions: Float[Tensor, "s 2"],
    slots: Int[Tensor, "s"],
    window: tuple[int, int],
    output: tuple[int, int],
) -> Float[Tensor, "n 2"]:
    """Compute absolute region means independently of batched query construction."""
    rows = slots // window[1] * output[0] // window[0]
    cols = slots % window[1] * output[1] // window[1]
    regions = rows * output[1] + cols
    anchors: list[Float[Tensor, "2"]] = []
    for query in range(output[0] * output[1]):
        selected = positions[regions == query]
        anchors.append(selected.mean(dim=0) if selected.shape[0] else positions.mean(dim=0))
    return torch.stack(anchors)


def reference_tile(
    layer: CrossAttnPooling2d,
    source: Float[Tensor, "s d"],
    slots: Int[Tensor, "s"],
    positions: Float[Tensor, "s 2"],
) -> Float[Tensor, "n d"]:
    """Evaluate projected single-head attention directly for one regular-grid window."""
    attention = layer.attention
    assert isinstance(attention, PackedCrossAttention)
    anchors = reference_anchors(positions, slots, layer.window_size, layer.output_window_size)
    q = attention.q_norm(rearrange(attention.to_q(layer.queries), "n d -> 1 1 n d"))
    keys, values = attention.kv(source).chunk(2, dim=-1)
    k = attention.k_norm(rearrange(keys, "s d -> 1 1 s d"))
    q, k = attention.pos_encoding.forward_padded(
        q, k, rearrange(anchors, "n c -> 1 n c"), rearrange(positions, "s c -> 1 s c")
    )
    scores = rearrange(q @ k.transpose(-1, -2), "1 1 n s -> n s")
    weights = (scores / math.sqrt(source.shape[-1])).softmax(dim=-1)
    output: Float[Tensor, "n d"] = attention.to_out(weights @ values)
    return output


def reference(
    layer: CrossAttnPooling2d, x: Float[Tensor, "b height width d"]
) -> Float[Tensor, "b output_height output_width d"]:
    """Pool spatial slices directly, without the implementation's partition helper."""
    wh, ww = layer.window_size
    oh, ow = layer.output_window_size
    batch, height, width, dim = x.shape
    result = x.new_zeros(batch, (height + wh - 1) // wh * oh, (width + ww - 1) // ww * ow, dim)
    for b in range(batch):
        for y in range(0, height, wh):
            for col in range(0, width, ww):
                values = x[b, y : y + wh, col : col + ww]
                h, w = values.shape[:2]
                yy, xx = torch.meshgrid(
                    torch.arange(y, y + h, device=x.device),
                    torch.arange(col, col + w, device=x.device),
                    indexing="ij",
                )
                positions = torch.stack((yy, xx), dim=-1).float()
                positions = torch.nn.functional.pad(
                    positions, (0, 0, 0, ww - w, 0, wh - h)
                ).reshape(-1, 2)
                values = torch.nn.functional.pad(
                    values, (0, 0, 0, ww - values.shape[1], 0, wh - values.shape[0])
                )
                source = values.reshape(-1, dim)
                slots = torch.arange(wh * ww, device=x.device)
                tile = reference_tile(layer, source, slots, positions).reshape(oh, ow, dim)
                result[
                    b, y // wh * oh : (y // wh + 1) * oh, col // ww * ow : (col // ww + 1) * ow
                ] = tile
    return result


def reference_positions(
    layer: CrossAttnPooling2d,
    grid: Float[Tensor, "height width d"],
    positions: Float[Tensor, "height width 2"],
) -> Float[Tensor, "output_height output_width 2"]:
    """Compute absolute output coordinates independently from unpadded source slices."""
    wh, ww = layer.window_size
    oh, ow = layer.output_window_size
    height, width = grid.shape[:2]
    shape = ((height + wh - 1) // wh * oh, (width + ww - 1) // ww * ow)
    expected = positions.new_zeros((*shape, 2))
    for y in range(0, height, wh):
        for x in range(0, width, ww):
            values = grid[y : y + wh, x : x + ww]
            slots = torch.arange(wh * ww, device=grid.device)
            coordinates = positions[y : y + wh, x : x + ww]
            coordinates = torch.nn.functional.pad(
                coordinates, (0, 0, 0, ww - values.shape[1], 0, wh - values.shape[0])
            ).reshape(-1, 2)
            tile = reference_anchors(
                coordinates, slots, layer.window_size, layer.output_window_size
            )
            out_y, out_x = (y // wh * oh, x // ww * ow)
            expected[out_y : out_y + oh, out_x : out_x + ow] = tile.reshape(oh, ow, 2)
    return expected


def test_reference(
    pool: CrossAttnPooling2d, spatial_input: Float[Tensor, "b height width d"]
) -> None:
    """Both layouts match direct attention on complete zero-aligned windows."""
    source = PackedTensor2d.from_list(list(spatial_input.unbind()))
    expected = reference(pool, spatial_input)
    result = pool(source)
    assert isinstance(result, PackedTensor2d)
    actual = result
    torch.testing.assert_close(
        actual.to_padded(), expected, atol=atol(actual.x.dtype), rtol=atol(actual.x.dtype)
    )


def test_varlen_dispatch(
    pool: CrossAttnPooling2d,
    grids: list[Float[Tensor, "height width d"]],
    varlen_calls: list[tuple[Tensor, Tensor, int, int]],
) -> None:
    """Prepared query tiles and aligned source windows share the existing varlen backend."""
    source = PackedTensor2d.from_list(grids)
    actual = pool(source)
    assert len(varlen_calls) == 1
    q_boundaries, k_boundaries, max_q, max_k = varlen_calls[0]
    assert max_q == pool.output_window_size[0] * pool.output_window_size[1]
    assert max_k == pool.window_size[0] * pool.window_size[1]
    assert q_boundaries.shape == k_boundaries.shape
    assert torch.equal(q_boundaries.diff(), torch.full_like(q_boundaries.diff(), max_q))
    assert torch.equal(k_boundaries.diff(), torch.full_like(k_boundaries.diff(), max_k))
    expected = pool(source)
    tolerance = atol(actual.x.dtype)
    for result_grid, expected_grid in zip(actual.to_list(), expected.to_list(), strict=True):
        torch.testing.assert_close(result_grid, expected_grid, atol=tolerance, rtol=tolerance)


def test_nonuniform_positions(
    pool: CrossAttnPooling2d,
    grids: list[Float[Tensor, "height width d"]],
    nonuniform_positions: list[Float[Tensor, "height width 2"]],
) -> None:
    """Absolute positions survive nonuniform source geometry and alignment padding."""
    source = PackedTensor2d.from_list(grids, abs_positions=nonuniform_positions)
    result = pool(source)
    for index, (grid, positions) in enumerate(zip(grids, nonuniform_positions, strict=True)):
        expected = reference_positions(pool, grid, positions)
        height, width = expected.shape[:2]
        torch.testing.assert_close(
            result._replace(x=result.abs_positions).to_list()[index],
            expected,
            atol=atol(grid.dtype),
            rtol=atol(grid.dtype),
        )
    assert torch.isfinite(result.abs_positions).all()


@pytest.fixture
def stages(device: torch.device) -> torch.nn.Sequential:
    """Use distinct stage parameters while keeping feature width fixed."""
    return torch.nn.Sequential(
        CrossAttnPooling2d(96, (4, 4), (2, 2)), CrossAttnPooling2d(96, (4, 4), (2, 2))
    ).to(device)


def test_stages_and_gradients(stages: torch.nn.Sequential, device: torch.device) -> None:
    """Repeated regrouping preserves record layout, original coordinate units, and gradients."""
    grid = torch.randn(32, 64, 96, device=device, requires_grad=True)
    positions = torch.randn(32, 64, 2, device=device, requires_grad=True)
    source = PackedTensor2d.from_list([grid], abs_positions=[positions])
    result = stages(source)
    assert isinstance(result, PackedTensor2d)
    output = result
    assert output.to_padded().shape == (1, 8, 16, 96)
    (output.x.square().sum() + output.abs_positions.square().sum()).backward()
    assert grid.grad is not None and torch.isfinite(grid.grad).all() and (grid.grad.abs().sum() > 0)
    assert (
        positions.grad is not None
        and torch.isfinite(positions.grad).all()
        and (positions.grad.abs().sum() > 0)
    )
    for parameter in stages.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


def test_zero_inputs(
    pool: CrossAttnPooling2d, spatial_input: Float[Tensor, "b height width d"]
) -> None:
    """Zero-aligned values produce finite zero outputs without an exclusion mask."""
    grids = [torch.zeros_like(grid) for grid in spatial_input.unbind()]
    source = PackedTensor2d.from_list(grids)
    result = pool(source)
    output = result
    assert torch.equal(output.x, torch.zeros_like(output.x))
    assert torch.isfinite(output.abs_positions).all()
