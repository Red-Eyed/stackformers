"""Spatial pooling against independent feature and nonuniform-coordinate references."""

import math

import pytest
import torch
from einops import rearrange
from jaxtyping import Bool, Float, Int
from torch import Tensor

from stackformers import CrossAttnPooling2d, PackedTensor2d, PaddedTensor2d
from stackformers.attention.packed_cross_attn import PackedCrossAttention
from stackformers.attention2d.sequence import materialize_spatial_mask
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
    """Compute physical region means independently of batched query construction."""
    rows = (slots // window[1]) * output[0] // window[0]
    cols = (slots % window[1]) * output[1] // window[1]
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
) -> Float[Tensor, "n d"]:
    """Evaluate projected single-head attention directly for one regular-grid window."""
    attention = layer.attention
    assert isinstance(attention, PackedCrossAttention)
    positions = torch.stack((slots // layer.window_size[1], slots % layer.window_size[1]), -1)
    positions = positions.float()
    anchors = reference_anchors(positions, slots, layer.window_size, layer.output_window_size)
    center = positions.mean(dim=0)
    q = attention.q_norm(rearrange(attention.to_q(layer.queries), "n d -> 1 1 n d"))
    keys, values = attention.kv(source).chunk(2, dim=-1)
    k = attention.k_norm(rearrange(keys, "s d -> 1 1 s d"))
    q, k = attention.pos_encoding.forward_padded(
        q,
        k,
        rearrange(anchors - center, "n c -> 1 n c"),
        rearrange(positions - center, "s c -> 1 s c"),
    )
    scores = rearrange(q @ k.transpose(-1, -2), "1 1 n s -> n s")
    weights = (scores / math.sqrt(source.shape[-1])).softmax(dim=-1)
    output: Float[Tensor, "n d"] = attention.to_out(weights @ values)
    return output


def reference(
    layer: CrossAttnPooling2d,
    x: Float[Tensor, "b height width d"],
    mask: Bool[Tensor, "b height width"],
) -> Float[Tensor, "b output_height output_width d"]:
    """Pool spatial slices directly, without the implementation's partition helper."""
    wh, ww = layer.window_size
    oh, ow = layer.output_window_size
    batch, height, width, dim = x.shape
    result = x.new_zeros(batch, ((height + wh - 1) // wh) * oh, ((width + ww - 1) // ww) * ow, dim)
    for b in range(batch):
        for y in range(0, height, wh):
            for col in range(0, width, ww):
                values = x[b, y : y + wh, col : col + ww]
                valid = mask[b, y : y + wh, col : col + ww].flatten()
                if not valid.any():
                    continue
                source = values.reshape(-1, dim)[valid]
                slots = torch.arange(wh * ww, device=x.device).reshape(wh, ww)
                slots = slots[: values.shape[0], : values.shape[1]].flatten()[valid]
                tile = reference_tile(layer, source, slots).reshape(oh, ow, dim)
                result[
                    b, y // wh * oh : (y // wh + 1) * oh, col // ww * ow : (col // ww + 1) * ow
                ] = tile
    return result


def reference_positions(
    layer: CrossAttnPooling2d,
    grid: Float[Tensor, "height width d"],
    valid: Bool[Tensor, "height width"],
    positions: Float[Tensor, "height width 2"],
) -> tuple[
    Float[Tensor, "output_height output_width 2"], Bool[Tensor, "output_height output_width"]
]:
    """Compute physical output coordinates independently from unpadded source slices."""
    wh, ww = layer.window_size
    oh, ow = layer.output_window_size
    height, width = grid.shape[:2]
    shape = (((height + wh - 1) // wh) * oh, ((width + ww - 1) // ww) * ow)
    expected = positions.new_zeros((*shape, 2))
    expected_valid = torch.zeros(shape, dtype=torch.bool, device=grid.device)
    for y in range(0, height, wh):
        for x in range(0, width, ww):
            values = grid[y : y + wh, x : x + ww]
            keep = valid[y : y + wh, x : x + ww].flatten()
            if not keep.any():
                continue
            slots = torch.arange(wh * ww, device=grid.device).reshape(wh, ww)
            slots = slots[: values.shape[0], : values.shape[1]].flatten()[keep]
            coordinates = positions[y : y + wh, x : x + ww].reshape(-1, 2)[keep]
            tile = reference_anchors(
                coordinates, slots, layer.window_size, layer.output_window_size
            )
            out_y, out_x = y // wh * oh, x // ww * ow
            expected[out_y : out_y + oh, out_x : out_x + ow] = tile.reshape(oh, ow, 2)
            expected_valid[out_y : out_y + oh, out_x : out_x + ow] = True
    return expected, expected_valid


@pytest.mark.parametrize("packed", [False, True])
def test_reference(
    pool: CrossAttnPooling2d, spatial_input: Float[Tensor, "b height width d"], packed: bool
) -> None:
    """Both public record layouts preserve features, tile order, and boundary normalization."""
    masks = torch.ones(spatial_input.shape[:3], dtype=torch.bool, device=spatial_input.device)
    masks[0, :4] = False
    masks[1, 1, 1] = False
    source = PaddedTensor2d.from_list(list(spatial_input.unbind()), masks=list(masks.unbind()))
    expected = reference(pool, spatial_input, masks)
    if packed:
        result = pool(source.to_packed())
        assert isinstance(result, PackedTensor2d)
        actual = result.to_padded()
    else:
        actual = pool(source)
        assert isinstance(actual, PaddedTensor2d)
    torch.testing.assert_close(
        actual.x, expected, atol=atol(actual.x.dtype), rtol=atol(actual.x.dtype)
    )


@pytest.mark.parametrize("packed", [False, True])
def test_nonuniform_positions(
    pool: CrossAttnPooling2d,
    grids: list[Float[Tensor, "height width d"]],
    nonuniform_positions: list[Float[Tensor, "height width 2"]],
    packed: bool,
) -> None:
    """Physical coordinates never substitute for missing integer source-slot indices."""
    masks = [torch.ones(grid.shape[:2], dtype=torch.bool, device=grid.device) for grid in grids]
    masks[0][:4] = False
    masks[-1][::2, ::2] = False
    source = PaddedTensor2d.from_list(grids, masks=masks, abs_positions=nonuniform_positions)
    if packed:
        result = pool(source.to_packed()).to_padded()
    else:
        result = pool(source)
    for index, (grid, valid, positions) in enumerate(
        zip(grids, masks, nonuniform_positions, strict=True)
    ):
        expected, expected_valid = reference_positions(pool, grid, valid, positions)
        height, width = expected.shape[:2]
        torch.testing.assert_close(
            result.abs_positions[index, :height, :width],
            expected,
            atol=atol(grid.dtype),
            rtol=atol(grid.dtype),
        )
        torch.testing.assert_close(
            materialize_spatial_mask(result)[index, :height, :width], expected_valid
        )
    invalid = ~materialize_spatial_mask(result)
    assert torch.equal(result.x[invalid], torch.zeros_like(result.x[invalid]))
    assert torch.isfinite(result.abs_positions).all()


@pytest.fixture
def stages(device: torch.device) -> torch.nn.Sequential:
    """Use distinct stage parameters while keeping feature width fixed."""
    return torch.nn.Sequential(
        CrossAttnPooling2d(96, (4, 4), (2, 2)), CrossAttnPooling2d(96, (4, 4), (2, 2))
    ).to(device)


@pytest.mark.parametrize("packed", [False, True])
def test_stages_and_gradients(
    stages: torch.nn.Sequential, device: torch.device, packed: bool
) -> None:
    """Repeated regrouping preserves record layout, original coordinate units, and gradients."""
    grid = torch.randn(32, 64, 96, device=device, requires_grad=True)
    positions = torch.randn(32, 64, 2, device=device, requires_grad=True)
    source = PaddedTensor2d.from_list([grid], abs_positions=[positions])
    if packed:
        result = stages(source.to_packed())
        assert isinstance(result, PackedTensor2d)
        output = result.to_padded()
    else:
        output = stages(source)
        assert isinstance(output, PaddedTensor2d)
    assert output.x.shape == (1, 8, 16, 96)
    (output.x.square().sum() + output.abs_positions.square().sum()).backward()
    assert grid.grad is not None and torch.isfinite(grid.grad).all() and grid.grad.abs().sum() > 0
    assert (
        positions.grad is not None
        and torch.isfinite(positions.grad).all()
        and positions.grad.abs().sum() > 0
    )
    for parameter in stages.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("packed", [False, True])
def test_fully_masked(
    pool: CrossAttnPooling2d, spatial_input: Float[Tensor, "b height width d"], packed: bool
) -> None:
    """Empty packed sequences and dense masked windows produce finite invalid output tiles."""
    grids = [torch.full_like(grid, float("nan")) for grid in spatial_input.unbind()]
    masks = [torch.zeros(grid.shape[:2], device=grid.device, dtype=torch.bool) for grid in grids]
    source = PaddedTensor2d.from_list(grids, masks=masks)
    if packed:
        result = pool(source.to_packed())
        assert result.x.shape[0] == 0
        output = result.to_padded()
    else:
        output = pool(source)
    assert torch.equal(output.x, torch.zeros_like(output.x))
    assert torch.equal(output.abs_positions, torch.zeros_like(output.abs_positions))
    assert not materialize_spatial_mask(output).any()
