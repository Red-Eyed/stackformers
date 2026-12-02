"""The public padded 2D record exports once and executes at multiple spatial sizes."""

import pytest
import torch
from torch import nn
from torch.utils import _pytree

from stackformers import CrossAttnPooling2d, PaddedTensor2d, WindowSelfAttention2d
from tests.export_utils import ONNX_OPSET_CASES


@pytest.fixture(params=["self", "cross"])
def layer(request: pytest.FixtureRequest) -> nn.Module:
    """Export both public spatial layers through their padded-record input/output API."""
    if request.param == "self":
        return WindowSelfAttention2d(8, (2, 3), 1).eval()
    return CrossAttnPooling2d(8, (2, 3), (1, 2)).eval()


@pytest.fixture
def example() -> PaddedTensor2d:
    """Use nonuniform positions and partially filled boundary windows as graph inputs."""
    return _input(5, 7)


def _input(height: int, width: int) -> PaddedTensor2d:
    """Construct synthetic runtime records with independently supplied physical coordinates."""
    values = torch.randn(1, height, width, 8)
    valid = torch.ones(1, height, width, dtype=torch.bool)
    valid[:, :2, :3] = False
    coordinates = torch.randn(1, height, width, 2) * 5
    return PaddedTensor2d(values, valid, coordinates, torch.tensor([[height, width]]))


@pytest.mark.parametrize("opset_version", ONNX_OPSET_CASES)
def test_dynamic_export(layer: nn.Module, example: PaddedTensor2d, opset_version: int) -> None:
    """One graph preserves values and metadata at padded, aligned, and narrow runtime widths."""
    height = torch.export.Dim("height", min=3, max=32)
    width = torch.export.Dim("width", min=2, max=64)
    shapes = torch.export.ShapesCollection()
    shapes[example.x] = {1: height, 2: width}
    assert isinstance(example.mask, torch.Tensor)
    shapes[example.mask] = {1: height, 2: width}
    shapes[example.abs_positions] = {1: height, 2: width}
    exported = torch.export.export(
        layer,
        (example,),
        dynamic_shapes=shapes.dynamic_shapes(layer, (example,)),
        prefer_deferred_runtime_asserts_over_guards=True,
    )
    program = torch.onnx.export(exported, opset_version=opset_version)
    assert isinstance(program, torch.onnx.ONNXProgram)
    if opset_version < 18 and program.model.opset_imports[""] == 18:
        pytest.xfail("ONNX converter has no Pad adapter from opset 18 to 17")
    assert program.model.opset_imports[""] == opset_version
    for h, w in [(5, 7), (6, 12), (3, 2)]:
        source = _input(h, w)
        with torch.no_grad():
            expected = _pytree.tree_flatten(layer(source))[0]
            actual = _pytree.tree_flatten(program(source))[0]
            assert len(actual) == len(expected) == 4
            for value, reference in zip(actual, expected, strict=True):
                torch.testing.assert_close(value, reference)
