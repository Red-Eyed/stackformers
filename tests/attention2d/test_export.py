"""Packed spatial models export and execute with dynamic data and absolute positions."""

import pytest
import torch
from torch import Tensor, nn
from typing_extensions import override

from stackformers import (
    AbsolutePositions,
    CrossAttnPooling2d,
    Encoder,
    Encoder2d,
    HardSwishGLUConfig,
    NormalizedWindowCoordinates,
    PackedSelfAttentionConfig,
    PackedTensor2d,
    RoPENDConfig,
    SandwichNormTransformerLayer,
    WindowEncoderStage2d,
    WindowSelfAttention2d,
    build_ff,
    build_pos_encoding,
    build_self_attn,
)
from stackformers.encoder2d.protocols import SpatialTransform2d
from tests.export_utils import REQUIRED_ONNX_OPSET_VERSIONS


class ExportModel(nn.Module):
    """Expose tensor graph inputs while preserving packed spatial data inside the model."""

    def __init__(self, model: SpatialTransform2d, window: tuple[int, int] = (1, 1)) -> None:
        """Register the spatial model without changing its position or attention policies."""
        super().__init__()
        self.model = model
        self.window = window

    @override
    def forward(self, data: Tensor, abs_positions: Tensor) -> tuple[Tensor, Tensor]:
        """Return features and positions so ONNX tests verify both contracts."""
        source = PackedTensor2d.from_tensor(data, abs_positions=abs_positions)
        source = source._for_window(self.window)
        result = self.model(source)
        return result.to_padded(), result.with_features(result.abs_positions).to_padded()


@pytest.fixture(params=["self", "pool", "stage", "encoder"])
def layer(request: pytest.FixtureRequest, input_window: tuple[int, int]) -> ExportModel:
    """Cover attention, pooling, reused 1D blocks, and a composed spatial encoder."""
    if request.param == "self":
        return ExportModel(WindowSelfAttention2d(8, (2, 3), 1), input_window).eval()
    if request.param == "pool":
        return ExportModel(CrossAttnPooling2d(8, (2, 3), (1, 2)), input_window).eval()
    block = SandwichNormTransformerLayer(
        build_self_attn(
            PackedSelfAttentionConfig(dim=8, heads=1, dim_head=8),
            build_pos_encoding(RoPENDConfig(dim_head=8, r_min=1.0, r_max=3.0)),
        ),
        build_ff(HardSwishGLUConfig(dim=8)),
        nn.RMSNorm(8),
        nn.RMSNorm(8),
        nn.RMSNorm(8),
        nn.RMSNorm(8),
    )
    stage = WindowEncoderStage2d(Encoder([block], nn.Identity()), (2, 3), AbsolutePositions())
    if request.param == "stage":
        return ExportModel(stage, input_window).eval()
    pooling = CrossAttnPooling2d(8, (2, 3), (1, 2), coordinates=NormalizedWindowCoordinates((2, 3)))
    return ExportModel(Encoder2d([stage, pooling], nn.RMSNorm(8)), input_window).eval()


@pytest.fixture(params=[(1, 1), (2, 3)])
def input_window(request: pytest.FixtureRequest) -> tuple[int, int]:
    """Cover initial row-major packing and the prepared window-order execution path."""
    value: tuple[int, int] = request.param
    return value


@pytest.fixture(params=[1, 2])
def source(request: pytest.FixtureRequest) -> tuple[Tensor, Tensor]:
    """Use arbitrary position pairs unrelated to row and column indices."""
    batch: int = request.param
    return torch.randn(batch, 5, 7, 8), torch.randn(batch, 5, 7, 2) * 3


@pytest.mark.parametrize("opset", REQUIRED_ONNX_OPSET_VERSIONS)
@pytest.mark.parametrize("dynamic", [False, True])
def test_onnx_runtime(
    layer: ExportModel, source: tuple[Tensor, Tensor], opset: int, dynamic: bool
) -> None:
    """Require real ONNX execution for aligned, unaligned, narrow, and singleton structures."""
    _assert_onnx_runtime(layer, source, opset, dynamic, ((6, 12), (1, 1), (3, 2)))


def _assert_onnx_runtime(
    layer: ExportModel,
    source: tuple[Tensor, Tensor],
    opset: int,
    dynamic: bool,
    dynamic_sizes: tuple[tuple[int, int], ...],
) -> None:
    """Export the tensor interface and compare ONNX Runtime values to PyTorch."""
    dimensions = {
        1: torch.export.Dim("height", min=1, max=64),
        2: torch.export.Dim("width", min=1, max=256),
    }
    shapes = (dimensions, dimensions) if dynamic else None
    with torch.no_grad():
        program = torch.onnx.export(
            layer,
            source,
            dynamic_shapes=shapes,
            opset_version=opset,
            optimize=True,
        )
        assert isinstance(program, torch.onnx.ONNXProgram)
        assert program.model.opset_imports[""] == opset
        batch, source_height, source_width, _ = source[0].shape
        sizes = dynamic_sizes if dynamic else ((source_height, source_width),)
        for height, width in sizes:
            runtime = (
                torch.randn(batch, height, width, 8),
                torch.randn(batch, height, width, 2) * 5,
            )
            expected = layer(*runtime)
            actual = program(*runtime)
            for value, reference in zip(actual, expected, strict=True):
                torch.testing.assert_close(value, reference)


@pytest.fixture
def morton_encoder() -> ExportModel:
    """Use rectangular Morton subdivisions, including pooling across two resolutions."""
    fine = WindowSelfAttention2d(8, (4, 6), 1, coordinates=NormalizedWindowCoordinates((4, 6)))
    pool = CrossAttnPooling2d(8, (2, 3), (1, 1))
    coarse = WindowSelfAttention2d(8, (4, 4), 1)
    model = Encoder2d([fine, pool, nn.Linear(8, 8), coarse], nn.RMSNorm(8))
    assert model._morton_order is not None
    assert model._morton_order.levels == ((8, 12), (4, 6), (2, 3))
    return ExportModel(model).eval()


@pytest.mark.parametrize("opset", REQUIRED_ONNX_OPSET_VERSIONS)
@pytest.mark.parametrize("dynamic", [False, True])
def test_morton_onnx_runtime(
    morton_encoder: ExportModel,
    source: tuple[Tensor, Tensor],
    opset: int,
    dynamic: bool,
) -> None:
    """Export shared Morton order across aligned, partial, and multiple root tiles."""
    _assert_onnx_runtime(morton_encoder, source, opset, dynamic, ((8, 12), (1, 1), (9, 13)))
