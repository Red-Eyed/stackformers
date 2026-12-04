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

    def __init__(self, model: SpatialTransform2d) -> None:
        """Register the spatial model without changing its position or attention policies."""
        super().__init__()
        self.model = model

    @override
    def forward(self, data: Tensor, abs_positions: Tensor) -> tuple[Tensor, Tensor]:
        """Return features and positions so ONNX tests verify both contracts."""
        source = PackedTensor2d.from_tensor(data, abs_positions=abs_positions)
        result = self.model(source)
        return result.to_padded(), result.with_features(result.abs_positions).to_padded()


@pytest.fixture(params=["self", "pool", "stage", "encoder"])
def layer(request: pytest.FixtureRequest) -> ExportModel:
    """Cover attention, pooling, reused 1D blocks, and a composed spatial encoder."""
    if request.param == "self":
        return ExportModel(WindowSelfAttention2d(8, (2, 3), 1)).eval()
    if request.param == "pool":
        return ExportModel(CrossAttnPooling2d(8, (2, 3), (1, 2))).eval()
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
        return ExportModel(stage).eval()
    pooling = CrossAttnPooling2d(8, (2, 3), (1, 2), coordinates=NormalizedWindowCoordinates((2, 3)))
    return ExportModel(Encoder2d([stage, pooling], nn.RMSNorm(8))).eval()


@pytest.fixture
def source() -> tuple[Tensor, Tensor]:
    """Use arbitrary position pairs unrelated to row and column indices."""
    return torch.randn(1, 5, 7, 8), torch.randn(1, 5, 7, 2) * 3


@pytest.mark.parametrize("opset", REQUIRED_ONNX_OPSET_VERSIONS)
@pytest.mark.parametrize("dynamic", [False, True])
def test_onnx_runtime(
    layer: ExportModel, source: tuple[Tensor, Tensor], opset: int, dynamic: bool
) -> None:
    """Require real ONNX execution for aligned, unaligned, narrow, and singleton structures."""
    dimensions = {
        1: torch.export.Dim("height", min=1, max=64),
        2: torch.export.Dim("width", min=1, max=256),
    }
    shapes = (dimensions, dimensions) if dynamic else None
    with torch.no_grad():
        exported = torch.export.export(
            layer,
            source,
            dynamic_shapes=shapes,
            prefer_deferred_runtime_asserts_over_guards=True,
        )
        program = torch.onnx.export(exported, opset_version=opset, optimize=False)
        assert isinstance(program, torch.onnx.ONNXProgram)
        assert program.model.opset_imports[""] == opset
        runtime_shapes = [(1, 6, 12), (1, 1, 1), (1, 3, 2)] if dynamic else [(1, 5, 7)]
        for batch, height, width in runtime_shapes:
            runtime = (
                torch.randn(batch, height, width, 8),
                torch.randn(batch, height, width, 2) * 5,
            )
            expected = layer(*runtime)
            actual = program(*runtime)
            for value, reference in zip(actual, expected, strict=True):
                torch.testing.assert_close(value, reference)
