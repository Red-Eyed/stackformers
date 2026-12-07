"""Resolution transitions, module registration, and record-preserving final normalization."""

import pytest
import torch
from jaxtyping import Shaped
from torch import Tensor, nn

from stackformers import (
    CrossAttnPooling2d,
    Encoder2d,
    NormalizedWindowCoordinates,
    PackedTensor2d,
    WindowSelfAttention2d,
)
from stackformers.attention2d import sequence, windows


def test_stage_composition(encoder: Encoder2d, source: PackedTensor2d) -> None:
    """Pooling between residual stages changes resolution while retaining absolute geometry."""
    result = encoder(source)
    assert result.to_padded().shape == (2, 3, 6, 8)
    assert result.spatial_shapes.tolist() == [[3, 6], [3, 6]]
    assert result.cu_seqlens.tolist() == [0, 18, 36]
    assert torch.isfinite(result.x).all()


def test_module_registration(encoder: Encoder2d) -> None:
    """Registered stage modules expose their parameters and buffers to PyTorch."""
    names = dict(encoder.named_parameters())
    assert any(name.startswith("layer_0.self_attn.") for name in names)
    assert "layer_1.queries" in names
    assert "final_norm.weight" in names
    state = encoder.state_dict()
    assert "layer_1.query_positions.regions" in dict(encoder.named_buffers())
    encoder.load_state_dict(state)


def test_stage_replacement_changes_execution(encoder: Encoder2d, source: PackedTensor2d) -> None:
    """Replacing registered pooling must also remove downsampling from the executed model."""
    replacement = nn.Identity()
    encoder.set_submodule("layer_1", replacement)
    assert encoder.layers[1] is replacement
    assert "layer_1.queries" not in dict(encoder.named_parameters())
    input = source
    result = encoder(input)
    assert result.x.shape == input.x.shape
    assert result.abs_positions is input.abs_positions
    assert result.spatial_shapes is input.spatial_shapes


def _shift_features(input: PackedTensor2d) -> PackedTensor2d:
    """Exercise stateless structural stages without introducing an nn.Module subclass."""
    return input._replace(x=input.x + 1)


def test_stateless_stage_is_replaceable(source: PackedTensor2d) -> None:
    """Stateless callables use the same registered execution path as stateful modules."""
    encoder = Encoder2d([_shift_features], nn.Identity())
    input = source
    shifted = encoder(input)
    torch.testing.assert_close(shifted.x, source.x + 1)
    encoder.set_submodule("layer_0", nn.Identity())
    replaced = encoder(input)
    torch.testing.assert_close(replaced.x, source.x)


def test_prepared_encoder_does_not_repack(
    encoder: Encoder2d, source: PackedTensor2d, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Residual blocks, pooling, and final norm retain prepared feature order."""
    prepared = source._for_window((2, 3))
    pack = windows.pack_grid

    def check_metadata_only(
        grid: Shaped[Tensor, "height width d"], window: tuple[int, int]
    ) -> Shaped[Tensor, "nt d"]:
        """Allow new integer topology metadata while rejecting feature or position repacking."""
        assert not grid.is_floating_point(), "encoder repacked feature or position storage"
        return pack(grid, window)

    def reject_unpack(*args: object, **kwargs: object) -> Tensor:
        """Reject conversion back into spatial grids during prepared encoder execution."""
        pytest.fail("encoder unpacked prepared storage")

    monkeypatch.setattr(sequence, "pack_grid", check_metadata_only)
    monkeypatch.setattr(windows, "pack_grid", check_metadata_only)
    monkeypatch.setattr(sequence, "unpack_grid", reject_unpack)
    monkeypatch.setattr(windows, "unpack_grid", reject_unpack)
    output = encoder(prepared)
    assert output.window_size == (1, 2)
    assert output.grid_shapes == ((3, 6), (3, 6))


@pytest.fixture
def morton_stages(
    device: torch.device,
) -> tuple[
    WindowSelfAttention2d,
    CrossAttnPooling2d,
    WindowSelfAttention2d,
    CrossAttnPooling2d,
    WindowSelfAttention2d,
]:
    """Construct two successive single-query pools with nested non-square windows."""

    def attention(window: tuple[int, int]) -> WindowSelfAttention2d:
        """Give each attention stage its own learned weights and local position frame."""
        return WindowSelfAttention2d(8, window, 1, coordinates=NormalizedWindowCoordinates(window))

    stages = (
        attention((4, 6)),
        CrossAttnPooling2d(8, (2, 3), (1, 1)),
        attention((4, 4)),
        CrossAttnPooling2d(8, (2, 2), (1, 1)),
        attention((4, 4)),
    )
    for stage in stages:
        stage.to(device=device)
    return stages


def test_morton_matches_independent_stages(
    morton_stages: tuple[
        WindowSelfAttention2d,
        CrossAttnPooling2d,
        WindowSelfAttention2d,
        CrossAttnPooling2d,
        WindowSelfAttention2d,
    ],
    device: torch.device,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Share one layout and preserve values, coordinates, extents and gradients across pools."""
    grids = [torch.randn(h, w, 8, device=device, requires_grad=True) for h, w in ((17, 29), (5, 7))]
    points = [torch.randn(*grid.shape[:2], 2, device=device) for grid in grids]
    source = PackedTensor2d.from_list(grids, abs_positions=points)
    expected = source
    for stage in morton_stages:
        expected = stage(expected)
    model = Encoder2d(morton_stages, nn.Identity())
    assert model._morton_order is not None

    prepare = PackedTensor2d._for_window

    def reject_local_pack(input: PackedTensor2d, window: tuple[int, int]) -> PackedTensor2d:
        """Catch any per-stage feature packing after entering the Morton route."""
        assert input is source and window == (1, 1)
        prepared = prepare(input, window)
        assert prepared is input
        return prepared

    monkeypatch.setattr(PackedTensor2d, "_for_window", reject_local_pack)
    actual = model(source)
    assert actual.grid_shapes == expected.grid_shapes
    torch.testing.assert_close(
        actual.with_features(actual.abs_positions).to_padded(),
        expected.with_features(expected.abs_positions).to_padded(),
    )
    actual_data = actual.to_padded()
    expected_data = expected.to_padded()
    torch.testing.assert_close(actual_data, expected_data)
    weights = torch.randn_like(actual_data)
    inputs = (*grids, *model.parameters())
    actual_grads = torch.autograd.grad((actual_data * weights).sum(), inputs, retain_graph=True)
    expected_grads = torch.autograd.grad((expected_data * weights).sum(), inputs)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)
