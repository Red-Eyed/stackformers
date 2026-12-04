"""Resolution transitions, module registration, and record-preserving final normalization."""

import pytest
import torch
from torch import nn

from stackformers import Encoder2d, PackedTensor2d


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
    assert "layer_1.query_positions._geometry_signature" in state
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


def test_checkpoint_geometry_mismatch(encoder: Encoder2d) -> None:
    """A changed built-in geometry revision must not silently load the same learned weights."""
    state = encoder.state_dict()
    key = "layer_1.query_positions._geometry_signature"
    state[key] = state[key].clone()
    state[key][1] += 1
    with pytest.raises(RuntimeError, match="geometry differs"):
        encoder.load_state_dict(state)
