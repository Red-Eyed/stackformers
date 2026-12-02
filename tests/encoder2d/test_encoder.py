"""Resolution transitions, module registration, and record-preserving final normalization."""

from typing import overload

import pytest
import torch
from torch import nn

from stackformers import Encoder2d, PackedTensor2d, PaddedTensor2d
from stackformers.attention2d.sequence import materialize_spatial_mask
from tests.conftest import atol


def test_stage_composition(encoder: Encoder2d, source: PaddedTensor2d) -> None:
    """Pooling between residual stages changes resolution while retaining physical geometry."""
    padded = encoder(source)
    packed = encoder(source.to_packed()).to_padded()
    assert padded.x.shape == (2, 3, 6, 8)
    assert padded.spatial_shapes.tolist() == [[3, 6], [2, 4]]
    tol = atol(source.x.dtype)
    torch.testing.assert_close(padded.x, packed.x, atol=tol, rtol=tol)
    valid = materialize_spatial_mask(padded)
    torch.testing.assert_close(padded.abs_positions[valid], packed.abs_positions[valid])
    assert torch.equal(padded.x[~valid], torch.zeros_like(padded.x[~valid]))


def test_module_registration(encoder: Encoder2d) -> None:
    """Registered stage modules expose their parameters and buffers to PyTorch."""
    names = dict(encoder.named_parameters())
    assert any(name.startswith("layer_0.self_attn.") for name in names)
    assert "layer_1.queries" in names
    assert "final_norm.weight" in names
    state = encoder.state_dict()
    assert "layer_1.query_positions._geometry_signature" in state
    encoder.load_state_dict(state)


@pytest.mark.parametrize("packed", [False, True])
def test_stage_replacement_changes_execution(
    encoder: Encoder2d, source: PaddedTensor2d, packed: bool
) -> None:
    """Replacing registered pooling must also remove downsampling from the executed model."""
    replacement = nn.Identity()
    encoder.set_submodule("layer_1", replacement)
    assert encoder.layers[1] is replacement
    assert "layer_1.queries" not in dict(encoder.named_parameters())
    input = source.to_packed() if packed else source
    result = encoder(input)
    assert result.x.shape == input.x.shape
    assert result.abs_positions is input.abs_positions
    assert result.spatial_shapes is input.spatial_shapes


@overload
def _shift_features(input: PaddedTensor2d) -> PaddedTensor2d:
    """Shift dense values without changing the spatial representation."""
    ...


@overload
def _shift_features(input: PackedTensor2d) -> PackedTensor2d:
    """Shift packed values without changing token order."""
    ...


def _shift_features(input: PaddedTensor2d | PackedTensor2d) -> PaddedTensor2d | PackedTensor2d:
    """Exercise stateless structural stages without introducing an nn.Module subclass."""
    return input._replace(x=input.x + 1)


@pytest.mark.parametrize("packed", [False, True])
def test_stateless_stage_is_replaceable(source: PaddedTensor2d, packed: bool) -> None:
    """Stateless callables use the same registered execution path as stateful modules."""
    encoder = Encoder2d([_shift_features], nn.Identity())
    input = source.to_packed() if packed else source
    valid = materialize_spatial_mask(source)
    shifted = encoder(input).to_padded()
    torch.testing.assert_close(shifted.x[valid], source.x[valid] + 1)
    encoder.set_submodule("layer_0", nn.Identity())
    replaced = encoder(input).to_padded()
    torch.testing.assert_close(replaced.x[valid], source.x[valid])


def test_checkpoint_geometry_mismatch(encoder: Encoder2d) -> None:
    """A changed built-in geometry revision must not silently load the same learned weights."""
    state = encoder.state_dict()
    key = "layer_1.query_positions._geometry_signature"
    state[key] = state[key].clone()
    state[key][1] += 1
    with pytest.raises(RuntimeError, match="geometry differs"):
        encoder.load_state_dict(state)
