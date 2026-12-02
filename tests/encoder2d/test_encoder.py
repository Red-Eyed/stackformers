"""Resolution transitions, module registration, and record-preserving final normalization."""

import pytest
import torch

from stackformers import Encoder2d, PaddedTensor2d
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
    """Tuple-held stage modules still expose their parameters and buffers to PyTorch."""
    names = dict(encoder.named_parameters())
    assert any(name.startswith("layer_0.self_attn.") for name in names)
    assert "layer_1.queries" in names
    assert "final_norm.weight" in names
    state = encoder.state_dict()
    assert "layer_1.query_positions._geometry_signature" in state
    encoder.load_state_dict(state)


def test_checkpoint_geometry_mismatch(encoder: Encoder2d) -> None:
    """A changed built-in geometry revision must not silently load the same learned weights."""
    state = encoder.state_dict()
    key = "layer_1.query_positions._geometry_signature"
    state[key] = state[key].clone()
    state[key][1] += 1
    with pytest.raises(RuntimeError, match="geometry differs"):
        encoder.load_state_dict(state)
