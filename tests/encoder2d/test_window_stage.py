"""Prepared spatial partitions shared across existing one-dimensional transformer blocks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from torch import nn

from stackformers import (
    Encoder,
    Encoder2dLike,
    HardSwishGLUConfig,
    NormalizedWindowCoordinates,
    PackedSelfAttentionConfig,
    PackedTensor2d,
    PaddedTensor2d,
    RoPENDConfig,
    SandwichNormTransformerLayer,
    WindowEncoderStage2d,
    build_ff,
    build_pos_encoding,
    build_self_attn,
)
from stackformers.attention2d.sequence import materialize_spatial_mask
from stackformers.encoder2d import window_stage
from tests.conftest import atol

if TYPE_CHECKING:
    from collections.abc import Callable

    from jaxtyping import Float, Int
    from torch import Tensor

    from stackformers.attention2d.packed_windows import PackedWindows
    from stackformers.sequence import PackedTensor, SequenceInput


@pytest.fixture
def stage(device_dtype: tuple[torch.device, torch.dtype]) -> WindowEncoderStage2d:
    """Use two independent sandwich blocks with Q/K normalization and HardSwishGLU."""
    blocks = [
        SandwichNormTransformerLayer(
            build_self_attn(
                PackedSelfAttentionConfig(dim=8, heads=1, dim_head=8, qk_norm=True),
                build_pos_encoding(RoPENDConfig(dim_head=8, r_min=1.0, r_max=2.0)),
            ),
            build_ff(HardSwishGLUConfig(dim=8)),
            nn.RMSNorm(8),
            nn.RMSNorm(8),
            nn.RMSNorm(8),
            nn.RMSNorm(8),
        )
        for _ in range(2)
    ]
    result = WindowEncoderStage2d(
        Encoder(blocks, nn.Identity()), (2, 3), NormalizedWindowCoordinates((2, 3))
    )
    device, dtype = device_dtype
    return result.to(device=device, dtype=dtype)


def test_layout_parity(stage: WindowEncoderStage2d, source: PaddedTensor2d) -> None:
    """Sandwich stages agree across layouts and retain their original physical metadata."""
    padded = stage(source)
    packed_input = source.to_packed()
    packed = stage(packed_input)
    tol = atol(source.x.dtype)
    torch.testing.assert_close(padded.x, packed.to_padded().x, atol=tol, rtol=tol)
    assert padded.abs_positions is source.abs_positions
    assert padded.mask is source.mask
    assert packed.abs_positions is packed_input.abs_positions
    assert packed.grid_indices is packed_input.grid_indices
    invalid = ~materialize_spatial_mask(source)
    assert torch.equal(padded.x[invalid], torch.zeros_like(padded.x[invalid]))
    assert isinstance(stage, Encoder2dLike)


def test_one_preparation_per_call(
    stage: WindowEncoderStage2d, source: PaddedTensor2d, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two blocks share one partition/frame, while subsequent calls prepare fresh input validity."""
    partition = window_stage.partition_packed_windows
    prepare = stage.coordinates.packed
    partitions: list[int] = []
    frames: list[int] = []

    def counted_partition(
        input: PackedTensor2d,
        window: tuple[int, int],
        output_window: tuple[int, int],
        *,
        crop: bool,
    ) -> PackedWindows:
        """Count complete spatial preparations independently of encoder depth."""
        partitions.append(1)
        return partition(input, window, output_window, crop=crop)

    def counted_frame(
        context: PackedTensor, slots: Int[Tensor, "nt"]
    ) -> tuple[PackedTensor, Callable[[PackedTensor], PackedTensor]]:
        """Count source-coordinate preparation, including for changed validity."""
        frames.append(1)
        return prepare(context, slots)

    monkeypatch.setattr(window_stage, "partition_packed_windows", counted_partition)
    monkeypatch.setattr(stage.coordinates, "packed", counted_frame)
    first = stage(source.to_packed())
    assert len(partitions) == len(frames) == 1
    valid = materialize_spatial_mask(source).clone()
    valid[:, 0] = False
    changed = source._replace(mask=valid).to_packed()
    second = stage(changed)
    assert len(partitions) == len(frames) == 2
    assert second.x.shape[0] < first.x.shape[0]
    assert second.grid_indices is changed.grid_indices


@pytest.mark.parametrize("packed", [False, True])
def test_rejects_encoder_shape_change(source: PaddedTensor2d, packed: bool) -> None:
    """An incompatible sequence encoder cannot silently broadcast into the spatial inverse."""

    def wrong_width(input: SequenceInput) -> Float[Tensor, "*tokens one"]:
        """Violate the shape-preserving encoder contract without changing token count."""
        return input.x[..., :1]

    stage = WindowEncoderStage2d(wrong_width, (2, 3), NormalizedWindowCoordinates((2, 3)))
    input = source.to_packed() if packed else source
    with pytest.raises(ValueError, match="preserve token count and channel width"):
        stage(input)
