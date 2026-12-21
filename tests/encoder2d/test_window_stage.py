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
    RoPENDConfig,
    SandwichNormTransformerLayer,
    WindowEncoderStage2d,
    build_ff,
    build_pos_encoding,
    build_self_attn,
)
from stackformers.attention2d import sequence, windows
from stackformers.encoder2d import window_stage

if TYPE_CHECKING:
    from collections.abc import Callable

    from jaxtyping import Float
    from torch import Tensor

    from stackformers.attention2d.windows import PackedWindows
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


def test_metadata(stage: WindowEncoderStage2d, source: PackedTensor2d) -> None:
    """A prepared stage restores original token shape and metadata identity."""
    result = stage(source)
    assert result.x.shape == source.x.shape
    assert result.abs_positions is source.abs_positions
    assert result.grid_indices is source.grid_indices
    assert isinstance(stage, Encoder2dLike)


def test_one_preparation_per_call(
    stage: WindowEncoderStage2d, source: PackedTensor2d, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two blocks share one partition/frame, while subsequent calls prepare fresh input shapes."""
    partition = window_stage.partition_windows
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
        context: PackedTensor,
    ) -> tuple[PackedTensor, Callable[[PackedTensor], PackedTensor]]:
        """Count source-coordinate preparation, including for changed shapes."""
        frames.append(1)
        return prepare(context)

    monkeypatch.setattr(window_stage, "partition_windows", counted_partition)
    monkeypatch.setattr(stage.coordinates, "packed", counted_frame)
    first = stage(source)
    assert len(partitions) == len(frames) == 1
    changed = PackedTensor2d.from_list(
        [grid[:3] for grid in source.to_list()],
        abs_positions=[
            positions[:3] for positions in source._replace(x=source.abs_positions).to_list()
        ],
    )
    second = stage(changed)
    assert len(partitions) == len(frames) == 2
    assert second.x.shape[0] < first.x.shape[0]
    assert second.grid_indices is changed.grid_indices


def test_rejects_encoder_shape_change(source: PackedTensor2d) -> None:
    """An incompatible sequence encoder cannot silently broadcast into the spatial inverse."""

    def wrong_width(input: SequenceInput) -> Float[Tensor, "*tokens one"]:
        """Violate the shape-preserving encoder contract without changing token count."""
        return input.x[..., :1]

    stage = WindowEncoderStage2d(wrong_width, (2, 3), NormalizedWindowCoordinates((2, 3)))
    input = source
    with pytest.raises(ValueError, match="preserve token count and channel width"):
        stage(input)


def test_prepared_stage_does_not_repack(
    stage: WindowEncoderStage2d, source: PackedTensor2d, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All injected blocks share prepared buffers without invoking packing or unpacking."""
    prepared = source._for_window((2, 3))

    def reject_conversion(*args: object, **kwargs: object) -> Tensor:
        """Fail if a stage attempts to change the existing rectangular storage order."""
        pytest.fail("stage converted prepared window storage")

    for module in (sequence, windows):
        monkeypatch.setattr(module, "pack_grid", reject_conversion)
        monkeypatch.setattr(module, "unpack_grid", reject_conversion)
    output = stage(prepared)
    assert output.window_size == prepared.window_size
    assert output.abs_positions is prepared.abs_positions
    assert output.grid_indices is prepared.grid_indices
