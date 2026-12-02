"""Compose spatial stages with sandwich norms, Q/K normalization, and HardSwishGLU."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import nn

from stackformers import (
    CrossAttnPooling2d,
    Encoder,
    Encoder2d,
    HardSwishGLUConfig,
    NormalizedWindowCoordinates,
    PackedCrossAttentionConfig,
    PackedSelfAttentionConfig,
    PaddedTensor2d,
    RoPENDConfig,
    SandwichNormTransformerLayer,
    WindowEncoderStage2d,
    build_cross_attn,
    build_ff,
    build_pos_encoding,
    build_self_attn,
)

if TYPE_CHECKING:
    from jaxtyping import Float
    from torch import Tensor


class SpatialEncoderResult(NamedTuple):
    """Storage shapes produced by the same model on padded and packed spatial inputs."""

    padded_shape: tuple[int, ...]
    packed_shape: tuple[int, ...]


def build_stage(dim: int, heads: int, depth: int, window: tuple[int, int]) -> WindowEncoderStage2d:
    """Keep deliberate model choices in composition, outside the reusable stage adapter."""
    if dim <= 0 or heads <= 0 or dim % heads or depth <= 0:
        raise ValueError("require positive dim, heads, and depth, with dim divisible by heads")
    position = RoPENDConfig(
        dim_head=dim // heads,
        r_min=(1.0, 1.0),
        r_max=(float(max(2, window[0] - 1)), float(max(2, window[1] - 1))),
    )
    blocks = [
        SandwichNormTransformerLayer(
            self_attn=build_self_attn(
                PackedSelfAttentionConfig(
                    dim=dim, heads=heads, dim_head=dim // heads, qk_norm=True
                ),
                build_pos_encoding(position),
            ),
            ff=build_ff(HardSwishGLUConfig(dim=dim)),
            norm_attn_pre=nn.RMSNorm(dim),
            norm_attn_post=nn.RMSNorm(dim),
            norm_ff_pre=nn.RMSNorm(dim),
            norm_ff_post=nn.RMSNorm(dim),
        )
        for _ in range(depth)
    ]
    encoder = Encoder(blocks, final_norm=nn.Identity())
    return WindowEncoderStage2d(encoder, window, NormalizedWindowCoordinates(window))


def build_encoder() -> Encoder2d:
    """Compose independently prepared stages around a pure attention-pooling transition."""
    dim, window = 96, (4, 4)
    pooling_attention = build_cross_attn(
        PackedCrossAttentionConfig(dim=dim, heads=1, dim_head=dim, qk_norm=True),
        build_pos_encoding(RoPENDConfig(dim_head=dim, r_min=1.0, r_max=3.0)),
    )
    pooling = CrossAttnPooling2d(
        dim,
        window,
        output_window_size=(1, 2),
        attention=pooling_attention,
        coordinates=NormalizedWindowCoordinates(window),
    )
    return Encoder2d(
        [build_stage(dim, 4, 2, window), pooling, build_stage(dim, 4, 2, window)],
        final_norm=nn.RMSNorm(dim),
    )


def run_example() -> SpatialEncoderResult:
    """Process nonuniform physical coordinates without resizing ragged feature grids."""
    torch.manual_seed(0)
    grids: list[Float[Tensor, "height width d"]] = [torch.randn(8, width, 96) for width in (17, 23)]
    positions: list[Float[Tensor, "height width 2"]] = []
    for grid in grids:
        y, x = torch.meshgrid(
            torch.arange(grid.shape[0]), torch.arange(grid.shape[1]), indexing="ij"
        )
        positions.append(torch.stack((y.float(), x.float().square() / 10), dim=-1))
    source = PaddedTensor2d.from_list(grids, abs_positions=positions)
    model = build_encoder().eval()
    with torch.no_grad():
        padded = model(source)
        packed = model(source.to_packed())
    return SpatialEncoderResult(tuple(padded.x.shape), tuple(packed.x.shape))


if __name__ == "__main__":
    print(run_example())
