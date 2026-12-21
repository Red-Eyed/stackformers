"""SwiGLU layout selection and discriminated JSON configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Literal

import pytest
from pydantic import BaseModel, Field, TypeAdapter
from torch import nn

from stackformers.feedforward.config import FeedForwardConfig, PackedSwiGLUConfig, SwiGLUConfig
from stackformers.feedforward.factory import build_ff
from stackformers.feedforward.packed_swiglu import PackedSwiGLU
from stackformers.feedforward.swiglu import SwiGLU

if TYPE_CHECKING:
    from stackformers.feedforward.protocols import FeedForward


class _IdentityConfig(BaseModel):
    """An application-owned config with a tag outside the built-in union."""

    kind: Literal["identity"] = "identity"

    def build(self) -> FeedForward:
        """Build the identity feed-forward module."""
        return nn.Identity()


@pytest.fixture(params=["separate", "packed"])
def config(request: pytest.FixtureRequest) -> SwiGLUConfig | PackedSwiGLUConfig:
    """Supply the two concrete configuration payloads at identical widths."""
    match request.param:
        case "separate":
            return SwiGLUConfig(dim=24)
        case "packed":
            return PackedSwiGLUConfig(dim=24)
        case _:
            pytest.fail("unknown SwiGLU test variant")


def test_swiglu_variant_roundtrip(config: SwiGLUConfig | PackedSwiGLUConfig) -> None:
    """The feed-forward enum dispatches from the saved concrete config variant."""
    restored = TypeAdapter(FeedForwardConfig).validate_json(config.model_dump_json())
    assert type(restored) is type(config)
    match config:
        case SwiGLUConfig():
            assert type(build_ff(restored)) is SwiGLU
        case PackedSwiGLUConfig():
            assert type(build_ff(restored)) is PackedSwiGLU


def test_conversion_config_variants() -> None:
    """The destination config describes the checkpoint layout after either transition."""
    packed = SwiGLU(SwiGLUConfig(dim=24)).to_packed()
    assert type(packed.config) is PackedSwiGLUConfig
    assert type(packed.unpack().config) is SwiGLUConfig


def test_build_application_config() -> None:
    """A caller-owned JSON union can pass a custom config to the public factory."""
    adapter = TypeAdapter(
        Annotated[FeedForwardConfig | _IdentityConfig, Field(discriminator="kind")]
    )
    config = adapter.validate_json('{"kind":"identity"}')
    assert isinstance(config, _IdentityConfig)
    assert isinstance(build_ff(config), nn.Identity)
