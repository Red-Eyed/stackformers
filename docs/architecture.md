# Stackformers architecture

## Composition

Users either assemble an encoder or decoder from injected modules or build a preset from a
Pydantic config. Pydantic selects concrete config variants when reading JSON. The factories
accept structural config protocols and supply collaborators to each config's `build()` method.
The assembled layers call structural protocols for attention, feed-forward computation, and
normalization. This lets a component change within its own execution and configuration
boundaries while presets keep the same wiring.

To add a configurable variant, follow the owning module's README. A feed-forward change, for
example, starts at the implementation and its discriminated config, then continues to the
preset tests that construct and serialize that config. Import contracts are exercised at the
package root. [Preset composition](../stackformers/presets/README.md) ·
[Feed-forward variants](../stackformers/feedforward/README.md) ·
[Public API tests](../tests/test_public_api.py)

## Sequence representation and execution

The 1D stacks pass `PaddedTensor` or `PackedTensor` records through their layers. Padded records
carry dense features, validity, and positions. Packed records carry flat features, cumulative
sequence boundaries, and positions. Attention interprets those boundaries and selects the
execution backend. Packed attention can use PyTorch's variable-length kernel when eligible or
scatter to a padded scaled dot-product attention call and gather the result. This fallback
preserves the caller's packed layout. [Tensor batches](api-guide.md#tensor-batches-and-conversions) ·
[Attention dispatch](../stackformers/attention/README.md#design)

Packing sequences and packing projection weights are independent. Sequence conversion changes
the tensor record. Projection conversion changes how a module stores and applies Q/K/V or
feed-forward weights. Inspect `packing.py` and the checkpoint round-trip tests if a change
affects parameter names, registered children, or the config saved with a preset.
[Projection conversion](api-guide.md#convert-projection-layouts) ·
[Packing tests](../tests/test_packing.py)

## Spatial execution

`PackedTensor2d` carries rectangular grid topology and absolute positions with flat features.
Spatial attention groups grid slots into contiguous windows and calls 1D attention. `Encoder2d`
can prepare a shared Morton order for compatible schedules so multiple stages reuse the packed
layout. Window pooling changes spatial resolution between residual blocks.
[Spatial windows](../stackformers/attention2d/README.md#rectangles-and-alignment) ·
[Shared Morton order](../stackformers/encoder2d/README.md#shared-morton-order)

## Decoder and export paths

The ordinary decoder runs the model equations on the supplied target and optional context.
Cached decoding composes the same supported decoder layers with adapters that own cache
admission and updates. Use the tests for the strategy whose state or export contract changes.

| Strategy | Entry point | Evidence |
| --- | --- | --- |
| Growing cache | [Decoder cache adapter](../stackformers/decoder_cache.py) | [Cache integration tests](../tests/test_decoder_cache.py) and [ONNX Runtime example test](../tests/test_encoder_decoder_example.py) |
| All-valid per-layer cache | [All-valid adapter](../stackformers/all_valid_decoder.py) | [All-valid tests](../tests/test_all_valid_decoder.py) |
| Fixed-capacity cache | [Preallocated adapter](../stackformers/preallocated_decoder.py) | [Preallocated tests](../tests/test_preallocated_decoder.py) |

Read the [inference contracts](inference.md) before changing validity, ownership, opset, or
binding assumptions. Check [compatibility evidence](compatibility.md) for the devices and
shapes exercised.
