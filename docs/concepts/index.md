# Visual concept guide

Use [model composition](./composition.md) to locate an operation in the model.
Each topic pairs a small tensor example or visualization with a public API call and
notes for comparison. For a protocol covering an entire experiment, start with
[experiment design and reproducibility](../research.md).

## Live walkthroughs

| Start with | Change on screen | Point out |
| --- | --- | --- |
| [Sequence packing](./sequence-packing.md) | Increase sequence B from one token to three. | The valid-token count rises and the start of sequence C moves in the flat buffer. |
| [Attention visibility](./attention-masks.md) | Switch from causal to bidirectional with five valid keys. | The visible pairs increase from 15 to 25 while the matrix shape stays the same. |
| [LayerNorm and RMSNorm](./normalization.md) | Add a shared offset to every input channel. | The centered output stays the same and the RMS-normalized output changes. |
| [KV caching](./kv-cache.md) | Decode twice, then switch from fixed capacity to growing. | Two slots remain valid while the number of allocated slots changes. |
| [Spatial pooling](./spatial-pooling.md) | Give each source window two query columns instead of one. | The toy output grows from 2 × 2 to 2 × 4. The source windows stay the same. |

## Model operators

| Operator | Experimental axis |
| --- | --- |
| [Self-attention](./self-attention.md) and [cross-attention](./cross-attention.md) | Choice of query and context, with score and output axes kept explicit |
| [Masks and windows](./attention-masks.md) | Visibility with fixed projections and input tokens |
| [MHA, GQA, and MQA](./grouped-query-attention.md) | Query-to-K/V grouping, accounting for projection parameters and cache width |
| [Positional encoding](./positional-encoding.md) and [distance bias](./distance-bias.md) | Coordinate units, displacement, and geometric invariance |
| [Directional RoPE](./directional-rope.md) | Axial or learnable Compass frequencies, with fixed input geometry |
| [Feed-forward](./feed-forward.md), [normalization](./normalization.md), and [placement](./norm-placement.md) | Activation and residual topology, accounting for hidden widths and parameters |
| [Masked modeling](./masked-modeling.md) | Masking policy and loss head, accounting for the additional encoder pass |

## Tensor layouts and execution

| Contract | Experimental axis |
| --- | --- |
| [Sequence packing](./sequence-packing.md) and [validity](./validity.md) | Same valid features, coordinates, and sample boundaries |
| [Projection packing](./projection-packing.md) and [dimension alignment](./dimension-alignment.md) | Weight conversion versus a change in parameter geometry |
| [Attention backend](./attention-backends.md) | Runtime dispatch, including fallback and intermediate allocations |
| [KV cache](./kv-cache.md) and [ONNX export](./onnx-export.md) | Cache ownership, sequence length, processing stage, and runtime provider |

## Release candidates and proposals

The spatial release candidate contains [packed grids](./packed-spatial-tensors.md),
[window attention](./spatial-window-attention.md), [cross-attention pooling](./spatial-pooling.md),
and [Morton order](./morton-order.md). Each page links to the source commit it describes.

[DyT and Derf](./dyt-derf.md), [attention sinks](./attention-sinks.md),
[output gates](./output-gates.md), and
[attention residuals](./attention-residuals.md) are proposal pages. Their diagrams
illustrate operations, and the linked PRs track implementation and validation.
