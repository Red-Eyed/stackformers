# Visual concept guide

Start with [model composition](./composition.md) to see how Stackformers assembles layers.
Use [the API guide](../api-guide.md) for configuration and end-to-end examples.

| Topic | What the visualizations show |
| --- | --- |
| [Tensor layout](./sequence-packing.md) and [projection packing](./projection-packing.md) | Which tokens or weight matrices share storage, and which boundaries still matter |
| [Explicit token validity](./validity.md) and [dimension alignment](./dimension-alignment.md) | When a mask is required and which internal parameter widths change |
| [Self-attention](./self-attention.md), [cross-attention](./cross-attention.md), and [masks](./attention-masks.md) | Where queries, keys, and values come from, and which pairs can interact |
| [Grouped-query attention](./grouped-query-attention.md) and [backends](./attention-backends.md) | How query heads share K/V heads and how a packed call can fall back to padded execution |
| [Position](./positional-encoding.md) and [distance bias](./distance-bias.md) | How direction, distance, and coordinate scales affect scores |
| [Feed-forward](./feed-forward.md), [normalization](./normalization.md), and [norm placement](./norm-placement.md) | How one token is transformed and where normalization sits in a residual branch |
| [Masked modeling](./masked-modeling.md) | Which inputs each encoder pass sees and which tokens contribute to reconstruction |
| [KV cache](./kv-cache.md) and [ONNX export](./onnx-export.md) | Which slots are appended and read, and where runtime and validation boundaries sit |

[Packed grids](./packed-spatial-tensors.md), [2D windows](./spatial-window-attention.md),
[pooling](./spatial-pooling.md), and [Morton order](./morton-order.md) describe the spatial release candidate.
The research pages describe proposals and link to their implementation PRs.
