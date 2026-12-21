---
layout: doc
aside: false
description: PyTorch transformer components, tensor contracts, and experimental evidence for DNN researchers.
---

# Stackformers

Composable PyTorch transformers for deep neural network research. Encoder, decoder,
and cross-attention stacks compose explicit attention, positional encoding,
normalization, and feed-forward modules. Sequence records carry validity, sample
boundaries, and coordinates through those modules.

## Experimental comparisons

| Research question | What to vary | What to control or measure |
| --- | --- | --- |
| How does attention structure affect the model? | [Visibility and windows](./concepts/attention-masks.md), [query/K/V head grouping](./concepts/grouped-query-attention.md), or [positional encoding](./concepts/positional-encoding.md) | Record head width, parameter count, and the exact allowed query–key pairs. |
| How does a residual block respond to an operator substitution? | [Feed-forward activation](./concepts/feed-forward.md), [normalization](./concepts/normalization.md), or [norm placement](./concepts/norm-placement.md) | Hold the training budget and data pipeline fixed. Report hidden widths and parameter counts. |
| What does a change in execution layout cost? | [Padded and packed sequences](./concepts/sequence-packing.md) and [projection layouts](./concepts/projection-packing.md) | Use the same model weights and valid tokens. Check numerical agreement before timing conversions and the selected [backend](./concepts/attention-backends.md). |
| How does decoding scale with prefix length? | [Growing and fixed-capacity caches](./concepts/kv-cache.md) and [ONNX execution](./concepts/onnx-export.md) | Compare the same prefixes, projection dtype, and execution provider. Track cache capacity and valid length. |

## Implement and reproduce

Use the [API and configuration guide](./api-guide.md) to assemble a baseline.
The [Visual concept guide](./concepts/index.md) shows operator contracts through
worked tensor examples and interactive diagrams. Its [live walkthroughs](./concepts/index.md#live-walkthroughs)
each identify a control to change and a value to compare. The sidebar identifies
the spatial release candidate and features proposed in research PRs.

Consult [compatibility and evidence](./compatibility.md) for tests and their
hardware and runtime limits. The [research checklist](./research.md) covers
version pinning, checkpoint reconstruction, ablation reporting, and citation.
