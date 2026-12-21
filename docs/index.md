---
layout: home
hero:
  name: Stackformers
  text: Understand transformer operations one at a time
  tagline: Work through small tensors, inspect what each operation does, and try the same ideas in PyTorch.
  actions:
    - theme: brand
      text: Browse concepts
      link: /concepts/
    - theme: alt
      text: API and configuration
      link: /api-guide
features:
  - title: Sequence layout
    details: Compare padded rows with packed tokens and read the boundaries that keep samples separate.
    link: /concepts/sequence-packing
  - title: Attention
    details: Follow one query through score weighting, visibility, and shared key/value heads.
    link: /concepts/self-attention
  - title: Inference
    details: Step through cache writes and see which positions a decoder reads at each step.
    link: /concepts/kv-cache
---
