import { defineConfig } from 'vitepress'

const repository = 'https://github.com/Red-Eyed/stackformers'
const docsDirectory = new URL(repository + '/blob/main/docs/')

export default defineConfig({
  title: 'Stackformers',
  description: 'Transformer operator contracts, ablation recipes, and runtime evidence for DNN researchers',
  base: '/stackformers/',
  markdown: {
    config(markdown) {
      const renderLink = markdown.renderer.rules.link_open
      markdown.renderer.rules.link_open = (tokens, index, options, env, renderer) => {
        const link = tokens[index]
        const href = link.attrGet('href')
        // Follow links that leave the published docs tree on GitHub.
        if (href && /^\.\.?\//.test(href) && typeof env.relativePath === 'string') {
          const source = new URL(env.relativePath, docsDirectory)
          const destination = new URL(href, source)
          if (!destination.href.startsWith(docsDirectory.href)) {
            link.attrSet('href', destination.href)
          }
        }
        return renderLink
          ? renderLink(tokens, index, options, env, renderer)
          : renderer.renderToken(tokens, index, options)
      }
    },
  },
  themeConfig: {
    nav: [
      { text: 'Experiments', link: '/research' },
      { text: 'Operators', link: '/concepts/' },
      { text: 'API reference', link: '/api-guide' },
    ],
    search: { provider: 'local' },
    socialLinks: [{ icon: 'github', link: repository }],
    sidebar: [
      {
        text: 'Experiments',
        items: [
          { text: 'Research overview', link: '/' },
          { text: 'Design and reproducibility', link: '/research' },
          { text: 'Compatibility and evidence', link: '/compatibility' },
        ],
      },
      {
        text: 'Model and tensor contracts',
        items: [
          { text: 'Operator index', link: '/concepts/' },
          { text: 'Model composition', link: '/concepts/composition' },
          { text: 'Tensor layout and packing', link: '/concepts/sequence-packing' },
          { text: 'Explicit token validity', link: '/concepts/validity' },
          { text: 'Projection packing', link: '/concepts/projection-packing' },
          { text: 'Dimension alignment', link: '/concepts/dimension-alignment' },
        ],
      },
      {
        text: 'Attention and position',
        items: [
          { text: 'Self-attention', link: '/concepts/self-attention' },
          { text: 'Cross-attention', link: '/concepts/cross-attention' },
          { text: 'Masks and windows', link: '/concepts/attention-masks' },
          { text: 'MHA, GQA, and MQA', link: '/concepts/grouped-query-attention' },
          { text: 'Positional encodings', link: '/concepts/positional-encoding' },
          { text: 'Relative distance bias', link: '/concepts/distance-bias' },
        ],
      },
      {
        text: 'Blocks and objectives',
        items: [
          { text: 'Feed-forward blocks', link: '/concepts/feed-forward' },
          { text: 'LayerNorm and RMSNorm', link: '/concepts/normalization' },
          { text: 'Normalization placement', link: '/concepts/norm-placement' },
          { text: 'Masked modeling', link: '/concepts/masked-modeling' },
        ],
      },
      {
        text: 'Execution and inference',
        items: [
          { text: 'Attention backends', link: '/concepts/attention-backends' },
          { text: 'KV cache', link: '/concepts/kv-cache' },
          { text: 'ONNX export', link: '/concepts/onnx-export' },
        ],
      },
      {
        text: 'Spatial release candidate',
        items: [
          { text: 'Packed 2D tensors', link: '/concepts/packed-spatial-tensors' },
          { text: 'Window attention', link: '/concepts/spatial-window-attention' },
          { text: 'Cross-attention pooling', link: '/concepts/spatial-pooling' },
          { text: 'Morton order', link: '/concepts/morton-order' },
        ],
      },
      {
        text: 'Research proposals',
        collapsed: true,
        items: [
          { text: 'DyT and Derf', link: '/concepts/dyt-derf' },
          { text: 'Directional RoPE', link: '/concepts/directional-rope' },
          { text: 'Attention sinks', link: '/concepts/attention-sinks' },
          { text: 'Output gates', link: '/concepts/output-gates' },
          { text: 'Attention residuals', link: '/concepts/attention-residuals' },
        ],
      },
      {
        text: 'Reference',
        items: [
          { text: 'API and configuration', link: '/api-guide' },
          { text: 'Architecture', link: '/architecture' },
          { text: 'Inference contracts', link: '/inference' },
        ],
      },
    ],
  },
})
