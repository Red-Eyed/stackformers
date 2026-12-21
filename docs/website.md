# Interactive documentation

The site renders the Markdown in `docs/` with VitePress. Concept pages live in
`docs/concepts/` alongside Vue components and TypeScript math. GitHub Pages serves
the generated static files under `/stackformers/`.

## Preview and validate

From the repository root, use Node.js 24 or newer.

```bash
npm --prefix docs ci
npm --prefix docs run dev
```

Open the URL printed by VitePress. To validate the production build:

```bash
npm --prefix docs run typecheck
npm --prefix docs test
npm --prefix docs run build
npm --prefix docs run test:browser
```

The browser smoke test uses installed Google Chrome. Set `CHROME_BIN` to a
specific Chrome or Chromium executable. It serves the built artifact over a
local HTTP socket with the same base path as Pages. Math tests cover the
illustrative frontend calculations. The [compatibility guide](compatibility.md)
links the evidence for PyTorch and ONNX behavior.

## Add or update a page

1. Add a Markdown page in `concepts/` with the smallest input that exposes the
   behavior, the resulting tensor shapes, and a runnable example or source
   example command.
2. Embed a visualization near the example. Use a step diagram for a fixed data
   flow. For an interactive view, keep state in its Vue component and extract
   numerical functions when they warrant standalone tests.
3. Link the page from the concept index and `.vitepress/config.ts`. Link API
   details from the guide or source where those contracts are maintained.

Label release-candidate and proposal pages with their source branches or PRs.
When an operation ships, update its example against that version and move the
page into the applicable sidebar group.

## Publish

The Documentation workflow runs on docs PRs. On `main` it builds and deploys
`docs/.vitepress/dist`. In **Settings → Pages → Build and deployment**, select
**GitHub Actions** as the source. The workflow can also be dispatched manually
from `main`. The project URL is [red-eyed.github.io/stackformers](https://red-eyed.github.io/stackformers/).
