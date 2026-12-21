# Interactive documentation

The documentation website is maintained in `docs/site/`. It is a static HTML/CSS/ES
module site, with no runtime dependencies, build, analytics, external fonts, or CDN
requests. Existing Markdown guides and source examples remain the canonical API reference.

## Preview and validate

From the repository root:

```bash
uv run --no-project python -m http.server 8000 --directory docs/site
```

Open http://localhost:8000. The server is needed for ES module loading.
Use the existing Justfile for Python package checks; the website has its own independent
Node.js 24 checks:

```bash
node --check docs/site/app.js
node --test docs/site-tests/*.test.mjs
```

The CI workflow also exercises the sliders, reset and rendering with the Chrome already
provided by the Ubuntu runner. To run that smoke test locally on a machine with Chrome:

```bash
node docs/site-tests/browser-smoke.mjs
```

Set `CHROME_BIN` to select a different Chromium executable.

The math tests check synthetic demonstrations, not the PyTorch implementations.
Run `just check` for package tests and consult the compatibility guide for the limits of
CPU-only evidence.

## Publish on GitHub Pages

1. Merge the documentation PR.
2. In the repository's **Settings → Pages → Build and deployment**, select **GitHub Actions**
   as the source, if it is not already selected.
3. If the merge run has not deployed successfully, open **Actions → Documentation**,
   then run the workflow from `main`.

The default project site URL is https://red-eyed.github.io/stackformers/.
The workflow validates documentation changes on PRs but only publishes the `docs/site`
artifact from `main`. It can also be invoked manually.

See [GitHub's custom workflow guide](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages).
This does not alter the PyPI release process.

## Maintain the examples

The site makes a distinction between released/stable API examples and research previews.
When a research PR is merged and the feature is released, update its description, API
examples, implementation limits and links in the same documentation change.
Do not turn mathematical illustrations into claims about measured latency, accuracy or
GPU memory use. Link performance claims to repeatable benchmarks and their environment.
Keep simulated values and their units explicit, and update the matching numerical tests
when changing a demonstration's equations.
