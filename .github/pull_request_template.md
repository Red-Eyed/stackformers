## Problem and resulting behavior

Describe the concrete problem and how this change affects users.

## Validation

List the checks run and their results. For behavior changes, include relevant numerical,
shape, or compatibility coverage. For documentation changes, verify examples and links.

## Compatibility and documentation

Describe migration requirements, configuration/checkpoint changes, and affected guides.
For performance claims, include reproducible measurements and the tested environment.

## PR checklist

Complete the checks that apply to this change.

- [ ] Update `CHANGELOG.md` for user-facing changes, including changes to supported
  dependencies and any upgrade impact.
- [ ] Follow the [versioning rules](https://github.com/Red-Eyed/stackformers/blob/main/AGENTS.md#versioning)
  and verify that the changelog and installed package agree on the version. For dependency
  changes, check the lockfile and wheel metadata.
- [ ] Update the affected API docs, public site pages, and compatibility guidance. Run new
  or changed examples and check their links.
- [ ] For paper-based implementations, cite the relevant equations or algorithms, explain
  how the code evaluates them and where it differs, and test against an independent
  numerical reference.
