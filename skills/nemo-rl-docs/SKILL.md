---
name: nemo-rl-docs
license: Apache-2.0
description: "Use when adding or updating NeMo-RL documentation, choosing between Fern and Sphinx for a PR, updating documentation navigation, or reviewing docstrings."
when_to_use: Adding or updating documentation, adding or moving a Markdown page, updating Fern or Sphinx navigation, or reviewing docstrings.
---

# Documentation Conventions

## Choose the Documentation Tree

Use the PR's target branch to choose where to edit.

- **PRs targeting `main`** use Nightly Fern. Edit pages under `fern/versions/nightly/pages/`. When adding, renaming, moving, or removing a page, update the appropriate section of `fern/versions/nightly.yml`. CI rejects additions, edits, deletions, and renames that touch `docs/`, including renames out of that directory.
- **PRs targeting release branches** use Sphinx. Edit pages under `docs/`. When adding, renaming, moving, or removing a page, update the appropriate section of `docs/index.md`.

## Docstring Format

Use [Google style](https://google.github.io/styleguide/pyguide.html) docstrings for classes and functions. These are parseable by Sphinx.

For interfaces that may be used outside a file, prefer docstrings over comments. Comments should be reserved for code within a function or interfaces local to a file.

## Document New Features

Update the existing page that best fits the new feature. If none fits, add a page in the documentation tree for the target branch and update its navigation or index.

Documentation changes are **not required** for bug fixes or CI-related changes.
