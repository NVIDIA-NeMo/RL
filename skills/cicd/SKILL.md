---
name: cicd
description: CI/CD reference for NeMo-RL. Covers GitHub Actions pipeline structure, CI triggering via /ok to test and /nightly-ci, and CI failure investigation.
when_to_use: Investigating a CI failure; understanding the pipeline structure; triggering CI; re-running CI; 'CI is red', 'how do I trigger CI', '/ok to test', 'nightly CI', '/nightly-ci', 'PR workflow', 'where are the logs', 'CI did not run', 'copy-pr-bot', 're-run', 'rerun', 'retry CI', 'flaky test'.
---

# CI/CD Guide

---

## How CI Works

NeMo-RL CI runs on GitHub Actions. Workflows live in `.github/workflows/`.

The main test workflow triggers on pushes to `pull-request/<number>` branches.
These branches are created automatically by **copy-pr-bot** when a contributor pushes to their fork and the PR receives a trust signal:
- The commit is GPG-signed by a maintainer, **or**
- A maintainer posts `/ok to test <full-sha>` as a PR comment.

---

## Triggering CI

After pushing a new commit to your PR, trigger CI with:

```
/ok to test <full-commit-sha>
```

Use `git rev-parse HEAD` (not the short form) to get the full SHA.

> **Re-triggering after new commits**: each `/ok to test <sha>` is specific to that SHA. After pushing additional commits, post a new comment with the updated SHA.

### Nightly CI with `/nightly-ci`

Members of the `automation` or `rl_autobot_approvers` GitHub teams can comment `/nightly-ci test-case=<test>` to run NVIDIA's nightly CI and build the RL image from the PR head. Fork PRs first need `/ok to test <full-sha>` vetting and a copy-pr-bot mirror matching that head.

With `run_as: requester`, the pipeline runs as the commenter. NVIDIA employees must enroll once as described in the internal Autobot `/nightly-ci` docs; unenrolled requests receive a neutral check. See [the CI/CD guide](../../docs/ci-cd.md#nightly-ci-with-nightly-ci) for settings and the `Autobot nightly CI` check. A new push supersedes the run without cancelling the running pipeline.

---

## CI Labels

Every PR **must** have exactly one `CI:*` label — the quality-check job stays red until one is attached. A bot sets it (see below). Labels control which test tier runs and whether a new container image is built.

| Label | What runs | Container |
|-------|-----------|-----------|
| `CI:docs` | Lint + Sphinx docs build only | None (no GPU) |
| `CI:Lfast` | Fast test subset | Reuses main container (PRs to a release branch such as `r0.8.0` reuse that branch's container, published only by pushes to that branch after merges) |
| `CI:L0` | Unit tests + docs + lint | Builds new image |
| `CI:L1` | L0 + functional tests | Builds new image |
| `CI:L2` | Same as L1 today (plan to add convergence tests) | Builds new image |
| `Skip CICD` | Nothing (skips all tests) | — |

**Default on merge group / push to main**: L1.

**The label is set automatically.** The `Set CI label` workflow (`.github/scripts/ci_label.py`) picks it from the changed files on every push, first match wins:

| Changed files | Label |
|---------------|-------|
| Any `pyproject.toml`, `uv.lock`, `Dockerfile*`, `docker/**.sh`, `docker/**.py` or `3rdparty/**` | `CI:L1` |
| Only `*.md`, `docs/**`, Fern pages, page images and navigation (`fern/versions/*.yml`, `fern/versions/*/pages/**`), `skills/**`, or `.github/**` files the main CI run doesn't read | `CI:docs` |
| Anything else | `CI:Lfast` |

These `.github/` files feed the main CI run, so they still mean `CI:Lfast`: `workflows/cicd-main.yml`, `workflows/_build_container.yml`, `actions/test-template/*`, `scripts/plan-tests.sh`, `scripts/checkout-megatron-lm-commit.sh`, `scripts/install-megatron-lock-artifact.sh` and `scripts/known-flake-patterns.txt`.

The Fern adapter script `fern/legacy-api-fragments.js` and the site config `fern/docs.yml` also mean `CI:Lfast`.

Only repo maintainers (admin or maintain role) can change it, for example to `CI:L1` for a broad core change, or add `Skip CICD`. A label anyone else sets is replaced, and the bot says so in one PR comment. A maintainer's label stays until a push changes the bot's own pick. Agents: do not set or change `CI:*` labels on PRs to `main`. Release branches have no label bot, so `cp-to-release` still copies the original PR's label.

---

## CI Failure Investigation

```bash
# List recent workflow runs for the PR
gh run list --repo NVIDIA-NeMo/RL --branch "pull-request/<pr-number>"

# View failing run summary
gh run view <run-id> --repo NVIDIA-NeMo/RL

# Stream failing job output
gh run view <run-id> --repo NVIDIA-NeMo/RL --log-failed
```

Common failure patterns:

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| CI never starts | No trust signal or copy-pr-bot not triggered | Post `/ok to test <sha>` |
| `semantic-pull-request` fails | PR title doesn't follow Conventional Commits | Fix PR title; see `contributing` skill |
| Linting fails | Style violation | Run `uv run ruff check --fix . && uv run ruff format .` |
| Unit test failure | Code regression or missing dependency | Reproduce locally; see `testing` skill |
| `CPU config checks` fails (on a PR, the rest of the run is cancelled) | A recipe config, test-suite list or weekly GPU-hour budget check failed (`tests/unit/test_recipes_and_test_suites.py`, `tests/unit/test_config_validation.py`) | For `test_suite_weekly_gpu_hours_within_budget`, check the affected nightly, release or performance entry in `SUITE_BUDGETS` for H100 or GB200 using the [weekly budget formula](../review-pr-team/references/details/weekly-gpu-hour-budgets.md). Reproduce on Linux (the lockfile has no macOS wheels) with `cd tests && RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} uv run --group test pytest unit/test_recipes_and_test_suites.py unit/test_config_validation.py`; the job runs on a GitHub-hosted CPU runner with these two variables set |

---

## Re-running CI

To retry a failed run on the **same commit**, re-run only the failed jobs:

```bash
gh run rerun <run-id> --failed --repo NVIDIA-NeMo/RL
```

In the UI this is **Re-run jobs → Re-run failed jobs**. It keeps every job that already passed and also re-runs jobs that were cancelled or skipped because of a failed job, including a run cancelled by a failing `CPU config checks` job.

Rules for agents:

- **Never run `gh run rerun <run-id>` without `--failed`**, and never suggest **Re-run all jobs**. A full re-run repeats every GPU job on a commit that already passed most of them.
- **Read the failure first** (`gh run view <run-id> --log-failed`). Re-run only when the failure is unrelated to the change: a known flaky test, a download or network error, a runner or container problem.
- **If the failure comes from the change, fix it and push.** A new commit needs a new `/ok to test <full-sha>` comment; do not re-run the old commit.
- **Do not push empty commits** to re-trigger CI; use `--failed` on the existing run.

