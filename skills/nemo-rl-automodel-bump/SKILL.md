---
name: nemo-rl-automodel-bump
description: Bump NeMo-RL's Automodel submodule to a given commit, fork-first and validated locally before CI. Covers the step gates, the fork branch and submodule pointer, the impact analysis and NeMo-RL migration, the local test rounds on GPU nodes (unit, functional, nightly recipes), failure triage with fixes in NeMo-RL or on the Automodel fork branch, the bump report, and the draft PR with CI.
when_to_use: Bumping or upgrading Automodel in NeMo-RL, moving the Automodel submodule pointer, testing NeMo-RL against a new Automodel commit or release, or fixing nemo_automodel import and API errors after a bump. Not for Megatron-Bridge, Gym, or TRT-LLM submodule bumps, and not for PyPI dependencies not driven by Automodel.
---

# Bump Automodel (fork first, validate locally, then CI)

**Goal:** Given a single Automodel target commit (full SHA, tag, or branch tip), produce a draft NeMo-RL PR labeled `CI:L1` whose submodule points to a branch on the user's Automodel fork. That branch contains the target commit plus any Automodel fixes required by the bump, and the PR includes local test evidence along with a green CI run on its head SHA. The workflow front-loads fast local validation rounds so that CI—which takes hours per run—only confirms what has already passed.

## Scope

This PR is strictly a bump and nothing more. A previous bump lost its initial design—and several weeks—to changes that drifted beyond these boundaries.

- **Only the bump.** Adjacent improvements that the new Automodel enables or makes tempting (enabling a new feature, reworking a neighboring code path, or general cleanup) do not belong in this PR. List them in the report as follow-ups for a separate PR.
- **Keep unchanged paths on their existing logic.** Where Automodel's behavior has not changed for a path, leave NeMo-RL's code for it untouched. Do not adopt a new upstream feature or interface during the bump; keep the existing path working, and reject any option that is no longer supported with an explicit error rather than half-supporting it.
- **No unnecessary defensive code.** Do not add assertions, validations, type casts, or CPU fallbacks that the existing code did not have. Backward compatibility is not an unconditional requirement either; do not keep a second code path alive for a case nothing uses.
- **Justify every changed line against `main`.** Every modified file and line—including comments and `pyproject.toml`—must be explainable as required by the bump. Do not edit existing comments, rename identifiers, or reformat code unless the bump forces it. Before each commit, inspect `git diff origin/main` and revert anything you cannot justify.
- **Make minimal dependency changes.** Pin versions the same way `main` does (an exact pin where `main` uses one, rather than a range), modify only the extra that needs the change, and avoid adding dependency groups or conflict declarations when a narrower edit suffices.
- **Keep temporary workarounds minimal.** Make any temporary workaround as small as possible so it is easy to remove later. Include a comment naming the upstream issue or bug and the exact condition for removing it.
- **Add only necessary tests.** Place new tests in the existing test file for that area. Do not add unrequested tests, and do not create a separate test file for a single case.

> **Outside this skill:** Cluster-specific details—such as how images are built and how GPU jobs are submitted—follow the user's established workflow. Any `torch` or `torchvision` upgrade belongs in its own PR. Opening upstream Automodel PRs, marking the NeMo-RL PR ready for review, and merging remain with the user.

## Steps and gates

Do not start a step until the previous step's gate passes. Open the referenced file (in the **Read** column) at the start of each step, even if you skimmed it earlier in the session.

| # | Step | Gate to pass | Read |
|---|---|---|---|
| 0 | Setup | Inputs confirmed with the user once; experiment directory exists and `STATE.md` records them | [Setup](#setup) |
| 1 | Fork the target | Fork branch tip equals the target SHA | [fork-and-adapt.md](fork-and-adapt.md#step-1-fork-the-target) |
| 2 | Point NeMo-RL at the fork | `uv lock --check` passes with the pinned `uv`; per-extra table is filled from `uv.lock`; an image built from that lock is recorded in `STATE.md` | [fork-and-adapt.md](fork-and-adapt.md#step-2-point-nemo-rl-at-the-fork) |
| 3 | Adapt NeMo-RL | `reports/impact.md` has a decision for every row; repo-wide grep finds no stale names; `git diff origin/main` contains nothing outside [the scope](#scope) | [fork-and-adapt.md](fork-and-adapt.md#step-3-adapt-nemo-rl) |
| 4 | Round A: fast tier | Static checks pass; every planned ID has a result; no row in `summary.tsv` remains `NOT RUN` | [rounds-and-triage.md](rounds-and-triage.md#round-a-fast-tier) |
| 5 | Triage and fix A | `reports/round-NN.md` is written; every failure has a classification, a fix, or a documented reason | [rounds-and-triage.md](rounds-and-triage.md#triage-and-fix) |
| 6 | Loop A (repeat 4–5) | A full Round A on the current `HEAD` and pointer is green, or only documented pre-existing or flaky failures remain | [rounds-and-triage.md](rounds-and-triage.md#round-a-passes-when) |
| 7 | Round B: nightly recipes | Every batch has finished | [rounds-and-triage.md](rounds-and-triage.md#round-b-nightly-recipes) |
| 8 | Triage and fix B | Same as step 5, started only after every running batch has finished | [rounds-and-triage.md](rounds-and-triage.md#triage-and-fix) |
| 9 | Loop B (repeat 7–8) | Every recipe meets its own thresholds on the current `HEAD` and pointer, and Round A is still green | [rounds-and-triage.md](rounds-and-triage.md#round-b-passes-when) |
| 10 | Report | Branch is up to date with `main`; `reports/final.md` is written for the current `HEAD` and pointer; user has its path and summary | [report.md](report.md) |
| 11 | Draft PR and CI | Started only after the user approves the report; CI is green on the head SHA (or every failure is explained in the PR); the false-green checklist is answered | [pr-and-ci.md](pr-and-ci.md) |

## Setup

Ask the user once at the start for the inputs that later steps cannot discover automatically, and record their answers in `STATE.md`:

- **Target commit:** resolved to a full SHA that exists upstream.
- **Automodel fork:** the user's GitHub fork of `NVIDIA-NeMo/Automodel`.
- **Workspace root:** the directory containing the NeMo-RL checkout that cluster jobs can access.
- **GPU execution & limits:** how GPU jobs are submitted on this cluster (the user's instructions or skill), plus resource limits to stay within (max concurrent nodes, max time per job).
- **Base image:** the container image to build on.
- **HF cache & token:** the HF cache directory for `HF_HOME`, and whether/where an HF token is available for gated models (`--hf-gated` unit tests).
- **W&B configuration:** the W&B project and entity for recipe runs.
- **Upfront approval:** permission to push to the fork branch and run GPU jobs within the agreed limits. *(Opening the draft PR is **not** approved here; it waits for the final report.)*

Create the experiment directory `<workspace-root>/automodel-bump/<sha12>/` (see [Naming](#naming)) and use it as `bump_dir` throughout all subsequent steps. If it already exists, a bump is already in progress—read its `STATE.md` and resume rather than starting over.

| Path | Holds |
|---|---|
| `STATE.md` | Single source of truth: current step, active image, fork commits, rounds, and open issues. Update at every step transition, image build, round, and fix. |
| `images/` | Images built for this bump (`nemorl-am-<sha12>-v<N>`), or symlinks to them if stored elsewhere. |
| `reports/` | `report.txt` and `impact.md` (steps 2–3), `round-NN.md` (steps 5 and 8), and `final.md` (step 10). |
| `logs/round-NN/<job>/` | `env.txt`, `summary.tsv`, one log per test, and recipe `metrics.json`. |

Initialize `STATE.md` with these sections:

```markdown
# Automodel bump <sha12>
## Inputs
Target commit, fork remote and branch, NeMo-RL branch, base image, HF cache and token, W&B project,
what the user approved at setup and, once given, the approval to open the PR.
## Current
Step, image in use (base image, commits and `uv.lock` hash it was built from), NeMo-RL HEAD and
Automodel pointer.
## Fork commits
| Fork commit | Fixes | Upstream PR |
## Rounds
| Round | Step | Image | Tests | Pass/Fail | Report | Jobs |
## Open issues
```

## Naming

Every identifier derives from a single bump ID, `<sha12>`: the first 12 characters of the target SHA. Use these exact names without inventing variants so that any later session or teammate can locate everything from the target commit alone.

| Item | Convention | Example |
|---|---|---|
| Automodel fork branch | `rl-bump-<sha12>` | `rl-bump-41f926247376` |
| Fork remote inside submodule | `fork` | — |
| NeMo-RL branch | `<user>/bump-automodel-<sha12>`, where `<user>` matches the prefix of the user's other NeMo-RL branches | `larkz/bump-automodel-41f926247376` |
| Experiment directory | `<workspace-root>/automodel-bump/<sha12>/` | `automodel-bump/41f926247376/` |
| Image | `nemorl-am-<sha12>-v<N>` plus format extension; `N` starts at 1 and increments on each rebuild (never overwrite) | `nemorl-am-41f926247376-v2` |
| Round | `round-NN`, two digits, one continuous sequence across Round A and Round B; every rerun is a new round | `round-03` |
| Job directory | `logs/round-NN/<job>/`, where `<job>` is one of `static`, `unit`, `functional`, `functional-ext`, `ci-automodel`, `ci-policy`, `ci-shared`, `b1`–`b8`, or `baseline` | `logs/round-03/b2/` |
| Scheduler job name | `am-rNN-<job>` for test jobs; `am-img-v<N>` for image builds | `am-r03-b2` |
| Test ID | lowercase with hyphens, prefixed by tier: `static-`, `smoke-`, `unit-`, `func-`, `research-<project>-`, `ci-`, `b<batch>-<algo>-<model>` | `b2-grpo-qwen3-8b-lora` |
| Reports | `reports/report.txt`, `reports/impact.md`, `reports/round-NN.md`, `reports/final.md` | — |
| Pointer commit in NeMo-RL | `build(automodel): point submodule at fork branch rl-bump-<sha12>`, then `build(automodel): move pointer to fork <fork-sha12> (<what>)` after each fork fix | — |
| Fork commit | `fix(<area>): <what>`, one fix per commit | — |
| PR title | `build(automodel): bump Automodel to <sha12>` | — |

## When to stop

Work through steps 1–10 autonomously without pausing to ask. **Always stop after step 10:** provide the user with the report path and summary, and open the PR / trigger CI only after explicit approval. An approval given before the report is written does not count.

Before step 10, stop only if:

- The target commit cannot work without selecting a different commit.
- A fix requires a product or behavior decision—such as a user-visible silent behavior change (a model implementation switch, a changed default, or a removed config key), loosening a threshold, or dropping a supported combination.
- The same failure signature survives two fix attempts, or a loop reaches its fifth round without converging.
- Continuing would exceed the node or time limits agreed at setup, or a job fails twice due to infrastructure issues.
- Step 11's CI fails in a way that local rounds did not reproduce.

Keep any stop report concise: what passes, each open signature with its classification and evidence, what has been tried, and the specific decision needed.

## Rules

- **Load contributing guidelines first.** Before writing code, load [contributing](../contributing/SKILL.md) and read every `skills/contributing/references/*.md`.
- **Follow cluster conventions.** Run GPU work the way the user runs it on this cluster, staying within the limits agreed at setup.
- **Respect the target commit.** The target commit is the user's choice. Never switch to a different upstream commit to make a step pass; place fixes on top of it on the fork branch.
- **Fix bugs at the source.** A NeMo-RL call site or mock encoding the old API is a NeMo-RL commit. An Automodel bug is a commit on the fork branch (with its test), followed by a NeMo-RL commit moving the pointer. Do not patch around an Automodel bug in NeMo-RL—workarounds outlive the bump, whereas the fork commit becomes the upstream PR.
- **Verify against target source.** Check every Automodel API against the target source (`git -C <submodule> show <sha>:<path>`), not the old call site. In a shallow clone, `git log -S` attributes everything to the oldest fetched commit; use the GitHub API for blame and history.
- **Use the pinned `uv`.** Always use the `uv` version pinned in `docker/Dockerfile` (`ARG UV_VERSION`), and never run `uv lock --upgrade`. Read dependency requirements directly from Automodel's `pyproject.toml` at the target commit.
- **Mount code; rebuild only for dependencies.** Mount the live checkout over the image's editable-install path instead of rebuilding for code edits. Rebuild the image whenever dependencies change.
- **Require live-run evidence for gates.** A gate passes only on an actual run against the current `HEAD` and pointer, never from reading code. `EMPTY`, `INCOMPLETE`, and `NOT RUN` all count as failures. Every cited result must record its image, NeMo-RL commit, Automodel commit, job ID, and log path.
- **Batch fixes per round.** Each round ends with one report and one batch of fixes. Because a single root cause often breaks multiple tests, fix the underlying signature rather than individual tests.
- **Never weaken checks.** Do not loosen thresholds, skip tests, or swallow exceptions to get a green run.
- **Check baselines for suspected pre-existing failures.** If a failure may predate the bump, rerun it on the base image without the bump before investing time debugging it.
- **Require proof before removing workarounds.** Remove a NeMo-RL workaround only with concrete evidence: the upstream fix commit, an ancestor check against the current pointer, and a test exercising that path on the real dependency.
- **Follow commit hygiene.** Use Conventional Commits and `git commit -s` in both repositories. Treat every fork commit as a future upstream PR: one self-contained fix with its test.

## Known failure modes

Each row captures an issue a past bump missed or caught late, along with the safeguard that now detects it.

| Failure mode | Caught by |
|---|---|
| `research/` (e.g., Flow-GRPO) uses Automodel APIs, and the impact scan skipped it | Step 2's scan includes `research/`; Round A runs research tests |
| Unit tests mocked the old Automodel API and stayed green after it broke | Step 2's scan flags tests mocking `nemo_automodel`; functional runs execute the real call |
| Offline loads failed because vLLM's weight-only download left a partial HF snapshot | Round A runs with the shared HF cache and `HF_HUB_OFFLINE=1`, matching CI for fork PRs |
| Task models (PPO value, reward) built on a base LM failed to load their new `score` head; an initial fix left Gemma3's head uninitialized | `unit-value-worker`, `func-ppo-value`, and `func-rm` in Round A; [Automodel fixes](rounds-and-triage.md#automodel-fixes) requires testing multiple model families |
| A removed adapter silently switched dense models to a different implementation | The [silent-change checklist](fork-and-adapt.md#silent-change-checklist); Round B thresholds |
| An upstream contract moved to the caller (TP replica gradient sync) and failed silently | The silent-change checklist; `b1-distill-qwen3-32b-to-4b-tp2` |
| A recipe rerun "passed" by skipping because an old `metrics.json` had already reached `MAX_STEPS`, or stopped early and exited 0 without checking thresholds | The recipe result directory is deleted before each run, and stopping below `MAX_STEPS` is marked `INCOMPLETE` |
| A job hit its time limit and unreached tests looked like passes; pytest collected nothing and exited 0 | Every planned ID initializes as `NOT RUN` in `summary.tsv`; `NOT RUN` and `EMPTY` count as failures |
| Jobs executed the image's baked-in code instead of the mounted checkout | Every job begins with an import check and is discarded if `nemo_rl` or `nemo_automodel` resolves outside the checkout |
| CI failed "PR branch is up to date" because the branch was more than 10 commits behind `main` | Step 10 [merges `origin/main` first](report.md#bring-the-branch-up-to-date-first) |
