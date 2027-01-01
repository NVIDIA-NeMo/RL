# Draft PR and CI

Step 11 of [the workflow](SKILL.md#steps-and-gates). Start this step only after Round A and Round B are both green on the same NeMo-RL `HEAD` and pointer, [the report](report.md) is written, and the user has approved opening the PR after reviewing it.

This approval covers the following outward actions only: pushing the branch, creating the draft PR, applying `CI:L1`, posting `/ok to test`, and subsequent pushes plus `/ok to test` comments to resolve CI failures on this PR. Do nothing beyond these actions—do **not** mark the PR ready for review, merge it, or open upstream Automodel PRs.

## Push, open, label, trigger

```bash
git push -u origin <branch>
gh pr create --draft --base main --title "build(automodel): bump Automodel to <sha12>" --body-file <body.md>
gh pr edit <n> --add-label "CI:L1"                     # exactly one CI:* label; L1 builds the image from this PR
gh pr comment <n> --body "/ok to test $(git rev-parse HEAD)"
```

> **Label note:** Only `CI:L0`, `CI:L1`, and `CI:L2` build the CI container from the PR's submodule and `uv.lock`. `CI:Lfast` and `CI:docs` reuse `main`'s image and would test the old Automodel.

Construct the PR body from `reports/final.md` with these sections:

1. **What this PR does:** old and new pointer, fork branch, and headline impact.
2. **Automodel fork commits:** table of commit, what it fixes, and upstream PR (`needed`), followed by [the fork caveat](#before-merge-the-fork-caveat).
3. **Migration summary:** one row per impact-table decision.
4. **Dependency resolution:** per-extra version table from `uv.lock` and the `uv` version used.
5. **Local validation:** Round A and Round B tables (job IDs, images, log paths, W&B links, and thresholds), plus pre-existing and flaky items with evidence.
6. **CI:** head SHA and workflow run link (updated once the run finishes).
7. **Known risks and follow-ups:** deferred items, uncovered layouts (e.g., 4-node recipes), and silent-change decisions.

End the PR body with the attribution line specified by the session.

## Read the run

```bash
gh run list --repo NVIDIA-NeMo/RL --branch pull-request/<n> --limit 3
gh run watch <run-id> --repo NVIDIA-NeMo/RL --exit-status   # run in the background
gh api repos/NVIDIA-NeMo/RL/actions/jobs/<job-id>/logs      # inspect a finished job's log before the whole run completes
```

- **Failure already explained locally:** Note it in the PR along with the local evidence.
- **New failure:**
  - Classify and fix it using [rounds-and-triage.md](rounds-and-triage.md), push the fix, and post a fresh `/ok to test <new full sha>` (each comment authorizes only a single SHA).
  - Use `gh run rerun <id> --failed` only for infrastructure failures, and only after reading the job log.
  - If local rounds should have caught the failure, add the missing test to the round tables and note this in `final.md`.
- **Expected submodule check failure:** `Submodule Fast-Forward Check` may fail because the fork branch diverges from the old pointer. This is expected; note it in the PR body.

## False greens

Verify and answer every item below in the PR before reporting CI as green:

| False green | Check |
|---|---|
| CI ran on an older SHA | The `/ok to test` SHA matches the PR `HEAD` |
| CI tested the old Automodel | The label is `CI:L1` (or `CI:L0`/`CI:L2`), and the run built its container for this SHA |
| Local runs executed stale code | Every cited job's `env.txt` confirms `nemo_rl` and `nemo_automodel` imported from the checkout |
| Recipe "passed" by skipping or stopping early | `summary.tsv` shows `PASS` (not `INCOMPLETE`), the old result directory was deleted beforehand, and `MAX_STEPS` was verified against this run's `metrics.json` |
| Test passed against a stale mock | All mocks listed by step 2's scan were updated to the new contract, and the matching functional test ran the real call |
| Tests were skipped, deselected, or never reached | No `EMPTY` or `NOT RUN` rows in the final round; job logs show non-zero Automodel test counts (not just "0 failed"); no `--deselect` or skip list expanded |
| Only one model family or layout was tested | Every impact row's affected families and layouts appear in a run, or are explicitly listed as uncovered |
| Workaround removed without proof | The upstream fix is an ancestor of the pointer, and a test exercised the path on the real dependency |

## Before merge: the fork caveat

Because `.gitmodules` points at the user's fork, **this PR must not be merged as is**. Before merging:

1. Every fork commit has landed upstream via its own Automodel PR (opened or approved by the user).
2. The submodule pointer has moved to an upstream commit containing all of those fixes, and `.gitmodules` points back to `https://github.com/NVIDIA-NeMo/Automodel.git` and the upstream branch.
3. The lockfile remains valid, and both Round A and CI have been rerun on that commit.

Include this as a checklist in the PR body and keep it updated as upstream PRs land.
