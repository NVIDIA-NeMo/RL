# Bump report

Step 10 of [the workflow](SKILL.md#steps-and-gates): once Round A and Round B are both green on the same NeMo-RL `HEAD` and pointer, write `reports/final.md`. This report summarizes everything the bump did—changes in NeMo-RL, changes in Automodel, and local validation results. Nothing has been pushed to NeMo-RL yet: the user reviews this file to decide whether to open the PR, and step 11 builds the PR body directly from it.

## Bring the branch up to date first

Because the report documents the exact commit the PR will carry, settle that commit before writing. CI's *"Check if PR branch is up to date"* fails if the branch is more than 10 commits behind `main`.

```bash
git fetch origin main
git rev-list --count HEAD..origin/main
```

If the branch is behind, merge (or rebase onto) `origin/main` first. Using a merge commit avoids needing a force push.

- If `main` modified `pyproject.toml`, `uv.lock`, `.gitmodules`, or Automodel call sites: relock with the pinned `uv` and rerun Round A on the merged commit.
- Otherwise: rerun at least the smoke test and the unit job on the merged commit.

## How to write it

- **Write from records, not memory:** Pull facts from `STATE.md`, `reports/impact.md`, every `reports/round-NN.md`, `git log origin/main..HEAD` in NeMo-RL, and `git log <target>..HEAD` on the fork branch.
- **Cite full evidence for every result:** Include job ID, log path, image name, and the exact NeMo-RL and Automodel commits tested. Clearly label any result from an older commit rather than presenting it as evidence for the final commit.
- **State gaps as plainly as passes:** Any skipped, CI-deferred, or unrun test gets an explicit row—never silence.
- **Keep it concise and scannable:** Use single-line table rows for commits and results, linking out to round reports and logs for details.
- **Keep it current:** If a later fix (such as during CI in step 11) advances `HEAD` or the pointer, update `reports/final.md` so it always reflects the current state.

## Sections

Use the following sections in this exact order:

```markdown
# Automodel bump <sha12>: report

## Summary
Old pointer -> target, fork branch `rl-bump-<sha12>` and its tip, NeMo-RL branch and HEAD, image.
Verdict in one line: Round A <passed>/<total>, Round B <passed>/<total>, <n> fork commits,
<n> items not covered.

## What was done
One line per step actually taken, in order: fork, pointer and relock, impact analysis, each round
with its result, each batch of fixes. Rounds: <n> of Round A, <n> of Round B.

## NeMo-RL changes
| Commit | Category | Area | Why (upstream change, impact row) |
Categories as in step 3: moved imports, API migration, behaviour change, workaround removal,
tests, docs, pointer and lock.
Below the table: behaviour deliberately kept by an explicit setting, and workarounds removed, each
with its evidence.

## Automodel changes
| Fork commit | Fixes | Root cause | Test added | Upstream PR |
One paragraph per commit (scenario, root cause, fix), ready to paste into the upstream PR.
"None" if the target needed no fix.

## Dependency changes
The per-extra version table from `uv.lock`, before and after, and the uv version used.

## Validation results
All on NeMo-RL <commit>, Automodel <commit>, image nemorl-am-<sha12>-v<N>.
### Round A
| Id | Status | Job | Log |
### Round B
| Id | Thresholds | Measured | Status | Job | W&B |
### Round history
| Round | Step | Failures | Signatures | Fixes |

## Not covered, pre-existing and flaky
| Item | Kind | Evidence |
Layouts and model families no run covered (for example 4-node recipes), impact rows still
`unverified`, pre-existing failures with both log paths, flaky tests with both runs.

## Risks and follow-ups
Silent-change decisions, deferred items, adjacent changes left out of this PR for a separate one,
and the before-merge checklist for the fork pointer.
```

## Gate

Step 10 passes when `reports/final.md` exists with every section populated, every ID from the final Round A and Round B runs has a row with full evidence, and the commits cited in the report match the current NeMo-RL `HEAD` and Automodel pointer.

Then **stop**. Share the report's path and summary with the user and ask whether to open the draft PR and run CI. Do not push the NeMo-RL branch, open the PR, add labels, or post `/ok to test` until the user explicitly approves. If the user requests changes, apply them, rerun the affected tests, update the report, and ask again.
