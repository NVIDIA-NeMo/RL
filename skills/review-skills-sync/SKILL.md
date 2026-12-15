---
name: review-skills-sync
description: Pull upstream NeMo-RL review-skill changes into local, or push local ones in a PR
user-invocable: true
argument-hint: pull | push
---

# review-skills-sync

Keep the local review skills and `NVIDIA-NeMo/RL`'s `skills/` in step, one direction at a time.
This is **not** "make the diff zero". Local may hold changes still being tested. Each run moves only what should move, and then archives local review memories that upstream already covers, so the context the review skills load stays small.

- **`pull`**: bring `origin/main`'s review skills into your local copy, keep local-only work.
- **`push`**: clean the local copy of internal details, then send every local change and lesson upstream in one PR.
- **`pull`** ends with the memory dedup step, so lessons upstream already has leave the local store, and the context every review loads stays small. A `push` does not run it: the next `pull` after the PR merges does.

Any maintainer can run it. The upstream side is always `skills/` on `NVIDIA-NeMo/RL`'s `main`:
`pull` reads from it, and `push` always ends in a PR against it. Only the local side differs per person.

## Where your local copy is

Run `review_sync.py where` first. It looks in this order and prints what it found and how:

1. `$REVIEW_SKILLS_DIR`, if set;
2. the folder a dotfiles manager deploys `review-pr-team/SKILL.md` to (it asks `chezmoi`, when installed);
3. the usual home folders: `~/.agents/skills`, `~/.claude/skills`, `~/.codex/skills`.

If it finds nothing, or the user is not sure that is the copy they use, **ask** where their review skills live, then set `REVIEW_SKILLS_DIR` for the rest of the run. Never guess between two copies.

Your review lessons and this skill's state live in `$REVIEW_MEMORY_DIR` (default `~/.claude/review-memory/RL/`, the folder `/review-pr-team` reads lessons from). Below, "the memory folder" means that folder. It holds:

| File | What it is |
|---|---|
| `*.md` | local review lessons (all but `question-bank.md`) |
| `question-bank.md` | local review questions not synced yet |
| `_upstreamed/` | lessons archived after upstream covered them |
| `.last-sync` | the upstream commit local was last merged with |
| `.not-taken.txt` | upstream lines you chose not to take (`missing` skips them) |
| `.keep-local.md` | skill-text hunks you chose to keep local (`push` skips them) |

## What is synced

| Local (your skills folder) | Upstream (`skills/` on `origin/main`) |
|---|---|
| `review-pr-team/` (SKILL.md, `references/`, `references/details/`, `question-bank.md`) | `review-pr-team/` |
| the memory folder's `question-bank.md` (local questions) | `review-pr-team/question-bank.md` |
| `review-pr-team-with-html/` | `review-pr-team-with-html/` |
| `review-pr-team-verify-followup/` | `review-pr-team-verify-followup/` |
| `pr-html-concise-public/` | `pr-html-concise-public/` |
| `review-skills-sync/` (this skill) | `review-skills-sync/` |
| the memory folder's other `*.md` (local lessons) | `review-pr-team/references/`, `contributing/references/` |

**The question bank works like the local memories.** New questions go into the memory folder's `question-bank.md` during reviews, never into a skill copy's `question-bank.md`, and stay local until a sync. `push` scrubs them and merges them into upstream's `review-pr-team/question-bank.md`, together with the `SKILL.md` sections that use the bank (the 1.4 leader-only bullets, the `ask-bank-questions` task, **3.0 Question pass**, the **Question bank** preview line, **Phase 6b**); `pull` brings upstream's questions into the skill copy and drops from the local bank each question upstream now has (merging its Seen list first). Both modes dedupe the bank (see **Question bank dedup** below): when a local and an upstream question ask the same thing, keep one, merge both Seen lists, and set `found` to the number of distinct comments in the merged Seen list.

**Never synced: personal files.** A file that exists only locally and that you mean to keep personal stays local: a `pull` leaves it alone, and a `push` never offers it once it is listed in `.keep-local.md`. The same holds for the hunks in a synced file that only make sense with it: record each in `.keep-local.md`, and leave those hunks out when pushing that file.

**Upstream-owned, never edited locally:** `review-pr-team/REVISION`, `review-pr-team/self-review-policy.json` and `review-pr-team/scripts/review_identity.py`. The identity footer reads its version and policy from whichever copy runs, so a local edit makes the footer lie or lets the preflight pass a model CI rejects.
`plan` lists them as `upstream-owned` whenever local differs, and a `pull` always copies them from `origin/main` byte for byte (no merge, no conflict resolution). A `push` never offers them, except the `REVISION` bump in push step 5.

`contributing/` and `testing/` have no local copy: the review skill reads them from the repo checkout. They are push targets and dedup sources only.

**Last-synced SHA:** `.last-sync` in the memory folder holds the upstream commit that local was last merged with. It is the base of every three-way compare. Without it you cannot tell "upstream changed this" from "I changed this". If the file is missing (a first sync), run `review_sync.py guess-base <repo>`: it prints the first `main` commit with the local `REVISION`, the oldest one your copy can have come from. Older is the safe side. Show it to the user and ask them to confirm or give the commit they copied from.

Helper: `review_sync.py` next to this file (uv script, run it directly). Below, `$SYNC` is its path.

## Never leak internal details upstream

Upstream is public. GitLab support itself is fine to push; the internal specifics around it are not.
Never let any of these reach a PR, a commit message or the PR description:

- Internal hostnames (any `*.nvidia.com` that is not a public site such as `docs.nvidia.com`), internal ports (e.g. the GitLab SSH port), internal project paths (GitLab group and project names).
- Cluster names or cloud providers. Name hardware by GPU SKU only.
- People: names, handles, Slack IDs, emails. Public PR numbers are fine.
- Home paths, personal tool names, internal sites and trackers, tokens or anything from `~/.env`.

**Code and features are fine, even ones not in NeMo-RL yet.** A lesson may name a feature, a config key, a class or a file path that NeMo-RL does not have yet (for example, one learned while reviewing a private branch), especially when the feature is already public elsewhere (Megatron-LM, Megatron-Bridge, Automodel, Gym). It describes how to build or review that feature. Keep those lessons and their examples. What must go is the internal *infrastructure and people* above (hosts, MR links, clusters, sites, trackers, names) and **unreleased model names**. A model name or version may stay when there is public evidence for it: a recipe or config on `main`, a public model card, a public announcement. Look before you decide. Without evidence (a codename, a version not announced yet), say "a large MoE model" or "a VLM" instead.

Replace each one with something generic that still works, **in your local copy first** (push step 3), so the files you run are the files upstream gets:
- A person → their role: "a maintainer", "the reviewer", "the PR author". Never a name.
- GitLab host → `$GITLAB_HOST` (what `glab` reads), e.g. `https://$GITLAB_HOST/<group>/<project>/-/merge_requests/<iid>`.
- Project path → `<group>/<project>` or `$GL_PROJECT`; port → drop it, or `<ssh-port>`.
- A citation of an internal MR or fork ("Seen: <project> !<iid> C6") → drop it, or "an internal MR".
  Public PR numbers (`#5465`) stay.
- A cluster → its GPU SKU.
- A lesson whose whole point is an internal detail → rewrite it as the general rule it teaches.
  Only if that is impossible, mark it `upstream: keep-local` and say so in the report.

`review_sync.py scrub <paths>` is a required check, not a full one. It matches by shape, so the public script never has to name an internal thing: non-public `*.nvidia.com` hosts, `host:port`, GitLab MR references and URLs, home paths, emails, Slack IDs, and the running user's own handles (`$USER`, git email, `gh` login). A shape cannot catch a cluster or an internal site name, so also read every line that will be pushed yourself.

## Workflow: pull

1. **Fetch and plan.** From a NeMo-RL checkout (a worktree is fine):
   ```bash
   git fetch origin main
   $SYNC where                       # once: confirm the local copy and memory folder
   $SYNC plan "$PWD" <base> "$SCRATCH/sync"   # <base>: .last-sync, or guess-base on a first sync
   ```
   It prints one row per differing file:

   | Bucket | Action |
   |---|---|
   | `upstream-only` / `upstream-deleted` | apply (copy from `origin/main`, or delete) |
   | `upstream-owned` | copy from `origin/main` byte for byte, whatever local holds |
   | `local-only` / `local-deleted` | keep (a local deletion stays deleted); nothing to do |
   | `BOTH: clean merge` | copy `$SCRATCH/sync/merged/<path>` over the local file |
   | `BOTH: N conflict(s)` | resolve each `<<<<<<<` block (rules below), then copy |
   | `BOTH: deleted/changed` | ask the user |

   A rename upstream shows as one deleted and one added path. Pair them, then move local-only edits from the old file into the new one so nothing is lost.

2. **Resolve conflicts with these rules.** Ask only when none applies.
   - Upstream holds the scrubbed form of a local line (`$GITLAB_HOST` vs the real host) → take upstream. `glab` reads `GITLAB_HOST` from the environment, so export it in your shell and it still works locally.
   - Upstream reworded or moved a rule that local also edited → take upstream's wording and carry local's extra content into it.
   - Real disagreement (they change the same behavior in different ways) → show both sides to the user in one line each and ask.

3. **Apply.** Write the files, show `diff -ru` for each changed skill as a numstat, and check that every deletion is one the plan called for. An unexpected deletion means a wrong bucket: stop.

4. **Check nothing upstream was lost (required).** A clean merge and hand-resolved conflicts can both drop an upstream rule without any sign. List every upstream line local still lacks:
   ```bash
   $SYNC missing "$PWD"
   ```
   It skips lines already recorded in `.not-taken.txt`. For each line it prints, find the rule it belongs to and decide:
   - **lost by the merge** → put it into the local file (in local's wording if local reworded the section), then run the check again;
   - **a deliberate local choice** (local rewrote or replaced that part, or the user chose local in step 2) → leave it.

   When only deliberate lines are left, record them with `missing "$PWD" --accept`. The check must end with `NONE MISSING` on a rerun. Report how many lines were lost-and-restored and how many were recorded as not taken, grouped by file, one line each.

5. **Memory dedup** (below).

6. **Record and persist.** Write `git rev-parse origin/main` into `.last-sync`. Then, if your skills folder or memory folder is kept in a dotfiles repo, save the changed paths there the way that tool expects, following any rules in the user's own instructions. Pull that repo first, so you never overwrite newer work from another machine, and check that the staged diff shows only this sync before committing. With chezmoi, for example: `chezmoi git -- pull --rebase`, then `chezmoi re-add` / `add` / `forget` the changed paths, `chezmoi git -- diff --staged`, commit with `-s`, push. If nothing manages them, there is nothing to do.

7. **Check the footer version.** `cmp` the three upstream-owned files against `origin/main`; any difference is a bug in this run, so fix it before reporting. Then report the local `REVISION` next to `origin/main`'s and `max_revision_lag` from `self-review-policy.json`.

## Revision lag (check before any self-review)

CI's self-review check rejects a footer whose `review-pr-team=v<REVISION>` is from an older MAJOR, or more than `max_revision_lag` MINOR versions behind `main`'s `REVISION` (PATCH never counts). The footer prints the local copy's `REVISION`, so a stale local copy fails CI even when the review itself is fine. Whenever this skill runs, and whenever you notice `/review-pr-team` about to run a self-review, compare your local `review-pr-team/REVISION` with `git show origin/main:skills/review-pr-team/REVISION` (after `git fetch origin main`). A gap of 2 or more MINOR versions, or any MAJOR gap: tell the user to run `/review-skills-sync pull` first, because the next upstream bump can push the footer past the limit.

## Workflow: push

A push moves **everything** review-related that upstream does not have yet: every changed or new file in the synced skills, and every local lesson. Nobody ticks items one by one. The PR is the review point: maintainers read it there. Only items marked keep-local (step 2) stay behind.

1. **Pull first** if `.last-sync` is behind `origin/main`, so the PR is built on what upstream has now and the local-only list is real.

2. **List what moves:** every `local-only` and `BOTH` row from the plan, plus every lesson in the memory folder's `*.md` and the questions in its `question-bank.md` (they go to the bank, not to `references/`). Leave out:
   - anything already in an **open** sync PR: `gh pr list --repo NVIDIA-NeMo/RL --author @me --state open --search 'head:review-skills-sync/'`. If one is open, add new items to that PR's branch rather than opening a second PR;
   - lessons with `upstream: keep-local` in their frontmatter, and skill-text hunks listed in `.keep-local.md` (one line in the report: "N kept local earlier");
   - anything whose text is already on `origin/main` (merged, but no pull since).

3. **Clean the local copy first.** Run `$SYNC scrub` on every local file that will move (the skill folders and the lessons from step 2), and read each of those lines yourself for what a pattern cannot catch. Fix every hit **in the local files**, with the replacements in **Never leak internal details upstream**, so that what you run and what upstream gets are the same text.
   Tell the user in one line what you are rewriting ("making 20 internal MR citations in question-bank.md generic, then pushing"); this needs no answer. Rerun until `CLEAN`, then save the local changes as in pull step 6.

4. **Place the lessons.** Skill files go to the same path upstream as they are. Each lesson goes where the table says; decide it yourself:

   | Destination | Use when | Format |
   |---|---|---|
   | `contributing/references/<theme>.md` | an author can follow it while writing code (memory `scope: repo-specific`) | one bold rule + short example + `(#PR)`; review-only steps go to `review-pr-team/references/details/` behind `Review Details:` |
   | `review-pr-team/references/<theme>.md` | only a reviewer acts on it (memory `scope: general`, or a repo convention only a reviewer checks) | one bold rule + short example; ★ if count ≥ 3; long steps go to `details/` behind `Details:` |
   | `review-pr-team/SKILL.md` (or a sibling skill) | a process change to how the review runs | one line per high-level change |

   Fit into an existing rule before adding one: widen its wording or bump its ★ instead of a near-duplicate bullet. A lesson that extends an upstream rule (its `**Extends:**` line) goes into that rule. If the user says to keep something local, set `upstream: keep-local` on the lesson (or add a line to `.keep-local.md`: `<skill>/<file> | <exact first line of the hunk> |
   <reason>`, `*` for a whole file), so later pushes skip it.

5. **Build the PR** in a fresh worktree off `origin/main` (`git branch --no-track review-skills-sync/<yyyy-mm-dd> origin/main`, then `git worktree add`). The `review-skills-sync/` branch prefix is how step 2 finds open sync PRs; always use it. Copy the cleaned skill files as they are, so upstream matches local byte for byte, and write the lessons into their destinations.
   Bump `skills/review-pr-team/REVISION` one step over the PR base when the PR changes anything under `skills/review-pr-team/`, `skills/contributing/` or `skills/testing/` (CI fails the PR otherwise): PATCH, MINOR or MAJOR per **Skill revision** in `review-pr-team/SKILL.md`. A sync that moves lessons or questions is MINOR. One step per PR: when adding items to an open sync PR that already bumped it, leave it, unless the new items need a bigger step (PATCH to MINOR); then set it one bigger step over the base. Bump it only in the PR worktree, never in the local copy; local gets the new number on the next `pull`.

6. **Stage, scrub again, then read.** Nothing is committed yet, so stage every change first, then scrub what is staged:
   ```bash
   git add -A
   $SYNC scrub $(git diff --cached --name-only --diff-filter=d origin/main)
   ```
   It must print `CLEAN` (also scrub the PR body file). Then read the full `git diff --cached origin/main` yourself. A hit here means step 3 missed it: fix it locally too, not only in the PR.

7. **Open the PR.** Title `docs(skills): ...`, commits with `-s`. Build the body from the PR template per the `pr-description` skill (keep every heading; never tick the review box). Under **What and why**, put a **changelog**: one section per skill the PR touches (`review-pr-team`, `review-skills-sync`, `contributing`, …), and under each, one plain line per change, saying what a reader would notice ("Stages the review without asking; only publishing waits for the user."). One line per behavior change, not per file or per hunk; a new lesson is one line naming its rule. Someone should see at a glance what changed in each skill without opening the diff. After the changelog, list where each lesson went. No people, no internal names. Do not archive lessons now: the next `pull` after the PR merges archives them through the dedup step, so archiving happens in one place only.

## Memory dedup (pull only)

Hand this to a **read-only** subagent so the memory files stay out of the main context. Brief:

> For each `*.md` in the memory folder (not `_upstreamed/` or `question-bank.md`), decide whether a rule in
> `skills/review-pr-team/references/**` or `skills/contributing/references/**` on `origin/main`
> would have caught the memory's triggering case if a reviewer followed it. Classify it as
> **covered** (same check), **extends** (an upstream rule is close but the memory adds a case or
> step; name the rule), or **different**. Return a table: memory, class, upstream file + rule, one-line reason.
> Do not edit anything.

Only send the subagent memories that need a verdict: skip a memory whose `dedup:` frontmatter already names the current `origin/main` SHA, or names an older SHA where `git diff --quiet <old> origin/main -- skills/review-pr-team/references skills/contributing/references` shows the reference files did not change since. A verdict stays fixed until the upstream rules or the memory itself change.

Then:
- **covered** → after the user OKs the list, move the file to the memory folder's `_upstreamed/`.
  Archive, never delete.
- **extends** → keep it; set (replace, never append) one line `**Extends:** <upstream file> — <rule>`.
- **different** → keep it as it is.
- For every kept memory, set `dedup: <class> @ <origin/main short SHA>` in its frontmatter.

**Question bank dedup** (pull and push, whenever local and upstream `question-bank.md` are merged): find questions that ask the same thing, keep one in the better wording, merge both Seen lists, and set `found` to the number of distinct comments in the merged list.

## Report

Lead with counts: files applied / kept / merged / asked; memories archived / kept. For push, the PR link, then three lists: skill files sent, lessons sent (with where each went), and items kept local. Keep raw diffs in the scratchpad.

## Gotchas

- **Claude Code only (Codex: skip this).** Worktree-isolated sessions refuse complex git commands (and any command string that contains `gitlab`). Run git as plain separate commands, and put longer logic in a scratch script. The sandbox may block writes to the skills folder and to a dotfiles tool's state; run those steps outside the sandbox.
- **Never copy the whole upstream folder over local.** That silently drops local-only work, the same failure a dotfiles "re-add" of a stale file causes in the other direction.
- **`.last-sync` moves only on a finished pull**, never on push, and only after every asked conflict is resolved and written.

## Running twice is a no-op

Both modes must be safe to run twice. A second run with no new upstream commits and no new local edits changes nothing:

- **pull:** `.last-sync` = `origin/main`, so every differing file is `local-only` and nothing is applied. `missing` prints `NONE MISSING` because the deliberate lines are in `.not-taken.txt`. Memories already judged at this SHA are skipped. `Extends:` and `dedup:` lines are set, never appended. A run that stopped partway can be rerun: files already applied now match upstream and are skipped.
- **push:** items in an open sync PR, items already on `origin/main`, and items marked keep-local are dropped in step 2, so the candidate list is empty and no PR is opened.
- **dotfiles:** if the staged diff in your dotfiles repo is empty, skip the commit; never make an empty one.

If a second run would change anything, report it as a bug in this skill rather than applying it.
