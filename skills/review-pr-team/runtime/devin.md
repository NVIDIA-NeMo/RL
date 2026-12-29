# Devin runtime

**Mandatory execution order:** Complete every applicable required step in the specified order; do not silently skip, abbreviate, sample, replace or waive it, cross its gate without evidence, or claim completion and explain an omission afterward; if a required step is blocked, identify it and keep dependent work pending unless the user explicitly authorizes a deviation or a higher-priority instruction requires it.

Read this file when running the shared review workflow in Devin CLI. Claude Code follows [SKILL.md](../SKILL.md) as written. The Claude teams flag, tmux panes, Claude sandbox flag, native shared task tools, peer-to-peer messaging, and Claude shutdown messages are not Devin prerequisites.

For Devin CLI, this adapter overrides conflicting instructions in the shared phases, role templates and posting audits. Apply the tool mapping, subagent profile rules, role adaptations and review checks below when preparing agent prompts; retain the remaining shared review criteria and approval gates.

## Tool mapping

Use the tools actually exposed in the Devin CLI session. Invoking `/review-pr-team` is the user's explicit authorization to spawn subagents for the review team.

| Shared workflow label | Devin CLI operation |
| --- | --- |
| `Agent` with a named role | `run_subagent(profile=..., title=..., task=..., is_background=true)` for parallel Wave 1 lanes; `is_background=false` when running a single foreground pass |
| `TaskCreate`, `TaskGet`, `TaskList`, `TaskUpdate`, `blockedBy` | Leader-owned task ledger (optionally mirrored in `todo_write` for user visibility) |
| `SendMessage` to a peer or completed agent | No peer-to-peer messaging; leader brokers questions and challenges by resuming the target subagent with `run_subagent(profile=..., title=..., task=..., resume=<agent_id>, is_background=false)` |
| Wait for a report | `read_subagent(agent_id=..., block=true, timeout=...)` or `<subagent_completion_notification>` |
| `TaskStop` or stop redundant work | No programmatic cancel tool; avoid launching duplicate passes, and wait for or ask the user to cancel any unneeded running subagent in the subagent panel |
| `AskUserQuestion` | `ask_user_question`, or numbered text options in chat when user rules prefer prose choices |
| `Read`, `Glob`, `Grep`, `Bash`, `WebFetch` | `read`, `find_file_by_name`, `grep`, `exec`, `webfetch` |

Devin subagents are stateless workers that return their final response directly to the leader, including on resumed turns. They cannot message each other directly; do not transfer Claude's peer `SendMessage` instructions or Claude's warning that a resumed agent's final text is lost.

## Subagent profiles, models and permissions

Devin CLI chooses a subagent's model from its `profile`, not from the prompt text:

- `subagent_general` inherits the parent session's selected model and has full tool access (foreground) or pre-approved tools only (background).
- `subagent_explore` is read-only, but runs on the server-routed default subagent model rather than the parent's model.
- Custom subagents under `.devin/agents/` or `~/.config/devin/agents/` can pin an explicit `model:` and restrict `allowed-tools`.

For specialist review roles, `devil-advocate`, and `comment-editor`, use `subagent_general` (or a custom read-only profile pinning an allowed model) so the review lanes run at the parent model's reasoning quality rather than silently downgrading through `subagent_explore`. Explicitly instruct every review subagent not to modify repository files unless the leader authorizes a local test script, and verify `git status --porcelain` before staging.

Background subagents (`is_background=true`) run in parallel but cannot prompt for new tool permissions; any unapproved tool call is automatically denied. Resumed subagents (`resume=<agent_id>`) always run in the foreground, and at most one foreground subagent can run at a time. Run independent Wave 1 lanes in the background in parallel, then run `resume` follow-ups and sequential Wave 2/3 passes cleanly one foreground call at a time (or launch independent fresh subagents in the background first).

## Context and permissions

- Read applicable `AGENTS.md` instructions. Discover shared skills in `skills/` (also exposed through `.agents/skills`); do not require `.claude` configuration.
- Review memory lives in `~/.config/devin/review-memory/RL` (also read `~/.claude/review-memory/RL` when present as a shared local store). Write Phase 6 lessons to `~/.config/devin/review-memory/RL` unless user rules specify a shared personal store.
- You MUST end the review body with the exact, unedited one-line identity footer from `scripts/review_identity.py footer --pr N --head <reviewed SHA>`; without it the CI `Self-review` check will not count the review. Example: `nemo-rl-review: kind=self harness=devin/3000.16.16 model=gemini-4-neon effort=high review-pr-team=v0.5.0 reviewed=3672697` (see SKILL.md Phase 5, Step 1). Run the Phase 0.1 preflight first; it resolves the active Devin session via `session_locks/` (which requires `--process-model=in-process`, since daemon mode shares a single background process and does not create unique per-process locks) and reads `sessions/<id>/` (file store) or `sessions.db` (SQLite store) for model, effort and same-session edit checks.
- Follow the active Devin CLI permission mode and sandbox. Do not pass Claude-only sandbox flags or request a blanket bypass.
- Pass the actual review worktree path, pinned base/head and submodule SHAs, initial working-tree status, PR description, linked issues, existing review comments, loaded guidelines/lessons, and local test/lint restrictions to every subagent, because Devin subagents do not inherit parent conversation history.

## Preparing role prompts

Before dispatch, translate the common preamble and assigned role template using this adapter. Include the applicable adaptations and Devin review checks below in the dispatched prompt so subagents receive consistent executable instructions:

- **All roles:** work on the assigned role/task and return the complete structured report directly in the final response. Remove native shared-task (`TaskList`/`TaskUpdate`) and peer `SendMessage` instructions; instruct the subagent to list any cross-role questions in a dedicated section of its report so the leader can broker them via `resume`. Apply the Devin context and permissions above instead of Claude-specific paths and settings.
- **`devil-advocate`:** start only after every Wave 1 report has arrived. Use the two-pass handoff below: spawn a fresh subagent to inspect raw artifacts first, then `resume` that same `agent_id` with the complete Wave 1 findings, check records, exclusion reasons and leader candidates for challenges.
- **`test-agent` and any role doing runtime validation:** user and host restrictions override the shared local test-execution instructions, including GPU work and collect-only. When execution is prohibited or unavailable, report evidence-backed coverage gaps and a proposed test plan, explicitly marked as not run. Do not present unexecuted test code as a verified suggestion or claim it passes.

## Devin review checks

Apply these checks to changed behavior and its related declarations, explanations and tests, including unchanged files. Keep the scope tied to the PR.

- **`rl-expert`:** trace changed options/backends through their owning schema (including inherited fields), validation and consumers; compare sibling declarations and adjacent error remedies with the newly accepted/rejected combinations. Check added, modified and related existing docstrings, comments, design flows and extension examples. Follow user-guide links to verify that target tables/examples include the promised backend or combination. For resource explanations, identify the executing process and allocator/stream/communicator owner and compare them with the text's subject. Missing new docstrings do not replace these checks.
- **`test-agent`:** for each changed branch or cross-backend call contract, identify the setup that reaches it and the assertion that would detect wrong or skipped behavior. Check mocks against the signature, attributes and return shape production actually inspects; verify library behavior from source/docs before flagging it. Distinguish matching implementations today from tests guarding their shared contract; an accepted parameter name alone does not validate payload contents. Search existing coverage before proposing another guard.
- **Coverage decisions:** distinguish unit, real-model, distributed, manual-run and recurring CI/nightly evidence where relevant. A broader test can reduce impact without making an ineffective local mock correct; a successful manual run does not establish recurring coverage. Keep discretionary test-matrix expansion a recommendation, separate from an unmet author request.
- **`comment-reviewer` and discovering agents:** match historical requests by concrete claim, target and requested edit. Preserve user-removed drafts; their disappearance is neither a code fix nor permission to restore them, and it does not exempt other locations or distinct issues. Record concrete excluded candidates with their specific evidence and reason. An existing-test exclusion needs its setup and detecting assertion; a duplicate exclusion needs the matching request's scope.
- **`devil-advocate`:** override the shared file-list disqualifier: an unchanged schema, diagnostic, test or document can require an update because of this PR. Require links to both the PR change creating that obligation and the missed update, and compare base/head to distinguish unrelated pre-existing defects. File-list absence alone does not establish a stale diff.
- **Leader and `devil-advocate`:** use the completion evidence below to distinguish discovery, verification and filtering. DA independently verifies the cited source and exclusions, including no-findings reports; omitted candidates receive peer verification and adversarial verdicts before editing. Keep these records internal.

## Discovery and completion evidence

For each changed behavior within a role's scope, record the affected contract, concrete source evidence, result (finding, checked with no issue, excluded with reason, or not applicable with reason), and actual execution status. Group related checks; a row per symbol or a fixed number of findings is not required. Use the following connections where the change makes them relevant:

- **Defaults and fallbacks:** When a change wraps, replaces or configures existing behavior, compare the base, head and pinned upstream behavior for both explicit inputs and omitted inputs. Trace defaults and fallbacks through configuration/environment lookup, normalization and the final consumer. Distinguish unset, empty, None and false where the implementation treats them differently. Tests or source checks using explicit overrides do not establish compatibility of the default path.
- **Behavior to explanations:** For each changed contract, use its concrete option, environment variable, API and dependency names to locate related docstrings, comments, diagnostics, design documents, support guides, READMEs and examples, including unchanged files. Read their relevant context and verify the specific claims about results, mechanisms, ownership, defaults, fallback behavior and dependency provenance against current source. Correct runtime behavior does not establish that its explanation is correct. After a named passage is fixed, check other passages making the same affected claim; searches locate evidence but do not replace reading it.
- **Work to observability:** when the PR compares the cost of a new processing stage, check which stage and population the existing metrics count and whether the new work reaches a logged metric. A missing metric is distinct from an already-requested benchmark or learning curve.
- **Claims to assumptions:** check numerical estimates and reference comparisons against batching/chunk boundaries, masks, denominators and the pinned reference's defaults and consumers. State the conditions under which a comparison holds; an estimate is not a measured result.
- **Copies to owners:** identify the defining declaration and all dependent producers/readers for copied formats, field names and values. Another module or schema in this repository is an owner too. Compare typed construction with handwritten payloads and the nearest sibling before dismissing a copy as repository-owned.

A file/member inventory, successful CI, resolved thread or completed agent report does not establish these checks. Before editing comments, the leader and DA must reconcile the evidence records with the changed behaviors; return unread or unexamined applicable checks to their owner and finish them. Do not describe a category as clean while its checks remain incomplete.

Owning specialists must identify the default/fallback paths and affected explanatory claims in their existing evidence records, with concrete inputs or passages, verifying source and outcome. Related cases may share a record; naming a file or saying "docs checked" is insufficient. DA must independently verify these dimensions, including source-backed no-findings conclusions, rather than repeating only API and runtime checks. Before comment editing, the leader must return any applicable but unexamined path or claim to its owner. Keep runtime behavior, default compatibility and explanation accuracy as separate conclusions; a clean result in one does not establish the others.

Keep independent claims separate during adjudication. Refuting a proposed crash or race does not refute a confirmed schema-contract or documentation mismatch at the same location. Record factual confidence separately from impact, apply the existing retention rules to the remaining claim, and show filtered candidates where those rules require it. Do not invent a runtime failure to justify a contract finding. Preserve explicit user exclusions rather than restoring declined comments.

## Independent discovery before challenges

Use one independent DA subagent for two passes, both after Wave 1 has reported. This replaces the shared immediate full-findings handoff in Devin CLI:

1. **Discovery:** spawn a fresh DA subagent (`run_subagent`, no `resume`) so it starts with a clean context. Supply the applicable instructions, review scope, raw PR description/discussions/diff, source location, pinned revisions and execution restrictions. Withhold Wave 1 reports and any leader-provided candidate list, suspected locations, verdicts or exclusion records. DA reads the artifacts and independently identifies affected contracts, potential omissions and source-backed clean results, then returns them to the leader. Do not treat this report as completion of the adversarial task.
2. **Challenges:** after receiving the discovery report, resume the same DA subagent (`run_subagent(..., resume=<da_agent_id>)`) with the complete Wave 1 findings, applicable check records, concrete exclusions and leader candidates. DA reconciles both sets, checks the evidence and exclusions, and returns either challenges for specific Wave 1 specialists or verdicts for every candidate, including its own discoveries. For each challenge, the leader resumes the owning specialist (`run_subagent(..., resume=<specialist_id>)`) with the challenge and evidence, then resumes DA with the specialist's reply (up to 2 rounds). Have the owning specialist independently verify new DA candidates before editing comments. Record both passes in the task ledger; adjudication is incomplete until the combined set and any missing checks are resolved.

This adds no agent role and does not change the comment-editor or posting approval gates.

## Test proposals and posting audits

The host/user execution limits above apply to every role, including bug-finder, and to collection, imports, stubs, dependency setup and lint. GPU detection is capability, not authorization. Where execution is permitted and available, run proposed tests before claiming they pass; otherwise report the statically established gap and a plan or example labelled not run.

For unexecuted proposed tests, override the shared verified-only test requirement and suggestion-block rules: use a language-tagged, non-committable example labelled not run. Comment-editor must preserve that form and execution status; the pre-POST `sugg` audit and pre-stage checklist accept "proposed test not run" as the reason. This exception does not change suggestion requirements for ordinary code fixes or weaken factual-premise checks.

## Task ledger and scheduling

Record task ID, role, dependencies, status, `agent_id`, received report summary/location, and unresolved questions. A small leader-maintained table is enough; persist it only when session/handoff instructions require that. Task states are queued, running, reported, or deliberately stopped. Mark a task reported only after receiving its substantive report, including an explicit no-findings report where applicable.

Preserve these dependencies in Devin CLI:

1. Launch all applicable Wave 1 roles in parallel with `is_background=true`, keeping work disjoint and read-only. Emit zero user-facing chat prose on any intermediate turn that dispatches, retries, or collects subagents — do not print a progress update or retry message before tool calls, because chat prose on a dispatch turn can trigger early end-of-turn and drop the `run_subagent` calls. Write the shared review brief to a scratch file first, then emit compact `run_subagent` calls directly with no prose wrapper. Once background subagents are launched, immediately continue leader work or collect every report with `read_subagent(agent_id=..., block=true)` (or completion notifications). If a background subagent failed because a required tool was denied, resume it in the foreground to approve the needed tool and finish its report.
2. After every Wave 1 report, run Wave 1b yourself: the `ask-bank-questions` task (**3.0 Question pass** in the shared workflow). Its findings join the Wave 1 set that DA challenges in step 4.
3. Broker any cross-role questions recorded in Wave 1 reports (for example docstring parameter checks with a submodule expert) by resuming the target specialist, and return any unexamined applicable checks to their owner before marking Wave 1 reported.
4. Launch the fresh `devil-advocate` discovery pass (`is_background=false` or `true`), collect its discovery report, then resume that same `agent_id` for the challenge pass with the complete Wave 1 set, leader candidates, check records and exclusions. Broker up to 2 rounds of challenges to Wave 1 specialists via `resume` and collect final verdicts for every candidate.
5. Only after both DA passes and the completion-evidence checks are finished, launch a fresh `comment-editor` subagent with the surviving findings (each tagged with its source lane) and body draft. The leader may not replace the editor pass with its own prose. If `comment-editor` flags a missing context question, broker it to the originating specialist via `resume` and resume `comment-editor` with the answer.
6. Stage the pending review only after the ledger shows every required report received and all outstanding passes completed. Keep logical role counts separate from the actual subagent count if any role was resumed; the preview and review body must describe the team that really ran.

The shared workflow's exception allowing continuation after a failed DA nudge does not apply in Devin CLI. Collect the DA verdicts before staging the pending review or posting a review. If recovery fails, report the incomplete pass; the hard gate remains closed.

## GitHub transport

Discover installed GitHub MCP tools first and prefer them when they provide the needed read/write operation. Otherwise check for `gh`. The shared `gh` examples are conveniences, not a dependency. Without `gh`, use an authenticated HTTP client such as Python `urllib.request` or `curl` against `https://api.github.com`:

| Shared example | HTTP equivalent |
| --- | --- |
| `gh pr view N` | `GET /repos/NVIDIA-NeMo/RL/pulls/N`; map `base.ref`, `base.sha`, `head.ref`, `head.sha`, `user.login`, and body/title |
| PR changed files | Paginated `GET /repos/NVIDIA-NeMo/RL/pulls/N/files` |
| PR commits | Paginated `GET /repos/NVIDIA-NeMo/RL/pulls/N/commits` |
| PR diff | `GET /repos/NVIDIA-NeMo/RL/pulls/N` with `Accept: application/vnd.github.diff`, or local merge-base/head diff |
| PR conversation/reviews | Paginated `GET /repos/NVIDIA-NeMo/RL/issues/N/comments`, `/pulls/N/reviews`, and `/pulls/N/comments` under the repo |
| Linked issue | `GET /repos/NVIDIA-NeMo/RL/issues/N` plus its paginated comments |
| `gh api PATH --method POST --input payload.json` | `POST /PATH` with the same JSON body |
| `gh api graphql --input payload.json` | `POST /graphql` with the same query/variables JSON |

Use GraphQL to obtain `mergeable`/`mergeStateStatus`, review requests, full review threads, and pending-review comment counts as required by the shared phases. Follow pagination; do not silently review only the first page. Use the current checkout's credential setup in the same shell, without printing credentials. Generate request bodies with `json.dump` and submit files/structured arguments; do not expand markdown or credentials through shell interpolation. Use a unique temporary directory for the review rather than shared `/tmp/q.json` filenames.

The approval gates apply equally to MCP tools and HTTP clients: the review request authorizes reading, not posting messages. Stage the pending review without asking; get explicit approval before publishing, except for a bot account (Phase 5, **The one exception**). Do not overwrite an existing user-owned pending review to make room for yours. Before publishing, read the pending review back and check that its body's last line starts with `` `nemo-rl-review: ``; if not, stop and add the footer first.

## Teardown

Collect all subagent reports first. Completed Devin subagents require no Claude `shutdown_request`. Report any incomplete required role honestly; teardown does not turn an incomplete pass into a completed review. Verify `git status --porcelain` is clean of any unintended subagent edits, and preserve pending drafts, user changes, and any required handoff record.
