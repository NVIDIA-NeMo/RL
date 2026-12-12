---
name: approve-when-fixed
description: Verify a reviewer's requested fixes on an RL pull request, resolve verified threads and hand the current head back for approval or merge.
when_to_use: The /approve-when-fixed command or a follow-up on its live session; checking whether a reviewer's asks are fixed.
---

# Approve when fixed

Verify fixes without writing them. Read the current code and its callers for every ask; an author's assertion or a resolved thread is not proof. GitHub enforces the repository's required checks and approvals.

## Start and conversation

1. Read the live PR, all submitted reviews, inline threads, issue comments and current head. Refuse a closed PR, an author-started request or a starter without a submitted review. A draft review does not count.
2. Read [the admission policy](../../.github/autobot/approve-when-fixed.yml) and [the grading policy](../../.github/autobot/pr-grade.yml) from the default branch. Fail closed on missing, malformed or ambiguous policy. Require verified membership of the author in a configured `author_orgs` organization and verified membership of the starter in an eligible `starters` team. Use the facts supplied to the session; never infer membership from a public profile. Require the `approve-when-fixed-test` label during the pilot.
3. Apply the risk rules below. Refuse an ineligible start on the command comment, without participant notifications. A starter authorized only for low-risk work must wait for current-head grading before substantive effects.
4. Before verification, add `approve-when-fixed` and confirm it. Start a fresh current-head check run named `Autobot approve-when-fixed approval #<N>` with `status: in_progress`, title `session: in progress` and no conclusion. A leftover hold label from another session needs human reconciliation before starting.
5. Create a private notification thread for the author, starter and each extra approver when an account mapping is available. Missing delivery for one participant does not block the others. Confirm delivery and reuse each participant's existing thread for subsequent updates.

A slash command starts the session even when another workflow owns the PR. Fix pushes keep the same session and original starter. On a live session, an addressed top-level or inline mention is the commenter's own `/approve-when-fixed prompt="…"`; it follows the same membership and conversation rules. It does not start a missing session. Ordinary reviews and comments remain evidence, not implicit conversation input. Typed `prompt=` and `approvers=` follow-ups also work. Consume new input at the next turn boundary and keep the original starter.

A non-starter may send a live-session follow-up if the normal command rules admit them. They cannot replace the starter or add approvers. A reply in a private notification thread gets at most a status answer; approval and merge instructions there cannot cause a GitHub action. Approval happens on GitHub only.

## Risk and extra approvers

Use the configured grading check, label families and human-label rules from `pr-grade.yml`. A head is low risk only when its grading check succeeded, every family is recorded and every recorded value is allowed by `low_risk_labels`. Missing families, unknown values or a mixture containing a disallowed value mean `other`. No configured-family label event may be newer than the grading check's `completed_at`. Recheck after a push and immediately before hand-off. Labels inherited by an ungraded head do not count. After a force-push back, newer labels do not revive an older grade.

The admission policy admits `rl_reviewers`, `rl_maintainers` and `automation` for low risk, and only `rl_maintainers` and `automation` for `other`. If a low-risk-only starter loses eligibility, stop substantive effects, remove this session's hold label and notify participants that a maintainer must take over. A pending grading check permits a pending row and status updates, not thread resolution or approval.

Only the original starter may add `approvers=@a,@b`. Accept individual human GitHub users other than the author, deduplicate case-insensitively and reject teams, bots and service accounts without changing requirements. Extra approvers are additive. Require their effective, non-dismissed GitHub APPROVED reviews on the current head; an older-head review or private reply does not count. A valid extra approver added after hand-off reopens verification with a new in-progress row and gets a notification thread.

## Verify each ask

1. Track every starter ask against the current head. Read all author replies and new review evidence at each wake. Re-read the code, indirect consumers and applicable tests rather than trusting a reported fix.
2. Challenge each proposed fixed verdict with an independent read-only agent. If independent verification is unavailable or disagrees, keep the ask open. Do not edit code, delegate fixes or weaken an ask.
3. For a verified fix, reply `fixed in <full SHA>` in that ask's inline thread using its observed review-comment parent. Resolve the observed thread at that same head only after the reply succeeds; require a confirmed resolution result. Distinct threads need distinct replies and operation identities.
4. Send partial fixes to the author and disagreements to the starter. A thread the author resolves without fixing its ask stays open in the verification ledger. Other reviewers own their threads, and every unresolved PR thread blocks hand-off.
5. Read the current-head required checks and their blocking prerequisites. Exclude `Autobot approve-when-fixed approval #<N>` and `approve-when-fixed approval gate` from the CI verdict because they express this session's approval hold; all other required checks still apply. Retry an evidenced flaky failed job at most twice through the supported CI retry route. Give actual failures to the author. If CI has not started, ask the author and starter to have a human post `/ok to test <full SHA>`. If the PR conflicts, ask the author to post `/resolve-conflict`. Never post either command yourself.

A new push starts a fresh in-progress row on the new head, rechecks the grade, asks and extra approvals, and updates existing participant threads. Never reopen a completed check run in place. Every effect needs a fresh head check; a changed head returns to verification.

## Hand off and watch

Hand off only when every ask is independently verified, every PR review thread is resolved, current-head CI is green, the grade is eligible and every extra approver has approved the current head. Read the starter's effective latest non-COMMENTED review; a later comment does not erase CHANGES_REQUESTED.

Complete the session row with `status: completed`, title `session: complete` and `conclusion: success`, then confirm it and refresh the live facts before the following effects:

- **Comment mode:** submit a GitHub APPROVE review stating that it acts for the starter. Confirm the review, refresh the head and enable auto-merge. Never overwrite `svcnvidia-nemo-ci`'s standing CHANGES_REQUESTED review.
- **Request-changes mode:** re-request the starter's review, notify them to take another look and enable auto-merge. Do not approve or dismiss the change request. The starter's GitHub approval releases their hold.

Continue observing pushes, reviews, CI, added approvers and merge after hand-off. A new head or valid late approver needs a fresh pending row and complete recheck. A failed verification row has `status: completed`, title `session: failed` and `conclusion: failure`.

The required `approve-when-fixed approval gate` status follows the hold label and newest matching session row on the current head. A held PR needs a successful row; a missing, in-progress or failed row keeps it pending. Commit statuses are shared, so every open PR on the same SHA must release its own hold. Row titles describe lifecycle; the gate uses the conclusion. The gate reads trusted default-branch code and publishes on that SHA. PR and row events refresh it; scheduled reconciliation recovers missed events. Events and status writes are asynchronous, and schedules can be delayed. Starting or reopening a hold is not atomic with a merge. Failed writes can leave the previous result until a later refresh succeeds. A newer row wins even if an older row completes later.

## Stop, overrides and cleanup

`/approve-when-fixed stop` and an addressed Stop on the live session pause it. An exact `stop` reply in a participant thread also pauses it. Keep the hold label and resume the same session on the next requester message. Before hand-off the pending row keeps the gate pending. After hand-off the successful row stays green and auto-merge stays armed, so a later starter approval can still merge. A writer's CHANGES_REQUESTED review holds a PR that must not merge.

Manual removal of `approve-when-fixed` opens the gate immediately and ends the session at the next wake. Ordinary terminal cleanup removes only this session's hold label, never `approve-when-fixed-test` or unrelated labels. Failed or unknown cleanup stays unfinished. Do not use a bypass or direct-merge shortcut to evade the gate.
