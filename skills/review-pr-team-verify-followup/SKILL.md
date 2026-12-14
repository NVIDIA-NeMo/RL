---
name: review-pr-team-verify-followup
description: After a published PR review, check fixes and new commits, close fixed threads, publish follow-ups
user-invocable: true
argument-hint: <pr-number> [owner/repo] | <GitLab MR url>
---

# Verify follow-up on a published review

Run this when the author has pushed since your review. It:

1. checks every thread you started against the code, **open or resolved**, and closes the open
   ones that are fixed;
2. does the same for threads from **other reviewers**, approved or not, and from the repo's
   **review bot** (see **The review bot**);
3. reviews the new code since the last check, not just the old threads;
4. publishes short follow-ups for partial fixes;
5. stops and hands back to you when it finds something you should judge;
6. on a branch in the repo itself, fixes small asks on the whitelist itself (docs, comments,
   unit tests; see `fixable-changes.md`), from anyone's thread, after checking each is right.

Problems with the branch itself (merge conflicts, failed lint, DCO) are not review asks, so this
skill leaves them alone. Whatever watches the PR (a person, or a babysit loop if you run one)
fixes those.

It runs the same way by hand and unattended (for example, a babysit loop can run it in a subagent
after the author pushes). It never asks a question. It ends with one `VERIFY_RESULT:` line (see step 9).

Default repo: `NVIDIA-NeMo/RL`. "You" / "the reviewer" = the `gh`-authenticated user (`gh api user --jq .login`).

**GitLab MR** (argument is a `$GITLAB_HOST/<project>/-/merge_requests/<iid>` URL):
run the same workflow with the calls in **GitLab MRs** at the end of this file. Every rule and
step below still applies; that section only swaps the calls and adds one step (threads the
author resolved).

## Rules that apply to every step

- **Load the same review rules as `/review-pr-team` before step 2.** Read every
  `../review-pr-team/references/*.md` next to this skill's folder (and a `details/` file when its rule applies),
  `../review-pr-team/question-bank.md`, and every `~/.claude/review-memory/<repo>/*.md`
  that exists (an empty glob is fine). They bind steps 2, 3 and 6: judging a fix, reviewing new code,
  and answering an author's question. A rule beats copying nearby code: on #4979 (2026-11-13) this
  skill answered "keep the new test line full tier" by copying the native line, against the rule
  that new `run_test` lines must be `fast`, because it had read only the repo's `CLAUDE.md`.
- **It may run in the session that wrote or suggested the code.** Only the first review needs
  fresh eyes: a session that worked on a PR for hours is blind to its own mistakes, so
  `/review-pr-team` refuses that session. This skill checks asks that review already made, against
  the code, so it may run there, and in the babysit loop.
- **No questions. Running this skill is the go-ahead for exactly these, without asking:**
  - close threads it judges fixed or moot (yours, and any other reviewer's);
  - publish follow-ups on **your own earlier asks** (partial fixes);
  - edit or trim the comments it staged on an earlier run;
  - push fixes for asks on the whitelist (step 1b, `fixable-changes.md`), fast-forward only, and
    post `/ok to test` once for the round.
- **It never publishes a new finding.** A new finding is: a bug or worrying change in the new
  code, or a thread from a reviewer who approved that turns out not to be fixed. Those are staged
  in the pending review, and the run ends with `STOP`. You decide.
- **Publish only a pending review that holds nothing but this skill's own follow-ups and
  replies.** If it holds a new finding, or anything this skill did not write (your own drafts),
  stage only and end with `STOP`.
- **Evidence, not the author's word — but read the word first.** A reply saying "fixed" proves
  nothing on its own. Still read every reply before judging: it tells you which fix they chose, where
  it lives, and what they skipped and why. Use it as a map, then check the code at the new head.
- **Enumerate with GraphQL**, never REST (REST under-reports pending and threaded comments).
- **One pending review per user per PR, and it is shared with you.** Never delete a pending review
  that holds anything you wrote. Re-read it live before every change. Every comment shows as your
  login, mine included, so authorship cannot tell them apart: only the record file (below) can. A
  comment not in the record is yours: leave it alone. A recorded comment that is gone was deleted on
  purpose: drop it from the record and do not raise the same point again.
- **Other reviewers' threads are handled too, approved or not.** Reviewers often leave a review and
  go, and one person runs this per PR, so closing their fixed threads is fine: push the allowed fix
  (step 1b), reply `fixed in <sha>` and resolve it. One that is not fixed stays open with no reply:
  it is the author's work, so the run cannot end `CLEAN`. Never @-mention them. (Seen on #5676: a
  reviewer's 24 threads waited a day because this rule used to say hands off.)
- **Check for someone else's work right before you write.** Another person may run their own loop
  on the same PR. Re-read the PR head just before a push, and the thread just before a reply or
  resolve. If either changed since you read it, drop that write and redo that part at the new state.
- **A resolved thread is not a fixed thread.** Anyone can click resolve. Check every resolved
  thread of yours, of any other reviewer, and of the review bot against the code, unless you
  already judged it fixed or moot (`judged` in the record). An author resolving it, or replying
  "Fixed in <sha>", is a claim to check, not proof (step 2a).

## The review bot

`svcnvidia-nemo-ci` on GitHub `NVIDIA-NeMo/RL` posts review threads of its own (`**C1 · 1 action
item.**` and so on). They may be real bugs your review missed, and `main` will not merge while one
is open. Treat its threads like yours in steps 2, 2a and 5: validate each, open or resolved,
and close an open one only when it is really **fixed** or **moot**. The differences:

- Never stage a follow-up or reply on a bot thread. A bot thread that is **partial**, **not
  addressed** or **needs reviewer** goes in the report as a line for the reviewer ("bot C2 on
  patches.py: not fixed — <why>; you decide whether it can be resolved"), and the run ends with
  `STOP`. The human decides whether the bot was right.
- If such a thread is resolved, reopen it (`unresolveReviewThread`) so it still blocks the merge
  until the human decides.
- **Anchor new comments against the CURRENT head** (`addPullRequestReviewThread` reads `line`
  against the current head, not the review's commit).
- **SHAs in replies are the full 40 characters, plain text, no backticks**, so GitHub auto-links them.
- **Never merge, never approve.** Approval is the job of `/approve-and-enable-automerge` (the
  babysit runs it after a `CLEAN` result).
- Plain, short words. No: load-bearing, non-trivial, orthogonal, leverage, semantics, canonical,
  idempotent, delta, by construction.

## The record file

`~/.cache/review-pr-team-verify-followup/<owner>-<repo>-<pr>.json` (for example
`NVIDIA-NeMo-RL-4106.json`). It is how a later run tells its own staged comments from yours, and
where the last check stopped. Missing file = first run.

```json
{
  "last_verified_head": "<40-char sha>",
  "next_c": 12,
  "pending_review_id": 5748519947,
  "staged": [
    {"node_id": "PRRC_…", "db_id": 2511111111, "kind": "followup", "about": "<old thread url>", "body_start": "**C9 · 1 action item.**"},
    {"node_id": "PRRC_…", "db_id": 2511111112, "kind": "new", "about": "nemo_rl/x.py:120", "body_start": "**C10 · 1 action item.**"},
    {"node_id": "PRRC_…", "db_id": 2511111113, "kind": "reply", "thread_id": "PRRT_…", "body_start": "fixed in 1a2b…"}
  ],
  "resolve_after_publish": [{"thread_id": "PRRT_…", "root_comment_id": 2400000000, "reply": "partially addressed in … — follow-up: …"}],
  "judged": {"PRRT_…": {"verdict": "fixed", "head": "<40-char sha>"}},
  "triaged": {"PRRT_…": "fixed_by_us" },
  "self_pushed": ["<40-char sha>"]
}
```

`triaged` maps every open thread step 1b has looked at to `fixed_by_us`, `not_fixable` (not on the
whitelist, or the author said they would do it) or `pushed_back` (the ask was wrong). The babysit
reads it: an open thread missing from `triaged` makes verify due at once. `self_pushed` lists the
commits step 1b pushed, so the babysit does not wait a tick for them.

Write it after every change to the PR, not only at the end, so a crash mid-run leaves it true.
A staged comment counts as this skill's only when its `node_id` is in `staged` **and** its live body
still starts with `body_start`. If you edited it, it is yours now: leave it.

## Workflow

### 1. Collect the state

1. PR head, base, author, commits, CI status:
   `gh pr view N --repo R --json headRefOid,baseRefName,author,commits,mergeStateStatus` and `gh pr checks N --repo R`.
2. **All** review threads with GraphQL, open and resolved: for each, `id`, `isResolved`,
   `resolvedBy.login`, `isOutdated`, `path`, `line`, and its comments (`id`, `databaseId`,
   `author.login`, `body`, `url`, `originalCommit.oid`). Sort them by who started the thread:
   - **mine** — first comment is yours;
   - **bot** — first comment is the review bot's (see **The review bot**);
   - **approved reviewer's** — the starter's latest review is `APPROVED`, or was an approval that a
     later push dismissed (timeline `review_dismissed` with `dismissed_review.state == "approved"`);
   - **others** — everyone else. Validate their threads like yours (step 2); what follows a verdict
     is in **Other reviewers' threads are handled too** above.
3. Your PENDING review, if any (`reviews(states: PENDING)`), read live. Split its comments into this
   skill's (per the record file) and yours.
4. Leftovers from an earlier run: if `resolve_after_publish` is not empty and the review those
   replies were in is now published, resolve those threads now and clear the list.
5. Baselines:
   - for threads: the reviewed commit (the review's `commit_id`, or each thread's `originalCommit`);
   - for new code: `last_verified_head` from the record, or on the first run the commit of your
     latest published review.

### 1b. Fix what is on the whitelist

Read `fixable-changes.md` next to this file. Skip this step on a fork's branch
(`isCrossRepository` true), when `mergeStateStatus` is `DIRTY`, and when the head is a draft the
author is clearly still pushing to (a commit in the last 15 minutes).

1. For each **open** thread from anyone (yours, the bot's, any reviewer's) not already in
   `triaged`, read the whole thread. Mark it `not_fixable` unless its ask fits an **Allowed** row
   and the author has neither pushed back nor said they are on it.
2. For each fixable one, make the change and check it per **Check before you push** in that file.
   An ask that turns out wrong is `pushed_back`. Handle it as that file says.
3. Push every fix of this run as **one commit**, on top of the live head, with the Git Data API.
   Never check out the branch, and never force:
   1. `POST git/blobs` for each changed file;
   2. `POST git/trees` with `base_tree` = the head's tree;
   3. `POST git/commits` with `parents` = [head]. The author and committer are the reviewer, with
      their work email (`git config user.email`), so DCO passes. The message is
      `<type>(<scope>): <what> (review follow-up)`, then `Signed-off-by:` with the same name and
      email.
   4. Re-read the PR head. If it is no longer the head you built on, someone else pushed: drop the
      commit and go on at the new head. Otherwise `PATCH git/refs/heads/<branch>` with
      `force: false`.

   If the ref update fails because the author pushed meanwhile, drop the commit, mark nothing
   fixed, and carry on with the run at the new head. The next run tries again.
4. Record the sha in `self_pushed`. On each thread it fixed:
   - anyone's (yours, the bot's, any reviewer's): re-read the thread; if nobody else replied or
     resolved it meanwhile, reply `fixed in <sha>`, resolve it, mark it `fixed_by_us`, and add it to
     `judged` as fixed.
5. Post `/ok to test <full-new-head-sha>` once, after the round's push (single space after `ok`,
   per copy-pr-bot), unless the branch is `DIRTY`. One trigger per run, not one per fix.
6. Write the record, then run the rest of this skill **at the new head**. Step 3 reviews the
   pushed commit like any other new code, at the same bar.

A run that pushed fixes can still end `CLEAN`. These are small by design, and auto-merge waits for
CI on the new head anyway.

### 2. Validate each thread (mine, the bot's, and other reviewers')

For each thread, do these four things **before** looking at diffs. Skipping them is how a quick
grep sweep produces wrong verdicts in both directions (on #3380 one pass called a fixed thread "not
addressed" and an unmet ask "fixed").

1. **Read the author's reply in the thread.** It usually names the fix they picked and the file:line,
   or explains why they skipped part of the ask. A reply that pushes back is input to your verdict,
   not noise to ignore.
2. **Re-read the original comment and list every fix it offered** ("(a) … or (b) …", "a script —
   or a description"). Check each one. Finding that option (a) is absent proves nothing if they did (b).
3. **Check the problem, not the line flagged.** Ask "can two packed datasets still collide
   silently?", not "is `task_name` still a constant?". An unchanged flagged line does not mean
   unfixed: the fix often lands somewhere else (a guard above it, a check at setup, a config check).
   When you can, re-run the failing case from the comment.
4. **Judge against the real need, not the comment's wording.** If the wording is met but the need
   is not (the docs describe the format, but nobody could produce the file from them), the verdict
   is **partial**.

Then find what changed:

- **Normal push:** `git log <reviewed>..<head>` and diff each new commit against the lines the thread is about.
- **Rebase, force-push, or a merge from the base** (the reviewed commit is not an ancestor of the
  head, or a merge commit brought the base in): compare the PR's own
  change before and after. Take `git diff <old-base> <old-head> -- <file>` against
  `git diff <new-base> <new-head> -- <file>`, looking only at the `+`/`-` lines. Base drift is not the
  author's change. Also re-check anything the review predicted a rebase would break: it may have landed.
- **Applied suggestion blocks:** diff the hunk the author applied and read its `-` lines. A one-click
  apply can swap a function header or delete code. `-1 +35` on a file you expected only to grow is the tell.
- **Re-run the check** the comment was about: the lint hook, the unit test, the grep, the failing command.
  Fixing the symptom is not the same as fixing the cause.

Verdicts:

| Verdict | When |
|---|---|
| **fixed** | The problem the comment was about is gone, the check passes, and it is obvious. Matching the comment's wording is not enough. |
| **partial** | Some of the ask landed; a specific piece (a file:line, a test, a doc copy) is left. Also: fixed, but the fix created a new problem on the thread's own lines. Also: the wording is met but the user's need is not. |
| **not addressed** | Nothing relevant changed — confirmed after reading the reply and checking every offered fix. One grep cannot prove absence. |
| **moot** | The code the comment was about is gone, or the premise no longer holds. Treat like fixed if the risk is gone; say why. |
| **needs reviewer** | The author's reply hands the reviewer a decision or a question: "that is your call", "up to you", "should we …?", or a part they say they cannot do and leave to you. The code may be fine; the thread is still not done. Never close it, even if the author resolved it (reopen it on GitLab). Stage a **draft reply** on that thread in step 6 that continues the discussion: answer the question with one recommended next step (who does what, in which file or job), backed by what you checked. The run ends with `STOP`, so the reviewer sees the draft before anything is published. |

**Read the whole reply, not just the code.** An author who resolves their own thread and adds
"X is your call" has not finished it. Seen on an internal MR (2026-11-05): the C3 reply said opencv in the
Megatron lanes was "your call", the author resolved the thread, verify called it fixed and returned
`CLEAN`, and the babysit approved and armed auto-merge before the reviewer saw the question.

**A new runtime requirement the reply mentions is a new finding**, not context. On the same reply:
"the container does not ship cv2 … the encoder now raises at construction". That changes what the
default path needs to run, so stage it in step 6 rather than listing it as a note.

Only mark a thread **fixed** or **moot** when you checked the code yourself or a verifier gave
evidence you confirmed. These get closed without a second look, so when in doubt, call it
**partial**.

**An approved reviewer's thread** that is fixed or moot gets closed like yours (step 5). One that
is **partial** or **not addressed** is a **new finding**: the reviewer may think it was fixed when
it was not. Stage a comment on it (step 6) and the run ends with `STOP`.

**A thread of a reviewer who has not approved** that is fixed or moot is closed like yours (step 5).
One that is **partial** or **not addressed** stays open with no reply: it is the author's work, and it
keeps the run from `CLEAN`.

If a PR rebase changed the SHAs, map each SHA the author cites to its new SHA by subject or content,
and reply with the new one.

### 2a. Re-check resolved threads

Take every **resolved** thread of yours, the bot's, and any other reviewer's that is not already
in `judged` as **fixed** or **moot**. This includes threads the author resolved with a "Fixed in
<sha>" reply: check that commit's change yourself. Validate each exactly as in step 2. Then:

- **fixed / moot** → leave it resolved and record it in `judged` with the head. If the thread has
  no `fixed in <sha>` reply from you and no pending review exists, add one (the step 5 reply), so
  the thread shows it was checked. Otherwise skip the reply.
- **partial / not addressed / needs reviewer**, your thread → reopen it (`unresolveReviewThread`)
  and treat it as an open thread with that verdict.
- **the same, on a bot or another reviewer's thread** → reopen it and handle it as a new finding
  (reviewer, step 6) or a line for the reviewer (bot). Either way the run ends with `STOP`.

Seen on #5266 (2026-12-10): the author resolved both bot threads with "Fixed in 068d392", and no
one checked those fixes before the babysit asked for approval.

### 3. Review the new code

Review the PR's own change between the new-code baseline and the head. This is how a bug added
while fixing the review gets caught.

- Compare the PR's own diff at both commits as in step 2 (merge-base to baseline, merge-base to
  head), so merges from `main` and rebases drop out of the interdiff.
- Empty interdiff → skip the interdiff read, but still check point 3 below.
- Step 2 covers each thread's own lines, including a problem a fix created there. This step covers
  the rest, which nobody has reviewed yet:
  1. **Code a fix reaches outside its thread's lines:** callers of a changed function, a changed
     default, other recipes that inherit a changed config.
  2. **Refactors or new features added alongside the fixes** that no thread asked for.
  3. **What the base brought in:** if the PR was rebased or merged the base since the baseline, code
     that landed on the base and now meets the PR's change (a new caller, config or guard the PR
     does not handle). The interdiff leaves base code out as not the author's change; the
     combination is still new.
- **Don't re-raise an open thread.** That is step 2's verdict.
- Read it as a reviewer, using the repo's review rules (`CLAUDE.md` **Code Review**), its
  coding skills, and the review rules loaded at the start (see **Rules that apply to every step**). **High confidence only:** bugs, logic errors, a check made weaker (raised tolerance,
  deleted assert, new skip or xfail), new behavior with no test, a silent wrong-config path, and a
  change that undoes a fix an earlier thread closed. No style, no nits, no naming.
- A big interdiff can go to a subagent when you can start one (a subagent running this skill
  usually cannot; then read it yourself). Confirm each candidate against the code before keeping it.

Each confirmed finding is a **new finding**.

### 4. Bring the staged review up to date (later runs)

If the pending review holds this skill's comments from an earlier run, check each against the new
head, one comment at a time:

- **The point is now fixed** → delete that one comment (`DELETE repos/$R/pulls/comments/$DB_ID`) and
  drop it from the record. If it was a follow-up on an old thread, that thread is now **fixed**:
  close it in step 5.
- **Partly fixed, or the text no longer matches the code** → edit it in place with GraphQL
  `updatePullRequestReviewComment` (`pullRequestReviewCommentId` = its node id). Keep its C number.
- **Its line is gone** → delete it and re-add it on the new line (step 6).
- **Still right** → leave it.

Never touch a comment that is not this skill's. If the pending review ends up with no comments and an
empty body, re-read it live; if it is still empty, delete it (nothing of yours can be in it).

### 5. Close the fixed threads

For each open **fixed** or **moot** thread (yours, the bot's, or any other reviewer's):

- **No pending review on the PR** → reply directly, then resolve:
  ```bash
  gh api repos/$R/pulls/$N/comments/$ROOT_COMMENT_ID/replies --method POST -f body="fixed in $FULL_SHA"
  ```
  ```bash
  gh api graphql -f query='mutation($t: ID!) { resolveReviewThread(input: {threadId: $t}) { thread { isResolved } } }' -f t="$THREAD_ID"
  ```
  Verify each shows `isResolved: true`.
- **A pending review exists** → GitHub rejects direct replies while it does. Add the reply to the
  pending review instead (GraphQL `addPullRequestReviewThreadReply` with `pullRequestReviewId` and
  `pullRequestReviewThreadId`), record it as `kind: "reply"`, and put the thread in
  `resolve_after_publish`. It is resolved once the review is published (step 8, or step 1.4 of a
  later run).

The reply is exactly `fixed in <sha>`, nothing else. For moot threads, one short sentence saying
why it no longer applies is fine.

### 6. Stage follow-ups and new findings (PENDING)

Add to the pending review (create one if there is none: REST `POST /pulls/N/reviews` without
`event`, `commit_id` = current head; add threads with GraphQL `addPullRequestReviewThread`, plus
`startLine` for multi-line anchors):

- one **follow-up** per **partial** thread of yours, anchored on the current head where the
  remaining work is. Do not reply inside the old thread yet;
- one **new** comment per new finding (step 2 approved-reviewer leftovers, step 3);
- one **reply** per **needs reviewer** thread, inside that thread (GitHub: pending
  `addPullRequestReviewComment` with `inReplyTo`; GitLab: a draft note with
  `in_reply_to_discussion_id`). It takes the next free `C<n>` ID and gives one recommended answer
  to the author's question, with the evidence you checked. Record it with `kind: "new"` so step 7
  stops on it.

**Any ask that is a small, clean code change gets a one-click `suggestion` block**, including the
answer to an author's question ("make this line `run_test fast`"). A suggestion replaces the lines
its thread is anchored on. So when the line to change is not the thread's anchor (the usual case
for a reply), skip the reply and put the ask in a new comment on the line that changes, linking the
author's question. Only describe the change in words when it cannot apply cleanly (several files, or
code you cannot write exactly). Seen on #4979 (2026-11-13): the C93 thread sat on lines 47–48, the
line to change was 51.

Skip any point already staged (step 4 kept it) and any point you deleted. A leftover with no line to
anchor on (for example, stale text in the PR description) goes in the review body. Record every
comment you add, with its `kind`, before moving on.

Each comment is written for the author, who has not read your notes. Follow the same comment rules
as `/review-pr-team`:
- an actionability line with the comment's ID (`**C<n> · 1 action item.**`). Take `next_c` from the
  record (or the review's next free number on a first run); never reuse a retired number;
- a bold one-line TL;DR saying what is still left (or, for a new finding, what is wrong);
- **Fixed:** what already landed, with a permalink (follow-ups only);
- **Still open:** exactly what remains, with a permalink to every place;
- one `### AI-1` with a `suggestion` block, or one clause saying why it can't be one;
- permalinks pinned to the new head, and a link back to the original thread when there is one.

Cut anything not worth another round. Drop leftovers that your own earlier suggestion caused, and nits.
Check the count with GraphQL `comments.totalCount`.

### 7. Publish, or stop

Re-read the pending review live, then pick the first that matches:

| Pending review | Do | Result |
|---|---|---|
| holds a `new` comment, or any comment not in the record | nothing more; leave it staged | `STOP` |
| any thread is **needs reviewer**, or the report would list anything "for you to decide" | nothing more | `STOP` |
| holds only this skill's `followup` / `reply` comments | publish it (below), then step 8 | `FOLLOWUPS_PUBLISHED` |
| a bot thread is not fixed (step 2 or 2a) | nothing more | `STOP` |
| none, and some of your threads are still open (not addressed) | nothing | `OPEN` |
| none, none of your or the bot's threads are open, and every resolved one is judged fixed or moot | nothing | `CLEAN` |

Publish: `gh api repos/$R/pulls/$N/reviews/$REVIEW_ID/events --method POST -f event=COMMENT`,
passing `-f body=...` in that same call if the review has a body (a pending body can be lost at
submit). Confirm the review state is `COMMENTED`.

`CLEAN` needs every open thread closed, other reviewers' included: `main` will not merge while any
thread is open.

`CLEAN` means **nothing is left for the reviewer**. If your report would say "left for you",
"your call", "open question" or similar anywhere, the result is `STOP` with that question as the
reason. A `CLEAN` result leads straight to an approval and auto-merge, so it must never carry a
question for the reviewer.

### 8. After publishing: close the old threads

A pending comment's link only works for its author, so this waits until the review is published.
For each partial thread that got a follow-up:

```bash
gh api repos/$R/pulls/$N/comments/$ROOT_COMMENT_ID/replies --method POST \
  -f body="partially addressed in $FULL_SHA — follow-up: $NEW_COMMENT_URL"
```

Then resolve it with `resolveReviewThread`, and resolve every thread in `resolve_after_publish`.
The follow-up comment is now the one open place for the remaining work. Clear those entries from
the record.

### 9. Report

Set `last_verified_head` to the head you checked and write the record. Then tell the reader:

- a table: thread link, one-line finding, **what the author's reply claims**, verdict, evidence
  (permalinks at the new head), the commit that did it. Putting the claim next to the verdict makes
  any disagreement visible;
- which threads were closed (and by which commit), including other reviewers' and the bot's;
- which resolved threads you re-checked (step 2a), and the verdict for each;
- which follow-ups were published, and which comments are staged (with links) and why;
- which threads were **not addressed** (no reply posted on those, by design);
- other reviewers' threads left open (not fixed): who, and how many;
- what step 1b pushed (sha, which threads, how each was checked), what it pushed back on and
  why;
- the CI status on the new head.

The `head=` in the result line is the head **after** any step 1b push, so the babysit treats the
run's own commit as checked.

End with exactly one line, so the babysit can read it:

```
VERIFY_RESULT: <CLEAN|OPEN|FOLLOWUPS_PUBLISHED|STOP> head=<40-char sha> <short reason>
```

For `STOP`, the reason says what needs a human: "2 new findings staged", "your own drafts are in the
pending review", "@x's thread on foo.py not really fixed".

## GitLab MRs

Same workflow, rules, verdicts, comment format and `VERIFY_RESULT:` line. Only the calls change,
plus one extra check (threads the author resolved). First used on an internal GitLab project, 2026-11-05.
Skip step 1b on GitLab for now: the whitelist and its push steps are written for GitHub
`NVIDIA-NeMo/RL` only (added 2026-12-11).

**Setup.** `P` = the URL-encoded project (`<group>%2F<project>`), `N` = the MR iid. Use `glab api`
(never the GitLab MCP), **with the sandbox off** (sandboxed `glab` cannot reach the trust store).
"You" = `glab api user --jq .username`. The record file is
`~/.cache/review-pr-team-verify-followup/<project-with-dashes>-<iid>.json`
(for example `mygroup-myproject-42.json`). It has one more field, `judged`: `{discussion_id: {"verdict", "head"}}`,
so a resolved thread already judged fixed is not re-checked every run.

| GitHub | GitLab |
|---|---|
| PR head, base, author | `GET projects/$P/merge_requests/$N` (`sha`, `target_branch`, `author.username`, `draft`, `has_conflicts`, `head_pipeline`) |
| review threads (GraphQL) | `GET .../merge_requests/$N/discussions` (paginate). A thread = a discussion whose first note is `resolvable`. Starter = `notes[0].author.username`; open = `notes[0].resolved` is false; `resolved_by` says who closed it. |
| reviewer approved | `GET .../merge_requests/$N/approvals` → `approved_by`. An approval reset by a push counts too: a system note "approved this merge request" by that user, followed by "reset approvals from @user". |
| your pending review | your draft notes: `GET .../merge_requests/$N/draft_notes` (it returns only yours) |
| reviewed commit / rebase compare | `GET .../merge_requests/$N/versions` gives each push's `base_commit_sha` and `head_commit_sha`. The reviewed version is the one current at your review (or `last_verified_head`). Fetch with `git fetch <remote> refs/merge-requests/$N/head` and the old SHAs, then compare `git diff <old-base> <old-head>` with `git diff <new-base> <new-head>` as in step 2. `pr-delta.sh` is GitHub only. |
| reply `fixed in <sha>` | `POST .../discussions/<id>/notes -f body="fixed in <40-char sha>"`. Allowed even while you have drafts (unlike GitHub), so no `resolve_after_publish` is needed for fixed threads. |
| resolve / reopen a thread | `PUT .../discussions/<id> -F resolved=true` / `-F resolved=false` |
| stage a comment | `POST .../draft_notes` with `note` and a text position on the current version: `position[position_type]=text`, `position[base_sha]`, `position[start_sha]`, `position[head_sha]` (all three from the MR's `diff_refs`), `position[new_path]`, `position[old_path]`, `position[new_line]`. A comment with no line (the "review body") is a draft with no position. A reply inside a thread is `in_reply_to_discussion_id=<id>`. |
| edit a staged comment | `PUT .../draft_notes/<id>`. **Re-send the full `position`** every time: a PUT with only `note` wipes the line anchor. |
| delete a staged comment | `DELETE .../draft_notes/<id>` |
| publish the review | Publish each draft **one by one**: `PUT .../draft_notes/<id>/publish`. **Never `bulk_publish`**: on an internal MR it also approved the MR. After publishing, re-read `approvals`; if your approval appeared and was not there before, `POST .../unapprove` and end with `STOP` ("publishing approved the MR; undone"). |
| permalinks | `https://$GITLAB_HOST/<project>/-/blob/<40-char sha>/<path>#L<n>`; a note is `<MR url>#note_<id>`. A full SHA in plain text auto-links. |

**Extra check in step 1: threads the author resolved.** Authors here often resolve threads
themselves without a word from you (all 8 on one internal MR). So besides open threads, collect every thread
of yours, and of any other reviewer, that is **resolved by someone other than you** and not in
`judged` with verdict `fixed`/`moot`. Validate each like an open one in step 2. Then:

- **fixed / moot** → leave it resolved, post nothing (the author already closed it), record it in
  `judged`.
- **partial or not addressed** → reopen it (`resolved=false`), so it counts as open again, then
  treat it exactly as GitHub treats an open thread with that verdict: **partial** gets a
  follow-up in step 6 and, after publishing, the step 8 reply and resolve; **not addressed** stays
  open with no reply. For another reviewer's thread it is a **new finding**: stage it and end
  with `STOP`.

**`CLEAN` on GitLab** means: every thread of yours (and of other reviewers) is resolved and
judged fixed or moot at this head, no reply hands the reviewer a decision (**needs reviewer**),
the new code had no finding, and you have no draft notes. The
babysit loop, if you run one, then approves and arms auto-merge (only while CI is still running); this skill never
approves or merges.
