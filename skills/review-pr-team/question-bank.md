# Review question bank

These are questions that led to a **published** review comment. A rule-based review does not catch everything: many real bugs turn up because someone asks "did you think about this case?" This file writes those questions down, so that any model or harness can ask them.

New questions are not added to this file during reviews. They go into the local bank, `~/.claude/review-memory/RL/question-bank.md`, like the local review memories, and stay there until a sync. Reviews read both files. `review-skills-sync push` scrubs them and sends them upstream; both `push` and `pull` dedupe them against the other side's questions.

## How the review uses it

See `SKILL.md`, **3.0 Question pass** and **Phase 6b**.

- **When it is read.** The leader reads it at setup and picks the situations that match the PR. The Wave 1 lanes never see it, so it can't narrow the main review.
- **When it is asked.** After Wave 1, the leader drops the questions the main review already answered, then asks the rest. A question that asks about every case ("what can change X … for each one") counts as answered only when every case has its own answer, not when one case turned up a finding.
- **What happens to the findings.** They go through devil's advocate like any other finding.
- **When it is updated.** Only after a review is published. Comments that were deleted, withdrawn, or never published add nothing.

## Format

- `## <situation>`: when the questions under it apply, in words that can be matched against a diff and a PR description.
- Each question gets one line:
  - **Text:** written as a question, with no answer in it.
  - **Tags:**
    - `[slug]`: a stable name, used to dedupe and to tag findings (`origin: question:<slug>`).
    - `by:` either `user` (The user asked it) or `agent` (the review thought of it).
    - `found:` how many published comments this question led to, once per comment. This is a record of how useful the question was. It is never a weight: don't rank, skip or trust questions by it.
  - **Seen:** the PR and the comment IDs it led to.

**Before adding a question,** check whether one already here would have asked the same thing. If so, bump that one's count and add to its Seen list instead. When two situations overlap, merge them and move their questions under one heading.

---

## The PR adds a second way to do something an existing path already does
(A new backend, frontend, worker path, or serving route that sits next to an existing one.)

- `[same-input-both-paths]` For each value both paths hand to the engine or the next stage, is it computed from the same input on both? Compare the inputs, not only the outputs. · by: agent · found: 1 · Seen: #4979 C84
- `[share-the-step]` Where the new path repeats a step the old path already does (or the same step now runs in two places, such as two build stages where one inherits the other), can both call one shared function, or can one copy go? If one copy gets a fix later, what makes sure the other copy gets it too? · by: user · found: 3 · Seen: #4979 C88, #5223 C2, #5267 C7
- `[same-filters-both-paths]` Does the new input path get the same filtering, ignore rules and checks as the default one, in the same order? For example, a separate Docker build context does not read the main context's `.dockerignore`, and a new engine that compiles before checking eligibility fails with the engine's error instead of the clear one. · by: agent · found: 2 · Seen: #5223 C1, internal MR C6
- `[stays-inside-the-opt-in]` Does the new option change only the component that opted in, or does it patch a shared object (a library instance, a class, a module) that other code in the same process also uses? Is that patch needed for the gain at all? · by: user · found: 1 · Seen: internal MR C9
- `[why-not-everywhere]` If the new path (or a new script, launcher or tool) does the same job as an old one, why is the old one kept at all? List what only the old one does, check whether that really needs a second copy, and if not, ask the author to move it over and delete the old one in this PR, including its docs and tests. Does the new path make a background or periodic process of the old one (a sync every minute, a watcher) unneeded, and what turns that process on: a setting, or only a line someone copies into a launcher? · by: user · found: 3 · Seen: internal MR C8, internal MR C9, internal MR C4
- `[every-step-in-the-recipe]` If the new path needs several steps run by hand (a seed run, a packaging step, an image build), does the guide name every step it depends on, which existing setup lines to keep and which to drop, and how long or how big each run must be? · by: user · found: 1 · Seen: internal MR C3
- `[round-trip-the-layout]` When one step writes files and a later step reads them (archive → unpack → copy in), does anything run the whole chain and check the files land at the exact path the reader opens? Does every doc that tells users which folder to set agree with that path, including any sketch the review itself suggested? · by: agent · found: 1 · Seen: internal MR C5
- `[new-path-has-own-test]` Does at least one test run the new path end to end and check what it produces (the files it writes, the metrics it logs, the value a caller keeps), or do the tests only run the old path through fakes that return the old shape? If one line on the new path were dropped, would any test fail? For an opt-in flag, does any functional test or nightly turn it on, with every setting it needs? For a function that handles each item's result through a chain of branches, does the test send at least one item down every branch, with a realistic layout (more than one worker per item)? · by: agent · found: 10 · Seen: #5139 C1, #5139 C4, #5024 C8, #5255 C13, internal MR C1, #5266 C11, #5349 C12, #5349 C13, internal MR C2, internal MR C14
- `[same-limits-both-paths]` Does the new path accept every shape the old path accepts (layout, size, number of nodes, parallelism)? Where it refuses one, is that limit forced by upstream in the mode the PR uses, or only a choice the PR made, and does the error say which? · by: user · found: 1 · Seen: #4912 C11
- `[new-class-just-for-hooks]` Does the PR add a new class (worker, actor, generation object) only to swap a few hooks? Could the existing class pick those hooks from config, so there is one class, one registration and one venv, and subclasses still inherit them? · by: user · found: 1 · Seen: #4912 C10
- `[one-source-for-where-a-role-runs]` Does the PR add its own way to find the nodes a role runs on (reading launcher labels, Slurm components, block counts), when the repo can already put things next to a named cluster (TQ's `storage_unit_placement`: `train` / `inference` / `teacher:<name>`)? Which one should be the source of truth, and can the new code ask for a cluster by name instead? · by: user · found: 1 · Seen: internal MR C8
- `[every-path-gets-the-fix]` The PR fixes a problem (or ports a fix) on one serving path, such as Dynamo or the native router. Which other paths have the same problem (native vLLM with and without the router, Dynamo), how many shipped recipes run on each, and is there one place in our own code that every call on those paths passes through? Does the fix need to live in a component we don't own (Gym), and if so, can it move to our own hop instead? · by: user · found: 1 · Seen: internal MR C17
- `[every-call-mode]` Does every mode of the call (streamed or not, captured or not, with or without tools) return the same reply on the new path as on the old? · by: agent · found: 1 · Seen: #4979 C89

## A change makes one path match another, or changes how a per-call value is computed
(This includes the author's fix for an earlier review comment.)

- `[fix-breaks-other-case]` List every case the value can take. Which cases did the old code get right that the new code gets wrong? A fix for case A can break case B. When one value feeds two branches (a node-local path and an env-provided root that may sit on a shared filesystem), check each branch on its own. · by: user · found: 2 · Seen: #4979 C91 (issue #5177), internal MR C1
- `[other-mode-same-failure]` The PR guards one mode or path (forest vs non-forest, managed vs legacy admission, native vs Dynamo). Does the other mode reach the same failure without the guard? Trace how its inputs arrive there, and if you can, run the same test with the other mode's input. · by: user · found: 1 · Seen: #5138 C4

## A fallback quietly accepts input the sender did not mean
(A new root, a default, a skip or a retry that makes the call "work" when a template, parser or upstream changed what was sent.)

- `[silent-fallback-hides-conflict]` When the fallback fires, did a component (a chat template, a parser) drop or move something the sender put there? If so, should the call fail with a clear, stable-coded error instead, even though the result stays on-policy? How would anyone find out today? · by: user · found: 2 · Seen: #5138 C4, C5
- `[unsupported-input-fallback-reachable]` When the PR skips or defaults a value for an input it cannot support (an `msc://` path, a missing setting), can that branch ever run given the earlier checks? What does the user see today if they try, and does the error name their setting, the fix and its cost? If the branch were removed, would the code then guess a wrong value instead of raising? · by: user · found: 1 · Seen: #5452 C6

## The PR adds a feature whose effect lands in a service CI does not run
(Sandboxes, an external store, a remote cluster: CI covers the calls but never sees the effect.)

- `[e2e-proof-without-ci-service]` What run shows the effect end to end (for example, the external objects actually deleted), and is its evidence in the PR description? Which part can CI still guard with a unit test? · by: user · found: 1 · Seen: #5452 C2

## The PR enforces a size, count or alignment rule when items are selected
(A multiple, cap or floor that every chunk or batch must meet, worked out once at setup.)

- `[count-changes-after-setup]` The rule is checked once, at setup. What can change the count later: a dropped or failed item, a filter with no spare left at the end of data, an eviction? For each one, does the smaller count still meet the rule, or does it now fail somewhere new? · by: user · found: 2 · Seen: #5248 C1, C5
- `[leftover-never-taken]` Can the rule leave an item that no later call will ever take, for example with a consumer that reads only one bucket? Does a fast failure turn into a wait until a watchdog fires? · by: agent · found: 1 · Seen: #5248 C2

## The PR passes a per-request flag or option into an upstream engine or library
(vLLM, Megatron, Dynamo, a tokenizer or chat template, a grammar backend.)

- `[engine-actually-reads-it]` Does the engine actually read this option in the configs we ship? What other setting has to be on for it to take effect, and do our recipes set it where the engine sees it, not only in a serving-layer block? · by: user · found: 1 · Seen: #4979 C91
- `[pinned-upstream-has-it]` Does every upstream field, kwarg or class the PR uses exist at the version the repo actually installs (read the lockfile or submodule pin, not the author's links)? If not, does a startup check fail before the model loads and name the version needed, rather than a crash at first use? · by: agent · found: 1 · Seen: #4912 C3
- `[do-we-hit-it-today]` Who sets the input that makes this matter (for example `response_format` or `tool_choice`), and does any shipped recipe use it? Do today's runs hit this bug, or is it latent? The answer decides between blocker and follow-up. · by: user · found: 1 · Seen: #4979 C91

## The PR touches requests that can be cut and resumed
(A checkpoint cut, prefix recovery, a retry that reuses saved tokens.)

- `[every-cut-point]` Walk through every place a cut can land: inside the thinking, right after its end marker, partway into the answer, inside a tool call. For each one, is every piece of per-call state right for the resumed call (flags, grammar, parser, stop strings, usage counts)? Does anything with internal state restart from its first state while the output is already half written? · by: user · found: 1 · Seen: #4979 C91 (issue #5177)

- `[cut-reads-new-output-shape]` The PR changes how an engine's output arrives (pieces instead of one final output, a new output kind, a join). Does a checkpoint cut, of a running call or of a finished but unstaged one, read that output or the engine's own state? Does the reader still get the whole call, and does a test fail if it gets only a piece? · by: user · found: 1 · Seen: #5524 C10
- `[id-unique-across-processes]` When the PR adds a counter or id generator, is it saved in the checkpoint, and is it unique across every process that sends to the same server (training vs. validation, before vs. after a resume)? What does the receiver key on that id? · by: agent · found: 1 · Seen: #5195 C1
- `[guard-sees-unfinished-work]` When a resume check compares the new choice against what finished rows recorded, what happens to a group whose rows were all saved partway (no row finished yet)? Is the choice the check protects recorded anywhere at first dispatch, or only when a row finishes? · by: user · found: 1 · Seen: #5158 C5

## The PR adds a control or data path between processes that may run on different hosts
(Frontend and workers, controller and actors, a service in another cluster.)

- `[can-it-reach-them]` If these processes run on another cluster or behind a frontend, can every process this path contacts directly actually be reached? Does the design depend on knowing worker addresses? · by: user · found: 1 · Seen: #4979 C47
- `[timeouts-nest]` When a request crosses several hops, does each hop wait at least as long as the hop below it? Otherwise the caller gives up while the work keeps running. · by: agent · found: 1 · Seen: #4979 C90

## The PR defines constants, names, key lists, defaults, or restates a rule

- `[already-defined-elsewhere]` Are these constants, key lists, names, rules (a check or function body), or a function's arguments copied by hand to forward them to another process, already defined elsewhere in this repo or in an upstream package? Can the PR import or call the existing ones instead of copying them, even with a lazy import and simple stand-in arguments? If not, what exactly prevents it? If a copy has to stay, what test fails when the two copies differ? If the copy exists because the owner is too heavy to import at that point, can the shared part move to a small module both sides import? Does that test also cover every config YAML that restates the value, and does the copy link its owner and sit where the repo keeps other copies of that owner's names? · by: user · found: 11 · Seen: #5147 C4, #5222 C2, #5229 C2, #5158 C1, #5362 C5, #5362 C6, #5362 C7, #5267 C1, #4968 C5, #4968 C7, #4968 C8

## The PR adds fields to a shared config model
(A pydantic/TypedDict options block that several encoders, workers or recipes read.)

- `[every-consumer-accepts]` Which other consumers receive this config after it is dumped with its defaults, and does every one of them accept the new keys (a constructor with no `**kwargs`, a strict schema)? Does a test build the real consumer, or only a stand-in that accepts anything? Is a hand-kept list of keys to drop the only thing keeping new fields away from a consumer, so the next field breaks it again? · by: agent · found: 2 · Seen: internal MR C1, internal MR C1
- `[changes-resume-identity]` Do the new keys become part of a saved identity or fingerprint (resume, cache key)? If the setting does not change the data, does turning it on or off, or moving a path it names, refuse to resume? · by: agent · found: 1 · Seen: internal MR C2
- `[one-setting-one-key]` Are two new keys always set together, with a validator (or a second check) to keep them in step? Could one key carry both, so the type does the checking? Is one of them a hidden "derived, users should not set it" flag that only records who filled in the other key? Would a user-facing setting named for the behavior it controls replace it? · by: user · found: 2 · Seen: internal MR C10, #5249 C1

## The PR adds tests that skip unless an env var, asset or wheel is present

- `[does-ci-set-it]` Does any CI job set the variable or provide the asset these tests need, or do they always skip in CI? If they always skip, what test covers the same code without the asset (a fake, a small stand-in)? · by: agent · found: 1 · Seen: internal MR C3

## The PR reorders steps in a build, pipeline or startup sequence
(Moving a Dockerfile RUN, a setup call, or a hook to an earlier or later point.)

- `[moved-past-a-fixup]` Which steps does the moved step now come after, or before, that it did not before? Does it now run after a step that cleans up, re-owns, checks or validates what earlier steps made, so its own output escapes that step? · by: agent · found: 1 · Seen: #5222 C1
- `[test-the-real-layer]` If the moved step now runs with only some files present, does the test that guards it run the step against exactly those files (taken from the build file), or does it check a stand-in such as an import list or a hand-kept set of names? · by: agent · found: 1 · Seen: #5229 C1

## The PR runs steps side by side that used to run one after another
(`asyncio.gather`/`wait`, a task group, a thread pool, or one step moved to a thread so others overlap it.)

- `[which-error-wins]` When two of the steps fail at once, or the whole group is cancelled, which error reaches the caller? Before, could the first failure stop the later steps from starting, so the two errors could never meet? Is there an error whose job is to stop the run (a "resource may still be held" error) that can now be replaced by a retryable one, or by a plain cancel? · by: agent · found: 1 · Seen: #5241 C1

## The PR adds a user-set knob that selects items (a build arg, env var, CLI string, or list of names)

- `[every-separator-every-reader]` If the value holds a tab, a newline, or only spaces, does every reader of it (the helper, a CI step, the docs) pick the same items, and does a bad value (a misspelled or unknown name) fail at startup instead of silently selecting nothing? · by: agent · found: 2 · Seen: #5217 C1, #4968 C6
- `[later-step-undoes-knob]` Does any later step (another sync, a `uv run`, a runtime command) put back what this knob leaves out? · by: agent · found: 1 · Seen: #5217 C2

## The PR makes a random or weighted choice per item (routing, sampling, mixing)

- `[is-the-split-logged]` Can a run's dashboard show how many items went each way in a step, including 0 for an option that got none? If metrics are built per group and then combined, does the combine step average them, so a count needs its own sum rule? · by: user · found: 1 · Seen: #5158 C7

## The PR wraps existing code in a new condition (a flag, a build arg, an `if` around old lines)

- `[comments-above-still-true]` Do the comments right above or beside the wrapped code still say when it runs? Look for words like "always", "unconditional", "every", or "never". · by: agent · found: 3 · Seen: #5221 C1, C2, C3

## The PR adds a metric or series to an existing family

- `[family-docs-list-and-usage-rules]` Where is this metric family listed for users (docs page, `TeedMetric` descriptions, dashboards)? Does that list include the new series, and do its usage rules ("sum across steps", "counters only") still hold for each new one, such as a ratio or gauge? Does each claim about which loop or mode produces it, or when it is missing, hold for every loop the page names? · by: agent · found: 3 · Seen: #2843 C1, #5410 C1, internal MR C2
- `[test-skips-production-filter]` Do the new tests feed data through the same filter, allow-list or aggregation step the production path uses, or do they call the inner function directly? If the new names were dropped from that filter, would any test fail? · by: agent · found: 1 · Seen: #2843 C2
- `[test-tells-formulas-apart]` Do the metric's test inputs make the plausible wrong formulas (per row vs per item, mean vs sum, before vs after a filter) give a different value from the right one? · by: agent · found: 1 · Seen: #4968 C4

## The PR is the follow-up an earlier PR or review promised

- `[delivers-the-promise]` What exactly did the earlier thread promise (behavior, default, tests, a training run)? Does this PR deliver each piece, and where it differs (for example, opt-in instead of the promised default), does it say why and get the people who asked to agree? · by: user · found: 1 · Seen: #4968 C1

## The PR changes a fact other code reasons from
(An actor option such as `max_concurrency`, a default, a limit, a timeout, a flag's meaning, or a reply a server can no longer send.)

- `[comments-elsewhere-state-old-fact]` Grep the repo for the old value or the setting's name: does any comment or docstring in another file (including test docstrings and test helpers) state the old fact ("carry no X", "default is N", "runs one at a time", "pending until written") as part of an argument, or still handle a reply that can no longer arrive? Is that argument's conclusion still true, and for what reason? If the PR removes a setting, does any doc or launch script still set it or tell users to set it? · by: agent · found: 8 · Seen: #5120 C1, #5150 C2, #5150 C4, internal MR C1, #5298 C2, #5024 C5, internal MR C3, #5451 C1
- `[checks-still-accept-old]` When the PR changes a default or a behavior, do the tests that should prove the new one (a log grep, an assert, an expected value in a functional script) still accept the old one too? Would they still pass if the change were reverted? · by: agent · found: 2 · Seen: #5451 C1, #5349 C14
- `[downstream-rejects-new-value]` A field that used to be always empty or `None` on this path is now filled in. Which downstream checks look at that field, and do any of them reject or act on the new value in some mode (a prompt format, an encoder, a backend, an upstream retry or migration stage that replays streamed tokens)? Which shipped or companion-PR configs run that mode, and does a per-item error there stop the run or quietly skip the item? · by: agent · found: 2 · Seen: internal MR C1, #5524 C9

## The PR runs one operation over a fleet of engines, workers or replicas
(Build, refit phases, sleep/wake, shutdown, fanned out over many engines, often split by role such as prefill and decode.)

- `[cost-at-fleet-size]` Take a large but real fleet (hundreds to a thousand engines). For each fleet-wide step, is it one wave (send to all, wait once), or a loop, rounds, or a role order whose time adds up per engine or per group? How does the existing backend on main do the same step, and what reason does the PR give for any difference? · by: user · found: 2 · Seen: #5024 C10, #5024 C11
- `[each-target-only-its-share]` When the same request goes to every worker or frontend and each answers for its own items, does each one still walk the whole list? For the items it does not hold, what does it log, count or build, and how does that grow with the number of targets? · by: agent · found: 1 · Seen: #5267 C5

## The PR lets producers run ahead of the consumer and throws away work that waits too long
(A sampler, queue or buffer with a concurrency knob and an age or staleness bound: too-old items are dropped or regenerated.)

- `[run-ahead-guaranteed-waste]` From the knobs alone (how many items run at once, how many the consumer takes per step, the age bound), is there a setting where a large share of the work is certain to be thrown away? Does config validation warn or fail before the run starts, and is the share thrown away logged? · by: user · found: 1 · Seen: #5599 C25

## The PR adds a step to shutdown, teardown or cleanup
(A notify, release, drain or attest call before stopping processes or services.)

- `[next-step-already-does-it]` Does the new step free or release anything that the next teardown step (stopping the process or service that owns it) does not already free? If a peer does not answer, how long does the step block, and does that wait repeat once per item? Does the upstream hook it calls have a precondition ("every rank exited") that this point in teardown does not meet? · by: agent · found: 1 · Seen: #5024 C3
- `[teardown-like-existing-backend]` At full teardown, is anything saved or handed on, or could this do what the existing backend does (for example one cleanup call to every worker with a short cap, then kill)? For each order or wait the PR keeps, what breaks if everything is killed at once? · by: user · found: 1 · Seen: #5024 C3
- `[every-exit-path]` When the cleanup frees memory or breaks a reference loop, does it work on every way the code can exit: normal finish, cancellation or deadline, and a raised error? A cancelled or failed task keeps its exception, and the traceback keeps the frame and its locals, so containers or loop variables that still hold the task can keep the data alive. Is there a test for each exit? · by: agent · found: 1 · Seen: #5318 C1

## The PR removes a feature, trainer or step (or later commits undo something an earlier commit added)
(A deleted trainer/actor/module, or a commit message like "remove the wait", "drop X", "refit without Y" partway through the PR's own history.)

- `[leftovers-of-removed-step]` For each thing the PR or a later commit removed, what still exists only to serve it? Check helpers, parameters, flags and the branches that read them, an order between steps that only the removed step needed, test helpers, fixtures, tests, docstrings, and the PR title and description. Go through every name the deleted code used, not just the names it defined. Which of these does production still call, here and in the PRs stacked above? Which production calls now do nothing because their input has no producer? · by: agent · found: 5 · Seen: #5024 C4, #5024 C6, #5024 C9, #5433 C12, #5433 C16 (user asked for the full sweep)
- `[replacement-guard-tested]` When the PR replaces several narrower checks, or the tests that enforced a rule, with one new guard, does a test fail if that guard is moved below a side effect or deleted? Did the tests the PR deletes cover the rule the guard now carries alone? · by: agent · found: 1 · Seen: #5433 C10

## The PR adds a gate that suppresses known failures (a baseline file, an ignore list, a snapshot, an allow-list)

- `[suppression-match-key]` What exactly does one suppression entry match on under the tool's default settings: file, error kind, column, message, count? Read the tool's source or docs, not the PR's description of it. Can one old entry hide a new failure with a different message, or several copies of the same one? Is there a stricter matching mode, and what does it cost? · by: agent · found: 1 · Seen: #5298 C1

## The PR acknowledges work before the work is done
(An ack, commit or "done" reply moved ahead of a write, flush or upload that now runs in the background.)

- `[background-step-keeps-failing]` If the background step fails every time (disk full, dead device, service down), what does the caller see, and when? What resources does each failed item keep while it waits to be retried, can they fill up and block unrelated work (new puts, reads of older data), and does the error the user finally gets name the real cause? Compare with what the old code did for the same failure. · by: agent · found: 1 · Seen: #5150 C1
- `[fail-fast-flag-outlives-cause]` When a fix adds a flag or saved error that switches the code into a fail-fast mode, what clears it? Can it stay set after the thing it describes is gone (the item released, the resource freed, the one-off error long past), and what does a healthy run hit then? Would a count of what is actually stuck right now be the better test? · by: user · found: 1 · Seen: #5150 C6
- `[held-room-counts-as-coming-back]` While the background step holds memory, disk or slots that callers have already freed, what does a new request that needs that room get: does it wait for the room to come back, or fail at once? Which path decides between "wait" and "fail" (a busy reply, a free-space check), and does it count the held room? Does each storage tier or config (with and without spill to disk) behave the same? · by: agent · found: 1 · Seen: #5255 C12

## Someone asks for before/after evidence on a change to a shipped recipe's training settings
(A reviewer or bot wants a convergence or throughput comparison against the base commit.)

- `[is-the-before-the-bug]` Is the "before" run itself the behavior this PR removes? If so, which run is the right reference: a different recipe, a full-batch variant, or a known-good older result? · by: agent · found: 1 · Seen: #5216 C3

## The PR claims a speedup
(A `perf:` title, a timing table, or "saves N s" in the description.)

- `[why-faster]` What work does the new path skip, move, or do more cheaply, and what work stays the same? What is the most it can save, and when is it slower (a fallback that pays for both paths, a new check on every call)? Were the numbers measured on this head, on the real model's data? · by: user · found: 2 · Seen: internal MR C1, #5266 C4
- `[fast-path-covers-production]` Which settings does the new fast path refuse or skip (a setup check, a per-request eligibility test)? Do production runs use any of them (top-k logprobs for score centering, media capture, multimodal)? For each refused setting, is there a real conflict with the fast path, or was it only left out of scope? · by: user · found: 2 · Seen: #5266 C9, #5266 C10

## The PR makes shipped recipes need new env vars, secrets or services
(A bump that turns on a sandbox, an API key, a hosted service.)

- `[guides-say-how-to-set-it]` Do the user guides that launch these recipes say how to set each new variable, and how to run without the service? What happens when one is missing: a clear error at startup, or a silent default? · by: agent · found: 1 · Seen: #5195 C3

## The PR changes a GitHub Actions workflow and says the effect only shows after merge
(A `concurrency`, trigger, or permissions change where the PR's Proof says "N/A, shows after merge".)

- `[which-triggers-run-the-pr-copy]` Which of the workflow's triggers run the PR's own copy of the file (`pull_request`, `pull_request_review`, `pull_request_review_comment` use `refs/pull/N/merge`) and which run the default branch's copy (`pull_request_target`, `issue_comment`)? Can part of the change be shown on this PR before merge, and does the Proof say which part? · by: agent · found: 1 · Seen: #5418 C2

## The PR adds a rule set, rubric or spec that an agent or reviewer applies case by case
(A skill's rubric, a classification guide, a policy file with examples, an output format with a sample.)

- `[two-rules-one-case]` For each rule, can you build a case that another rule also matches with a different answer? Does the stated precedence ("a specific rule beats a general one") pick one, or are both specific? Run each rule's own cited examples through every other rule: does any of them come out with a different answer? · by: agent · found: 2 · Seen: #5362 C3, #5362 C4
- `[example-meets-its-spec]` Does every example (sample JSON, title, table row) satisfy the format rules written next to it, and does every step write values in the same shape the output section defines? · by: agent · found: 1 · Seen: #5362 C1
- `[cited-example-shows-it]` Does each cited example (PR number, file, link) actually show what it is cited for? Is any example cited for two different answers? · by: agent · found: 1 · Seen: #5362 C2

## The PR adds or changes a vLLM plugin (a `vllm.general_plugins` entry point) or a patch it applies
(A `[project.entry-points."vllm.general_plugins"]` line in `pyproject.toml`, a `register()` vLLM calls in every process, or a vLLM function swapped from inside one.)

- `[plugin-coexists]` If another package installs its own vLLM plugin in the same environment, does this one still work? Is the entry-point name one name for the whole package rather than one feature, so the next feature does not need a new name and a rename never breaks `VLLM_PLUGINS` lists? Does each patch call the original function, register no name it does not own, stay safe to run twice, and fail loudly when the plugin is not loaded (vLLM only logs a plugin that fails to import)? · by: user · found: 1 · Seen: #4090 C20
- `[batch-sized-shapes]` Does the patched code assume a per-request shape (number of logprob columns, row width, length) that the engine actually sizes for the whole step or batch? What happens when a neighbor request in the same step asks for more, and does an error there stop a shared loop that other requests need? · by: agent · found: 1 · Seen: #5266 C3

## The PR bumps a submodule or regenerates a lock file
(A 3rdparty pin move, a bot dependency bump, a rewritten `uv.lock`.)

- `[old-state-across-bump]` Does the new upstream write or read saved state (checkpoints, ledgers, manifests) differently? Does a run saved before the bump resume correctly, or get refused with a clear error by a version check, or resume quietly with wrong results? · by: agent · found: 1 · Seen: #5432 C1
- `[every-tool-reads-new-lock]` Was the lock written by a newer tool version (format revision, dropped fields)? Does every place that reads it (each Dockerfile, CI job and local pin) run a version that accepts it, or will one fail `--locked` or quietly rewrite it? · by: agent · found: 1 · Seen: #5432 C2
- `[deleted-test-replaced]` When the bump makes a test fail because upstream now accepts something it used to refuse, does the PR add a test that the new path works through our own code, or only delete the old one? · by: agent · found: 1 · Seen: #5432 C4
- `[upstream-now-recovers-where-it-failed]` Which upstream startup, retry or fallback paths changed in the bump? Where upstream now recovers from a case that used to fail (a port in use, a missing server, a timeout), does it rewrite a value RL passed in (port, URL, path, name), and does RL read that value back from upstream or keep using its own copy? · by: agent · found: 1 · Seen: #5553 C1

## The PR adds an opt-in flag that guards a correctness or safety property
(A new off-by-default boolean or enum value that makes an existing mode safe: a cache salt, an extra check, an isolation key.)

- `[unsafe-mode-has-a-use]` Without the flag, the existing mode is unsafe. Does anyone ever want that unsafe combination? If not, should the flag go away and the existing setting imply the fix, with a warning (naming the backend) wherever the fix can't run? Does turning the fix on where it's not needed cost anything, so it should be scoped to where it's needed? Once the flag is gone, does an existing CI run already exercise the fix? · by: user · found: 1 · Seen: internal MR C18
