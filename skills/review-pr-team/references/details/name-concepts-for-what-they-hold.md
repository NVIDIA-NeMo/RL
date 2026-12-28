# name-concepts-for-what-they-hold

> A new concept name (class, named step, boundary field, mode, module) must say what the thing holds, in words the domain already uses; audit a PR's new names as a set

A name that stands for a concept in the repo must say what the thing holds or does, in words someone who knows the domain already uses (chat template, prompt, tokens, capture, checkpoint). The test: say the sentence a colleague would use to describe the code. If the name needs a second sentence to explain it, or means something else in a nearby subsystem, it is the wrong name.

**What counts** (flag these): new classes and dataclasses; functions that are a named step other code or docs refer to; fields that cross a boundary (wire format, TQ record, config key, CLI flag, metric name); mode or enum values; new modules. Vague nouns (`plan`, `context`, `info`, `data`, `manager`, `wire`, `replay`, `digest`) and made-up compounds are the usual signal.

**What does not** (never flag): local variables, parameters, private one-off helpers, loop names, test names. Renaming those is the "minor naming suggestion" the repo `CLAUDE.md` says to skip. A badly named concept is different: every later reader has to learn it before reading the code around it, so it is a low-severity suggestion with a concrete rename, like the other maintainability smells `CLAUDE.md` asks reviewers to flag.

**Suffixes and words.** `Meta`/`Metadata` is for objects that point at data elsewhere (TQ keys, lengths, tags), like `KVBatchMeta`; an object holding real tensors next to `PackedSeqParams` is `…Params`. Prefer plain words over shape metaphors. Version numbers and library nicknames in a name are a smell: name what it is, not which release.

**Why:** Reviewing #4506, it took several rounds to learn that `request_replay` held per-message hashes, not a replay. Issue #5123 renames it to `request_message_hashes`, along with `candidate_replay` → `parent_history_hash`, `render_digest` → `chat_template_options_hash`, `mode="candidate"` → `"maybe_continues"`. A sketch on #4979 renamed `plan_chat_call` / `ChatCallPlan` → `prepare_prompt` / `PreparedPrompt` and `to_wire` → `to_json`.

**How to apply:**
1. List the new concept names in the diff. Skip everything else.
2. For each, write the one sentence describing it. If it needs a glossary word, or the name collides with another concept, propose a name built from what it holds.
3. Raise one low-severity suggestion per feature: before/after sentence plus a rename table.
4. Only names the PR adds; old names get their own rename issue.
5. Apply the same test to names in our own sketches and fixes.
6. When a PR adds many names, audit them as a set: do they collide with each other, with main, or with upstream names (four different "engine" classes in one stack)?
7. In a stack, if the PR below is about to merge and its names were never audited, raise them on the next PR alongside its own names.

**Seen:** #5123, #4537 C15, #4912, #4979 C88
