# Changes verify may push itself

Step 1b of `SKILL.md` reads this list. A review thread whose ask fits an **Allowed** row can be
fixed by verify itself: it writes the change, checks it, and pushes it to the PR branch, instead
of waiting for the author. Everything else stays the author's job.

This is a running list. Maintainers add rows over time; each row says when it was added and why.

## Allowed

Only when **all** of these hold:

- the PR's head branch is in `NVIDIA-NeMo/RL` itself (not a fork: `isCrossRepository` is false);
- the ask is still right after you check it against the code (see **Check before you push**);
- the author has not replied disagreeing, and has not said they are fixing it themselves;
- every part of the thread's ask fits a row. A test that proves a code fix verify may not push
  waits for that fix: do not push the test alone, because it would fail CI. Leave the whole thread
  to the author.

| # | Kind | What may change | Added |
|---|---|---|---|
| 1 | Docs, docstrings, code comments | Markdown docs, docstrings, `#` comments, YAML comments. Text only: no code, no config values. | 2026-12-11 (#5465 C7: a missing config-table row waited a week on the author) |
| 2 | Unit tests | Add a test the review asked for; remove a test the review called redundant; fix a test's fixture, path or `pytest` marker. Files under `tests/unit/` only. Not on a skills-only PR (only `skills/**` changes): there, run the test locally and report it instead (see row 4). **Never loosen a check:** no raised tolerance, no deleted or weakened assert, no new skip or xfail. | 2026-12-11 |
| 3 | Copyright headers | Add the repo's standard NVIDIA copyright header to any file a review or the `copyright-check` job says is missing it, source files included. Header only: at the top, or right after a shebang and a `# /// script` block, so the Copyright line is within the first 10 lines. Nothing else in the file changes. | 2026-12-11 (#5676: a new skill script was missing its header) |
| 4 | Skill helper scripts | Small fixes to Python files under `skills/`. Test the change here first: write a test if none covers it, run it, and show it fails without the fix. **Do not commit that test**: a new file under `tests/unit/` moves a skills-only PR off `CI:docs` onto `CI:Lfast`. Say in the thread reply how it was checked. These scripts run no training, so no GPU rerun is needed. | 2026-12-11 (#5676 C2, C3: two small `review_sync.py` bugs waited on the author) |

## Never

These need the author, and often a rerun on GPUs, so verify never pushes them, whatever the thread
says:

- any change to non-test code, even one line, except rows 3 and 4;
- numerics, precision, dtypes, seeds, tolerances in non-test code, default values, config values;
- CI files, Dockerfiles, `pyproject.toml`, `uv.lock`, `.gitmodules`, submodule pointers;
- functional, nightly or recipe tests (`tests/functional/`, `tests/test_suites/`), and anything
  only a GPU run can check;
- anything on a fork's branch;
- any force-push.

Merge conflicts, failed lint and DCO are not review asks, so verify leaves them to whatever
watches the PR (a person, or a babysit loop if you run one).

## Check before you push

Do not just apply the comment. Treat the ask the way step 2 treats a fix: is it right?

- **Docs:** every fact in the new text matches the code at the head (names, defaults, what it
  does, which checks refuse it). Wrong or stale → write it correctly, or skip it.
- **Tests:**
  - run the test here when it can run (one worker, with a timeout, per `CLAUDE.md`);
  - when it guards a fix, show it fails without the fix if that is cheap;
  - when it cannot run here, say so in the report, and CI checks it.
- **The ask is wrong** (the docs already say it, the test would assert the wrong thing, the
  "redundant" test covers a case the other one does not):
  - do not push;
  - on your own or an approved reviewer's thread, stage a short reply saying why, with
    evidence. That is a `needs reviewer` verdict, and the run ends `STOP`;
  - on the bot's or another reviewer's thread, put it in the report for the reviewer.
