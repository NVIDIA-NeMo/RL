# submodule-pin-on-main

> Every submodule pin in a PR bound for RL main must be on the submodule's main and move forward; the fast-forward bot does not check "on main"

Every submodule bump (Gym, Megatron-Bridge, Megatron-LM, Automodel, ...) in a PR whose final target is RL `main` must pin a commit that is on the submodule's `main`, and should move forward from the old pin (ideally a fast-forward). A pin on a feature branch is not allowed even when old → new is a clean fast-forward: if the next bump moves to a main commit and that branch was never merged, the feature silently disappears. A pin that goes backward must be flagged too.

Check with the GitHub compare API on the submodule repo:
- `compare/main...<new-pin>` must be `behind` or `identical` (`ahead_by` 0). `diverged` or `ahead` means not on main.
- `compare/<old-pin>...<new-pin>` should be `ahead`. `behind` or `diverged` is a rewind.
- The compare API finds commits anywhere in the fork network, so "compare works" does not mean the commit is in the repo `.gitmodules` points at. Read the PR description for why it pins where it does, and find which branch actually holds the pin.
- Say what the real re-pin will cost (schema or YAML breaks, `uv.lock` changes), because that work has to land in this PR.

Leave a file-level review comment on the submodule path: "before this PR merges, the pin must be a commit on <sub>'s main, preferably a fast-forward from the old pin." It is a merge blocker, not a nit. A stacked PR whose base is another dev branch still counts, because it ends up on main.

Exception: PRs into RL release branches (`r0.X.0`) may pin a fork or hotfix commit that is not on the submodule's main.

**Why:** On #4979 Gym was pinned to an open feature branch that a rebase later orphaned. The bot's fast-forward check passed, because it checks only old → new.
**Seen:** #4979 C32
