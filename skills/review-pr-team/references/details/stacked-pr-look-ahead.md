# stacked-pr-look-ahead

> On a stacked PR, check each thing it adds against the top of the stack: used later, reversed later, renamed later; but a "not yet" guard is not obsolete

A PR in a stack is reviewed as one diff, but its code only makes sense next to what the later PRs do with it. Before staging, read the top of the stack and check each thing this PR adds:
- **Used later?** Grep every new function, class, config key and argument at the top PR's head. A helper nothing ever calls is dead code, not "groundwork".
- **Deleted or reversed later?** Diff this PR's files from its head to the top head, and use `log -S'<text>'` at the top head to find which later PR removes a line. A default a later PR flips, or code a later PR rewrites because it was wrong, should be fixed in this PR.
- **Renamed later?** Ask for the final name now, so the rename does not ripple through every PR above.

Expected stack evolution is fine: a refusal the last PR removes on purpose, or a setting widened when a feature arrives.

**A guard is not obsolete just because a later PR deletes it.** If the check refuses something that does not work yet, and the later PR deletes it in the same change that makes it work, it is a "not yet" guard doing its job. Trace each PR in between: does the check still matter there? Does something earlier already refuse the whole feature? At most, ask that its message say "not supported yet".

**Why:** On #4801 (PR 1 of 6) the look-ahead found an `expose_http_server must be false` check that a later PR deletes. That comment was itself wrong and was deleted: the check was a "not yet" guard, since #4801 refused every Dynamo config anyway. The look-ahead is still worth doing; the mistake was skipping the trace through the PRs in between.
**How to apply:** find the chain (`gh pr list --author <author>`, `merge-base --is-ancestor` to confirm order), run the three checks, and say in the review body which top head (SHA) you checked against and whether the upper PRs are rebased onto this PR's latest head.
**Seen:** #4801 C14
