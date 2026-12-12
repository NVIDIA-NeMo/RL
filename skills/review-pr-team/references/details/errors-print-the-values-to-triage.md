# errors-print-the-values-to-triage

> Every error a PR adds should let someone triage from the log alone: found vs expected, which item, and a short sure fix

For every error a PR adds, ask: could someone triage this from the log alone, without rerunning? If not, ask for the one or two values already in scope that answer it:
- **found vs expected**: "needs schema >= 4; checkpoint has schema 3", not "Obsolete snapshots are unsupported".
- **which one**: the rollout or attempt id, group id, file path or key that failed.
- **what to do**, only when it is a short, sure fix ("Start a fresh run.").

Keep messages short. Do not ask for dumps of whole objects: a count plus a few ids beats a full list. A message that interpolates a whole config object (`f"{cfg}"` gives the full pydantic repr) is the same failure as one with no values, because the user still cannot see which setting to change. Also flag tests whose `match=` regex passes only because that dump happens to contain a field name.

**Why:** On #4200, "Obsolete Forest snapshots are unsupported; start a fresh run" did not say what made it obsolete; the check was just `schema < 4 and forest_training`. On #5216 a merged guard dumped the estimator's repr where the messages it replaced named the setting and both numbers. On #5266 a packed token-mismatch error printed no position or token ids.

**How to apply:** list every new `raise`/`assert` message in non-test code and check which strings are new against the base. Point at a neighboring error that already prints its values, as the model. Post one low-priority comment, anchored on the worst one with a suggestion block, plus a short table for the rest ("Where | Today | Add"). Skip pre-existing messages unless the PR makes them newly user-facing (for example, turns a retried error into a run stop).
**Seen:** #4200 C8, #5216 C5, #5469 C3/C4, #5266 C8
