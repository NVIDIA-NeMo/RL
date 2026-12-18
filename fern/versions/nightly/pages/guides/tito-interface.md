---
title: "Token-in/token-out inference interface"
---

Capture diagnostics report why calls start new roots and count tokens in non-first roots.

## Measuring roots

With token capture enabled, these metrics are computed per prompt group from its captured manifest calls, with or without the interface. Training logs report their mean over consumed groups with a nonempty manifest, not training-step totals; groups without captured calls are omitted. Calls with no recorded root reason enter neither a reason bucket nor the rerooted-token sum.

| Metric | Meaning |
| --- | --- |
| `finalize/root_reason_<reason>_count` | Calls that started a root, per Gym root reason. `first_call` means that the agent instance and model server had no committed predecessor, so a rollout can have several. |
| `finalize/rerooted_tokens` | Sum of captured token lengths for roots whose recorded reason is not `first_call`. This measures full non-first-root tokens, not text-render work; token-only roots do not establish server or caller rendering. |
