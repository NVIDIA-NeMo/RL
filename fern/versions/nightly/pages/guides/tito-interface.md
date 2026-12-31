---
title: "Token-in/token-out inference interface"
---

Capture diagnostics report why calls start new roots and count tokens in non-first roots.

## Measuring roots

With token capture enabled, these metrics are available with or without the interface. Training logs average each metric over consumed prompt groups with at least one captured call. Calls without a recorded reason contribute to neither metric.

With Forest disabled (the default), Gym usually leaves the reason unset, so a group can have roots and still show zero in every bucket. A match on another model server can produce `model_server_changed`. With `token_capture.forest.enabled: true`, Gym uses source history and records reasons such as `first_call` and `no_prefix_match`.

| Metric | Meaning |
| --- | --- |
| `finalize/root_reason_<reason>_count` | Calls that started a root, per Gym root reason. `first_call` means that the agent instance and model server had no committed predecessor, so a rollout can have several. |
| `finalize/rerooted_tokens` | Sum of captured token lengths for roots whose recorded reason is not `first_call`. This measures full non-first-root tokens, not text-render work; token-only roots do not establish server or caller rendering. |
