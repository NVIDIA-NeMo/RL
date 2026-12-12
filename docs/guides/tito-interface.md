# Token-in/token-out inference interface

Capture diagnostics report why calls start new roots and how many tokens are re-rendered.

## Measuring roots

These finalize metrics are reported whenever token capture is on, with or without the interface:

| Metric | Meaning |
| --- | --- |
| `finalize/root_reason_<reason>_count` | Calls that started a root, per Gym root reason. Every rollout has one `first_call`. |
| `finalize/rerooted_tokens` | Total length of the roots that are not a first call. Their history was rendered from text. |

