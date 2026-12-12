# Token-in/token-out inference interface

An opt-in token-only HTTP route continues captured parents with appended token IDs. Existing chat preprocessing is unchanged.

## Configuration

| Key | Values | Behavior |
| --- | --- | --- |
| `policy.generation.vllm_cfg.tito_interface` | `false` (default), `true` | Serve `/v1/tito/generate`. |
| `policy.generation.vllm_cfg.tito_reject_root_reasons` | `[]` (default), list of Gym root reasons | Reject a token-only call with HTTP 400 when its admission starts a root for one of these reasons. Requires `tito_interface`. `first_call` is not allowed. |

Requirements, checked when the run starts:

| Requirement | Reason |
| --- | --- |
| `vllm_cfg.async_engine: true` and `vllm_cfg.expose_http_server: true` | The interface is part of the HTTP server. |
| No routed experts, media capture, sampler top-k capture, or generation-prefix cuts | The interface does not carry them yet. |

## The token-only route

`POST /v1/tito/generate` runs one model call from token IDs.

Request:

| Field | Type | Meaning |
| --- | --- | --- |
| `token_ids` | list of int | Tokens to append after the parent, or the full prompt when the call has no parent. |
| `ng_capture` | object, optional | Gym's capture admission. A `token_in` admission names the parent call; a `text` admission starts a root. Omit it for a call that is not recorded. |
| `temperature`, `top_p` | float | Must match the training or validation sampling profile, as on the chat route. |
| `top_k` | int, optional | Must be unset or equal the profile's. |
| `max_tokens` | int, optional | Clamped to the remaining context. |
| `seed` | int, optional | Sampling seed. |

Response:

| Field | Meaning |
| --- | --- |
| `call_id` | The captured call's ID, or `null` when the call is not recorded. |
| `prompt_token_count` | Length of the engine prompt, parent included. |
| `token_ids`, `logprobs` | The sampled tokens and their log probabilities. |
| `finish_reason`, `stop_reason` | As vLLM reports them. |
| `ng_commit_coords` | Where capture staged the call, or `null`. |

The engine prompt is the parent's prompt and generated tokens followed by `token_ids`. The server does not render, truncate, or re-tokenize it.

The route answers with HTTP 400 and generates nothing when:

- `ng_capture` is sent to a worker without token capture,
- the admission is still a `candidate`, which only the chat route resolves,
- the parent's stored tokens differ in length from the admission,
- the admission restores a generation prefix,
- the prompt fills the model's context.

## Measuring roots

These finalize metrics are reported whenever token capture is on, with or without the interface:

| Metric | Meaning |
| --- | --- |
| `finalize/root_reason_<reason>_count` | Calls that started a root, per Gym root reason. Every rollout has one `first_call`. |
| `finalize/rerooted_tokens` | Total length of the roots that are not a first call. Their history was rendered from text. |

## Limits

- The token-only route and its root-reason rejection are on the vLLM backend.
- Text prompts only.
- Parent matching, root reasons, and training rows are unchanged; see the [token capture ledger](../design-docs/token-capture-ledger.md).
