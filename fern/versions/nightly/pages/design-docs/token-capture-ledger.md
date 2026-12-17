---
title: "Token Capture Lineage Ledger"
---
Exact-token capture for blackbox agentic rollouts is coordinated by a single per-rollout **capture ledger**: NeMo Gym's `LineageStore`, extended so that its append-only JSONL rows are simultaneously the request-time lineage index and the token-free record of rollout capture state. There is no separate gate state machine; serving workers coordinate only through the ledger, and NeMo RL (the rollout owner) assembles the `RolloutReceipt` itself at rollout end.

The external staging contract (`StagingSink` / `StagingSource`), the vLLM worker capture path, and the `verify_and_linearize()` trust boundary are unchanged from the worker-custody design.

## Why a ledger and not a gate

An earlier iteration paired the lineage store with a `RolloutCaptureGate` and a cross-process `GateStateStore`. The gate did not provide a second lineage algorithm — parent resolution ran upstream through `LineageStore.resolve()`, and the gate cross-checked that result against its own copy of the call state, storing each call's cumulative token IDs **twice** (gate state + lineage JSONL). Its file-backed state store also serialized the entire global gate state — every live rollout's cumulative token arrays — under one exclusive lock, three transactions per model call.

Everything the gate legitimately provided — admission, rollout completeness, terminal selection, cleanup — is either a pure function of the lineage result or belongs to the framework that already owns the rollout. So each responsibility moved to its natural owner and the redundant state machine was deleted.

## The ledger

`FileLineageStore` writes one locked, fsynced JSONL row per committed call.
In external-staging mode (`token_id_capture.external_staging: true`) each row additionally carries the token-free `CallRecord` custody columns — `parent_call_id`, `staging_key`, `weight_version`, `prev_len` / `delta_len` / `cum_len`, the staged record's `digest` and `extras_digest`, `mode`, the served `response_id` (the envelope id the agent received; terminal attribution's join key), `admitted_at`, and the call's content fingerprints.
Four surfaces make it the single record of capture state (the `CaptureLedger` protocol):

- `record(...)` — the extended commit row, written by the model server's commit hook after the worker's `CommitCoords` arrive.
- `record_failure(rollout_id, model_call_id, reason)` — a poison row for a call whose capture did not commit. Failure rows carry no fingerprint, so `resolve()` can never return them as parents.
- `manifest(rollout_id)` — the token-free read-back (committed rows + failures), exposed over one bearer-protected control route: `GET /training-token-capture/control/rollouts/{rollout_id}/manifest`.
- `has_rows(rollout_id)` — whether any ledger row (committed or failed) exists for the rollout; this is how admission tells a seeded assistant history (no rows) from a broken chain.

`InMemoryLineageStore` cannot serve the ledger role: its resolution index evicts rollouts under memory bounds, which is fine for a cache but not for a completeness record. External staging requires a non-evicting store and rejects the in-memory store at startup.

## Admission is a pure function

When external staging is enabled, `resolve_parent()` builds the `CaptureAdmission` directly from the lineage result — a strict tri-state:

| Lineage outcome | Admission |
| --- | --- |
| `ROOT` — empty assistant fingerprint, or unmatched fingerprint on a rollout with no ledger rows (seeded assistant history) | `text` mode, no parent |
| `MATCH` — unique fingerprint match with verified context digest | `token_in` mode, the parent's ordered `staging_chain`, cumulative length, and chain hash |
| `UNRESOLVED` — non-empty fingerprint with no match, ambiguity, or digest mismatch | no admission; `record_failure()` poisons the call |

`UNRESOLVED` is never silently converted into a new root: doing so would turn earlier policy-generated tokens into mask-zero prompt tokens and corrupt the training row. The completion still serves the agent; only training capture is poisoned.

## Commit ordering

The invariant the external sink requires — *a call must not become a lineage parent until its staged record is durable* — holds structurally: the worker stages through `StagingSink.stage()` before acknowledging, coordinates exist only after the bytes are durable, and the ledger row (which is what makes a call resolvable as a parent) is written only after the coordinates arrive.
On `disposition == "staged"` the commit hook appends the token-free coordinates and lineage witnesses to the ledger. On `capture_failed`, missing coordinates, or any acknowledgement error it appends a failure row instead. A request that dies after admission is poisoned from the capture middleware's `finally` hook.

### Megatron Inference payload staging

MInf now uses the same canonical durability boundary through two generic engine hooks. These hooks (`DynamicInferenceEngine.payload_stager` / `prompt_preparer`, the `RequestPayloadStager` protocol, and the rendered prior-turn tokens plus EOS id carried as request metadata) come from [NVIDIA/Megatron-LM PR #7015](https://github.com/NVIDIA/Megatron-LM/pull/7015), which the Megatron-LM pinned through Megatron-Bridge includes.

Gym's complete `CaptureAdmission` travels as opaque request metadata.
Before engine admission, the model-parallel coordinator resolves an admitted `staging_chain` through `TQTokenSource`, prepends the exact parent to submitted suffix tokens for `ng_tito_append`, or combines it with a rendered chat prompt using the enabled `bridge_suffix` path or default `replace_prefix_tokens`, and broadcasts that prepared request to every rank. When generation completes, the coordinator passes that admission, the exact `OffloadedRequestPayload`, and the finished request's policy epoch to `TQMegatronTokenStager`. A request that straddles a refit carries more than one `policy_epoch` boundary; the stager stamps the admission epoch — the first `policy_epoch` boundary — matching vLLM's `begin_call` semantics, and counts the span on `epoch_span_count` (logged at WARNING) rather than masking the rollout.

The stager invokes Gym's engine-neutral `RolloutTokenCapture`, which constructs the canonical delta and writes it through the same `TQTokenSink` used by vLLM.
Only after that write returns does MInf attach `ng_commit_coords` to the HTTP response. Gym consequently commits an ordinary token-free `CallRecord` before the response is released to the agent. No local metadata ledger or rollout-end conversion is involved in the active path.

![Token capture custody](../assets/token-capture-ledger-queue-data-flow.png)

### MInf router replay

When `policy.router_replay.enabled=true`, MInf records the selected top-k expert identities for every MoE layer. Its native payload has shape `[T - 1, L, K]`: the last sampled token has no row because it never enters a subsequent inference forward pass. Gym's staging contract instead requires one route row for each token in the call delta.

The canonical MInf stager owns both that payload and Gym's admission, including `prev_len`. Before committing the call it appends an all-`-1` terminal row to form `[T, L, K]`, then slices from `prev_len`. A child call starts the slice one row earlier, at `prev_len - 1`: the parent's last sampled token never entered a parent forward pass, so only the child's prefill routed it. The result has `delta_len` rows (plus that boundary row for a child) and is committed as the call's digest-bound `routed_experts` extra; route assembly writes the boundary row over the parent's terminal row, exactly as for vLLM.
`-1` is the replay fallback sentinel: at that position the trainer lets its current router select experts. After assembly only the rollout's final token keeps it. All other positions reuse MInf's expert identities while still computing the current policy's router scores and probabilities for those experts.

```mermaid
flowchart LR
    subgraph Serve["MInf serving worker"]
        Forward["MoE forwards<br/>record top-k expert IDs"]
        Native["OffloadedRequestPayload<br/>routes: [T-1, L, K]"]
    end

    subgraph Gym["Gym capture core"]
        Admission["CaptureAdmission<br/>prev_len, parent, lineage"]
        Commit["canonical CallRecord<br/>and rollout manifest"]
    end

    subgraph TQ["TransferQueue"]
        Staged["canonical staged call delta<br/>tokens, logprobs, routes"]
        Canonical["canonical training row<br/>routed_experts: [B, S, L, K]"]
    end

    subgraph Finalize["NeMo-RL CPU finalizer"]
        Verify["digest verification<br/>route-plan execution<br/>chain linearization"]
    end

    Trainer["Megatron trainer<br/>replay expert IDs;<br/>compute current scores"]

    Admission -->|"request metadata"| Native
    Forward --> Native -->|"align with prev_len"| Staged
    Native -->|"complete call"| Commit
    Staged --> Verify
    Commit --> Verify --> Canonical --> Trainer
```

MInf currently does not support `token_capture.defer_routed_experts_to_policy=true`. The default (`false`) executes the route plan in the finalizer and publishes the aligned tensor in the canonical training row.

### Multimodal rollouts on Megatron Inference

The media transport is shared with the vLLM backend and is described in `docs/guides/single-controller.md` (media columns `MEDIA_STAGING_FIELDS`: `media_present`, `media_has_frames`, `media_imgs`, `media_imgs_sizes`, `media_num_frames`; `TQTokenSink.stage(record, attachments=...)`; `validate_media_tensors` on write and read; batched `TQTokenSource.fetch_media`; `RolloutReassembler._resolve_media`). This section covers only what Megatron Inference adds.

A vision-language engine has two token spaces. The chat endpoint tokenizes the render in *compact* form (one media token per image or video); the engine expands every media token into one token per projected embedding and runs on the *expanded* form. The trainer needs the expanded ids, and they are also what the next turn splices in: the engine splits an already-expanded prefix back off and expands only the media placeholders after it (NVIDIA/Megatron-LM#7598), so only one token space is ever staged.

- MInf's `OffloadedRequestPayload` carries `media_tensors` (`imgs` as packed patches, `imgs_sizes`, optional `num_frames`). The pixel tensors travel beside the record as `complete_call_from_response(..., attachments=...)` and land in the same put as the token columns.
- `TQMegatronPromptPreparer` resolves a `staging_chain` (`TQTokenSource.fetch_prefix_chains`) to its expanded tokens and the number of media items its rows staged. It prepends that chain to submitted suffix IDs for `ng_tito_append`; otherwise it uses the enabled `bridge_suffix` path or default `replace_prefix_tokens` on the compact render, counting the endpoint's EOS ids and preserving the model's emitted EOS. It hands Gym the same chain as `required_prefix_token_ids` and records `media_prev_count` in `offload_params["ng_capture_minf"]`. When earlier turns carried media, the endpoint writes `_prefix_media_count`; the preparer checks it against the chain's count and answers with `_prefix_expanded_token_count` (the chain's length), which tells the engine where the expanded prefix ends.
  `media_prev_count`, and the per-item `(height, width)` rows recorded next to it as `media_prev_sizes`, are read from the parent rows' small media columns (`media_present`, `media_has_frames`, `media_imgs_sizes`, `media_num_frames`), never from pixels, and only when the source was built with `capture_media=True`; setup sets the source's and the sink's `capture_media` from the same flag.
- `TQMegatronTokenStager` checks the first `media_prev_count` items of the payload's `media_tensors` against `media_prev_sizes`, so a later turn that resends an earlier image at a different size fails the call instead of staging the earlier turn's pixels (vLLM makes the same geometry check on its placeholder items; placeholder-token checks stay vLLM-only since MInf reports no spans). It then slices the tensors at `media_prev_count` (`slice_media_tensors`) so each row holds only the media new to that call (every chat request carries the whole conversation, so the engine hands over pixels for every image in the prompt), and passes the remainder to Gym as attachments (`None` for text calls). A malformed payload poisons the call with `capture_failed` coordinates instead of raising.
- Both workers pin the staging column dtype to the dtype the trainer's vision encoder casts pixels to before encoding them (`_encode_images` reads it off the encoder's parameters), so staging in that dtype changes no trained value and halves the pixel bytes a float32 row would carry. vLLM reads it from the engine model dtype, which the Omni processor already emits. MInf's image preprocessing emits torchvision `ToTensor` + `Normalize` patches uncast (float32), so the Megatron worker reads the vision tower's parameter dtype at setup and the stager casts the sliced `imgs` to it before handing them to Gym. The sink rejects any other pixel dtype, so a drift in either path fails loudly at the first media stage.
- `RolloutReassembler.finalize_group` drops a group in which no valid rollout carried media when `capture_media` is set (`media capture on, no valid rollout carried media`, printed in the finalizer log line). The controller does not replace a finalizer-dropped group, even under `on_dropped_prompt="replace"`: the step closes one group short and the drop is counted in that step's `dropped_prompt_groups`. TQ answers a batch fetch with only the fields every requested key produced, so a train shard mixing such keys with VLM keys would lose `pixel_values` for the VLM rows too.

Tensor contents are not bound to Gym's digest. A staging key written twice would go undetected by the media columns alone; Gym rejects a second completion of the same call at admission, so this is defence against a bug, not a live path. `num_tiles` is not staged: the capture path rejects static tiling (`nemo_rl/data/captured_media.py`) and both backends assume the packed-patch layout. Setup accepts `token_capture.enabled` with a multimodal policy on both the vLLM and Megatron generation backends and rejects `grpo.deduplicate_multimodal_data=true` with capture enabled (capture rows carry their own media).

## Framework-owned receipt and cleanup

NeMo RL fetches the manifest at rollout end and assembles the receipt locally.
For vLLM:

- `manifest` = the fetched `CallRecord` list, deduped by `model_call_id`;
- `terminal_model_call_id` = the row Gym's `resolve_terminal(records, scored_response, declared_response_id=...)` attributes: the harness's declared response id, the scored response's own `id`, and the response's content fingerprints each independently name a row through `CallRecord.response_id` and the recorded fingerprints; agreeing witnesses attribute, disagreeing witnesses attribute nothing;
- `capture_poisoned` = a failure row present whose reason is outside Gym's `UNSERVED_CALL_FAILURE_REASONS` (the reasons of a call that served no completion), or no row for the terminal request.

MInf and vLLM both produce committed `manifest` rows that point directly to canonical TQ records.

Terminal selection has a strict precedence: **declared / response-id / content witnesses > heuristic > mask**. A harness-declared terminal is authoritative — a declared id that matches no committed row masks the rollout and never falls back. When no witness attributes (and nothing was declared), Gym's `select_terminal_call` infers one from the manifest's explicit parent links (earliest-admitted root by `admitted_at`, an extended sibling beating an abandoned childless retry); any ambiguous shape — a retry of the final call, divergent extended branches — masks with the selection reason. The heuristic only chooses *among* digest-verified rows: `verify_and_linearize` still verifies the chosen chain. The receipt records the resolving stage in `terminal_selection` (`declared` / `response_id` / `content` / `heuristic`) and the finalizer emits `finalize/terminal_selection_heuristic_fraction` per group.

`verify_and_linearize(receipt, snapshots)` runs unchanged. Retry duplicates appear as dead-branch sibling rows in the manifest: their staged rows are fetched, verified, and cleaned like any other, but they never join the terminal chain (`_validate_manifest_graph` tolerates rows unreferenced by the terminal chain). Cleanup is manifest-enumerated in the finalizer; an abandoned dispatch's staged rows are swept with the staging partition at run end (there is no prefix-clear primitive in the data plane yet).

## Failure semantics (all fail-closed)

- **Capture fails mid-rollout:** the model call still succeeds for the agent; a failure row is written. Later calls miss resolution → `UNRESOLVED` → more failure rows. Finalization sees failure rows → poisoned → masked placeholder row (the group still publishes exactly N rows).
- **Terminal response lost, harness retries:** the retry is a sibling row (per-request `uuid4` identity). The harness reports the retry's response id, so receipt assembly selects the retry's row; the lost attempt is a dead branch. An ambiguous mid-rollout sibling (identical regenerated text) poisons via `UNRESOLVED` instead of silently becoming a root.
- **Crash after staging, before the ledger append:** descendants resolve `UNRESOLVED` and poison; a terminal orphan poisons via the missing terminal row.

Retry *idempotency* (harness-minted logical request ids + deterministic `model_call_id`, collapsing identical retries into the same row instead of poisoning) is an explicit follow-up; no retry outcome is silently wrong today.
