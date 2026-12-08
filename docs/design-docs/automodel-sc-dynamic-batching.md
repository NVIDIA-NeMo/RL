# AutoModel Single Controller Dynamic Batching

AutoModel Single Controller (SC) can divide one selected GRPO batch into synchronized token-budget microbatches for training and policy/reference logprobs. There is one optimizer and scheduler update per selected batch. Dynamic batching changes execution shapes; it does not filter or replace prompt groups.

## Configuration

Start from `examples/configs/grpo_math_1B_automodel_single_controller.yaml` and set:

```yaml
policy:
  dynamic_batching:
    enabled: true
    train_mb_tokens: 1024
    logprob_mb_tokens: 2048
    sequence_length_round: 64
```

| Existing setting | Dynamic behavior |
|---|---|
| `policy.dynamic_batching.train_mb_tokens` | Maximum padded positions per rank per training microbatch: rows times sequence width. |
| `policy.dynamic_batching.logprob_mb_tokens` | Independent maximum for both policy and reference scoring. |
| `policy.dynamic_batching.sequence_length_round` | Positive width alignment, divisible by `policy.make_sequence_length_divisible_by`. |
| `policy.train_global_batch_size` | Selected samples per optimizer step; must divide evenly across the actual policy DP size. |
| `policy.train_micro_batch_size`, `policy.logprob_batch_size` | Positive legacy settings; dynamic boundaries come from the token plan. |
| `async_rl.min_groups_for_streaming_train` | Must equal `grpo.num_prompts_per_step`; streaming with dynamic batching remains gated. |

Both budgets must fit `policy.max_total_sequence_length` rounded up to `sequence_length_round`. Dispatch also checks the actual lengths, so an oversized sample fails before workers run. Budgets count padded positions, including masked tokens. They are not loss-normalization denominators.

The initial scope is text GRPO, FSDP2, TP=CP=PP=1, disaggregated async vLLM, and in-order sampling. Native MoE/EP uses the existing model mesh and dispatcher, with zero auxiliary loss on loaded AutoModel gates. Model and dispatcher alignment requirements still apply. Packing, dynamic sampling (DAPO), streaming with dynamic batching, and CP combinations retain their gates. All other AutoModel SC restrictions remain in effect.

## Shared execution contract

```mermaid
flowchart LR
  selected[Selected sample IDs and lengths] --> budget[Check padded sample length against budget]
  budget --> planner[Shared driver DP planner]
  planner --> fetch[Fetch rows and attach schedule]
  fetch --> execute[AutoModel variable microbatches]
  execute --> finish[Normalize and commit once]
```

`TQPolicy` selects the stage budget through `TQDriverMixin._packing_args`. `shard_meta_for_dp` calls the existing `BatchedDataDict.shard_by_batch_size` planner. Sorting and strided DP assignment preserve sample IDs, tags, and lengths together. Planning uses the maximum corresponding length across ranks, so each rank executes identical row boundaries and padded widths.

The driver rejects samples whose padded length exceeds the stage budget, then uses the existing planner to construct common row boundaries and widths. Normal SC training and scoring dispatches attach that plan to each rank's metadata, and workers consume it. The existing shared worker fallback for calls without plan metadata is unchanged.

For DP2, lengths `[3, 4, 7, 8, 11, 12]`, alignment 4, and budget 16, each rank runs `(rows=2, width=8)` followed by `(rows=1, width=12)`. Nominal GBS6 with legacy MBS2 is valid dynamically, while static batching still requires divisibility by DP times MBS.

The global forward padding target is preserved for fetching data. The iterator narrows individual microbatches to their planned widths and pads jagged routes per microbatch. At CP1, AutoModel forward preparation preserves these dimensions. Policy and reference results are padded back to dispatch width and written to their presharded sample IDs; reference scoring excludes rollout routes.

Loss normalization uses the selected batch's global valid-token/sample counts. A rank with no local valid tokens still participates. A globally empty objective fails before backward and cannot commit. Abort clears gradients and restores accumulated router loads; a failed commit retains the checkpoint-recovery fence.

## Recipes and validation

Maintained recipes and matching nightly drivers:

- [Qwen2.5 Math 1.5B, dense DP4](../../examples/configs/recipes/llm/grpo-qwen2.5-math-1.5b-instruct-1n8g-automodel-single-controller-dynamicbatch.yaml): inherits the static SC recipe's four-training/four-generation layout and workload; its nightly checks all 450 updates, reward and step time as in the static nightly, plus dynamic-shape metrics.
- [Qwen3.5 35B A3B, EP16](../../examples/configs/recipes/llm/grpo-qwen3.5-35ba3b-base-3n8g-automodel-ep16-single-controller-dynamicbatch.yaml): inherits the existing 16-training/8-generation layout and zero auxiliary loss; its nightly checks 20 updates, reward, logprob agreement and checkpoint artifacts as in the static nightly, plus dynamic-shape metrics.

Run the two-GPU generation/train/refit/checkpoint/resume smoke:

```bash
bash tests/functional/automodel_sc_dynamic_batching_smoke.sh
```

It is registered in `L1_Functional_Tests_AutoModel.sh` for both L1 and Lfast, separately from the recipe-backed nightlies. It reuses the fixed full-batch smoke's checkpoint and finite-metric assertions and requires at least two training shapes to have executed after resume. A run that happens to produce uniform lengths does not satisfy that assertion. The fixed full-batch and streaming smokes remain regression checks; DP2 and EP2 numerical parity use the distributed worker tests.

SC logs `train/dynamic_batching/microbatches` and `train/dynamic_batching/padded_tokens` summed across DP ranks, plus `train/dynamic_batching/shapes_per_rank` averaged across ranks. These are collected from consumed model inputs and reported only after successful full-batch execution. Use them with existing timing/GPU-memory metrics to compare a fixed workload; no universal speedup threshold is asserted.

`test_dynamic_tq_matches_fixed_updates` in `tests/unit/models/policy/test_automodel_split_parity.py` uses real TQ and AutoModel workers on two GPUs, deterministic local dense and native Qwen3 MoE checkpoints, FP32, and `rtol=1e-5`, `atol=1e-7`. It compares policy/reference logprobs, losses, clipped gradient norms, final weights, and abort/retry behavior against fixed batching on identical selected data. Planner, oversized-input rejection, shared-plan consumption, route alignment, size checks, and empty-objective behavior have targeted unit coverage.

GPU parity, EP collectives, and real generation/checkpoint/resume must be run in the qualified backend environment before claiming those layouts validated. CPU tests cannot establish distributed numerical parity or model-specific padding safety. Streaming (A12), CP (A5), and accepted-tail DAPO (A2+D1) require separate joint qualification.
