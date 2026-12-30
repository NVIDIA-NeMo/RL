---
title: "AutoModel single-controller: full-batch implementation design"
---
## Overview and scope

AutoModel integrates with the single-controller (SC) runtime through a split training lifecycle: compute gradients, then commit or cancel the optimizer step.
This lets the shared controller own rollout admission, training dispatch, and weight synchronization while AutoModel owns model execution and optimization.
The [single-controller guide](/guides/single-controller) describes the controller, sampler, and rollout architecture shared with the Megatron backend.
This document describes the AutoModel worker contract and its full-batch execution.

Text GRPO supports full-parameter training or LoRA with FSDP2, TP=1, CP>=1, fixed or dynamic microbatches, disaggregated async vLLM or SGLang, and `in_order` sampling at any lookahead.
Pipeline parallelism (`PP>1`) requires full-parameter training and full-batch execution with fixed microbatches.
Lookahead zero and one are covered by nightly recipes; lookahead four has been exercised in a 50-step functional run (see [Enabling lookahead](#enabling-lookahead)).
Dense and MoE models use the same lifecycle.
Expert parallelism uses AutoModel's existing MoE mesh, dispatcher, gradient synchronization, and distributed clipping.
Configure expert parallelism and the dispatcher through the existing AutoModel settings.
Native GRPO supports [Router Replay (R3)](/guides/router-replay#automodel-policy-backend) with or without context parallelism. Set `policy.router_replay.enabled: true` and keep vLLM prefix caching enabled.
Supported expert layouts, model architectures, and weight-refit formats remain subject to the AutoModel and generation backends.

The same FSDP2 lifecycle also supports [LoRA](/guides/single-controller#automodel-lora). The optimizer updates adapters, and the worker merges them into full weights for rollout without changing the frozen base. The controller uses the same weight version and synchronization protocol as full-parameter training.

Vision-language GRPO requires full-batch execution, TP=1, PP=1, CP=1, and disaggregated async vLLM. Disable LoRA and sequence packing for vision-language models.
The CLEVR recipes for [Nano Omni](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/recipes/vlm/vlm_grpo-nemotron-omni-30ba3b-clevr-2n8g-automodel-single-controller.yaml) and [Qwen2.5-VL](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/recipes/vlm/vlm_grpo-qwen2.5-vl-3b-clevr-1n8g-automodel-single-controller.yaml) use disaggregated async vLLM and zero lookahead.

AutoModel SC dynamic batching uses synchronized token-budget microbatches in both full-batch and streaming execution. HSDP, CPU offload, draft training, quantization, PPO, distillation, token capture, and colocation are outside the supported scope.
Setup validates the configuration before allocation and checks MoE gates after loading the model.

Sequence packing supports full-parameter BF16 text GRPO with TP=CP=PP=1 and fixed prompt counts. Packing is disabled for native Qwen3-Next because its linear attention does not preserve sample boundaries.
Native Qwen3 MoE is also excluded because its attention layer does not receive packed document offsets.
Native Qwen3.5 dense and MoE models use Transformer Engine attention with fused RoPE disabled.

## Configuration entrypoint

Start from `examples/configs/grpo_math_1B_automodel_single_controller.yaml`:

```bash
uv run examples/run_single_controller.py \
  --config examples/configs/grpo_math_1B_automodel_single_controller.yaml
```

This exemplar inherits `grpo_math_1B.yaml` and supplies the supported AutoModel SC settings: async vLLM on separate GPUs, TransferQueue, in-order sampling with zero lookahead, fixed microbatches, and full-batch admission.
The default layout uses one training GPU and one rollout GPU.
Global batch size, admission threshold, and buffer capacities follow the configured prompt/generation counts.
Checkpointing is disabled in the base; enabling it retains optimizer and native TQ replay state.
Configure the run length, model, workload, and resources for the intended experiment.

Model-specific examples inherit the same exemplar:

| Recipe | Training resources | Rollout resources |
| --- | --- | --- |
| [Gemma4 E2B IT, lookahead one](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/recipes/llm/grpo-gemma4-e2b-it-1n8g-automodel-single-controller-full-batch-lag1.yaml) | 4 GPUs, EP=1 | 4 GPUs |
| [Qwen3.5-35B-A3B Base](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/recipes/llm/grpo-qwen3.5-35ba3b-base-3n8g-automodel-ep16-single-controller-full-batch.yaml) | 16 GPUs, EP=16 with HybridEP | 8 GPUs, TP=8 |

The configured global batch size (GBS) must match the target rollout size.

```text
GBS = num_prompts_per_step × num_generations_per_prompt
GBS % DP size = 0
```

Fixed microbatches additionally require `GBS % (DP size × MBS) = 0`.
With [dynamic sampling](/guides/single-controller#dynamic-sampling), full-batch dispatch can include fewer groups if the dataloader runs out of replacement prompts.
The worker then accumulates gradients over its local microbatches.
For example, GBS=32, DP=16, and MBS=1 gives two forward/backward microbatches per rank and one optimizer update.
The full-batch restriction describes the dispatch boundary, not the number of model forward/backward calls.

### Enabling lookahead

The exemplar defaults to lookahead zero; the Gemma4 E2B recipe above ships with lookahead one.
To overlap up to `N` future rollout batches with training while keeping one complete RL batch per optimizer update, apply these overrides to an AutoModel single-controller configuration, shown here for `N = 1`:

```yaml
async_rl:
  sampler:
    name: in_order
    max_lookahead_versions: 1
  max_inflight_prompts: ${mul:2,${grpo.num_prompts_per_step}}
  max_buffered_rollouts: ${mul:2,${grpo.num_prompts_per_step}}
loss_fn:
  force_on_policy_ratio: false
  use_importance_sampling_correction: true
```

The capacities must cover the current and the `N` lookahead prompt batches, so both are `(N + 1) × num_prompts_per_step`; each prompt group contains `num_generations_per_prompt` responses.
The controller still dispatches batches in target-step order. `train/weight_version_lag_max` reports the largest policy version lag in the batch, at most `N`.

The Gemma4 E2B recipe above was also run for 50 steps at `max_lookahead_versions: 4` with both capacities at `5 × num_prompts_per_step`.
The lag climbed one version per step and held at four from step five onward; mean `gen_kl_error` was 4.6e-4 and the median token-multiplier error 1.009, matching the lookahead-one nightly.
This is a functional check, not a convergence study.
Sampler warmup overrides remain unsupported for AutoModel SC. For partial streaming dispatch, see the [AutoModel streaming guide](/guides/single-controller#automodel-streaming).

## Interfaces and ownership

`setup_single_controller` constructs `TQPolicy`.
Its methods delegate through `TQWorkerMixin` to the backend's `begin_train_step`, `train_microbatch`, `finish_train_step`, and `abort_train_step`.
These lifecycle interfaces and the separation of backward from optimizer commit match the Megatron backend.

```mermaid
flowchart TD
    A[Rollout workers write samples to TQ] --> B[Controller selects a full batch]
    B --> C[TQPolicy dispatches policy and optional reference logprobs]
    C --> D[Advantage calculation]
    D --> E[begin_train_step]
    E --> F[TQPolicy shards training metadata across DP ranks]
    F --> G[TQWorkerMixin fetches and materializes each shard]
    G --> H[train_microbatch accumulates gradients]
    H --> I[finish_train_step commits one update]
    I --> J[Controller refits rollout weights and releases samples]
    H -. Cancel before commit .-> K[abort_train_step discards pending work]
```

Logprob calculation uses the existing AutoModel `get_logprobs` and reference logprob methods through TQ's metadata wrappers.
Workers fetch the required input columns and write logprobs back to TQ for advantage and loss computation.
This phase is separate from the forward/backward calls that accumulate gradients.

An internal `_TrainStepState` holds the loss function, GBS/MBS, dispatch status, completed metrics, and a snapshot of the MoE router load counters needed for cancellation.
The worker creates this state at begin and releases it at finish or abort.
At most one logical optimizer step can be open; the one-dispatch restriction is an explicit full-batch execution constraint.

| Operation | Preconditions | Work and ownership |
| --- | --- | --- |
| Begin | Idle, valid batch configuration | Snapshot router load counters; clear gradients; open state. |
| Dispatch | Open | Validate the local row count on every DP rank. Compute backend microbatches and retain gradients and metrics across dispatches. |
| Finish | Dispatch completed | Clip, optimizer step, existing MoE gate-bias hook, scheduler step; return metrics; release step. |
| Abort | Open or idle | Restore pre-step router load counters and discard gradients; no optimizer/scheduler update; idempotent. |

The MoE gate-bias update at finish and the router-load restore at abort are covered only by the unit test in `tests/unit/models/policy/test_automodel_split_state.py`, which drives a real AutoModel `Gate` with a positive `gate_bias_update_factor`.
The Qwen3 and Qwen3.5 MoE validation runs set `gate_bias_update_factor=0.0`, so they do not exercise these paths.

Mark dispatch attempted before execution.
A failure requires abort before opening a new step. Each successful streaming dispatch adds gradients for its own rows.
If the controller skips a step after training begins, `abort_train_step` discards the accumulated gradients.
For static and dynamic batching, DP row validation uses a collective minimum/maximum before forward collectives. It requires equal positive rows on every DP rank without exceeding the remaining local step batch. Static batching also requires MBS alignment.
For sequence packing, a collective sum counts rows and empty ranks. Ranks may have different row counts, and each must have at least one row. The cumulative number of trained rows must stay within GBS.
When filtering masks every response token in a streaming chunk, the controller skips that chunk and records its sample IDs.
At commit, the number of trained rows plus the number of explicitly skipped rows must equal GBS. Only trained tokens and sequences contribute to gradient normalization.
A step with no valid training tokens cannot update the policy.
Full-batch admission requires the streaming threshold to equal prompts per step and zero prompt-drop budgets.

Commit failures are not transactional: optimizer updates cannot be rolled back.
After a failed commit the worker rejects further SC steps, and the run has to be restarted from a checkpoint.
Abort never clears that failure.
Callers must not interleave legacy `train()` with an open SC step.
Abort does not rewind RNG or controller rollout state.

## Numerical implementation

The synchronous `train()` method owns its complete training loop.
SC implements the split lifecycle using the same numerical primitives, so model execution, loss normalization, gradient handling, and metrics follow the established AutoModel implementation:

| Primitive | Responsibility |
| --- | --- |
| `check_sequence_dim` | Validate sequence axes. |
| `process_global_batch` | Select the complete local batch and collectively compute valid-token/sequence denominators. |
| `get_microbatch_iterator` | Existing batching and input preparation. |
| `LossPostProcessor` | Existing loss, precision-independent normalization, and metrics. |
| `automodel_forward_backward` | Forward/backward microbatches, autocast, FSDP and router-replay contexts. |
| `aggregate_training_statistics` | Existing metric reductions. |
| `scale_grads_and_clip_grad_norm` | Existing distributed clipping and norm calculation. |

The dispatch uses `num_global_batches=1`.
It may perform many forward/backward passes.
If the first dispatch is smaller than the configured batch, `finish_train_step` normalizes gradients using the actual valid token or sequence count.
Gradient clipping, optimizer and scheduler each happen once at finish.
Learning-rate metrics record the pre-update rate, matching V1.
Retained-gradient logprob phases are allowed for `PP=1` streaming; full-batch runs compute logprobs before `begin_train_step`, and finish restores training mode before the model's gate-bias update hook.

AutoModel's `Gate` accumulates `_cumulative_expert_load` outside registered buffers.
Snapshot and restore that counter explicitly, so aborted samples do not affect the next successful bias update.
Dispatcher temporary tensors are released through the existing `release_moe_dispatcher_state` utility after completion/cancellation.
Additional model-owned mutable state must be accounted for when extending architecture support; parameter rollback after commit is not promised.

## Forward padding and expert parallelism

TQ stores variable-length token columns and reconstructs padded tensors when the driver or workers fetch them.
Each model dispatch carries a shared `GLOBAL_FORWARD_PAD_SEQLEN` in its metadata.
The target is computed from the longest valid sequence and all applicable alignment requirements:

```python
alignment = lcm(
    policy["make_sequence_length_divisible_by"],
    producer_padding_multiple,
    dynamic_batching_sequence_round,
)
target_length = round_up(longest_sequence, alignment)
```

`TQDriverMixin._stamp_pad_seqlen` computes the target before DP sharding.
`TQPolicy._stamp_placed_pad_seqlen` applies the same constraints across metadata batches already assigned to ranks.
Driver reads and worker fetches use that target; valid sequence lengths are preserved and added token-mask positions are zero.
Dispatch metadata is isolated per consuming model so one model's alignment or an inherited stale target does not dictate another model's shape.

The Qwen3.5 HybridEP recipe sets `make_sequence_length_divisible_by: 64` for `CP=1`.
This provides aligned input shapes for HybridEP's default 64-token chunks: its combine kernel requires the per-rank token capacity to be a multiple of the chunk size.
With microbatch size 1 and default chunks, global alignment must therefore be divisible by `64 * context_parallel_size` so each rank's post-split capacity stays a multiple of 64 (for `CP=2`, see [the CP=2 recipe](https://github.com/NVIDIA-NeMo/RL/blob/1180c68881b03f2b7856bd55f06b5ffa9ef7ea4c/examples/configs/recipes/llm/grpo-qwen3.5-35ba3b-base-3n8g-automodel-ep16cp2-single-controller-full-batch.yaml), which sets `make_sequence_length_divisible_by: 128`).
For a longest sequence of 2336 at `CP=1`, the padded target is 2368.
TQ honors the configured alignment; it does not infer the dispatcher's requirements or change its chunk size.
The generic TQ calculation also handles dynamic rounding. AutoModel SC requires that rounding satisfy the model's configured alignment.
The EP16CP2 recipe enables dynamic batching with `sequence_length_round: 128` to preserve the same per-rank HybridEP alignment.

## Checkpoint and recovery boundary

Trainer checkpoints are taken at completed step boundaries.
The worker's open `_TrainStepState`, pending gradients, and cancellation snapshots are temporary; they are not an independently resumable partial training step.
Model and optimizer restoration use the existing AutoModel checkpoint path.

The controller separately owns dataloader progress, sampler position, rollout recovery, and the TQ snapshot.
Enable optimizer and data-plane saving when continuing training from a checkpoint.
See [Checkpointing and Replay Recovery](/guides/single-controller#checkpointing-and-replay-recovery) for the shared checkpoint contents and replay behavior.

## Extension boundaries

Streaming accumulates partial dispatches and normalizes across the complete step before clipping and committing. Full-batch execution retains its one-dispatch constraint. Both modes use the same four lifecycle methods and existing numerical primitives.
Lookahead and sampler selection remain controller concerns.
Dynamic batching requires equal positive rows across DP ranks and a shared token-budget schedule per dispatch.
Broader parallelism and model features receive capability-specific tests rather than dense-versus-MoE implementations.

## Matched training curves

The following figures compare V1 and full-batch SC on Gemma4 E2B IT and Qwen3.5-35B-A3B Base.
The paired configurations use the same model, optimizer, seed 42, and sampling settings.
SC uses full-batch dispatch, in-order sampling, and lookahead zero.
V1 uses legacy Ray data transport; SC uses TQ.

| Model | Plotted updates | Prompts × responses per prompt | Global batch | Microbatch |
| --- | ---: | ---: | ---: | ---: |
| Gemma4 E2B IT | 1–150 | 32 × 16 | 512 | 1 |
| Qwen3.5-35B-A3B Base, EP=16 | 1–500 | 8 × 4 | 32 | 1 |

Both comparisons use a 4,096-token total sequence limit and at most 2,048 generated tokens.
Dynamic sampling and reward shaping are disabled.
Rollouts are sampled independently, so these curves describe training behavior for one seed; they do not establish exact numerical parity or statistical quality equivalence.
Identical-input worker replay provides the separate numerical equivalence evidence.
These runs do not include held-out evaluation.

All five panels use the original NeMo RL metric names: `train/reward`, `train/mean_gen_tokens_per_sample`, `train/loss`, `train/gen_kl_error`, and `train/approx_entropy`.
The figures use native training scalar records.
Each panel includes every update in its stated window, with no nonfinite values or removed outliers.
Faint lines show raw values; solid lines show trailing 10-update means, starting at update 10.
The logged metrics retain the configured sample masking behavior.

### Gemma4 E2B IT: batch 512, 150 updates

Each run uses four training and four rollout H100 GPUs, with EP=1.
The figure uses the shared first 150 updates of the larger-batch comparison.
Mean reward increases from 0.3653 in updates 1–50 for both paths to 0.4494 for V1 and 0.4452 for SC in updates 101–150.

To reproduce the SC batch configuration with the Gemma4 recipe above, return it to lookahead zero and widen the batch:

```bash
uv run examples/run_single_controller.py \
  --config examples/configs/recipes/llm/grpo-gemma4-e2b-it-1n8g-automodel-single-controller-full-batch-lag1.yaml \
  async_rl.sampler.max_lookahead_versions=0 \
  async_rl.max_inflight_prompts=32 \
  async_rl.max_buffered_rollouts=32 \
  grpo.num_prompts_per_step=32 \
  grpo.num_generations_per_prompt=16 \
  grpo.max_num_steps=150
```

Global batch size and full-batch admission capacities follow the prompt counts through the exemplar's interpolations.
The checked-in recipe retains its smaller starter batch; the curves use the overrides above.

![Gemma4 E2B IT at batch 512: V1 versus full-batch SC over 150 updates, showing reward, mean generated tokens per sample, loss, generation KL error, and approximate entropy.](../assets/automodel-sc/gemma4-e2b-b512-v1-vs-sc-150steps.png)

<span id="qwen3-5-35b-a3b-base-ep-16-500-updates"></span>

### Qwen3.5-35B-A3B Base: EP=16, 500 updates

Each run uses sixteen training H100 GPUs with HybridEP and eight rollout H100 GPUs with TP=8.
The histories include checkpoint/resume and contain updates 1–500 once.
Mean reward increases from 0.2919 / 0.2766 (V1 / SC) in updates 1–100 to 0.6291 / 0.6413 in updates 401–500.
The final 20-update means are 0.6750 / 0.7219.
SC policy-version lag stays zero in both model comparisons.

Use the Qwen3.5 recipe above with `grpo.max_num_steps=500` for this run length.

![Qwen3.5-35B-A3B Base at EP=16: V1 versus full-batch SC over 500 updates, showing reward, mean generated tokens per sample, loss, generation KL error, and approximate entropy.](../assets/automodel-sc/qwen3.5-35ba3b-ep16-v1-vs-sc-500steps.png)

## Full-batch LA1 training behavior

Lookahead one (LA1) overlaps collection of the next rollout batch with training on the current batch.
The controller admits samples up to one policy version behind the trainer, in target-step order.
Each optimizer update still consumes one complete global batch through the same AutoModel lifecycle.
The [LA1 overrides above](#enabling-lookahead) enable importance-sampling correction and allocate capacity for the current and lookahead prompt batches.

The following comparisons use full-batch LA0 and LA1 with the same model, seed 42, batch configuration, learning rate, and resource layout within each model pair.
All runs use GRPO on DAPOMath17K, microbatch size 1, a 4,096-token total sequence limit, and at most 2,048 generated tokens.
Learning rates use 10 warmup updates followed by a constant schedule.
Dynamic sampling, reward shaping, and online validation are disabled.

| Model | Plotted updates | Prompts × responses | Training / rollout H100 GPUs | Learning rate |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-35B-A3B Base | 1–500 | 8 × 4 | 16 / 8 | 1e-6 |
| Nemotron 3.5 Lightning-30B-A3B | 1–600 | 8 × 4 | 16 / 8 | 1e-6 |
| Gemma4 E2B IT | 1–900 | 32 × 16 | 4 / 4 | 2e-6 |
| Qwen3-8B | 1–600 | 8 × 4 | 8 / 8 | 1e-6 |

The two MoE models use EP=16 for training and TP=8 for rollout.
Qwen3-8B uses the ordinary full-batch LA0 control and disables thinking in both arms.
The Qwen3.5 LA1 curve comes from the fresh HF-base run with both native-FP32 `A_log` refit and FP32 prefill-convolution products enabled from the start.
Its LA0 curve is the existing SC reference, available through update 500, which predates those two precision fixes.
Both Lightning arms include the fixes.
The Qwen3.5 comparison therefore includes the precision-fix difference as well as lookahead; it does not isolate their individual effects.
The FP32 prefill-convolution change is a vLLM patch that this branch does not ship.
A 150-update LA0 ablation on the Qwen3.5 EP=16 recipe (same seed, `A_log` fix in both arms, patch on versus off) found no measurable `train/gen_kl_error` difference: mean 8.7e-4 without the patch versus 9.3e-4 with it, and matching token-multiplier medians.
The curves above are therefore representative of the shipped code with respect to that patch.

### Curve and timing methodology

Each model has the five panels used in the V1/SC comparisons above: `train/reward`, `train/mean_gen_tokens_per_sample`, `train/loss`, `train/gen_kl_error`, and `train/approx_entropy`.
A sixth panel adds the logged `timing/train/total_step_time` in seconds, on a logarithmic axis so startup and checkpoint outliers remain visible.
Faint lines include every raw update; solid lines are trailing 10-update means starting at update 10.
Gray dotted lines mark continuations.
Canonical histories select the later committed record at resumed overlaps, so each plotted update appears once.
No nonfinite points or finite outliers are removed, and metrics retain their configured sample masking behavior.

Training reward broadly tracks LA0 even when LA1's `gen_kl_error` rises later in training.
The diagnostic compares generation logprobs with the current policy's pre-update logprobs on sampled responses, so it reflects both policy-version lag and training/inference numerical differences.
The KL gap appears at different stages across the models.
Response length and entropy can also diverge while training reward remains close; similar reward does not imply identical policy distributions.

The table reports mean reward and generation KL over the last 100 plotted updates.
Mean step times use the same set of updates in both arms after warmup, excluding checkpoint updates and continuation-boundary updates.
Observed speedup is LA0 mean step time divided by LA1 mean step time.

| Model | Reward, last 100: LA0 / LA1 | gen_kl_error, last 100: LA0 / LA1 | Mean step time (s): LA0 / LA1 | Observed speedup |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-35B-A3B Base | 0.6412 / 0.6531 | 0.000915 / 0.001368 | 130.39 / 66.76 | 1.95× |
| Nemotron 3.5 Lightning-30B-A3B | 0.6703 / 0.6619 | 0.001337 / 0.003708 | 84.11 / 43.58 | 1.93× |
| Gemma4 E2B IT | 0.4902 / 0.4965 | 0.000527 / 0.000739 | 70.25 / 60.11 | 1.17× |
| Qwen3-8B | 0.5075 / 0.5428 | 0.000387 / 0.000519 | 40.50 / 21.59 | 1.88× |

LA1 has shorter logged step times in all four comparisons.
These timings describe independently sampled training workloads with different generated lengths and trajectories; a fixed-work benchmark would be needed to isolate execution speed.
The single-seed training curves provide behavioral evidence, with held-out evaluation and identical-input numerical replay remaining separate validation.

<span id="qwen3-5-and-nemotron-3-5-lightning"></span>

### Qwen3.5 and Nemotron 3.5 Lightning

![Full-batch LA0 versus LA1 for Qwen3.5-35B-A3B Base over 500 updates and Nemotron 3.5 Lightning-30B-A3B over 600 updates. Each model shows reward, generated length, loss, generation KL error, entropy, and training step time; faint raw curves and trailing 10-update means retain all plotted updates.](../assets/automodel-sc/la0-vs-la1-qwen35-nemotron35.png)

### Gemma4 E2B IT and Qwen3-8B

![Full-batch LA0 versus LA1 for Gemma4 E2B IT at batch 512 over 900 updates and Qwen3-8B at batch 32 over 600 updates. Each model shows reward, generated length, loss, generation KL error, entropy, and training step time; faint raw curves and trailing 10-update means retain all plotted updates.](../assets/automodel-sc/la0-vs-la1-gemma4-qwen3.png)

<span id="context-parallelism-cp-1-vs-cp-2-training-behavior"></span>

## Context parallelism (CP=1 vs CP=2) training behavior

Context parallelism shards sequence length across the CP group during AutoModel forward, backward, and logprob computation while keeping the single-controller dispatch, microbatch accumulation, and global normalization contracts unchanged for both full-batch and streaming modes.

The following comparisons pair `CP=1` and `CP=2` across full-batch (1 dispatch/step) and streaming (4+4, 2 dispatches/step) on `DAPOMath17K` using the same seed (42), global batch 32 (8 prompts × 4 responses), microbatch size 1, `lr=1e-6`, `max_total_sequence_length=4096`, and `max_new_tokens=2048`. `CP=2` runs set `make_sequence_length_divisible_by=128` so per-rank lengths remain 64-aligned after splitting. All 16 runs completed with zero skipped steps and zero nonfinite metrics.

| Model (layout) | Mode / LA | Updates (CP=1 / CP=2) | Reward, last 20 (CP=1 / CP=2) | Mean `gen_kl_error` (CP=1 / CP=2) | Mean step time (s): CP=1 / CP=2 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.5-35B-A3B Base (EP=16, 16t+8g) | Full-batch, LA0 | 200 / 200 | 0.523 / 0.528 | 9.2e-4 / 8.7e-4 | 133.6 / 136.8 |
| Qwen3.5-35B-A3B Base (EP=16, 16t+8g) | Streaming 4+4, LA0 | 200 / 200 | 0.497 / 0.539 | 9.6e-4 / 1.0e-3 | 137.8 / 139.8 |
| Nemotron 3.5 Lightning-30B-A3B (EP=8, 16t+8g) | Full-batch, LA0 | 100 / 100 | 0.402 / 0.350 | 9.5e-4 / 9.4e-4 | 87.0 / 90.3 |
| Nemotron 3.5 Lightning-30B-A3B (EP=8, 16t+8g) | Streaming 4+4, LA0 | 100 / 100 | 0.356 / 0.350 | 9.4e-4 / 9.4e-4 | 93.4 / 96.1 |
| Qwen3-8B (Dense, 4t+4g) | Full-batch, LA0 | 100 / 100 | 0.039 / 0.019 | 8.1e-4 / 8.4e-4 | 42.1 / 44.5 |
| Qwen3-8B (Dense, 4t+4g) | Streaming 4+4, LA0 | 100 / 100 | 0.033 / 0.027 | 8.3e-4 / 8.4e-4 | 43.9 / 46.9 |
| Qwen3-8B (Dense, 4t+4g) | Full-batch, LA1 | 100 / 100 | 0.023 / 0.025 | 8.5e-4 / 8.2e-4 | 20.9 / 22.0 |
| Qwen3-8B (Dense, 4t+4g) | Streaming 4+4, LA1 | 100 / 100 | 0.031 / 0.023 | 8.2e-4 / 8.2e-4 | 21.4 / 23.3 |

<span id="qwen3-5-and-nemotron-3-5-lightning-cp-1-vs-cp-2"></span>

### Qwen3.5 and Nemotron 3.5 Lightning (CP=1 vs CP=2)

![CP=1 versus CP=2 for Qwen3.5-35B-A3B Base and Nemotron 3.5 Lightning-30B-A3B across full-batch and streaming modes. Each model shows reward, generated length, loss, generation KL error, entropy, and training step time; faint raw curves and trailing 10-update means retain all plotted updates.](../assets/automodel-sc/cp1-vs-cp2-qwen35-nemotron35.png)

<span id="qwen3-8b-la0-and-la1-cp-1-vs-cp-2"></span>

### Qwen3-8B LA0 and LA1 (CP=1 vs CP=2)

![CP=1 versus CP=2 for Qwen3-8B across full-batch and streaming modes under LA0 and LA1. Each panel group shows reward, generated length, loss, generation KL error, entropy, and training step time; faint raw curves and trailing 10-update means retain all plotted updates.](../assets/automodel-sc/cp1-vs-cp2-qwen3-8b-la0-la1.png)

## Full-batch pipeline-parallel validation

The chart compares `PP=1` and `PP=2` for full-batch SingleController GRPO on Qwen3.5-35B-A3B Base.

![AutoModel Single-Controller Full-Batch GRPO: PP=1 vs PP=2 on Qwen3.5-35B-A3B](../assets/automodel-pp/pp1-vs-pp2-sc-full-batch-qwen35.png)
