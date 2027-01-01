---
title: "Train with Single-Controller (Async GRPO and PPO)"
---
<Warning>
The Single-Controller path is a **beta feature** and still under active development. The API and configuration surface are not yet stable and may change without notice. Issues and feedback are welcome — please file them at [github.com/NVIDIA-NeMo/RL/issues](https://github.com/NVIDIA-NeMo/RL/issues).

</Warning>

The Single-Controller (SC) path is an alternative async GRPO and PPO runtime that runs rollout generation and policy training as two independent *pumps* coordinated by a single Ray actor (`SingleControllerActor`) sitting over a shared TransferQueue (TQ) data plane. Compared to the legacy async GRPO in [async-grpo.md](/guides/async-grpo), SC decouples per-prompt rollouts from the per-step batch boundary: producers push finished rollouts into `TQReplayBuffer` at group granularity, and a pluggable `StalenessSampler` decides which groups the trainer consumes on each step.

## Configure the Single-Controller Path

The SC path is launched via a dedicated entrypoint:

```bash
uv run examples/run_single_controller.py --config <your-sc.yaml>
```

`run_single_controller.py` mirrors `run_grpo.py` for config loading — the same YAML files apply — but requires a few settings the legacy path does not. The default exemplar lives at [examples/configs/grpo_math_1B_megatron_single_controller.yaml](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/grpo_math_1B_megatron_single_controller.yaml); the PPO one at [examples/configs/ppo_math_1B_megatron_single_controller.yaml](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/ppo_math_1B_megatron_single_controller.yaml).

### AutoModel full-batch baseline

AutoModel supports text GRPO on dense and MoE models with full-parameter training or [LoRA](#automodel-lora) using FSDP2, TP=1, CP>=1, and disaggregated generation with async vLLM or native SGLang.
For full-batch execution, set `async_rl.min_groups_for_streaming_train` equal to `grpo.num_prompts_per_step`.
Choose `in_order` (the default), `ready_first`, `weight_fifo` or `windowed` from the [shared sampler modes](#sampler-modes).
AutoModel does not support `queue_recycle` or `custom`.
With `PP=1`, both full-batch and [streaming](#automodel-streaming) dispatch support [DAPO dynamic sampling](#dynamic-sampling) with fixed or dynamic microbatches.
`weight_fifo` requires dynamic sampling to be disabled because replacement prompts can start on a newer policy version.
Pipeline parallelism (`PP>1`) requires full-parameter training and full-batch execution with fixed microbatches and dynamic sampling disabled.
Packing, CPU offload, HSDP, draft training, PPO, distillation, and token capture remain unsupported.
Set both prompt-drop budgets and `loss_fn.positive_example_nll_weight` to zero for all AutoModel SC runs.
Set MoE auxiliary-loss coefficients to zero when using streaming, dynamic sampling, dynamic batching, or `windowed` with finite epochs.
Explicit unsupported settings fail at setup.

Vision-language GRPO requires full-batch execution with `in_order` sampling, TP=1, PP=1, CP=1, and disaggregated async vLLM. LoRA is unsupported for vision-language models.
The CLEVR recipes for [Nano Omni](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/recipes/vlm/vlm_grpo-nemotron-omni-30ba3b-clevr-2n8g-automodel-single-controller.yaml) and [Qwen2.5-VL](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/recipes/vlm/vlm_grpo-qwen2.5-vl-3b-clevr-1n8g-automodel-single-controller.yaml) use disaggregated async vLLM and zero lookahead.

The base AutoModel SC configuration uses fixed microbatches. The [Qwen3.5-35B-A3B EP16CP2 recipe](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/recipes/llm/grpo-qwen3.5-35ba3b-base-3n8g-automodel-ep16cp2-single-controller-full-batch.yaml) enables dynamic batching with the following settings.

```yaml
policy:
  dynamic_batching:
    enabled: true
    train_mb_tokens: 8192
    logprob_mb_tokens: 8192
    sequence_length_round: 128
```

Choose a positive `sequence_length_round` that is a multiple of `policy.make_sequence_length_divisible_by`.
Set `train_mb_tokens` to fit the longest sequence after rounding. The same requirement applies to `logprob_mb_tokens` when either the policy or reference logprob pass runs.

Dynamic batching requires MoE router bias updates to be disabled. Padding tokens can affect expert loads with both fixed and dynamic batching.
For model implementations that support `moe_overrides`, set `policy.automodel_cfg.automodel_kwargs.moe_overrides.gate_bias_update_factor` to `0.0`. This sets the runtime attribute `Gate.bias_update_factor`. Qwen3.5 MoE already uses this value.
If the checkpoint contains `e_score_correction_bias` (for example, DeepSeek-V3 or GLM-4 MoE), also set `force_e_score_correction_bias: true` under the same `moe_overrides` block. This keeps the buffer registered so AutoModel can load the pretrained bias even when updates are disabled.

With the current SGLang pin (`sglang-miles@3003d70f`), BF16 MoE models that auto-select `flashinfer_trtllm` on GB200 (for example, Qwen3/Qwen3.5, NemotronH, and GLM-4 MoE) require `policy.generation.sglang_cfg.moe_runner_backend: triton` for hot refit.

Expert parallelism uses the existing AutoModel MoE path; SC does not impose EP=1.
Configure `policy.automodel_cfg.expert_parallel_size` and a compatible dispatcher for the model and allocated training GPUs.
The same full-batch lifecycle and gradient clipping operate on AutoModel's expert mesh.

One full-batch dispatch still runs multiple backend forward/backward passes.
The optimizer and scheduler advance once, in `finish_train_step`.
If a dispatch or commit fails, restart from a checkpoint.
The existing synchronous AutoModel training path retains its broader configuration support.

For example, run `ready_first` with one batch of lookahead on two GPUs.
The same overrides work with `weight_fifo` or `windowed` by changing the sampler name.

```bash
uv run examples/run_single_controller.py \
  --config examples/configs/grpo_math_1B_automodel_single_controller.yaml \
  async_rl.sampler.name=ready_first +async_rl.sampler.max_staleness_versions=1 \
  grpo.num_prompts_per_step=2 grpo.num_generations_per_prompt=4 \
  async_rl.max_inflight_prompts=4 async_rl.max_buffered_rollouts=4 \
  loss_fn.use_importance_sampling_correction=true
```

Only `in_order` uses `max_lookahead_versions`.
For `ready_first` and `weight_fifo`, set `max_buffered_rollouts` to at least `num_prompts_per_step × (1 + max_staleness_versions)`.
Setting `max_inflight_prompts` to the same value lets all admitted prompts run concurrently.
`ready_first` keeps late groups even when their lag exceeds that setting and always requires importance sampling correction.
`weight_fifo` waits for a full batch from the oldest eligible policy version.
`windowed` needs at least one batch of buffer space and evicts groups that exceed the lag bound.
Evictions can leave the last batch incomplete when the dataset runs out. With finite `grpo.max_num_epochs`, `windowed` therefore requires `PP=1` and zero MoE auxiliary loss.
To use `windowed` with `PP>1`, set `grpo.max_num_epochs=null` to cycle the data until `grpo.max_num_steps` is reached.
Run `bash tests/functional/automodel_sc_samplers.sh` to check all three samplers on two GPUs.
To run one sampler, pass its name before any config overrides, for example `bash tests/functional/automodel_sc_samplers.sh weight_fifo`.

Run the checkpoint/resume integration smoke on two GPUs:

```bash
bash tests/functional/automodel_sc_full_batch_smoke.sh
```

The script runs the AutoModel SC exemplar with a small batch on one training GPU and one rollout GPU.
It saves after step 1 and resumes through step 4.
Append normal config overrides for a local model path or W&B logging; set the `EXP_DIR` environment variable to a fresh parent directory to choose where both launches write logs and checkpoints.

Run the numerical parity suite against `train()` on two GPUs in the AutoModel environment.
Dynamic batching tests use CP1 × DP2 for dense and MoE models and CP2 × DP1 for the dense model.

```bash
cd tests
uv run --extra automodel pytest unit/models/policy/test_automodel_split_parity.py \
  --automodel-only --hf-gated
```

See the [AutoModel full-batch design](/design-docs/automodel-single-controller-full-batch) for the lifecycle, numerical primitives, forward-padding contract, and training comparison curves.

### AutoModel LoRA

For full-batch or streaming GRPO, use the [LoRA exemplar](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/grpo_math_1B_automodel_lora_single_controller.yaml) on one training GPU and one rollout GPU:

```bash
uv run examples/run_single_controller.py \
  --config examples/configs/grpo_math_1B_automodel_lora_single_controller.yaml
```

The FSDP2 trainer (TP=PP=1) updates only the adapters. For models that support context parallelism, set `policy.automodel_cfg.context_parallel_size` to the desired CP degree. Set `policy.generation.lora_refit_mode: merged` so the rollout engine receives full weights at startup and after each update. [Merged refit](/guides/lora#grpo) can round small adapter updates away in reduced precision. Native adapter refit and DoRA are unsupported. For expert weights, SC LoRA supports only `unquantized`, the default for `policy.automodel_cfg.lora_cfg.expert_weight_format`.

- The exemplar targets `["*_proj"]` with `match_all_linear: false`. Do not adapt `lm_head` when the model ties it to the input embeddings.
- To include grouped MoE experts, use `["*_proj", "*experts"]` with a compatible AutoModel expert backend. Set `gate_bias_update_factor` to zero: adapter checkpoints do not save dynamic router bias.
- To start from an existing adapter, set `policy.automodel_cfg.lora_cfg.restore_from` to its PEFT directory or `step_N/policy/weights`. Use a fresh checkpoint directory. On resume, keep the same `restore_from`: the live policy and optimizer resume from the run checkpoint, while the KL reference stays at the initial adapter (or the base model for a fresh start).

Run `bash tests/functional/automodel_sc_full_batch_smoke.sh --lora` to test checkpoint/resume and then warm-start a streaming run from the saved adapter with lookahead one.

### AutoModel streaming

Text GRPO with the per-prompt `grpo` advantage estimator also accepts `0 < async_rl.min_groups_for_streaming_train < grpo.num_prompts_per_step`.
Streaming requires `in_order` and accepts the same lookahead settings as full-batch dispatch.
The trainer processes ready prompt groups while the remaining groups generate. The optimizer and scheduler advance once per trained step, followed by one refit.
With static batching, the sampler aligns chunks to the training microbatches on every DP rank, and to the logprob microbatches when a policy or reference logprob pass runs.
With dynamic batching, chunks need only align to the DP split. Each dispatch is divided into synchronized token-budget microbatches.
For DP16 with four responses per prompt and MBS1, chunks contain multiples of four prompt groups, so an eight-prompt step can split 4+4.
Setup rejects a streaming floor that rounds up to the whole step.
The sampler may return the entire step when it is already ready.
`train/policy_train_dispatches` records the number of actual policy backward dispatches, including a value of one when the entire step is selected together.

Streaming retains the full-batch restrictions above and requires `policy.automodel_cfg.pipeline_parallel_size: 1`.
Token-level and sequence-level losses use the total valid counts across all dispatches; gradients normalize once before clipping.
FSDP continues synchronizing each backward and retains reduced gradient shards between dispatches.
This changes floating-point rounding; BF16 full-batch and streaming updates are not expected to be bitwise identical.

Recovery from an interrupted streaming step restores the last committed checkpoint and its rollout metadata.

Streaming is experimental.
BF16 gradient differences require fixed-input qualification for each model and recipe.
Qwen3.5 EP16 has not met the declared 1% gradient-difference limit; long-run reward curves do not replace that check.

### Mandatory settings

1. **Enable the TransferQueue data plane** (required — the entrypoint refuses to start otherwise):

    ```yaml
    data_plane:
      enabled: true
    ```

2. **Pick a generation backend**. With vLLM, **disable colocated inference** (setup rejects `colocated.enabled: true` for every backend except Megatron) and enable the async engine (SC drives rollout via `RolloutManager.generate_and_push`, which is only supported on the disaggregated async engine):

    ```yaml
    policy:
      generation:
        backend: "vllm"
        vllm_cfg:
          async_engine: true
        colocated:
          enabled: false
          resources:
            num_nodes: 1
            gpus_per_node: 4  # inference GPUs; remainder go to training
    ```

    Megatron generation is also supported, colocated or non-colocated. It requires the Megatron trainer (`policy.megatron_cfg.enabled: true`) and NeMo-Gym rollouts additionally require `policy.generation.mcore_generation_config.expose_http_server: true`. Colocated (`colocated.enabled: true`) additionally requires `async_rl.min_groups_for_streaming_train == num_prompts_per_step`: the engine stands down for the whole train step, so each step must be assembled as one full batch before training takes the GPUs. Per-request deadlines (`generation_timeout_s`, `rollout_timeout_s`) exclude the time the engine is stood down: in-flight requests freeze with their clocks suspended, and the clocks resume on the post-step wake.
    The non-colocated exemplar — a NeMo-Gym run with the OpenAI server exposed — lives at [examples/nemo_gym/grpo_qwen3_0_6b_megatron_generation_single_controller.yaml](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/nemo_gym/grpo_qwen3_0_6b_megatron_generation_single_controller.yaml); the colocated exemplar at [examples/configs/grpo_math_1B_megatron_generation_colocated_single_controller.yaml](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/grpo_math_1B_megatron_generation_colocated_single_controller.yaml):

    ```yaml
    policy:
      megatron_cfg:
        enabled: true
      generation:
        backend: "megatron"
        mcore_generation_config:
          expose_http_server: true  # required for NeMo-Gym rollouts
        colocated:
          enabled: false  # set true for colocated (no resources split needed)
          resources:
            num_nodes: 1
            gpus_per_node: 1  # inference GPUs; remainder go to training
    ```

    TensorRT-LLM generation (`backend: "trtllm"`) is supported in non-colocated mode (`colocated.enabled: false`) with `trtllm_cfg.async_engine: true` and `trtllm_cfg.expose_http_server: true` for NeMo-Gym rollouts. Prefill-decode (PD) disaggregation requires NeMo-Gym, and token capture is text-only and hosted on the PD frontends with `frontend_tokenize: true`. TRT-LLM runs with a fixed fleet: shard restart, refit deadline, generation router, and router replay are not supported. See [examples/configs/recipes/llm/grpo-qwen3-1.7b-2n4g-megatron-trtllm-disagg-swe1-single-controller.yaml](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/recipes/llm/grpo-qwen3-1.7b-2n4g-megatron-trtllm-disagg-swe1-single-controller.yaml).

    For default non-colocated vLLM refit, the SingleController entrypoint uses the same vLLM generation path as legacy GRPO/PPO, so you can opt into vLLM's native reload API with:

    ```yaml
    policy:
      generation:
        backend: "vllm"
        refit_transport: null
        colocated:
          enabled: false
        vllm_cfg:
          async_engine: true
          refit_with_reload_api: true
    ```

    This reload API path has the same limitations described in [Weight Refit](/guides/refit#vllm-reload-api).

3. **One RL step = one training batch.** [`validate_config`](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/config/validation/__init__.py) checks at startup that the training batch covers the entire step. A GRPO step is also one optimizer step. A PPO step applies `ppo.ppo_epochs` actor updates and `ppo.critic_ppo_epochs` critic updates over that same batch. Both counts must be at least 1 and can be configured independently. The exemplar defaults the critic count to `${ppo.ppo_epochs}`.

    ```python
    num_prompts_per_step * num_generations_per_prompt == policy.train_global_batch_size
    num_prompts_per_step * num_generations_per_prompt == value.train_global_batch_size  # PPO
    ```

4. **Enable importance sampling correction** whenever the sampler admits off-policy data. This includes `queue_recycle` at every supported bound, `windowed` and `weight_fifo` with `max_staleness_versions > 0`, and `in_order` with `max_lookahead_versions > 0`. See [Why Importance Sampling Correction Is Required for Async](/guides/async-grpo#why-importance-sampling-correction-is-required-for-async) for the derivation.

    ```yaml
    loss_fn:
      use_importance_sampling_correction: true
    ```

5. **Save the data plane for replay recovery.** When Single-Controller checkpointing is enabled, all built-in samplers require `checkpointing.save_data_plane: true` so completed, unconsumed rollout groups survive a restart. Native TQ checkpointing supports `simple`, `mooncake_cpu` and `nixl` through these same checkpoint settings; no backend-specific switch is needed. For multi-node runs, `checkpoint_dir` must be on a durable filesystem visible at the same path from every node.

    ```yaml
    checkpointing:
      enabled: true
      checkpoint_dir: /shared/checkpoints/my-run
      save_data_plane: true

    data_plane:
      enabled: true
      backend: "simple"
    ```

6. **(PPO) Set `ppo:` instead of `grpo:`** — the two algorithm blocks are mutually exclusive, and SC reads every step setting from whichever one is present. A PPO run also needs `value:`, `value_loss_fn:` and `ppo.adv_estimator.name: gae` (same schemas as legacy PPO), a Megatron critic, and `policy.offload_optimizer_for_logprob: true`, which is what keeps the policy optimizer off the GPU while the critic runs. `ppo.policy_training_start_step: N` gives the usual critic warmup: for the first N steps the policy is neither trained nor refit, while the critic trains every step. `ppo.warm_start_value_checkpoint` seeds that critic from another run's checkpoint instead, so a fresh run can skip the online warmup entirely — see [Warm-Starting the Critic](/guides/ppo#warm-starting-the-critic).

## Reward penalties and effort shaping with token capture

With NeMo-Gym and `token_capture.enabled: true`, use the following settings to check rewards and shape them by effort level.

```yaml
reward_penalties:
  penalize_duplicated_reasoning: true
  penalize_empty_final_answer: true
  penalize_unwanted_tokens: true
  penalize_malformed_think_tag: true
  token_ids:
    unwanted: [12345]  # Replace with IDs from your model's tokenizer.
env:
  nemo_gym:
    effort_levels:
      low_weight: 1.0
      low_penalty: 1.0
      low_ub: 1000
      low_string: "<budget>"
```

The manager checks the scored `response.output` and classifies the original prompt using the last user message. The finalizer shapes the raw reward using **the terminal call's generated length**, then sets it to `0.0` if any enabled penalty matches, including when the shaped reward is negative. Unwanted IDs are checked across all selected generated spans, including terminal tokens (under Forest training, the scored segment's spans up to the scored call, plus every other segment with `token_capture.forest.penalty_scope: all_segments`; see [context compaction](/guides/context-compaction)); prompt, tool, and abandoned-branch tokens do not count. The final-function-call exception for empty answers is preserved. Token IDs, logprobs, and training masks keep their existing behavior.

The malformed think-tag check runs on each generated span. When think-tag IDs are configured or each tag is a single token, a balanced prompt allows no generated tags. One unmatched opening tag requires exactly one closing tag. Other imbalances fail. The decoded text must also contain no opening tag and at most one closing tag. Gym's message-level `has_malformed_thinking` flag is not used with capture.

**Length cutoffs with token capture.** If a call reaches its output limit inside a thinking block, the next verified prompt can supply the missing close. Its new tokens must begin with the adjacent pair `</think><|im_end|>`, the tokenizer's thinking markers must match the penalty IDs, and both calls must have generated tokens. The checker counts the close once for the preceding call. It remains a prompt token and receives no training loss.

Prompt splicing accepts any configured turn-end token when both template renders place the closing tag immediately before the same turn end. Reward recovery requires the stricter ChatML pair above. When the malformed-tag penalty is enabled, the reassembler warns at initialization if it cannot verify the thinking tags, the turn end, or the configured token IDs. Templates such as `qwen3_history.jinja` insert separators between the markers and do not qualify. A missing close on the final call still incurs the penalty. Without token capture, a later prompt cannot repair a missing close for reward scoring.

Non-finite generation logprobs are rejected at staging, and the rollout is masked as `capture_poisoned`.

Both paths share the classification, text checks, token membership check, and shaping formula. For low-effort prompts:

```text
term = min(1, low_weight * (1 - terminal_generation_length / low_ub))
reward = raw_reward + raw_reward * max(term, 0) + low_penalty * min(term, 0)
```

Setting `low_weight <= 0` or an empty `low_string` disables shaping. Active shaping requires `low_ub > 0`. High-effort rewards remain unchanged. A 900-token call followed by a 100-token call uses 100 tokens for shaping in both paths.

Recovery saves raw rewards and three Boolean checks per unfinished rollout, and reward settings once per checkpoint. Reward-penalty and effort settings compare active rules, so irrelevant extras, inactive parameters and reordered or repeated unwanted IDs do not prevent resume. Forest's `token_capture.forest.penalty_scope` is compared only while a token penalty (unwanted tokens or malformed think tags) is on. Length-penalty settings compare the normalized reward parameters, excluding logging settings. Changes to compared settings fail before replay and identify the differing settings. Finalized rows retain their saved rewards. Recovery schema 3 also preserves pending reward observations and optional agent log context. Only the current schema is readable; a checkpoint saved with token capture disabled cannot be resumed with token capture enabled.

Penalty rates and final reward statistics use valid finalized rows. Reward mean, standard deviation, minimum, maximum, exact median and histogram are pooled from individual final rewards for the groups consumed by each training step. Agent reward statistics use those same final values. When full-result table logging is enabled, agent results retain their context and sample identity with the final reward substituted after shaping and penalties. This retains one reward observation per valid row, plus optional table data, in pending checkpoint state.
Existing low/high effort means and exact length medians are preserved; `mean_reward_low` measures the shaped reward before penalties. Pending statistics survive recovery and are consumed once. Message-level advantage overrides remain unsupported with capture and fail at setup.

## Masking incomplete rollouts

An environment drops a sample from the loss by setting `instance_config.mask_sample` in its response. With NeMo-Gym, `env.mask_sample_rules` derives the same flag from fields the Gym response already carries, so no environment change is needed:

```yaml
env:
  mask_sample_rules:
    - name: eval_incomplete        # verifier timed out / errored
      field: evaluation_completed
      equals: false
    - name: harness_unfinished     # agent harness hit its budget
      field: opencode_finished
      equals: false
```

A rule matches when the dotted `field` exists and equals `equals` (type-strict for booleans). Rules apply after the `env.should_mask_flagged_samples` gate, so they are honored even when the environment's own flags are dropped. They require the NeMo-Gym rollout path; setup rejects them otherwise, and the legacy GRPO driver rejects them too.

A masked row contributes no loss. By default, `grpo.masked_reward_policy: exclude_infra` also excludes an environment-flagged row's reward from the baseline unless its `failure_kind` is listed in `grpo.policy_failure_kinds`. See [Masked rewards in advantage statistics](/guides/grpo#masked-rewards-in-advantage-statistics) for all three policies. Token-capture placeholders never vote.

Per-step metrics, logged under `train/`:

- `mask_rules/*`, two families:
  - Per group, averaged over the groups trained in the step: `<name>_rate` and `any_rate`.
  - Per step, over every rollout generated since the previous step, including groups that are filtered or retried: `<name>_count`, `<name>_frac`, `any_count`, `any_frac` and `rollouts_seen`, plus `<name>_reward_mean`, the mean reward of the rollouts the rule matched.
- `masking/*`: why rows were masked (placeholder, env flag, truncated, sequence-logprob error), trained vs masked vs baseline rows, and the mean reward of each population.
- Rollout distributions: `gen_tokens/*`, `turns/*`, `seq_len/*`, `groups/*`, `reward/{std,pass_frac}` and `truncated_frac`.

`masking/*` and the rollout distributions are counted per physical row, so they are not emitted under Forest training (`token_capture.forest.enabled`).

## Checkpointing and Replay Recovery

With `checkpointing.save_data_plane: true`, each Single-Controller checkpoint contains:

- The normal model, dataloader, and controller state, plus optimizer state when configured.
- A native TQ snapshot containing rollout tensor payloads and TQ state.
- A metadata-only replay index describing the completed rollout groups stored in TQ.
- A `rollout_recovery.pt` ownership ledger describing unfinished prompt groups that must be redispatched after a restart.
- A `replacement_reserve.pt` sidecar containing a dictionary with independent `replacement` (fault tolerance) and `filtered` (dynamic sampling) prompt pools, including empty lists for empty pools. The reader also accepts the legacy single-list format; schema-3 checkpoints may omit an empty reserve.
- The sampler dispatch position needed to continue scheduling from the correct point.

The TQ snapshot and replay index are captured under the same checkpoint barrier. Completed-group commits and destructive TQ clears wait while the barrier is held. With `data_plane.simple.async_checkpoint: true` or `data_plane.nixl.async_checkpoint: true`, the barrier covers only the capture, and the snapshot files are written after commits resume. This ensures that the TQ snapshot and replay index describe the same set of groups.

On resume, Single-Controller validates the TQ snapshot against the trainer checkpoint, restores the replay index, and makes completed, committed, unconsumed groups available to the sampler before training resumes.

Only the current `rollout_recovery.pt` schema is accepted, for every recovery level. Data-plane checkpoints written with an earlier schema, such as those from releases before turn-level recovery, cannot be resumed; start those runs in a new `checkpoint_dir`.

Replay recovery is supported by all built-in samplers: `in_order`, `weight_fifo`, `ready_first`, and `windowed`. Custom samplers must explicitly declare `supports_buffer_checkpoint = True`. Otherwise, setup emits a warning and completed buffered groups are not restored.

[Forest-training runs](/guides/context-compaction) recover the same way and need no extra settings.

Restart does not resume a Gym tool call that was in progress, and it does not guarantee that external side effects happen exactly once. In token-capture runs, if Gym reports capture writes it could not confirm, the run stops instead of retrying, so no uncertain write is cleared or repeated.

Every Megatron training resume (all algorithms, not only forest training) loads the saved RNG when the parallel layout supports it, and preserves it through reference-model and wrapper setup. Changing `seed` before a resume no longer reseeds the restored Megatron RNG. Fresh runs and PEFT warm starts are unchanged.

### Periodic rollout snapshots

Normal trainer checkpoints are written at step boundaries. Periodic rollout snapshots preserve newer rollout progress between those trainer checkpoints, including while the train pump is accumulating a streamed step:

```yaml
checkpointing:
  enabled: true
  checkpoint_dir: /shared/checkpoints/my-run
  save_data_plane: true
  save_period: 1

rollout_checkpointing:
  snapshot_attempt_interval_s: 120
  snapshot_on_trainer_checkpoint: true
  telemetry_interval_s: null
  max_consecutive_failures: 3
  keep_latest_k: 2
  restore_mode: latest
  extra_fingerprint_excluded_paths: []

token_capture:
  enabled: true
```

`snapshot_attempt_interval_s` is the cadence at which Single-Controller attempts a rollout snapshot. It is not a guarantee that a snapshot is written at every interval. An attempt after step N succeeds only when the immutable trainer checkpoint `step_N` is already durable. Consequently, `save_period: 1` is recommended for continuous post-step coverage; with a larger value, attempts are skipped until the matching trainer checkpoint exists. Before the first training step, snapshots are anchored to the initial model and a fingerprint of the rollout-semantic configuration.

With `rollout_recovery.target_level: turn`, rollout snapshots are on even with `snapshot_attempt_interval_s: null`, because only a snapshot holds the environment's state. A snapshot also follows the trainer checkpoint that `checkpointing.checkpoint_must_save_by` triggers, before the run stops. The snapshot runs while the policy weights are still being written and is moved into `step_N` once it is published, so leave room in that deadline for the longer of the two saves. `step_N` never waits for the snapshot: if the job ends first, it restores from `step_N` and redoes the unfinished turns.

| Saves environment state | `snapshot_on_trainer_checkpoint` | `snapshot_attempt_interval_s` |
|---|---|---|
| After every trainer checkpoint and at the deadline | `true` | `null` |
| Only at the deadline | `false` | `null` |
| After every trainer checkpoint, at the deadline, and every 300 s | `true` | `300` |

Setup rejects turn-level recovery that would never save: `false`, no interval, and no `checkpoint_must_save_by`.

`telemetry_interval_s` controls an independent wall-clock sampler for rollout throughput and checkpoint pressure. It is `null` (disabled) by default; set it to a positive number such as `30` to emit one sample every 30 seconds. This does not change the checkpoint cadence. See the [Single-Controller rollout recovery metrics](/observability/metrics#single-controller-rollout-recovery-metrics) for the emitted fields.

`max_consecutive_failures` is the number of consecutive retryable periodic-save failures tolerated before training aborts. A successful or skipped checkpoint attempt resets the count; checkpoint invariant failures still fail immediately.

The bootstrap fingerprint is fail-closed: every configuration value affects compatibility unless NeMo-RL's built-in denylist identifies it as operational, such as logging, cluster placement, checkpoint location, runtime ports, or credentials. This means configuration added by an external algorithm is safe by default—a change prevents bootstrap recovery instead of silently mixing incompatible rollout state.
The bootstrap manifest also stores this credential-redacted compatibility identity so a rejected restart can report the exact changed dotpaths instead of showing only two opaque digests.

An integration may use `extra_fingerprint_excluded_paths` for additional runtime-only values that are not part of NeMo-RL's built-in configuration:

```yaml
rollout_checkpointing:
  extra_fingerprint_excluded_paths:
    - custom_algo.observability
    - env.private_agent.runtime_endpoint
    - env.private_agent.workers.*.log_dir
```

Each dotpath removes that value and its children from the compatibility identity. `*` matches one mapping or list level and `**` matches any number of levels.
Only exclude values that cannot affect prompts, generation, rewards, lineage, or the interpretation of persisted rollout data. These exclusions must be set on the original run as well as its restart.

Periodic snapshots currently require all of the following:

- `checkpointing.enabled: true` and `checkpointing.save_data_plane: true`.
- `data_plane.backend: simple`, `mooncake_cpu` or `nixl`, because native TQ save/load is required.
- `token_capture.enabled: true`.
- A replay-recoverable sampler with training-claim ownership. All built-in samplers qualify. A custom sampler must explicitly declare both `supports_buffer_checkpoint = True` and `supports_training_claims = True`.

Each trainer or bootstrap anchor has a `rollout_snapshots/` directory. A published `snapshot_NNNNNN/` contains the native TQ snapshot and matching replay, dataloader, controller, replacement-reserve, and unfinished-rollout metadata. `keep_latest_k` retains recent committed snapshots as fallbacks; temporary or interrupted directories are never selected for recovery.

With `restore_mode: latest`, startup selects the newest compatible committed snapshot under the latest trainer anchor. With `trainer_checkpoint`, it ignores newer periodic rollout progress and resumes from the trainer checkpoint bundle.
Checkpoint selection is read-only: neither mode removes snapshots. If no trainer checkpoint exists, `trainer_checkpoint` cannot safely reuse an existing bootstrap namespace, so startup fails without modifying it. Recover that state with `latest` or choose a new `checkpoint_dir` to start a fresh bootstrap lineage. Obsolete bootstrap snapshots are removed only by retention after a durable trainer checkpoint exists.

> **Bootstrap-only `trainer_checkpoint` behavior:** A bootstrap rollout snapshot has no corresponding model or optimizer checkpoint. Therefore `restore_mode: trainer_checkpoint` deliberately fails when bootstrap state exists but no trainer checkpoint does. It does not ignore or delete that state. Use `latest` to recover it, or select a new `checkpoint_dir` to start from scratch.

<Note>
Completed groups are restored directly from the TQ snapshot. For unfinished token-capture groups, `rollout_recovery.target_level` selects the requested restart boundary:

- `prefix` also keeps the tokens each active model call has decoded, and resumes the call from them.
- `turn` requests coordinated Gym participant recovery from the last saved turn.
- `sibling` preserves each sealed sibling and redispatches only unfinished ones.
- `prompt_group` retries every sibling in the group when any sibling is unfinished.

`sibling` is the default and avoids regenerating completed work. Use `prompt_group` when every generation in a recovered group must come from the policy weights live at redispatch.

Turn recovery coordinates Gym and RL as one rollout-snapshot cut. Each prompt group is pinned to the Gym shard replica that accepted it. SC first closes its narrow `/run` dispatch admission gate; already-submitted requests, completion callbacks, finalization, and TQ writes remain live. Gym parks its participants and commits the subset of candidate episodes it still owns into the checkpoint's `gym-instances/` tree. Candidate replies already on the wire drain through the ordinary RL/TQ completion path. SC then acquires the exclusive data-plane barrier, verifies that the remaining Gym-owned episodes and their TQ staging keys match the Gym commit, and captures TQ plus the rollout ledger. Gym reports as restarts the episodes a participant cannot capture, such as rollouts on a restart-only resources server or on an agent without checkpoint support. SC leaves them out of the commit, does not wait for them, and records them in `gym_checkpoint.json`; they keep running, and after a crash they start over from their tasks. If any other candidate is neither exported by Gym nor drained before the deadline, the checkpoint aborts and every deployment is resumed.

Because a restart-only server would make turn- or prefix-level recovery quietly restart its rollouts, SC reads every Gym participant's checkpoint `mode` from discovery before the first rollout. If any server's mode is `restart_only` (the default for agents, resources servers and environment servers), setup fails and names it, unless `rollout_recovery.allow_restart_only_gym_servers` is true, which accepts it with a warning. Each saved snapshot logs `gym_restarted_episodes`, the episodes that would start over after a crash.

Gym leases are renewed throughout. Gym resumes as soon as the cut is captured, before SC writes its sidecars and publishes the snapshot, so new rollouts wait only for the Gym commit and the TQ capture, not for the publish. Gym's own coordination guide publishes first and resumes after; resuming first is safe because every Gym commit is already written and resume only reopens admission. A resume that still fails after a successful cut is logged as a warning instead of failing the snapshot: that deployment reopens on its own once its lease grace, `3 * token_capture.control_timeout_s`, runs out.

Gym keeps a rollout it retired, or continued through a restore, refused by ID on every participant until the controller forgets it. Before each prepare, while Gym is idle, SC retires the episodes it dropped since the last snapshot and then forgets them, together with restored rollouts whose continued attempt has since sealed; RL never sends those rollout IDs again. A deployment that refuses the forget gets the retire again and then the forget. Forgetting is best effort: a deployment that still refuses keeps its rollouts queued for the next snapshot, since each costs one small entry, and the snapshot goes ahead.

Some Gym servers keep part of a checkpoint outside it, such as a sandbox snapshot per session, which deleting a rollout snapshot leaves behind. After each rollout snapshot is published and older ones are pruned, and once more when the run ends, SC releases Gym: it names the Gym checkpoints that the published rollout snapshots still on disk use, and each server that reports `keeps_external_state` deletes what only other checkpoints used. Gym deletes in the background after SC releases its save lock, so a trainer checkpoint never waits for it; the next rollout snapshot waits for a release still running, and logs its duration as `gym_release_seconds`. Releasing is best effort: a release that fails, or that cannot read a snapshot's `gym_checkpoint.json`, is logged as a warning, and the next release deletes what it left. A snapshot whose `gym_checkpoint.json` reads but is not valid cannot be restored, so its Gym checkpoint is left out with a warning. Each Gym deployment records that state in its own Gym `checkpoint.state_dir`, which SC sets to `<checkpointing.checkpoint_dir>/gym_checkpoint_state/gym-instances/<shard>/replica-<n>`, so every run and its restarts have their own. Gym locks it with `flock` across nodes: on Lustre, the checkpoint directory's filesystem must be mounted with `-o flock`, not `localflock`. Rollout snapshots, and so `rollout_recovery.target_level` `turn` or `prefix`, do not support an `msc://` `checkpointing.checkpoint_dir` yet; SC rejects that config at startup.

A run keeps the sandbox snapshots of every checkpoint still on disk when it ends, whether it finishes or crashes, so that a later run can resume from them. The sandbox service never expires them, and deleting the checkpoint directory does not delete them. Once you no longer need a run's checkpoints, delete its sandbox snapshots first, while the checkpoint directory still holds each deployment's `state_dir_id`. With OpenSandbox, run Gym's snapshot tool from an environment with NeMo Gym installed; leave out `--reap` to list the snapshots without deleting them:

```bash
for id_file in <checkpoint_dir>/gym_checkpoint_state/gym-instances/*/*/state_dir_id; do
  python -m nemo_gym.sandbox.providers.opensandbox.snapshots \
    --connection-config <opensandbox-connection.yaml> \
    --name-prefix "ng-$(cat "$id_file")-" \
    --reap
done
```

`rollout_recovery.gym_prepare_timeout_s` (default 300 seconds) bounds how long Gym gets to park its in-flight steps; raise it for long agent or environment steps. Every other Gym control call keeps `token_capture.control_timeout_s`. A snapshot whose Gym cannot park in time, or is unavailable, is skipped and retried under the `max_consecutive_failures` budget. The stall watchdog keeps counting while Gym is parked, so setup requires `async_rl.stall_watchdog.stall_timeout_s` to exceed `gym_prepare_timeout_s + 2 * token_capture.control_timeout_s`; raise it together with the prepare timeout.

Gym state is saved only in rollout snapshots. A trainer checkpoint never pauses Gym, so a slow or unavailable Gym cannot fail it. It wakes the snapshot loop, which captures Gym anchored to it as soon as the checkpoint is durable.

On restart, SC validates that the episodes `gym_checkpoint.json` saves, together with those it records as restarts, are exactly the episodes owned by the rollout ledger, and that the saved Gym actor topology matches the live one. It restores Gym before starting rollout dispatch, advances each restored episode to its next attempt, and routes it back to the same Gym actor; recorded restarts start over from their tasks.
If one shard replica fails restore, every replica conservatively retires its replacement attempts before the outer restore fails. This also covers a lost Ray reply where the remote restore may actually have succeeded, so a partially restored topology is never released for execution. A second checkpoint taken after restore but before redispatch includes the unclaimed restored attempt, so another crash does not lose the saved turn boundary.

If no rollout snapshot follows the newest trainer checkpoint, SC restores that checkpoint on its own: completed groups come back from TQ and unfinished turn- and prefix-level rollouts restart from their tasks. A rollout snapshot without its `gym_checkpoint.json` is refused.

Gym rollout snapshots need Gym checkpoint schema version 3. NeMo RL refuses a snapshot written with an earlier version: resuming it with the current Gym would treat the tokens the policy already generated as prompt, so they would not be trained on. To continue such a run, resume with the NeMo RL and Gym versions that wrote it, or set `rollout_checkpointing.restore_mode=trainer_checkpoint` to restart unfinished episodes from the last trainer checkpoint. If the run has no trainer checkpoint yet, start in a new `checkpointing.checkpoint_dir`.

The `prefix` target needs everything the `turn` target needs (listed below). With score centering on (`policy.generation.top_logprobs > 0`), each cut also stages the sampler top-k of the tokens it saves, and a resumed row trains with it for its restored prefix. With router replay on, each cut also stages the routes of the tokens it saves. A resumed row trains with those saved routes for its restored prefix, and with the resumed call's own routes for the token at the cut and the new tail, as an uninterrupted call would when `async_rl.recompute_kv_cache_after_weight_updates` is false. A prefix restored after its call had already finished has no route for the previous turn's last token; that one token uses the policy's own router. A call whose routes cannot be read at the cut, or do not cover every token it saved, is not cut and restarts from its last saved turn. Each cut must finish within `token_capture.control_timeout_s`; a call that is not cut in time restarts from its last saved turn. Some calls are never cut and also restart from their last saved turn:

- Calls using stop strings, multi-token `bad_words`, or a per-request `seed` while sampling, because a resumed call could not apply them to the tokens it already decoded.
- Calls with structured output (a non-text `response_format`, `guided_*` or `structured_outputs`) or a `tool_choice` other than `auto` or `none`, which NeMo Gym leaves uncut.

The `turn` target currently requires vLLM generation, NeMo Gym, token capture, periodic rollout snapshots, `restore_mode: latest`, and the same named Gym shards and replica counts on restart. Only checkpoints using the current rollout recovery schema are accepted.

`task_source_target_level_overrides` can coarsen the target using the Gym `task_source` embedded in the raw rollout row. Unlike `agent_ref`, this identity is available before Gym resolves the concrete agent and SC reserves the recovery group. When a row already carries an `agent_ref`, a matching `agent_target_level_overrides` entry wins over a matching task-source entry, mirroring Gym's concrete-route precedence. Otherwise the task-source override, then the global default, applies. A materialized Gym task row carries no agent, so its `task_id.taskset` is looked up in `task_source_granularity_overrides` instead, and `agent_granularity_overrides` does not apply. Set taskset keys in YAML: a command-line override cannot express a key that contains `:`, such as `weather:train`. The agent map also keeps datasets collated before Gym recorded `task_source` working, although re-collating them is recommended. Overrides may only select a coarser level than the global target, and are not supported with `turn` or `prefix` yet: a checkpointing Gym deployment exports every live episode, so a coarser route on it would fall outside the commit scope. Until Gym advertises group-scoring capabilities, configure group-scored routes such as GenRM explicitly as `prompt_group`. Non-default policies require `token_capture.enabled: true`. The task source and resolved policy are persisted in `rollout_recovery.pt`, so recovery does not reinterpret an existing group using changed configuration. A generation that already finished keeps its tokens in the token-capture staging area, so `sibling` reuses them unchanged; a redispatched sibling produces a new sample from the same prompt. Neither becomes a training row until every generation in the group has finished.

</Note>

When a sampler does not support replay recovery, a requested data-plane checkpoint is written in `shadow` mode. The TQ snapshot is retained, but no authoritative replay index is written and its rows are not restored into the training replay buffer.

Native TQ save/load works with `data_plane.backend: "simple"`, `"mooncake_cpu"` and `"nixl"`, using the existing `checkpointing.enabled: true` and `checkpointing.save_data_plane: true` settings. A failure while saving or validating the TQ snapshot prevents the incomplete checkpoint bundle from becoming the latest resumable checkpoint.

## Async-RL Knobs and Sampler Modes

All SC async-RL runtime knobs live under `async_rl:` in the master config. The most important choice is the `sampler`, which sets the staleness policy shared by the rollout pump (how far it may run ahead) and the train pump (which groups it may consume).

### Sampler modes

Pick a sampler with `sampler.name` and use the settings listed for that mode. `queue_recycle` rejects unknown settings, including `max_lookahead_versions` inherited from an `in_order` recipe.

![Sampler modes: same buffer, four different training batches](../assets/sc-sampler-modes.png)

*Same buffer under trainer weight 2 (`num_prompts_per_step=2`, staleness window `[0, 2]`). `windowed` and `weight_fifo` select on `start_weight` (stamped at dispatch); `in_order` selects on `target_step` (stamped at admit). The three usually pick the same groups and diverge only when rollouts finish out of order, as drawn here.*

| `sampler.name` | Rollout gating                                                                                                          | Train selection                                                                                                   | Typical use                                                                                                  |
| -------------- | ----------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `in_order`     | Dispatch may lead the trainer by up to `max_lookahead_versions` batches. Each dispatch is stamped with a `target_step`. | Consume the group whose `target_step == current_train_weight`.                                                    | Sync mode (`max_lookahead_versions=0`) and legacy-async exact-batch semantics (`max_lookahead_versions>=1`). |
| `weight_fifo`  | Same gate as `in_order` (`max_staleness_versions` of lookahead).                                                        | Drain the oldest in-window `start_weight` first, waiting for that weight's batch to fill.                         | Strict weight-version FIFO under a bounded lookahead.                                                        |
| `ready_first`  | Same gate as `weight_fifo` (`max_staleness_versions` of lookahead).                                                     | Take any ready group generated by a policy version no newer than the trainer, including late stragglers.         | Completion-order streaming without stale-group eviction.                                                    |
| `windowed`     | Ungated — rollout keeps producing until the buffer fills.                                                               | Take any ready group with `start_weight` in `[train - max_staleness_versions, train]`, optionally freshest-first. | Over-sampled streaming; aged groups outside the window are evicted (wasted compute).                         |
| `queue_recycle` | Dispatch continues while completed groups wait in the FIFO queue. | Select completed groups in order. At dequeue, recycle any prompt whose lag reaches the configured bound. | Async GRPO with regeneration and one batch of prefetch. |
| `custom`       | Determined by the imported class.                                                                                       | Determined by the imported class.                                                                                 | `target: "module:ClassName"` — bring your own `PromptGroupSampler`.                                          |


PPO supports `in_order` and `ready_first`, with full-step batches or streaming chunks. Streaming requires `ppo.ppo_epochs: 1` and `ppo.adv_estimator.normalize_advantages: false`; the policy accumulates gradients across chunks, then updates and refits before critic training. By default each critic epoch uses the assembled full batch; `ppo.value_training_mode: split` instead replays the same chunks into one critic update per epoch. For `ready_first`, set `loss_fn.use_importance_sampling_correction: true`; its `max_staleness_versions` controls admission lookahead, while already-admitted rollouts remain selectable. With any sampler, `loss_fn.force_on_policy_ratio: true` requires `ppo.ppo_epochs: 1`: the forced ratio equals the true one only for the first optimizer step on a batch. In-loss sequence-logprob filtering (`loss_fn.seq_logprob_error_in_loss`) also requires advantage normalization to be off; see [Single-forward sequence-logprob filtering](/guides/grpo#single-forward-sequence-logprob-filtering).

Advantage statistics must use the same samples regardless of chunk sizes or `async_rl.num_advantage_workers`. GRPO computes statistics within each complete prompt group, so it supports both streaming and splitting groups across workers as whole units. PPO with normalized advantages and GRPO with the `reinforce_plus_plus` or `gdpo` estimator need the full batch: set `async_rl.min_groups_for_streaming_train` equal to the algorithm's `num_prompts_per_step`. Setup rejects smaller chunks for these estimators. Increasing advantage workers does not split their batch: the controller sends each complete call to one worker. PPO with normalization disabled can stream because each response's raw GAE and returns depend only on that response.

<span id="config-behavior-map"></span>

### Config → behavior map

The following examples show how to size the buffer for common sampler modes.

| Mode                             | `sampler.name` | Sampler knob                   | `min_groups_for_streaming_train` | `max_buffered_rollouts`                               | Exemplar |
| -------------------------------- | -------------- | ------------------------------ | -------------------------------- | ----------------------------------------------------- | -------- |
| Sync / on-policy                 | `in_order`     | `max_lookahead_versions: 0`    | `${grpo.num_prompts_per_step}`   | `num_prompts_per_step × 1`                            | [`grpo-qwen2.5-math-1.5b-instruct-1n8g-megatron-single-controller-sync.yaml`](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/recipes/llm/grpo-qwen2.5-math-1.5b-instruct-1n8g-megatron-single-controller-sync.yaml) |
| Async, exact batch→step matching | `in_order`     | `max_lookahead_versions: >= 1` | `x <= num_prompts_per_step`   | `num_prompts_per_step × (max_lookahead_versions + 1)` | [`grpo_math_1B_megatron_single_controller.yaml`](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/grpo_math_1B_megatron_single_controller.yaml) |
| Streaming, gated dispatch        | `weight_fifo`  | `max_staleness_versions: >= 1` | `x <= num_prompts_per_step`      | `num_prompts_per_step × (max_staleness_versions + 1)` | — (none shipped) |
| Streaming, ready-first           | `ready_first`  | `max_staleness_versions: >= 1` | `x <= num_prompts_per_step`      | `num_prompts_per_step × (max_staleness_versions + 1)` | [`grpo-llama3.1-8b-instruct-2n8g-ready-first-single-controller.yaml`](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/recipes/llm/grpo-llama3.1-8b-instruct-2n8g-ready-first-single-controller.yaml) |
| Streaming, over-sampled          | `windowed`     | `max_staleness_versions: >= 1` | `x <= num_prompts_per_step`      | Larger than the gated capacity (dispatch is ungated)  | [`grpo-llama3.1-8b-instruct-2n8g-async-1off-single-controller-streaming2.yaml`](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/recipes/llm/grpo-llama3.1-8b-instruct-2n8g-async-1off-single-controller-streaming2.yaml) |

Field definitions:

- `max_inflight_prompts` limits concurrent prompt generation. With `weight_fifo`, positive lookahead and `min_groups_for_streaming_train > 1`, set it to at least `num_prompts_per_step × max_staleness_versions`. Colocated generation pauses when training starts, so it needs one extra batch of slots, for a minimum of `num_prompts_per_step × (1 + max_staleness_versions)`. A lower limit can split a batch across policy versions at refit and leave the oldest version permanently short.
- `max_buffered_rollouts` — limits unconsumed groups in the data plane. For gated samplers, setup checks that the cap can hold the widest admission window, including `warmup_lookahead_versions` when set. For `queue_recycle`, the cap applies only to completed groups waiting in the FIFO. See [FIFO prompt recycling](#fifo-prompt-recycling) for sizing.
- `min_groups_for_streaming_train` — minimum ready groups the trainer waits for before dispatching a chunk; the sampler may select more. Set to `num_prompts_per_step` for full-batch execution; lower for streaming. PPO streaming requires `ppo.ppo_epochs: 1`: value/policy/reference forwards, GAE and policy backward run per chunk, followed by one policy optimizer update and refit. Each critic epoch is one optimizer update over the same samples, assembled for `whole_batch` or replayed chunk by chunk for `split`. The minimum must be at least the setup-computed policy/value prompt-group multiple; static batching includes both training and inference microbatch sizes. Full-batch PPO also permits multiple policy epochs. GRPO dispatches only whole multiples of its group multiple, so a floor below the multiple waits until one full multiple is ready.
- `max_groups_for_streaming_train` — optional ceiling on the prompt groups dispatched in one training chunk; `null` (the default) means no ceiling. Set it to bound the host memory one dispatch materializes: on a generation-bound run a full buffer otherwise hands the trainer a whole step's rows at once. It must be at least `min_groups_for_streaming_train`, so lower the floor too; a value at or above `num_prompts_per_step` has no effect. GRPO chunks are whole multiples of the setup-computed prompt-group multiple (the DP split, and whole microbatches under static batching), so a shorter chunk stays aligned and any remaining groups wait for the next chunk; the sampler waits until at least the floor, rounded up to that multiple, is ready. Setup rejects a `num_prompts_per_step` or a ceiling that is not a multiple of it. With a multiple above 1, setup also rejects streaming with `weight_fifo`: it selects from the oldest weight version only, so a leftover group there never pairs and the step stalls. A step that loses prompts closes on the largest whole multiple left, still bounded by `min_step_batch_fraction`; this covers a prompt dropped under `on_dropped_prompt: shrink`, `replace` once its spares run out, and a dynamic-sampling step that runs out of spares. The remaining groups stay in the buffer. At data exhaustion a tail smaller than the multiple is not trained, for any sampler. Forest training is exempt from the alignment because its producer pads each group. For streaming PPO, a floor close to the ceiling waits for a full chunk. It does not bound the data plane — consumed groups stay claimed until the step closes either way, so size `max_buffered_rollouts` as before — and each extra chunk costs a logprob pass, so take the largest ceiling that fits the memory budget. Check chunk sizes in the `train_pump: step ... chunk ...` and `closing on ... chunk(s)` logs.
- `sampler.warmup_lookahead_versions` (PPO, `in_order` only) — lookahead used while `ppo.policy_training_start_step` critic warmup is in progress, shrinking back to `max_lookahead_versions` afterwards. The SC equivalent of `ppo.async_ppo.warmup_generation_lead_steps`.
- `num_advantage_workers` — CPU Ray actors that run the advantage stage. `0` (the default) keeps it in the controller process, which is correct but both holds a whole cohort's advantage inputs in the controller's heap and blocks the controller's event loop for the duration of the computation — long enough at Ultra scale to miss Ray's actor liveness ping. A positive value moves both costs onto dedicated actors, placed off the dedicated Ray head so their host-memory peak does not land beside the controller. Each advantage estimator declares `requires_global_batch`, based on its settings. When true, setup rejects streaming chunks and the pool sends the complete batch to one actor. Reinforce++ and GDPO always require the global batch; PPO does when `normalize_advantages: true`, and OPD does when `subtract_global_baseline: true`. Standard GRPO, unnormalized PPO, and OPD without the global baseline may shard across actors, keeping each prompt group intact. New estimators must implement this property alongside their calculation; streaming validation and actor dispatch read the same requirement. Each stage logs `advantage stage: N row(s) over M shard(s), pool=P` with the reason whenever `M` is 1. Under `data_plane.backend: mooncake_cpu` each actor is its own TransferQueue client and mounts a full `global_segment_size + local_buffer_size`, like each token-capture finalizer, so budget it on top of `gpus_per_node × (segment + buffer)`.
- `refit_actor.enabled` — runs the weight synchronizer in a separate CPU Ray actor (`RefitActor`) on the controller's node. `false` (the default) keeps it in the controller process, where every refit's fan-out to the train workers and generation leaders, and the wait on their replies, shares the controller's process with rollout dispatch and advantage computation. Enabled, the controller awaits the actor's refit under the same deadline and keeps the rollout gate, generation pause/resume, refit membership and `RefitAborted` recovery; only the transport moves. A RefitActor that dies ends the run with an error naming it: it dies only on an OOM or node loss on the controller's node, which a refit retry cannot recover. Requires non-colocated vLLM or TensorRT-LLM generation with `policy.generation.refit_transport` `null` (collective) or `nccl_reshard`; setup rejects anything else before starting any workers.
- `log_full_train_data` — writes every consumed sample to the log dir, as Parquet chunks by default or as `train_data_step<N>.jsonl` with `debug_writer.target: json`. The advantage stage is what holds the untruncated tensors, so the stage writes the dump wherever it runs: with a pool and the `json` writer each shard writes its own `train_data_step<N>.jsonl.part-<shard>` and the controller merges them in shard order on a completed optimizer step, assigning `idx` across the merged file. That requires the pool to share a filesystem with the controller: the log dir was controller-only before this, so a node-local one worked and now would not. The controller checks the merged row count against what the shards reported and fails the step rather than publishing a dump that is short a shard. JSON serialization runs in the background. The `train_data_dump` timer sums chunk preparation, submission and backpressure waits with the controller's remaining flush wait and final-file publication; serialization overlapped with computation is excluded. Debug-only — leave it `false` for production runs.
- `defer_async_checkpoint_finalize` — with `policy.megatron_cfg.checkpoint.async_save: true`, finalizes an async policy checkpoint at a later step boundary, once every rank's background write is done, instead of from a background thread whose blocking finalize holds the policy workers until the write lands. The train pump polls at the top of each step, before the step's first policy-worker call; the next save and training exit still finalize blocking, and so does teardown after a failure. `tmp_step_N` is renamed to `step_N` only after that finalize, and resume reads only `step_N`, so a crash in that window — typically one step — resumes from the previous checkpoint. It cannot be combined with rollout snapshots taken while training continues (`rollout_checkpointing.snapshot_attempt_interval_s`, or `snapshot_on_trainer_checkpoint` with turn-level recovery), and setup rejects that combination: a snapshot anchors on `step_N`, which a deferred finalize publishes only after training has moved past step N. The snapshot at the `checkpoint_must_save_by` deadline is allowed: that save publishes `step_N` in the background right away, and the run then stops. Only non-colocated generation gains: a colocated refit, and PPO's per-chunk critic handoff, block on the finalize anyway. Time spent finalizing at a step boundary is reported as `timing/train/checkpoint_finalize`. Leave it `false` (the default) when `async_save` is off; setup rejects that combination.
- `stall_watchdog.gym_unhealthy_threshold` — with `stall_watchdog.stall_action: abort`, the number of health checks in a row that one NeMo-Gym actor fails before the run ends. The check (`stall_watchdog.gym_subprocess_check`, on by default) asks every NeMo-Gym actor once per watchdog tick whether its Gym servers are alive. An actor's check fails when it raises, which it does for a dead server, or when it is not answered within `stall_watchdog.interval_s`. Each actor has its own count, so failed checks of different actors do not add up, and a check that the actor passes sets its count to zero. `1` (the default) ends the run at the first failed check. Raise it when a run ends because an actor `did not answer its health check` although its Gym servers are alive: the actor answers on the event loop that also streams its rollouts, and the controller waits for that answer on its own event loop, so either one being busy for longer than `interval_s` leaves a check unanswered. A dead server fails every later check, so a higher threshold only delays the end of such a run by `gym_unhealthy_threshold - 1` ticks. Below the threshold, each tick with a failed check prints one warning that states every failing actor's count and the threshold. Ticks are at least `interval_s` apart, and an unanswered check adds up to `interval_s` more. Under `stall_action: warn` every failed check only prints a warning, so the threshold is not read.

### Prompt-group staleness

Each training step reports one observation per selected prompt group, pooled across all chunks in the step. When sibling responses have different start versions, the oldest start version represents the group. The three lag measurements use policy versions.

For lag per retained rollout, see `train/weight_version_lag_*`. A prompt with four retained responses contributes four observations to those metrics and one to `staleness/total/*`.

| Measurement | Calculation |
| --- | --- |
| `total` | Trainer version before the optimizer update minus the group's rollout start version |
| `pre_queue` | Trainer version when the group became selectable minus its start version, including generation and any reward processing before admission |
| `in_queue` | Trainer version before the optimizer update minus the version when the group became selectable |

For start, ready, and train versions of 10, 12, and 15, the three lags are 5, 2, and 3. Find the summaries at `staleness/<measurement>/<statistic>` and `staleness/category/<category>/<measurement>/<statistic>`. An older checkpoint may lack the ready version. Such groups contribute to total lag, and `staleness/decomposition/frac_known` reports the fraction that also contributes to the other two measurements.

Materialized NeMo-Gym tasks use `task_id.taskset` as their category. Other prompts use the first nonempty value among `task_source`, `agent_ref.name`, `attribution_key`, and the task name, falling back to `unknown`. Flat Gym rows without a `task_source` therefore share a category when they share an agent.

`staleness/skipped` is 1 when the controller skips the calculation because the rollout metadata is invalid. It is 0 when the calculation succeeds, including steps with no selected groups.

Set `async_rl.log_staleness_buckets: true` to add scalar counts `count_0` through `count_40` and `count_ge_41` to each distribution. The default logs summaries and group counts. For each distribution with buckets enabled, the counts sum to its `num_groups`.

### FIFO prompt recycling

Use `queue_recycle` for GRPO with separate generation and training workers, full prompt batches, and both token capture and GRPO dynamic sampling disabled. Set `grpo.max_num_epochs: null` and a positive `grpo.max_num_steps` so the source dataset can cycle. Both rollout drop budgets must be zero.

Save this example beside `examples/configs/grpo_math_1B_megatron_single_controller.yaml`. The parent selects `in_order` and supplies `max_lookahead_versions`, which belongs to that sampler. The top-level `_override_` replaces the parent's entire `async_rl` block. When adapting another parent, carry over any async settings you need in the replacement block.

```yaml
defaults: grpo_math_1B_megatron_single_controller.yaml
grpo:
  max_num_epochs: null
  max_num_steps: 100
async_rl:
  _override_: true
  sampler:
    name: queue_recycle
    max_staleness_versions: 8
  min_groups_for_streaming_train: ${grpo.num_prompts_per_step}
  max_inflight_prompts: ${grpo.num_prompts_per_step}
checkpointing:
  enabled: true
  save_data_plane: true
loss_fn:
  use_importance_sampling_correction: true
```

The sampler examines completed groups in FIFO order. With the bound above, a gap of 7 at dequeue admits the group. A gap of 8 sends its original prompt back for generation. Prefetch can admit the next batch before the current update finishes, so a group admitted at a gap of 7 can train at a gap of 8. `train/queue_recycle/recycled_groups` counts recycling events since the last report and `train/queue_recycle/pending_prompts` measures prompts awaiting regeneration.

The staleness bound applies to each completed group. A prompt that repeatedly takes several policy updates to finish can be recycled multiple times. There is no per-prompt retry limit or guarantee that the prompt will contribute to training before the run ends. Completion order can therefore change which prompts train within a fixed step budget. Compare reward and response length with `in_order` on your workload when choosing a bound.

One staleness window can train `num_prompts_per_step × max_staleness_versions` groups. Setup warns when more than 25% of the slots requested by `max_inflight_prompts` exceed that count and rejects the configuration above 50%. Lower `max_inflight_prompts` or raise `max_staleness_versions` to fit the workload. The observed recycle rate depends on when rollouts finish.

When sizing replay storage, allow for up to `max_buffered_rollouts + 2 × num_prompts_per_step` completed groups. A group frees its FIFO slot at dequeue, while its rows can remain in the data plane for the current training batch or the prefetched next batch.

With data-plane checkpointing, completed groups retain their queue order, selected groups retain their batch assignments, and pending prompts retain their source dataset identity. Unfinished rollouts run again after resume and may finish in a different order.

## Dynamic sampling

For [AutoModel](#automodel-full-batch-baseline), the [Qwen2.5-1.5B recipe](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/recipes/llm/dapo-qwen2.5-1.5b-instruct-1n8g-automodel-single-controller.yaml) uses fixed microbatches. To use token budgets, set `policy.dynamic_batching.enabled=true` as in the [Gemma 4 E2B recipe](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/recipes/llm/dapo-gemma4-e2b-it-1n8g-automodel-single-controller.yaml).

Set `grpo.use_dynamic_sampling: true` to drop prompt groups whose participating rewards carry no group-relative advantage signal, as in [DAPO](/guides/dapo). The filter reads the environment's reward as the environment returned it, before `env.nemo_gym.effort_levels` shaping and `reward_penalties`, on both rollout paths. A group whose rewards differ only because of that shaping or a penalty is therefore dropped, even though the trained rewards differ. `in_order` and `ready_first` draw substitutes from a filtering pool. `in_order` can fill a stamped step immediately by borrowing a later step's finished group; `ready_first` does not stamp steps. `windowed` uses later ordinary dispatches instead of a pool. Setup requires:

- `grpo.dynamic_sampling_max_gen_batches >= 1` (default `10`). A step may consume this many generation batches in total, the batch it was admitted with included, counted in prompts. Past that the run raises, as v1 does: a step that cannot be filled within its allowance means the filter is rejecting faster than the data can refill it. This is a separate budget from `async_rl.rollout_failure.max_replacement_attempts`, which covers rollout failures only; neither drop spends the other's allowance.

  Size it from the drop rate the run reports. At drop rate `p` a step needs about `1 / (1 - p)` prompts per committed group, so `grpo.dynamic_sampling_max_gen_batches` has to exceed `1 / (1 - p)` with room for the variance around it. Read `p` off `zero_variance_fraction`.
- `async_rl.sampler.name`: `in_order`, `ready_first`, or `windowed`. `in_order` charges filtered replacements to the stamped step; `ready_first` charges the step currently being assembled. `windowed` uses later ordinary dispatches instead of a filtering spare pool and closes its final step on the groups left, subject to the train-or-skip batch floor. A `custom` sampler must declare the boolean class attribute `requires_single_weight_batch = False` and implement `TransactionalAdmissionSampler` so the pump can refill prompts during admission waits. It must declare the drop-accounting members (`uses_pooled_replacements`, `closes_short_at_exhaustion`, `requires_shortfall_reconciliation`, `charge_step_for_lost_group`); setup rejects a custom sampler that omits any. Setup rejects policies requiring a complete single-weight batch, including `weight_fifo` loaded through a custom class path or subclass: a replacement may land in a newer weight-version bucket and leave the oldest bucket permanently short. Nonzero rollout-failure drop budgets use the same selection requirement check.
- `grpo.num_generations_per_prompt >= 2`.

With `token_capture.enabled: true` the rewards are final only after the finalizer has verified the group's rows, so the filter runs there: a group whose voting rewards carry no signal is rejected after its canonical rows are written but before it becomes selectable, and those rows are cleared. The replacement, the borrow and the per-step allowance work as above. Which rows vote follows `grpo.masked_reward_policy`, `grpo.overlong_filtering` and the environment's `mask_sample` flags, as on the non-capture path; a row that failed capture verification never votes. A filtered group has already paid for row assembly, so a high drop rate costs more here than without capture. `token_capture.min_valid_fraction_per_group` is checked first, and a group that fails it is replaced from the fault-tolerance pool (`async_rl.rollout_failure`), not the filtering pool.

For samplers that use a pool, SC pre-warms its filtering pool with one dataloader batch (`grpo.num_prompts_per_step` raw prompts). Below that low-water mark it adds a whole batch, so the pool can hold more than PPS prompts. An empty pool is refilled on demand, including while admission or dispatch is blocked. This is an internal policy, independent of the fault-tolerance pool controlled by `async_rl.rollout_failure.replacement_reserve_prompts`; only `grpo.dynamic_sampling_max_gen_batches` limits the generation attempts for a training step.

The sampler's `uses_pooled_replacements` flag declares whether it uses pool-based replacements. Filtering and rollout failures have separate prompt pools and budgets; this flag selects the shared replacement strategy, while each feature enables its own pool independently. `in_order` and `ready_first` enable the strategy; `windowed` uses ordinary future dispatches instead.

`async_rl.rollout_failure.on_dropped_prompt` does not gate filtering. `in_order` and `ready_first` refill their filtering pool under `shrink` too; `windowed` uses no pool and relies on later ordinary dispatches. A data-exhausted step allowed to close short trains only if its valid groups meet `ceil(num_prompts_per_step * min_step_batch_fraction)`. Otherwise it is skipped, accumulated gradients are discarded, and no optimizer update is performed (`train/skipped_step=1`). Skipped steps advance the scheduling step/version so later admitted steps can finish; they do not advance the optimizer or count toward trained samples.

Expect fewer training steps than `grpo.max_num_steps`. `in_order` and `ready_first` draw replacements from dataloader batches diverted into a filtering pool; `windowed` consumes later ordinary dispatches. `max_num_steps` is clamped to `grpo.max_num_epochs * len(dataloader)`. Each committed group costs `1 / (1 - p)` prompts at drop rate `p`, so a single epoch yields about `(1 - p)` of the steps it otherwise would. The run then ends cleanly either way: a step left short because the data ran out is trained or skipped according to `min_step_batch_fraction`. Raise `grpo.max_num_epochs` to absorb the shorter epoch if the run needs its full step budget, or set it to `null` for no epoch limit at all, in which case nothing clamps `max_num_steps` and the loader wraps.

SC requires `grpo.batch_multiplier=1` because the dataloader reads `grpo.num_prompts_per_step` prompts per batch. Filtered groups are counted separately from rollout failures and do not use up `max_skipped_prompts` or `max_consecutive_dropped_prompts`. This section covers GRPO only: SC rejects `ppo.use_dynamic_sampling` on every PPO run, Forest included, because zero within-group reward variance does not imply zero PPO advantage.

`reward` stays the mean over the trained rows, which only hold groups with reward spread, so it can stay flat while the policy still improves. Watch `unfiltered_reward` (or `first_attempt_reward`) for the pre-filter progress signal instead. These per-step metrics are also reported. A group from a sampler that stamps no step is counted under the step being assembled when it finishes:

| Metric | Meaning |
| --- | --- |
| `unfiltered_reward` | Mean reward over every generated group, kept or dropped; the progress signal to watch under dynamic sampling. |
| `first_attempt_reward` | Mean reward over each slot's first attempt only (replacements excluded). |
| `generated_prompt_groups` | Groups generated for the step, including dropped ones. |
| `zero_variance_prompt_groups` / `zero_variance_fraction` | Count and fraction of generated groups whose participating rewards carry no signal: zero or one participating reward, or all participating rewards equal. |
| `rollout/zero_variance_groups_total` | Running total of dropped groups. |

The reward totals are kept in memory only, so after a checkpoint resume the in-flight step's reward metrics cover just the groups generated after the resume.

## Opt-In Startup Optimizations

These settings shorten the time from job start to the end of the first training step. All are off by default. Set the `NRL_MEGATRON_*` variables in the driver's environment, which `init_ray` passes to every Ray actor.

| Setting | Effect | Needs |
| ------- | ------ | ----- |
| `NRL_MEGATRON_TRITON_CACHE_AUTOTUNING=1`, `NRL_MEGATRON_TORCH_COMPILE_JOB_ID=<id>` | Keep Triton autotune results and torch.compile shape profiles in the Megatron compile cache between jobs. The trainer saves all ranks' shape profiles as one set after steps 1, 2, 4, 8 and so on when one changed, and a job loads the newest set for its job id, user, model, parallel layout, world size and torch version, or none. `NRL_MEGATRON_TRITON_PRINT_AUTOTUNING=1` logs each benchmark. | The [persistent JIT compile caches](/guides/persistent-jit-caches), and the same job id in every run. |
| `async_rl.early_trainer_build: true` | Builds the trainer while setup reserves the vLLM workers, not after. Creating both sets of actors at once adds load on the Ray GCS. | NeMo-Gym, non-colocated vLLM, `cluster.segment_size` and no resume. |
| `async_rl.trainer_warmup.enabled: true` | Runs a synthetic first training pass while the trainer waits for generation or the first rollouts. | A Megatron trainer and non-colocated generation. Setups it does not cover, such as PPO, router replay or CUDA graphs, skip it and log why. |
| `async_rl.trainer_warmup.seqlens: [<a>, <b>, ...]` | Sets the warm-up's sequence lengths. The default, `null`, fills two microbatches near the microbatch token budget. | `async_rl.trainer_warmup.enabled: true`. |

With cached autotune results, a kernel runs the config of whichever job tuned it first, which a job without the cache may not pick; the trainer warns about this when `zero_train_gen_mismatch` or `batch_invariant_mode` is on. On Mamba-hybrid models the backward SSD kernels are still benchmarked in every job.

## Implementation Structure

The SC path splits the async-GRPO loop across a rollout pump and a train pump that share a `TQReplayBuffer` and are orchestrated by the `SingleControllerActor`.

![SC ownership and call model: driver, SingleControllerActor, and remote worker groups](../assets/sc-ownership.png)

*The driver builds every heavy object and cloudpickles it into `SingleControllerActor` (a CPU-only Ray actor). `TQReplayBuffer`, `RolloutManager`, and the sampler live inside that actor — reaching them is a direct call, not RPC. Only the generation worker group, `TQPolicy`, and the TransferQueue data plane are separate processes; the dashed arrows are the only hops that cross a process boundary.*

### Core components

<span id="singlecontrolleractor-nemo-rl-algorithms-single-controller-py"></span>

#### 1. `SingleControllerActor` (`nemo_rl/algorithms/single_controller.py`)

- Single Ray actor that runs `_rollout_pump` and `_train_pump` concurrently as asyncio tasks.
- Receives a fully-constructed `SingleControllerActorArgs` (cloudpickled by the driver) — the actor does no construction work of its own, because running setup inside a nested Ray actor breaks `runtime_env` resolution. Exception: `Logger` is built inside the actor, because wandb/TB backends hold a `_thread.lock` that cloudpickle can't serialize.
- On startup, rebinds `self._rollout_manager._tq_buffer = self._buffer`. `rollout_manager` and `tq_buffer` are separate fields on the args dataclass, so Ray deserializes them as two independent buffers; without the rebind, the writer and the sampler would see different copies and the sampler would never observe committed groups.
- Pump crashes propagate to the driver; in-flight rollouts drain on exit.

<span id="tqreplaybuffer-nemo-rl-algorithms-async-utils-replay-buffer-py"></span>

#### 2. `TQReplayBuffer` (`nemo_rl/algorithms/async_utils/replay_buffer.py`)

- Group-granular replay buffer with reserve/commit slot accounting.
- `start_weight` is stamped on the slot at `reserve` (dispatch); `commit` tensorizes the group into N training-shaped rows, records `end_weight`, and flips the slot ready. Because slots are appended at reserve, buffer index order equals dispatch order and `start_weight` only ever increases down the buffer — which is why `windowed` and `weight_fifo` usually pick the same groups and diverge only when rollouts finish out of order.
- Tracks `target_step` per group when the sampler assigns one at admit time (used by `in_order`).

<span id="rolloutmanager-generate-and-push-nemo-rl-experience-rollout-manager-py"></span>

#### 3. `RolloutManager.generate_and_push` (`nemo_rl/experience/rollout_manager.py`)

- One entry point per prompt group: reserve a buffer slot, drive the rollout via `AsyncRolloutImpl` or `AsyncNemoGymRolloutImpl`, and commit with the observed weight versions.
- `env_handles` provide per-task environments to the rollout implementations.

<span id="samplers-nemo-rl-algorithms-async-utils-staleness-sampler-py"></span>

#### 4. Samplers (`nemo_rl/algorithms/async_utils/staleness_sampler.py`)

- Filter-only prompt-group selector over `TQReplayBuffer`. The base `PromptGroupSampler` protocol defines `admit`, `select`, and `evict`.
- `WindowedSampler`, `ReadyFirstSampler`, `WeightFifoSampler`, `QueueRecycleSampler`, and `InOrderSampler` are the built-in policies (one per row in the [Sampler modes](#sampler-modes) table). The `custom` mode (`CustomSamplerConfig.target`) makes `create_sampler` import a user-supplied class by FQN and type-check it against `PromptGroupSampler`.

<span id="rollout-pump-and-train-pump"></span>

#### 5. `_rollout_pump` and `_train_pump`

- `_rollout_pump`: pulls prompts from the dataloader, calls `sampler.admit`, dispatches `RolloutManager.generate_and_push`, and honours `max_inflight_prompts` as a backpressure cap.
- `_train_pump`: for each chunk, `sampler.evict → sampler.select → _value_stage (PPO only) → policy/reference logprobs → _advantage_stage → TQPolicy backward`. Streaming PPO accumulates gradients with `begin_train_step / train_microbatches_from_meta` across chunks, then runs `finish_train_step → policy refit → _value_train_epochs (assembled or split) → dp_client.clear_samples`.

<span id="transferqueue-controller-overrides-nemo-rl-data-plane-adapters-tq-controller-patch-py"></span>

#### 6. TransferQueue controller overrides (`nemo_rl/data_plane/adapters/tq_controller_patch.py`)

The TransferQueue controller serves every data-plane request on one thread, so `tq.init` starts it with two overrides of the pinned TransferQueue:

- `kv_retrieve_meta` reads the field mask with one `.tolist()` instead of one tensor read per field. Results are identical.
- `FieldMeta.remove_samples` skips the nested-to-regular relabel. Stock TransferQueue re-checks every nested field's label on every clear, at a cost of O(live rows). The situation that triggers a relabel does happen in NeMo-RL, but nothing in NeMo-RL reads the label. Readers of row shapes get them from `BatchMeta.get_shapes`, which serves the same shape for every row under either label. So skipping the relabel changes no data a run sees, and a clear costs O(cleared rows).

Only `nemo_rl/data_plane` may import `transfer_queue`, so no other code can read that label. `test_only_the_data_plane_imports_transfer_queue` in `tests/unit/data_plane/test_architecture_invariants.py` enforces this. `test_rows_survive_a_clear_that_stock_would_collapse` checks that rows round-trip unchanged on the `simple` and `mooncake_cpu` backends.

### Coordination Flow

1. **Driver setup**: `setup_single_controller` builds the worker groups, virtual cluster, dp client, dataloader, `TQReplayBuffer`, `RolloutManager`, and weight synchronizer, and packs them into a `SingleControllerActorArgs` that the entrypoint cloudpickles into the actor.
2. **Actor startup**: `SingleControllerActor` launches `_rollout_pump` and `_train_pump` concurrently as asyncio tasks; both share the same `TQReplayBuffer` and `StalenessSampler`.
3. **Rollout pump loop**: `sampler.admit` gates dispatch against the current trainer version (returning a `target_step` for `in_order`); the pump then reserves a buffer slot, drives `RolloutManager.generate_and_push`, and commits with the observed `start_weight` / `end_weight`.
4. **Train pump loop**: `sampler.evict` removes out-of-window groups, and `sampler.select` chooses the next chunk. For PPO, `_value_stage` computes critic values and `_advantage_stage` computes advantages. TQPolicy then updates the policy: full-batch PPO uses `ppo.ppo_epochs` updates, while streaming PPO accumulates gradients across chunks for one update. Streaming PPO refits the updated policy before `_value_train_epochs` performs `ppo.critic_ppo_epochs` critic updates, using the assembled batch in `whole_batch` mode or replaying chunks in `split` mode. GRPO uses one TQPolicy optimizer step per RL step.
5. **Weight sync**: after each optimizer step the pump bumps the trainer version, clears rollout permission, asks the generation backend to pause in-flight work, calls the weight synchronizer, resumes generation, and re-opens the rollout pump for the next version. vLLM's native pause preserves active request state; backends without pause support warn and retain their existing refit behavior. In streaming PPO, it does the weight sync as soon as the policy training is finished, which is before the critic model training starts. This allows new batch generation with the updated policy weight overlapping with the critic training epochs.

   For non-colocated vLLM, freezing a request does not stop its end-to-end generation timeout. Size `NRL_VLLM_ASYNC_TIMEOUT_SECONDS` and, when the generation router is enabled, `async_rl.generation_router.backend_timeout_s` to cover the longest expected generation plus time spent paused for refit, including membership recovery and a possible retry. With a finite `async_rl.generation_fleet_health.refit_timeout_s`, pause, each transfer attempt, and resume each use that timeout plus a 60 s grace; these are separate call budgets, not a single total refit budget. When `refit_timeout_s` is `null`, pause and resume retain a 360 s budget each, but the collective transfer wait is unbounded, so no finite worst-case total pause duration is guaranteed.

## Rollout-Only Simulator

See the [Single-Controller simulator guide](/guides/single-controller-simulator) for setup, usage, timing metrics and limitations.

## Relation to Legacy Async GRPO

The [legacy async GRPO](/guides/async-grpo) (`grpo.async_grpo.enabled: true` under `run_grpo.py`) and the SC path both target the same async training problem but partition responsibilities differently:

|                  | Legacy async GRPO                        | Single-Controller                                                                    |
| ---------------- | ---------------------------------------- | ------------------------------------------------------------------------------------ |
| Entrypoint       | `run_grpo.py`                            | `run_single_controller.py`                                                      |
| Data-plane       | Direct actor RPC                         | TransferQueue (`data_plane.enabled: true` required)                                  |
| Rollout batching | Full-batch `AsyncTrajectoryCollector`    | Per-prompt `RolloutManager.generate_and_push` into a group-granular `TQReplayBuffer` |
| Staleness policy | Single knob (`max_trajectory_age_steps`) | Pluggable `StalenessSampler` (`in_order` / `weight_fifo` / `ready_first` / `windowed` / `queue_recycle` / `custom`) |
| Batch boundary   | Sampled by target weight                 | Sampler-defined; can decouple rollout dispatch from train batch (streaming)          |

### Migrating a legacy async config

SC reads its async knobs from `async_rl:` and **requires `grpo.async_grpo: null`** (or `ppo.async_ppo: null` on a PPO run) — `run_single_controller.py` raises if a legacy block is still present, so null it out when porting rather than leaving it in place.

Do not carry `max_num_epochs: -1` across either. [ppo.md](/guides/ppo#asynchronous-ppo) requires that value for legacy async PPO, but SC has no `-1` convention: the rollout pump gates on `_current_epoch < max_num_epochs`, so any non-positive value trains zero steps and exits successfully. Setup rejects it — set a positive `max_num_epochs` and bound the run with `max_num_steps`.

| Legacy `grpo.async_grpo.*` / `ppo.async_ppo.*` | SC equivalent `async_rl.*` |
| -------------------------- | -------------------------- |
| `enabled: true` | Implicit — SC is always async; use `sampler.max_lookahead_versions: 0` for sync semantics, `>= 1` for async |
| `max_trajectory_age_steps: N` | `sampler.name: in_order` with `sampler.max_lookahead_versions: N` |
| `warmup_generation_lead_steps` (PPO) | `sampler.warmup_lookahead_versions` — the lookahead to use while critic warmup is in progress |
| `recompute_kv_cache_after_weight_updates` | `recompute_kv_cache_after_weight_updates` (same, defaults to `true` in both loops); when vLLM pauses natively, preserved requests recompute their KV cache after refit, repeating prefill. Set `false` to retain pre-update KV. For Megatron generation, pair `true` with `kv_cache_management_mode: recompute`, or `false` with `persist`/`offload`. |
| `in_flight_weight_updates` | Always effectively true; `false`-equivalent behavior is not yet supported (drain-gate tracked in [issue #2625](https://github.com/NVIDIA-NeMo/RL/issues/2625)) |
| *(no legacy equivalent — matches legacy full-batch train semantics)* | `min_groups_for_streaming_train: ${grpo.num_prompts_per_step}`, or `${ppo.num_prompts_per_step}` on a PPO run |
| *(no legacy equivalent — matches legacy `max_trajectory_age + 1` batches in flight)* | `max_inflight_prompts: num_prompts_per_step × (max_lookahead_versions + 1)` |
| *(no legacy equivalent — legacy sizes its buffer to `num_prompts_per_step × max_trajectory_age_steps × 2`)* | `max_buffered_rollouts: num_prompts_per_step × (max_lookahead_versions + 1)` (tight; see the [Config → behavior map](#config--behavior-map) for per-sampler values) |

### Compare frozen drafters with streaming GRPO

The [LLM performance recipes](https://github.com/NVIDIA-NeMo/RL/tree/main/examples/configs/recipes/llm/performance) with `single-controller-streaming4` in the name use Megatron training and a separate vLLM pool. Each optimizer update splits the prompt batch into four equal chunks. The policy trains while the drafter stays fixed. The `in_order` sampler allows one version of lookahead for `1off` and eight for `8off`.

Start a [Ray cluster](/environment-start/cluster#interactive-launching) on four nodes with four GB200 GPUs each. In the interactive Slurm example, set `NUM_ACTOR_NODES=4` and export `GPUS_PER_NODE=4` before submitting. Request `--gres=gpu:4` where GPU GRES is enabled. On clusters with block topology, use `--segment=2` to match the recipe.

Run the control and drafter separately from the repository root on the Ray head node. If you run both commands in one allocation, request `--time=3:00:00` to allow 90 minutes per run.

```bash
recipes=examples/configs/recipes/llm/performance
base=grpo-qwen3-30ba3b-4n4g-async-1off-single-controller-streaming4
uv run examples/run_single_controller.py --config "$recipes/$base-collective.yaml"
uv run examples/run_single_controller.py --config "$recipes/$base-dspark.yaml"
```

Use the same model, topology and precision for both runs. Remove the final `-eagle3`, `-dflash` or `-dspark` suffix to find the autoregressive control. For the Qwen3-30B-A3B 4n4g BF16 example above, add `-collective` to the base name to match the drafter's collective weight transfer and CUDA graphs. The unsuffixed control preserves the legacy recipe's NCCL reshard and default graphs for a separate comparison of the two controllers.

| Target | Layouts, nodes × GPUs | Additional precision variants | EAGLE-3 K | DFlash K | DSpark K |
| --- | --- | --- | ---: | ---: | ---: |
| Llama 3.1 8B Instruct | 2×4, 2×8 | FP8 on 2×8 | 3 | 9 | 7 |
| Qwen3-30B-A3B | 4×4, 4×8, 24×8 | MXFP8 rollout on 4×4 | 2 | 7 | 5 |
| Qwen3-32B | 8×4, 8×8 | MXFP8 rollout on 8×4 | 3 | 15 | — |
| Qwen3-235B-A22B | 32×4, 32×8 | MXFP8 rollout on 32×4 | 3 | — | — |
| Nemotron 3 Super 120B-A12B | 32×4, 32×8 | MXFP8 rollout on 32×4 | — | 7 | — |
| Nemotron 3 Ultra 550B-A55B | 64×4 | — | — | 7 | — |

The 24×8 Qwen3-30B-A3B control uses 16 prompts and 32 responses per prompt to keep one optimizer update at global batch size 512. The legacy recipe generates 64 prompt groups per rollout batch. Compare throughput per training token when the amount of work differs.

Each recipe runs 20 updates with validation and checkpointing off. Use steps 6–20 for the steady-state comparison. Compare `timing/train/total_step_time`, `timing/train/valid_tokens_per_sec_per_gpu`, `train/weight_version_lag_max` and `train/truncation_rate`. Near the context limit, the vLLM worker reduces the response budget by up to K + 1 tokens to leave room for the draft. For a 128-token prompt in the 4,096-token example, the control can generate up to 3,968 tokens and DSpark K5 up to 3,962.

The K values are starting points. Measure acceptance by dividing total accepted draft tokens by total proposed draft tokens over the same steps. Check acceptance and GPU memory use before increasing K or `max_num_seqs`. Each drafter recipe pins a public revision. Gated targets such as Llama still require access.

## Known Missing Features

The SC path is still under active development. Feature gaps are tracked in [issue #2625](https://github.com/NVIDIA-NeMo/RL/issues/2625). Notable items:

- Multimodal/VLM PPO is supported with vLLM generation and Megatron policy/value workers for Qwen2.5-VL-style wrappers. The critic must use the same VLM as the policy. The validated path uses TP=2, PP=1, CP=1, and no sequence packing; wrappers that self-pack or slice context-parallel inputs are not yet supported by the value worker. See the [multimodal PPO guide](/guides/ppo#multimodal-ppo).
- For multimodal/VLM GRPO, set `policy.is_vlm: true` and leave `grpo.deduplicate_multimodal_data` disabled. SingleController stores media per completion.
  Use [AutoModel full-batch training](#automodel-full-batch-baseline) with disaggregated async vLLM or use Megatron generation as shown in the [CLEVR Single-Controller recipe](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/recipes/vlm/vlm_grpo-nemotron-omni-30ba3b-clevr-8n4g-megatron-single-controller-async.v1.yaml).
- NeMo-Gym token capture also supports Omni dynamic-resolution images and native video rollouts with async vLLM generation and a Megatron learner, and with Megatron Inference generation through the same media columns and finalizer (the expanded-prefix splicing that backend adds is described in [Token-capture ledger](/design-docs/token-capture-ledger#multimodal-rollouts-on-megatron-inference)).
  With `token_capture.enabled: true` and the VLM processor configured, workers capture the processed media used for inference together with each call's token delta.
  RL hands the owned tensors (`imgs`, `imgs_sizes`, and optional `num_frames`) to Gym's `complete_call_from_response` as opaque attachments, and the TQ sink writes them in the same `put` as the token columns, so `staged` coordinates acknowledge tokens and pixels together and a failed write is `capture_failed` at call time. Tensors keep their native shapes and dtypes on the wire; two per-row flags (`media_present`, `media_has_frames`) mark which rows carry pixels and whether they are video. Media-enabled staging partitions carry these columns on every row; text-only runs register and read none of them.
  vLLM pixels are rearranged losslessly into packed patches; the finalizer reads the presence flags with the base columns, then issues one batched read of the tensor columns for the terminal-chain calls that carry media, and publishes `pixel_values`, `imgs_sizes`, and `num_frames` for the existing Megatron learner without resampling or normalizing the media again.
  Only newly introduced occurrences are staged. vLLM-specific `media_spans` extras retain placeholder positions and token hashes for multi-turn prefix replacement, including video's timestamp-separated visual-token spans.
  With `rollout_recovery.target_level: prefix`, the first durable prefix row for a model call carries that call's new media metadata and a SHA-256 digest of each packed tensor, not the pixels; later token chunks carry no media. The prefix digest covers that metadata, so a restore checks it with the prefix, then reprocesses the reissued request, checks its media against those tensor digests, and stages the reprocessed tensors in the canonical terminal row. A prefix that fails its digest check makes the call regenerate from its turn boundary, like any unusable prefix; reprocessed media that does not match the digests is rejected with `retained_media_changed`. The original image or video must therefore still be resolvable by vLLM when the request is reissued: this path does not provide source-free media prefill if the original media has disappeared.
  Capture requests use vLLM's `skip_mm_cache=True` path to obtain concrete processor tensors. vLLM can still reuse its processor-only cache; this does not guarantee fresh preprocessing. vLLM tiles images from a dummy prompt, so the request text never changes geometry, but the images of one request share the token budget: adding an image under a tight budget can re-tile a retained one, and a warm processor-only cache can keep a geometry a fresh processor would not reproduce. If that changes retained geometry or placeholder tokens, the worker rejects the continuation before inference with HTTP 400 and error code `retained_media_changed` (other capture-time validation failures use `media_capture_rejected`). Gym's current exception middleware wraps the upstream error in HTTP 500, retaining the code in the response body. RL then classifies it as an infrastructure `GymTransportError`, eligible for the configured prompt retry policy; it is not a dedicated terminal rejection.
  Text-call rows carry sentinels in each column's own dtype, because TransferQueue keeps one dtype per field across live rows.
  Media-enabled rows also store `media_metadata_digest`, a SHA-256 checksum of the small route-less extras JSON. Sources check it before exposing media descriptors, without reading pixels or routed-expert tensors. Missing or changed checksums reject the row. This detects accidental metadata corruption; it is independent of Gym's receipt and combined `extras_digest` commitment.
  Media bundles are structurally validated before writing and after reading (required tensors, patch geometry, frame grouping); malformed or missing columns reject the rollout as `invalid_media_columns`, incompatible parts along a chain as `media_chain_incompatible`. Tensor contents are not hashed; retained occurrences are checked by geometry on both backends and additionally by placeholder tokens on vLLM, the only engine that reports them. Media must remain immutable for the rollout's lifetime and preprocessing must be deterministic. Same-shape pixel changes and corruption of stored pixel values are outside this check's coverage. Call rows share the existing checkpoint and cleanup lifecycle. TQ has no transactional rollback: a failed combined write is discarded best-effort by the sink, and a failed discard is logged at ERROR.
  Upgrade the paired Gym and RL changes together. The GB200 functional shard `L1_Functional_Tests_GB200_Vllm_Omni_Single_Controller.sh` smokes the vLLM path end to end (CLEVR-style images through Gym `string_match`, native video through Gym `mcqa`), and `L1_Functional_Tests_GB200_Megatron_Omni_Single_Controller.sh` smokes the Megatron Inference path on the same CLEVR-style images. Both gate on `train/finalize/media_row_rate == 1`, the metric that reports the fraction of learner rows built from captured media.
  The Megatron Inference path relies on the pinned Megatron-LM carrying `media_tensors` on the offloaded payload and expanded-prefix stitching (NVIDIA/Megatron-LM#7598).
  A group in which no rollout carried media (an all-text prompt in a mixed dataset) is published with empty media rows in the partition's pinned pixel dtype and patch width, so its keys can share a train fetch with media keys.
  Compaction, mixed image/video conversations, native audio, video token pruning, static tiling (`image_num_patches`), other processor families, and `token_capture.defer_routed_experts_to_policy: true` are not supported.
- Multi-Teacher On-Policy Distillation (MOPD) is supported for text-only NeMo Gym rollouts; multimodal/VLM MOPD is not yet supported. See [Multi-Teacher On-Policy Distillation](/about/algorithms/mopd#running-mopd).
- Multi-reward native environments (for example `math_multi_reward`) are supported: the rollout payload carries one `reward/<name>` column per reward component, and `total_reward` is their sum.
- GDPO (`grpo.adv_estimator.name: gdpo`) is supported for multi-reward native environments and for NeMo Gym rollouts, with or without token capture. See [GDPO](/guides/grpo#gdpo-group-reward-decoupled-normalization-policy-optimization-for-multi-reward-rl-optimization).
  - Payload and batching: the rollout payload carries one `reward/<name>` column per reward component (for NeMo Gym, per entry of the verifier's `reward_components`), and the advantage stage reads every such column. SC preserves the verifier's scalar `reward` independently of the named scores. With token capture the components travel with each rollout's receipt through the recovery ledger, and the finalizer publishes them on every row, placeholders included. GDPO needs the full batch (see [Sampler modes](#sampler-modes)).
  - Setup rejections:
    - `token_capture.forest.enabled: true` — forest training requires token-level GRPO or PPO with GAE.
    - Scalar-only reward adjustments (`grpo.reward_shaping.enabled: true`, `grpo.length_penalty`, any `reward_penalties.penalize_*` flag, and active `env.nemo_gym.effort_levels`) — these adjust only the scalar reward, which GDPO does not read.
    - `loss_fn.use_kl_in_reward: true` with positive `loss_fn.reference_policy_kl_penalty` — GDPO does not apply KL to reward.
- Train backend: Megatron supports the configurations described in this guide.
  AutoModel supports the [full-batch baseline](#automodel-full-batch-baseline) and [streaming GRPO](#automodel-streaming).
- Generation backend: vLLM, Megatron, SGLang, and TRT-LLM generation are supported.
  - vLLM: non-colocated only. It can also serve through Dynamo (`policy.generation.dynamo: true`); see [Dynamo serving](/guides/dynamo-generation).
  - Megatron: both non-colocated and colocated modes.
  - SGLang: non-colocated, native rollout path only, with either Megatron or AutoModel policy workers. Setup requires `sglang_fault_tolerance_config.use_fault_tolerance: false`, `async_rl.generation_fleet_health.enabled: false` and `async_rl.generation_fleet_health.refit_timeout_s: null`; see the [Megatron example](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/grpo_math_1B_sglang_single_controller.yaml) and [AutoModel example](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/grpo_math_1B_automodel_sglang_single_controller.yaml).
  - TRT-LLM: non-colocated only (`trtllm_cfg.async_engine: true`) with Megatron policy workers only (AutoModel is not supported); colocated inference, fleet health/shard restart, refit deadline, VLM token capture, `top_logprobs` with `token_capture`, router replay, and generation router are not supported.
- [Training-time validation](#training-time-validation) is supported for GRPO with direct, non-colocated vLLM (native environments or NeMo Gym) or non-colocated SGLang (native environments).
- (PPO without `token_capture.forest.enabled`) Rollout drop budgets — `async_rl.rollout_failure.max_skipped_prompts` and `max_consecutive_dropped_prompts` must both be `0`. A drop shortens the step, but each critic epoch must contain exactly `value.train_global_batch_size` samples in either value-training mode, so setup rejects a non-zero budget. A Forest PPO critic trains on the step's actual row count, so a non-zero budget is accepted there. The resiliency layer stays available on GRPO.
- Reward shaping and sample filtering — setup rejects what is unimplemented rather than silently skipping it.
  - `reward_scaling` — supported. The advantage stage applies it ahead of the baseline and the logged `reward`, as v1 does. Under GDPO it rescales each `reward/<name>` component as well as `total_reward`. Configuration requires `source_min < source_max`.
  - `reward_shaping` — supported, both the DAPO overlong penalty and the `stop_properly_penalty_coef` truncation penalty. Applied after `reward_scaling`, as v1 orders them: the overlong penalty is subtracted from the reward, so its magnitude is only meaningful against the scaled range. Response length comes from `token_mask`, which the stage already fetches, so nothing is added to the rollout schema. Setup rejects an enabled DAPO block missing any of `overlong_buffer_length` / `overlong_buffer_penalty` / `max_response_length`, one whose `overlong_buffer_length` is not positive, or one whose `overlong_buffer_penalty` is negative or non-finite; `stop_properly_penalty_coef` needs none of them and must be in `[0, 1]`. Setup warns when `max_response_length <= overlong_buffer_length`. Not supported under `token_capture.forest.enabled`, which rejects it at setup.
  - `overlong_filtering` — supported. Truncated completions are excluded from the loss through `sample_mask`.
  - `grpo.agent_overrides` — supported with token capture: per-environment `overlong_filtering` and `adv_estimator.normalize_rewards`. See [Per-Environment Settings](/guides/grpo#per-environment-settings).
  - Environment-flagged sample masking — supported. A step in which every completion is filtered is rejected rather than skipped.
  - `use_dynamic_sampling` — supported for GRPO under the constraints in [Dynamic sampling](#dynamic-sampling).
- The `windowed` sampler has no `over_sampling_ratio` cap — over-produced groups aged past the window are evicted, wasting rollout compute.
- On validation steps, SingleController drains admitted training rollouts before refit and resumes dispatch after validation.

### Training-time validation

Enable validation with a separate `data.validation` dataset or a dataset-provided validation split. Validation runs on the refitted generator and uses its own rollouts. NeMo Gym validation rows use the environment reward and response text, skipping token capture and training postprocessing. Validation pauses training rollout dispatch and waits for in-flight rollouts, adding wall-clock time on validation steps. For Gym, `avg_length` uses the output token count reported by the environment response when available. Gym checkpoint ranking and early stopping can select `accuracy`, `num_samples`, or `pass_k` when multiple generations are enabled.

| Setting | Behavior |
| --- | --- |
| `grpo.val_at_start`, `grpo.val_period`, `grpo.val_start_at`, `grpo.val_at_end` | Evaluate at step zero, on absolute multiples of the period at or above the start step, or at the final step. |
| `grpo.max_val_samples`, `grpo.val_batch_size`, `grpo.val_num_generations_per_prompt` | Set the prompt cap, number of prompts loaded per DataLoader batch, and completions per prompt. |
| `async_rl.max_inflight_val_prompts` | Limit concurrent validation prompts across all batches. Set a positive integer or leave it at `null` to inherit `async_rl.max_inflight_prompts`. Training concurrency stays unchanged. |
| `policy.generation.val_temperature`, `val_top_p`, `val_top_k` | Set validation sampling. With NeMo Gym, changing `val_top_k` also requires changing `val_temperature` or `val_top_p` from the training value. Use temperature zero and one completion for greedy evaluation. With multiple sampled completions, `validation/pass_k` reports the fraction of prompts with a positive reward among their completions. |
| `grpo.stop_at_validation_metric`, `grpo.stop_at_validation_threshold` | Stop when the selected validation metric meets or exceeds the threshold. If checkpointing is enabled, a stop after a training update saves that step. |
| `checkpointing.metric_name` | Set `val:accuracy` or `val:pass_k` to rank checkpoints by validation. A checkpoint records the score from its own step. Align the save and validation periods to rank periodic checkpoints. |

If training samples eight completions per prompt and validation samples one, the same prompt limit gives validation one eighth as many concurrent completions. For example, set `async_rl.max_inflight_prompts=8` and `async_rl.max_inflight_val_prompts=120` to allow up to 120 validation prompts at once, even with `grpo.val_batch_size=32`. As soon as a slot opens, validation can start the next prompt even if earlier batches are still running. Size the limit for the generation and environment capacity, accounting for `grpo.val_num_generations_per_prompt` completions per prompt.

Periodic and final validation require a sampler other than `queue_recycle`, whose completed queue may need trainer consumption before in-flight rollouts can finish.
Validation logs its metrics under `validation/` and writes completion records to `val_data_step{N}.jsonl`.

### Full training-data dumps

Set `async_rl.log_full_train_data: true` to write every consumed sample to the logger directory, as Parquet chunks by default (see `async_rl.debug_writer` below). This is independent of `env.should_log_nemo_gym_responses` and OPD diagnostics. Dumps retain masked samples and include full token IDs, token/sample loss masks, final clipped advantages, rewards, sample IDs and metadata, generation logprobs, and the student/teacher logprobs when computed. Only padding beyond `input_lengths` is removed; response content is not capped. The `json` writer uses the legacy singleton-batch JSONL shape. Chunks stream through `.jsonl.partial` files; the final name is published only after the optimizer step completes. A partial file is not proof of a completed training step.

Each row also gets the loss's training-forward outputs, read from the loss rather than from an extra pass: `curr_logprobs`, the per-token logprobs, and `seq_logprob_error`, the per-row train-vs-rollout error that the in-loss sequence filter compares with its threshold (`NaN` in Parquet, `null` in JSON for a row with no valid tokens). `curr_logprobs` is unmasked, so it is present for rows the loss masks; `seq_logprob_error` uses the incoming `sample_mask` (before the in-loss sequence filter), so rows rejected by the in-loss filter keep their error while rows already masked before the loss get `NaN`/`null`. The policy workers write them back to the data plane during the training microbatches. After the optimizer step, and before the rows are cleared, the dump adds them to the rows the advantage stage already wrote. These are late columns. The JSON writer adds them to each row before it publishes the file. The Parquet writer puts them in separate `late-step-*.parquet` files that the manifest lists under `late_files`; join them to the `files` rows on `sample_id`. A late file holds only `step`, `sample_id` and the late columns, so take `input_lengths` from the chunk file. For a row whose chunk had no valid training tokens, `curr_logprobs` is empty and `seq_logprob_error` is `NaN` in Parquet (`null` in JSON). A step without a policy update, such as a warmup step, has no late columns. They are not written with `on_policy_distillation.full`, or with PPO when `ppo.ppo_epochs` is greater than 1, because each later epoch would overwrite them with post-update values. Those runs keep `prev_logprobs`. To add another output, change only the loss: declare it in `row_output_kinds` as `"token"` (a `[S - 1]` float32 tensor per row) or `"sample"` (one float per row), and return its rows under `ROW_OUTPUTS_KEY` in the metrics. The TransferQueue registration, the worker write-back and both writers follow the declaration. A new per-token column is stored padded; `curr_logprobs` is listed in the codec's token-aligned fields, so it is stored jagged.

The default `async_rl.debug_writer.target: parquet` selects `ParquetDebugWriter`: it writes each chunk as a Parquet file under `train_data_parquet/step-<N>/` in the logger directory, adds reference logprobs and PPO values/returns when computed, and publishes `_manifest.json` in the step directory after the optimizer step. Read only the files the manifest lists; the chunks alone are not proof of a completed step. It needs `pyarrow` and a log directory shared by the workers and the controller. To store the dump elsewhere, set `target` to the dotted import path of a `DebugWriter` subclass, for example `my_pkg.my_module.MyWriter`; any other keys under `async_rl.debug_writer` are passed to its constructor after `log_dir` and `shard_id`. The class implements `_write_chunk`, which receives each validated chunk as tensors; `_write_late_chunk`, which receives the late columns of rows already written, in the same order; and `_publish_step(step, receipts, late_receipts)`, which publishes both together. It may override `close`, which the controller calls once at shutdown. It is built on the controller and on every advantage shard, so it must be importable in each of those processes.

The per-step `timing/train/train_data_dump` metric reports wall-clock seconds summed across chunk preparation/writes, the late-column reads after the optimizer step, and final-file publication. The late-column reads run after training and before the step's rows are cleared, so they add to the step time. Chunk dump time is also included in `advantage_calculation`; these timings overlap.

