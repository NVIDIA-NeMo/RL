# AutoModel Single Controller DAPO

AutoModel uses Single Controller's shared dynamic sampling, replacement accounting, reward preparation and clipped policy objective. Enable `grpo.use_dynamic_sampling` with `examples/run_grpo_single_controller.py`; the [maintained recipe](../../examples/configs/recipes/llm/dapo-qwen2.5-1.5b-instruct-1n4g-automodel-single-controller.yaml) allocates two training GPUs and two async vLLM GPUs.

```bash
uv run examples/run_grpo_single_controller.py \
  --config examples/configs/recipes/llm/dapo-qwen2.5-1.5b-instruct-1n4g-automodel-single-controller.yaml
```

## Supported configuration

Use text, full-parameter FSDP2, BF16 or FP32, TP=CP=PP=1, fixed microbatches, noncolocated async vLLM and the `in_order` sampler. Keep `async_rl.min_groups_for_streaming_train` equal to `grpo.num_prompts_per_step`: DAPO streaming remains disabled. Existing MoE expert parallelism is available with zero auxiliary-loss coefficients on the loaded native gates; individual model/EP combinations still require qualification. Setup validates the actual gates, including coefficients derived from nested model configuration.

**Every prompt group must be independently shardable: `num_generations_per_prompt % (actual_DP × lcm(train_micro_batch_size, logprob_batch_size)) == 0`.** Setup obtains DP from the trainer's sharding annotations before rollout admission. Nominal global-batch divisibility alone is insufficient. For example, DP2, both microbatch sizes 1, and four generations per prompt allow any whole-group tail. DP4 with two generations is rejected even if the nominal batch divides evenly. No padding samples or duplicated rows are introduced.

| Setting | Requirement or effect |
|---|---|
| `grpo.adv_estimator.name` | `grpo`, with at least two generations per prompt |
| `policy.train_global_batch_size` | Prompts per step × generations per prompt |
| `loss_fn.positive_example_nll_weight` | Zero; independent normalization is incompatible with deferred tail normalization |
| `loss_fn.normalization` | The recipe explicitly selects `global_token_mean` |
| `loss_fn.ratio_clip_min`, `ratio_clip_max` | The recipe inherits 0.2 for the lower bound and selects 0.28 for the upper bound |
| `async_rl.rollout_failure.min_step_batch_fraction` | Train/skip floor for exhausted data, inherited as 0.9 |
| `async_rl.sampler.max_lookahead_versions` | Start at zero; bounded nonzero lookahead uses shared promotion/replacement accounting |
| `policy.dynamic_batching.enabled` | Remains disabled pending joint A2/D1 qualification |

Packing, token capture, colocation, VLM, LoRA, PPO and other existing AutoModel SC exclusions remain in force. See [Single Controller](single-controller.md) for the complete configuration and checkpoint contract.

## Filtering and exhausted data

The shared filter tests exact equality of participating original rewards, including zero- and one-voter groups. It respects dataset weights, `masked_reward_policy`, truncation and infrastructure-failure participation. Identical prompt text retains separate group identities. Length shaping cannot turn a constant-original-reward group into an accepted group.

For accepted data, rewards are scaled before shaping and group-relative advantage calculation. Original rewards remain in the data plane. SC filters original rewards; legacy V1 filters scaled pre-shaping rewards. Non-injective reward clipping can therefore change which groups the two paths accept. This is the shared SC contract for both MCore and AutoModel.

For `N` prompts and `K=dynamic_sampling_max_gen_batches`, pooled sampling permits `(K−1) × N` replacement draws. Attempting another draw raises the shared budget diagnostic. An exhausted dataloader/reserve instead permits a short batch: the controller trains at or above the configured floor and skips below it. With N10, G4 and a 0.9 floor, nine retained groups train on 36 rows and eight groups skip. Empty or skipped steps apply no optimizer/scheduler update; an admitted batch with no valid training tokens is a diagnostic failure.

The worker keeps nominal GBS while accumulating numerator gradients for a short batch. It normalizes over the accepted valid tokens before clipping and committing once. Abort restores gradients/router accumulation state; failed commits retain the existing recovery fence.

## Validation

Run `bash tests/functional/automodel_sc_dapo_smoke.sh` on four GPUs for controlled filtering/replacement/tail scenarios followed by live generation, weight refit and checkpoint/resume. The deterministic scenarios check selected prompt/sample identities and one update at the floor versus no update below it; their scripted completions are separate from the live-generation smoke. GPU qualification must pass before treating a model/layout as validated.

The two-GPU `test_exhausted_tail_matches_direct_accepted_rows` in `tests/unit/models/policy/test_automodel_split_parity.py` compares loss, gradient norm and resulting weights against synchronous training on exactly the accepted rows, at FP32 `rtol=1e-5`, `atol=1e-7`, for dense and native MoE EP2. Shared unit suites cover filtering participation, replacement budgets, reward transforms, clipping, group identity, exhausted tails and checkpoint ownership.

For A2 integration, preserve the same accepted IDs and objective in the fixed and dynamic executions, including short/empty tails. The layout helper already uses shared `sample_multiple`, which becomes actual DP for dynamic batching. Relax the configuration rejection only after combined worker/planner and DAPO tests pass.
