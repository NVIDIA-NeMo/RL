# Semi-async tail rollout experiment

The synchronous baseline uses [NeMo RL's existing same-GPU GRPO pattern](https://github.com/NVIDIA-NeMo/RL/blob/v0.1.0/nemo_reinforcer/algorithms/grpo.py).
The experiment targets the pure-RL overlap in
[MiniMax M4's semi-async scheduler (section 6.4, figure 21)](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf):
most GPUs switch to training while a smaller pool finishes stragglers.
This version uses native NeMo RL and vLLM, without Fast MegaEngine or P/D switching.

This native text GRPO experiment dedicates whole nodes from the existing
allocation to a second vLLM fleet. The remaining nodes alternate between vLLM
and training. Groups are pinned to a fleet for their full lifetime. The
default fills the bounded tail slots first. For a workload with offline
decode-length estimates, set `async_rl.semi_async_tail_min_estimated_decode_tokens`
and supply `estimated_decode_tokens` on message-format math dataset rows.
Only groups meeting the threshold use available tail slots. Missing hints and
overflow go to the primary pool; admission never waits for a tail slot.
The estimate does not change sampling, and the prototype does not produce its
own forecasts or migrate live requests.

When a full training batch is ready, the controller stops primary admissions
and drains the primary pool before training on the shared GPUs. In continuous
mode the tail can still admit groups during training. Before refit it stops
admissions and drains groups that would exceed the staleness window. The
controller pauses the tail engine, refits it over NCCL and resumes it while
the primary pool refits over CUDA IPC. The primary reopens only after its
refit and cache reset succeed. Windowed replay allows a group to start at
most one version behind the training version. This bounds age by admission
version; an in-flight tail request can span a refit.

## Compare against synchronous colocation

Run once per recipe on the same two nodes with four GPUs per node:

```sh
uv run examples/run_grpo_single_controller.py \
  --config examples/configs/grpo_math_1B_vllm_colocated_single_controller.yaml \
  cluster.num_nodes=2 cluster.gpus_per_node=4 \
  grpo.num_prompts_per_step=8 grpo.num_generations_per_prompt=4 \
  loss_fn.use_importance_sampling_correction=true

uv run examples/run_grpo_single_controller.py \
  --config examples/configs/grpo_math_1B_vllm_tail_single_controller.yaml
```

Use identical model, dataset and seed overrides for both runs. Increase the
number of updates for a performance comparison after the smoke succeeds.
`tail/generation_overlap_seconds` measures overlapping generation RPCs;
`tail/group_overlap_seconds` also includes environment and grading waits.
Compare completed samples per GPU-hour and end-to-end step time, including
the post-training tail drain and the two refits. Use
`drain_primary_rollout_groups` and `sleep_colocated_generation` for the pre-training
handoff. `drain_rollouts_before_refit` measures the residual wait for the tail
after training, and `refit_tail_vllm` / `refit_colocated_vllm` measure each
fleet's refit and cache reset. The latter three timers are breakdowns of
`weight_sync`, not additional time. These timers exclude the initial model
sync before rollouts start. Check `batch_age` and dropped or evicted groups
alongside throughput. A positive overlap metric by itself does not imply a speedup.

If the natural math smoke finishes with zero generation overlap, use a separate
controlled decode workload before extending the run. For message-format math
rows, `max_new_tokens_for_sample` caps actual generation, independently of the
`estimated_decode_tokens` routing hint. For a reproducible stress check, interleave
short and long budgets, disable dataset shuffling, and use the same budgets and
generation settings for both arms. If EOS is ignored to force each budget, treat
this as a systems test, not a model quality comparison.
