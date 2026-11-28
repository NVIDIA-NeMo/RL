# Nemotron 3.5 Super VL Workplace Assistant

[`workplace_assistant_ppo_megatron.yaml`](workplace_assistant_ppo_megatron.yaml) trains the text-only Workplace Assistant task with PPO, a learned critic, Megatron, and asynchronous SingleController rollouts. Both policy and critic initialize from `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16`; the vision tower and projection stay frozen. The existing [`workplace_assistant_automodel.yaml`](workplace_assistant_automodel.yaml) remains the GRPO/Automodel recipe.

| Setting | PPO recipe |
| --- | --- |
| Allocation | 20 nodes × 4 GB200 GPUs: 12 nodes shared by policy and critic, 8 for generation |
| Policy and critic parallelism | TP4, EP16, expert TP1, PP1, CP1; sequence parallelism and full activation recomputation |
| PPO batch | 360 prompts × 1 trajectory; policy and critic global batch 360, microbatch 1 |
| Training | 100 controller steps, first 20 critic-only; one policy and one critic PPO epoch per step |
| Learning rates | Policy 1e-6, critic 2e-5; zero learning-rate warmup iterations for both |
| Generation | vLLM TP4/EP4; 16,384-token context, 8,192 new tokens per model call |
| Tools and thinking | Checkpoint chat template, `qwen3_coder` tool parser, `nemotron_v3` reasoning parser, thinking retained in history |
| Memory | Sequence packing and overlapping gradient/parameter communication disabled; refit buffer ratio 0.006, one buffer |
| Checkpoints | Every 10 steps, retain all; checkpoint deadline 3 h 50 min |
| Validation | Separate held-out evaluation; SingleController inline validation is disabled |

The 48 training GPUs give 12 dense data-parallel ranks at TP4/PP1/CP1 and three expert data-parallel ranks at expert TP1/EP16/PP1. A global batch of 360 provides 30 microbatches per dense data-parallel rank. The policy and critic share this allocation (`value.dedicated: false`). Gym owns the inner tool-use loop; the inherited `ppo.max_rollout_turns: 1` counts one outer NeMo RL rollout.

## Prepare and launch

Use the standard [NeMo RL installation](../../../docs/about/installation.md) and [cluster setup](../../../docs/cluster.md). Prepare the pinned Gym environment and collate the data before training; the public dataset has 1,255 training and 545 validation tasks. The prepared rows must route to `workplace_assistant_simple_agent`.

```bash
git submodule update --init --recursive 3rdparty/Gym-workspace/Gym
(
  cd 3rdparty/Gym-workspace/Gym
  uv sync
  uv run gym dataset collate \
    --config resources_servers/workplace_assistant/configs/workplace_assistant.yaml \
    --mode train_preparation \
    --output-dir data/workplace_assistant \
    --download \
    +data_source=huggingface \
    '+hf_token=${oc.env:HF_TOKEN}'
)
```

Make the downloaded model directory, collated data, and checkpoint storage accessible at the same paths to the workers that use them. Keep runtime caches, environments, and logs on storage appropriate for the cluster. In particular, give both Megatron roles an explicit shared initial-conversion directory; a node-local HF cache cannot hold a conversion checkpoint needed by every training rank.

Run from the repository root in the allocated Ray cluster:

```bash
export MODEL_DIR=/path/to/prepared/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16
export DATA_DIR=/path/to/collated/workplace_assistant
export CHECKPOINT_DIR=/path/to/shared/ppo-super-vl-b360
export NRL_MEGATRON_CHECKPOINT_DIR=/path/to/shared/megatron-initial-super-vl

uv run examples/run_grpo_single_controller.py \
  --config examples/nemo_gym/nemotron-3.5-super-vl/workplace_assistant_ppo_megatron.yaml \
  policy.model_name="$MODEL_DIR" \
  data.train.data_path="$DATA_DIR/train.jsonl" \
  data.validation.data_path="$DATA_DIR/validation.jsonl" \
  checkpointing.checkpoint_dir="$CHECKPOINT_DIR" \
  +policy.megatron_cfg.env_vars.NRL_MEGATRON_CHECKPOINT_DIR="$NRL_MEGATRON_CHECKPOINT_DIR" \
  +value.megatron_cfg.env_vars.NRL_MEGATRON_CHECKPOINT_DIR="$NRL_MEGATRON_CHECKPOINT_DIR"
```

Use an empty checkpoint directory for a fresh run. Reusing the directory resumes policy, critic, optimizers, scheduler, and replay state. Adjust `checkpointing.checkpoint_must_save_by` for the allocation's time limit; the reference run reached step 62 in one allocation and resumed through step 100 without repeating critic warmup. The dataloader drops incomplete prompt batches, so each shuffled epoch supplies three batches of 360 tasks and omits the remaining 175.

## Reference run and comparison

The [PPO batch-360 run](https://wandb.ai/nvidia/nemo-rl-ppo-workplace-assistant/runs/n35tp4b360-9354536) completed 100 steps (80 policy updates) and reached **504/545 = 92.48%** held-out success at step 100. The [original Super VL GRPO reference](../../../docs/guides/models/nemotron/nemotron-3.5-super-vl.md#reference-results) reports **91.6%** at step 40 in its published figure. These are descriptive results: GRPO uses 64 prompts × 16 trajectories, Automodel, and 64 GPUs; PPO uses 360 × 1, Megatron, and 80 GPUs. Equal controller steps do not imply equal rollout counts, policy updates, or compute.

![Super VL PPO batch 360 and published GRPO learning curves](../../../docs/assets/nemotron/nemotron-3.5-super-vl-workplace-ppo-b360-learning-curves.png)

![Super VL PPO batch 360 and published GRPO training diagnostics](../../../docs/assets/nemotron/nemotron-3.5-super-vl-workplace-ppo-b360-diagnostics.png)

PPO curves use exact saved W&B history, and its 11 held-out points use one stochastic rollout per task over all 545 validation tasks: temperature 1, top-p 1, no top-k cutoff, driver seed 42. There is no separately measured PPO base point in this campaign. The GRPO training traces are approximate digitizations of the existing guide's figure; its validation points are rounded figure labels, not reconstructed integer success counts. Reward, generated-token, and turn curves use trailing five-step means with faint raw traces; KL and token probability mismatch remain unsmoothed. Missing PPO policy diagnostics during critic-only steps remain missing.

The GPU run used NeMo RL [`da067f13`](https://github.com/NVIDIA-NeMo/RL/commit/da067f1331683b136022ab39172673fc05702dfe) plus launch configuration and a Ray initializer interpreter fix that explicitly passed the worker Python executable. This port preserves the measured hyperparameters and uses current-main defaults for newly added inactive features; it has not been rerun on GPUs at the PR revision. The figures document that historical run, not a new current-main convergence result.

The [provenance file](../../../docs/assets/nemotron/nemotron-3.5-super-vl-workplace-ppo-b360-provenance.json) records evaluation run links, exact PPO counts, sampling, and the published GRPO source. Aggregate [training](../../../docs/assets/nemotron/nemotron-3.5-super-vl-workplace-ppo-b360-training-metrics.csv) and [validation](../../../docs/assets/nemotron/nemotron-3.5-super-vl-workplace-ppo-b360-validation-metrics.csv) CSVs reproduce the figures without model checkpoints or W&B access:

```bash
uv run --no-project --with matplotlib \
  docs/assets/nemotron/plot_super_vl_workplace_ppo.py
```
