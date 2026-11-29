# Nemotron 3.5 Super VL

This page collects NeMo RL guidance for text and image post-training of Nemotron 3.5 Super VL (`NemotronH_Omni_Reasoning_V3`), a hybrid Mamba + Attention MoE model with 512 routed experts (22 active) and a RADIO vision tower. It covers Automodel text DAPO, image GRPO and NeMo Gym agentic GRPO, plus Megatron PPO for text-only Workplace Assistant tasks with an asynchronous SingleController.

## What's Supported

| Model | Modality | Training backend | Parallelism | Inference | Precision |
| --- | --- | --- | --- | --- | --- |
| Nemotron 3.5 Super VL (120B-A12B) | LLM (text) | Automodel | FSDP2 + EP | vLLM | BF16 compute, FP32 master |
| Nemotron 3.5 Super VL (120B-A12B) | VLM (image) | Automodel | FSDP2 + EP | vLLM | BF16 compute, FP32 master |
| Nemotron 3.5 Super VL (120B-A12B) | Agentic tool use (NeMo Gym, text) | Automodel | FSDP2 + EP + CP | vLLM (async, non-colocated) | BF16 compute, FP32 master |
| Nemotron 3.5 Super VL (120B-A12B) | Agentic tool use (NeMo Gym, text, PPO) | Megatron | TP + EP; policy and critic share GPUs | vLLM (async, non-colocated) | BF16 compute, FP32 master |

Notes:

- **Automodel training** uses FSDP2 over all parameters and expert parallelism (HybridEP dispatcher) for the routed experts. **PPO training** uses Megatron for both policy and critic, with TP4, EP16, expert TP1, PP1 and CP1 on a shared training allocation.
- **Generation** uses the pinned stock vLLM, which registers `NemotronH_Omni_Reasoning_V3` and loads the checkpoint's RADIO weights from disk (`load_format=auto`). The policy is refit from the trainer every step.
- The DAPO recipe drives the model text-only: the tokenizer path (no processor) is used, so the Automodel worker runs with `is_vlm=false` and vLLM never receives images. The image GRPO recipe uses the checkpoint's processor and sends CLEVR images through vLLM; which towers train is controlled by `automodel_kwargs.freeze_config`.

## Environment

Use the standard NeMo RL environment described in the [installation guide](../../../about/installation.md). The Automodel submodule pinned on `main` (`r0.6.0` at `b916107a5` or later) registers `NemotronH_Omni_Reasoning_V3` and includes the fixes these recipes depend on (Automodel [#3874](https://github.com/NVIDIA-NeMo/Automodel/pull/3874) and [#4211](https://github.com/NVIDIA-NeMo/Automodel/pull/4211)); the stock vLLM pin registers the same architecture for generation. No custom source checkouts or manual builds are needed. For container and worker-venv details, see [Dependency Management](../../../design-docs/dependency-management.md).

All recipes train [`nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16): the text recipe on the DAPO-Math-17K training set with AIME-2024 validation, the image recipe on CLEVR-CoGenT (trainA / valA), and the agentic recipes on the NeMo Gym `workplace_assistant` tasks, all from Hugging Face. Set `HF_HOME` to a cache visible from every node:

```bash
export HF_HOME=<path-to-shared-huggingface-cache>
export WANDB_API_KEY=<your-wandb-api-key>
```

The recipes enable W&B logging; pass `logger.wandb_enabled=false` if W&B is not configured.

## Example Recipes

All recipes use vLLM generation. The text and image recipes colocate generation with Automodel training; the agentic recipes run async GRPO or PPO with generation on its own node pool. The recipe YAMLs are the source of truth.

| Algo | Data | Seq | Train EP / CP | vLLM TP/EP | `max_new_tokens` | Nodes | Recipe |
|---|---|---|---|---|---|---|---|
| DAPO (text) | DAPO-Math-17K / AIME-2024 | 9216 | 4 / 1 | 4 / 4 | 8192 | 16 x 4 GPUs (colocated) | [`dapo-nemotron3.5-super-vl-120BA12B-16n4g-automodel.yaml`](../../../../examples/configs/recipes/llm/dapo-nemotron3.5-super-vl-120BA12B-16n4g-automodel.yaml) |
| GRPO (image) | CLEVR-CoGenT | 8192 | 4 / 1 | 4 / 4 | 4096 | 16 x 4 GPUs (colocated) | [`vlm_grpo-nemotron3.5-super-vl-120BA12B-clevr-16n4g-automodel.yaml`](../../../../examples/configs/recipes/vlm/vlm_grpo-nemotron3.5-super-vl-120BA12B-clevr-16n4g-automodel.yaml) |
| Async GRPO (agentic, NeMo Gym) | `workplace_assistant` | 16384 | 4 / 2 | 4 / 4 | 8192 | 8 train + 8 gen x 4 GPUs | [`workplace_assistant_automodel.yaml`](../../../../examples/nemo_gym/nemotron-3.5-super-vl/workplace_assistant_automodel.yaml) |
| Async PPO (agentic, NeMo Gym, batch 360) | `workplace_assistant` | 16384 | 16 / 1 (TP4) | 4 / 4 | 8192 | 12 shared policy/critic + 8 gen x 4 GPUs | [`workplace_assistant_ppo_megatron.yaml`](../../../../examples/nemo_gym/nemotron-3.5-super-vl/workplace_assistant_ppo_megatron.yaml) |

The three Automodel recipes use 16 x 4-GPU GB200 nodes and training EP4. PPO uses 20 x 4-GPU GB200 nodes and Megatron EP16. All use vLLM TP4/EP4 (one engine per generation node). See [Parallelism](#parallelism) for the backend-specific EP constraints.

The image recipe mirrors the Nano Omni CLEVR recipe (`vlm_grpo-nemotron-omni-30ba3b-clevr-1n8g-automodel-ep8.v2.yaml`): image placeholder tokens are `bad_words`, `limit_mm_per_prompt.image: 2`, `mm_processor_cache_gb: 0`, the Nemotron Omni CLEVR prompt, and `train_global_batch_size: 64` (a multiple of the 64-way data parallelism).

The text recipe mirrors the Nemotron 3.5 Lightning DAPO recipe: dynamic sampling (`batch_multiplier: 3`), Clip-Higher (`ratio_clip_max: 0.28`), overlong filtering and soft overlong reward shaping, `reference_policy_kl_penalty: 0`, FusedAdam with FP32 master weights, activation checkpointing, and `moe_parallelizer.ignore_router_for_ac: true` (required with activation checkpointing on this MoE: the BF16 router top-k is nondeterministic on recompute).

The agentic recipes are described in [NeMo Gym agentic recipe](#nemo-gym-agentic-recipe) below.

### Model-specific settings

These settings apply to the Automodel recipes. The PPO recipe shares the vLLM settings and uses `policy.megatron_cfg.mtp_num_layers: 0` and `value.megatron_cfg.mtp_num_layers: 0` to disable MTP. Both Megatron roles also freeze the vision tower and projection and set `radio_force_cpe_eval_mode: true`.

| Setting | Value | Why |
|---|---|---|
| `policy.hf_config_overrides.num_nextn_predict_layers` | `0` | The checkpoint ships one MTP layer (`mtp.*` tensors). AutoModel builds it by default; this drops it on the training side. Keep `generation.vllm_kwargs.speculative_config` unset for the same reason. |
| `policy.generation.vllm_kwargs.skip_mm_profiling` | `true` | Skip vLLM's multimodal profiling pass and its encoder-cache reservation. The text recipe never sends images; the image recipe's CLEVR inputs (at most two small images per prompt) run without the profiling-based reservation. |
| `policy.generation.vllm_kwargs.mm_processor_cache_gb` | `0` | Drop vLLM's default 4 GiB host-side multimodal processor cache; host memory is the tight resource for these recipes. |
| `policy.generation.vllm_kwargs.limit_mm_per_prompt.image` | `1` (text) / `2` (image) | vLLM sizes the encoder budget from this limit, and an unset modality defaults to 999 images per prompt. |
| `policy.generation.bad_words` (image recipe) | `<image>`, `<img>`, `</img>`, `<so_embedding>`, `<so_start>`, `<so_end>` | Keep the policy from emitting image placeholder tokens in its responses. |
| `policy.generation.vllm_kwargs.mamba_ssm_cache_dtype` | `float32` | Matches the checkpoint's `mamba_ssm_cache_dtype`. |
| `policy.generation.vllm_cfg.skip_tokenizer_init` | (automatic) / `false` | vLLM's multimodal encoder budget calls the tokenizer during engine init for this architecture. `NemotronH_Omni_Reasoning_V3` is listed in `TOKENIZER_REQUIRED_ARCHITECTURES`, so NeMo RL keeps the tokenizer regardless of the text-only default; the image recipe inherits `false` from `vlm_grpo_3B.yaml` and the agentic recipe sets it explicitly (the Gym HTTP server needs the tokenizer). |
| `policy.automodel_cfg.automodel_kwargs.force_hf` | unset | The custom AutoModel implementation and its state-dict adapter are required for EP and per-tensor refit. |
| `policy.automodel_cfg.env_vars.PYTORCH_CUDA_ALLOC_CONF` | unset | With `expandable_segments:True` PyTorch exports CUDA IPC handles as file descriptors fetched via `pidfd_getfd`; on clusters where that syscall path is unavailable the colocated trainer-to-vLLM refit fails with `pidfd_getfd: Bad file descriptor`. The default allocator uses legacy `cudaIpcMemHandle` sharing. |

### Parallelism

- **Automodel training EP stays within a node.** The three Automodel recipes use `expert_parallel_size: 4` on 4-GPU GB200 nodes with the HybridEP dispatcher (`policy.automodel_cfg.automodel_kwargs.backend.dispatcher: hybridep`), whose kernels require the per-rank token count to be a multiple of 64 (`make_sequence_length_divisible_by: 64` in the colocated recipes, `256` with CP2 in the agentic recipe). The DeepEP dispatcher also works at EP=4 but its V1 `Buffer` API assumes an expert-parallel group of up to 8 ranks is intranode; EP=8 on 4-GPU nodes fails with `CUDA error ... deep_ep.cpp 'invalid resource handle'`.
- **Megatron PPO uses EP16 across nodes** with the `alltoall` dispatcher. Policy and critic share 48 training GPUs: TP4/PP1/CP1 gives 12 dense data-parallel ranks, and expert TP1/EP16 gives three expert data-parallel ranks. Batch 360 gives 30 microbatches per dense data-parallel rank.
- **vLLM TP and EP live on the same GPUs.** `expert_parallel_size == tensor_parallel_size` runs one engine per node with dense layers TP-sharded and experts EP-sharded (`enable_expert_parallel`). Set both to the GPUs per node.
- FSDP2 shards all parameters (including experts) over the full world, so persistent memory per GPU does not depend on EP; EP only changes the transient unsharded expert weights and all-to-all traffic.

### NeMo Gym agentic recipe

`examples/nemo_gym/nemotron-3.5-super-vl/workplace_assistant_automodel.yaml` trains the model on the NeMo Gym `workplace_assistant` environment: multi-step tool use (up to six tool calls and one final answer per task) against simulated calendar, e-mail, document and project databases, with no code sandbox. It is text-only and runs **async GRPO with non-colocated generation**: training and vLLM live on separate node pools and weights are refit through an NCCL collective every step.

| Setting | Value |
|---|---:|
| Base recipe | `examples/nemo_gym/grpo_workplace_assistant_nemotron_nano_v2_9b.yaml` (task, data layout, GRPO/loss settings) |
| Rollouts per step | 64 prompts x 16 generations (global batch size 1,024) |
| Maximum sequence length | 16,384 tokens (8,192 generated) |
| Training | Automodel FSDP2, EP=4, CP=2, `moe_parallelizer.reshard_after_forward: true`, activation checkpointing, 8 nodes |
| Generation | vLLM TP=4 / EP=4, one engine per node, 8 nodes; `qwen3_coder` tool parser, `nemotron_v3` reasoning parser, prefix caching off |
| Async GRPO | `max_trajectory_age_steps: 1`, in-flight weight updates, on-policy KL approximation + truncated importance sampling |
| Optimizer | TransformerEngine `FusedAdam`, lr 1e-6, wd 0.1, FP32 master weights |
| Validation | full validation set (545 tasks) at start and every 10 steps |

Settings specific to this recipe, on top of the model-specific settings above:

| Setting | Value | Why |
|---|---|---|
| `policy.automodel_cfg.context_parallel_size` | `2` | At 16K context the 120B trainer on 32 GPUs is memory-bound; CP2 gives the headroom the backward needs. |
| `policy.automodel_cfg.moe_parallelizer.reshard_after_forward` | `true` | Automodel keeps every block's gathered weights resident through the backward by default; re-sharding after each forward is what fits the optimizer states on 184 GB GPUs (same as the Nemotron 3 Super 120B automodel recipe). |
| `policy.make_sequence_length_divisible_by` | `256` | HybridEP's kernels are specialised on the per-rank token count and require it to be a multiple of their 64-token chunk; with CP2 each rank sees half the padded sequence, so the padding multiple must be a multiple of 64 x CP = 128 (256 is used). |
| `policy.generation.vllm_cfg.enable_prefix_caching` | `false` | Multi-step tool-use trajectories re-prefill the growing conversation every agent step; with prefix caching on, the cached Mamba state of the earlier steps made `token_mult_prob_error` jump from 1.02 to 1.45. |
| `policy.generation.vllm_kwargs.max_num_batched_tokens` | `16384` | vLLM's default 2,048-token chunked-prefill budget throttles the repeated 4-20K-token prefills of the agent loop. |
| `env.nemo_gym.policy_model...uses_reasoning_parser` / `enable_thinking` | `true` | The checkpoint thinks before every tool call; Gym needs the reasoning parser on to strip `<think>` blocks from the tool-call messages. |

#### Megatron PPO, batch 360

[`workplace_assistant_ppo_megatron.yaml`](../../../../examples/nemo_gym/nemotron-3.5-super-vl/workplace_assistant_ppo_megatron.yaml) uses the same text-only Gym task with PPO and a learned critic. It runs through `examples/run_grpo_single_controller.py`, which selects PPO when the config contains a `ppo` block. Gym handles the multi-step tool loop within each outer rollout.

| Setting | PPO batch 360 | Published GRPO reference |
| --- | --- | --- |
| Prompts × trajectories per step | 360 × 1 | 64 × 16 |
| Training backend | Megatron | Automodel |
| Training allocation | 12 nodes shared by policy and critic | 8 policy nodes |
| Generation allocation | 8 nodes | 8 nodes |
| Training parallelism | TP4 / EP16 / expert TP1 / PP1 / CP1 | FSDP2 / EP4 / CP2 |
| Training length | 100 controller steps; first 20 critic-only | 40 policy steps |
| Learning rates | Policy 1e-6; critic 2e-5; LR warmup 0 for both | Policy 1e-6 |
| Checkpoints and validation | Checkpoint every 10 steps, retain all; separate held-out evaluation | Inline validation at start and every 10 steps |

Both PPO roles initialize from the same Super VL checkpoint, with a value head for the critic. They share the training allocation (`value.dedicated: false`) and use global batch 360, microbatch 1, and one PPO epoch per update. Full activation recomputation and sequence parallelism are enabled; sequence packing and overlapping gradient/parameter communication are disabled. The recipe uses a refit buffer ratio of 0.006 with one buffer, disables prefix caching, and preserves in-flight request state across weight updates. It uses the checkpoint's chat template, the `qwen3_coder` tool parser and the `nemotron_v3` reasoning parser with thinking retained in history. The context limit is 16,384 tokens, with up to 8,192 generated tokens per model call. The inherited `ppo.max_rollout_turns: 1` counts one outer NeMo RL rollout; Gym owns the inner tool-use loop. Critic-only warmup is separate from learning-rate warmup: policy updates begin at step 21, with no LR ramp for either optimizer.

Prepare the [collated data](#data) and follow the [PPO launch instructions](#ppo-singlecontroller) below. SingleController inline validation is disabled; the held-out results below come from separate evaluations of saved policies.

#### Data

The environment's tasks are published as [`nvidia/Nemotron-RL-agent-workplace_assistant`](https://huggingface.co/datasets/nvidia/Nemotron-RL-agent-workplace_assistant) (`train.jsonl`, 1,255 tasks; `validation.jsonl`, 545 tasks):

```bash
uvx --from huggingface-hub hf download nvidia/Nemotron-RL-agent-workplace_assistant \
  --repo-type dataset --local-dir $DATA_DIR/workplace_assistant
```

For the PPO SingleController recipe, prepare the pinned Gym environment and **collate** the data to add routing metadata for `workplace_assistant_simple_agent`:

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

Use these collated files for PPO. At 360 prompts per batch, the training dataloader uses three full batches per shuffled epoch and drops the remaining 175 tasks.

## Launch

The text and image recipes default to 16 nodes x 4 GPUs; agentic GRPO uses 8 training + 8 generation nodes, while PPO uses 12 shared policy/critic + 8 generation nodes (`cluster.num_nodes` is the sum, `policy.generation.colocated.resources.num_nodes` the generation share). The NeMo Gym venvs for the `workplace_assistant` resource server are built on first launch, or prebaked into the container as in the [Nemotron 3.5 Lightning guide](nemotron-3.5-lightning.md#container) with `--build-arg NEMO_GYM_PREFETCH_CONFIGS="examples/nemo_gym/nemotron-3.5-super-vl/workplace_assistant_automodel.yaml"`; use the PPO config path when preparing that recipe.

```bash
# Text DAPO (DAPO-Math-17K / AIME-2024)
uv run examples/run_grpo.py \
  --config examples/configs/recipes/llm/dapo-nemotron3.5-super-vl-120BA12B-16n4g-automodel.yaml

# Image GRPO (CLEVR-CoGenT)
uv run examples/run_vlm_grpo.py \
  --config examples/configs/recipes/vlm/vlm_grpo-nemotron3.5-super-vl-120BA12B-clevr-16n4g-automodel.yaml

# Agentic GRPO (NeMo Gym workplace_assistant)
uv run examples/nemo_gym/run_grpo_nemo_gym.py \
  --config examples/nemo_gym/nemotron-3.5-super-vl/workplace_assistant_automodel.yaml \
  data.train.data_path=$DATA_DIR/workplace_assistant/train.jsonl \
  data.validation.data_path=$DATA_DIR/workplace_assistant/validation.jsonl
```

For launching on a multi-node Slurm or Kubernetes cluster, see the [cluster guide](../../../cluster.md); keep `cluster.num_nodes` and `cluster.gpus_per_node` in step with the allocation. Interrupted runs resume automatically from the latest checkpoint in `checkpointing.checkpoint_dir`.
See the [GRPO guide](../../grpo.md) for GRPO algorithm and common configuration details.

### PPO (SingleController)

Make the downloaded model directory, [collated data](#data), and checkpoint storage accessible at the same paths to the workers that use them. Keep runtime caches, environments, and logs on storage appropriate for the cluster. Give both Megatron roles an explicit shared initial-conversion directory so every training rank can access the converted checkpoint.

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

Use an empty checkpoint directory for a fresh run. Reusing the directory resumes policy, critic, optimizers, scheduler, and replay state. The recipe saves checkpoints every 10 steps and retains all of them. Its checkpoint deadline is 3 h 50 min; adjust `checkpointing.checkpoint_must_save_by` for the allocation's time limit. The reference run reached step 62 in one allocation and resumed through step 100 without repeating critic warmup.

## Reference Results

### Training curves

The original text, image and agentic GRPO runs use 16 x 4-GPU GB200 nodes with Automodel EP4 and vLLM TP4/EP4. The PPO batch-360 run uses 20 x 4-GPU GB200 nodes with Megatron TP4/EP16 and vLLM TP4/EP4. All were chained as 4-hour Slurm jobs that resume from the latest checkpoint. The text and image figures are W&B exports; the agentic comparison below combines exact PPO history with digitized traces from the published GRPO figure. The x axis is the controller step, which does not normalize rollout counts or compute across algorithms.

**Text DAPO, DAPO-Math-17K / AIME-2024** — 43 steps, `max_new_tokens: 8192`, starting from `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16`.

![Nemotron 3.5 Super VL text DAPO training curves](../../../assets/nemotron/nemotron-3.5-super-vl-text-dapo-16n4g.png)

AIME-2024 validation accuracy climbs from 0.41 at step 0 to **0.76 at step 40** (0.45 at step 10, 0.48 at step 20, 0.59 at step 30) while the mean validation response length falls from ~6,450 to ~4,600 tokens and `truncation_rate` drops from ~0.40 to ~0.15: the policy gets both more accurate and more concise.
Training reward rises from a noisy -0.6 to -0.1 band to 0.2-0.6 after step 20.
`gen_kl_error` drifts slowly from ~0.003 to ~0.0045 as the policy sharpens, the same order as the drift documented for other models; the isolated `token_mult_prob_error` spikes (steps 20, 32, 38) are single-step outliers and `token_mult_prob_error` returns to ~1.03 on the next step. The chain ran as five 4-hour Slurm jobs that resumed from the latest checkpoint.

**Image GRPO, CLEVR-CoGenT** — 63 steps, `max_new_tokens: 4096`, starting from `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16`.

![Nemotron 3.5 Super VL image GRPO training curves](../../../assets/nemotron/nemotron-3.5-super-vl-image-grpo-clevr-16n4g.png)

CLEVR-CoGenT (valA, 256 samples) accuracy rises from 0.78 at step 0 to **0.90 at step 50** (0.82 at step 10, 0.88 at step 20, 0.90 at steps 30 and 40, 0.90 at step 60) while the mean validation response length falls from ~1,120 to a minimum of ~770 tokens at step 30 and settles around 800-840 afterwards.
Training reward moves from a 0.71-0.87 band in the first ten steps to 0.86-0.95 after step 30. `gen_kl_error` stays flat at 0.0024-0.0031, `token_mult_prob_error` at 1.02-1.04 and `truncation_rate` below 0.09 and mostly under 0.03 after step 20: trainer and vLLM stay in agreement across every refit. Steps take ~8 minutes (16 to 20 minutes when the batch retries generation); the chain ran as three 4-hour Slurm jobs that resumed from the latest checkpoint (steps 21 and 43).

**Agentic GRPO, NeMo Gym `workplace_assistant`** — 40 steps, async non-colocated generation on 8 training + 8 generation nodes, starting from `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16`.

[Original published GRPO figure](../../../assets/nemotron/nemotron-3.5-super-vl-workplace-assistant-16n4g.png).

Validation accuracy on the 545 held-out tasks rises from 0.80 at step 0 to **0.92 at step 40** (0.86 at step 10, 0.89 at steps 20 and 30) while the mean validation response length falls from ~910 to ~860 generated tokens. Training reward moves from a 0.76-0.92 band in the first ten steps to 0.82-0.97 after step 20. The number of agent turns per trajectory (tool calls plus the final answer) stays at 4.0 on both train and validation: the policy learns to call the right tools with the right arguments rather than to call more or fewer of them. `gen_kl_error` stays flat at 0.0022-0.0024 and `token_mult_prob_error` at 1.02 across every refit. Steps take ~5.5 minutes (rollout and training overlap); the run was two 4-hour Slurm jobs that resumed from the latest checkpoint (step 32).

**Agentic PPO, batch 360, NeMo Gym `workplace_assistant`** — 100 controller steps, including 20 critic-only steps and 80 policy updates, on 12 shared policy/critic + 8 generation nodes. The [training run](https://wandb.ai/nvidia/nemo-rl-ppo-workplace-assistant/runs/n35tp4b360-9354536) reached step 62 in job 9354536 and resumed through step 100 in job 9379307 with optimizer, RNG and replay state restored. Critic warmup was not repeated.

![Super VL PPO batch 360 and published GRPO learning curves](../../../assets/nemotron/nemotron-3.5-super-vl-workplace-ppo-b360-learning-curves.png)

![Super VL PPO batch 360 and published GRPO diagnostics](../../../assets/nemotron/nemotron-3.5-super-vl-workplace-ppo-b360-diagnostics.png)

PPO reaches **504/545 = 92.48%** success on the complete held-out set at step 100. Each checkpoint was evaluated with one stochastic rollout per task, temperature 1, top-p 1, no top-k cutoff, driver seed 42, an 8,192-token per-call generation cap and a 16,384-token context. No separately measured PPO base point is available for this campaign. The step-10 and step-20 values are stochastic evaluations during critic-only warmup, not evidence of policy learning during that interval.

| PPO checkpoint | Successes / 545 | Held-out success |
| --- | ---: | ---: |
| 10 | 449 | 82.39% |
| 20 | 439 | 80.55% |
| 30 | 459 | 84.22% |
| 40 | 468 | 85.87% |
| 50 | 479 | 87.89% |
| 60 | 485 | 88.99% |
| 62 | 490 | 89.91% |
| 70 | 489 | 89.72% |
| 80 | 485 | 88.99% |
| 90 | 499 | 91.56% |
| 100 | 504 | **92.48%** |

The published GRPO figure labels validation at steps 0/10/20/30/40 as 80.4%/85.7%/88.6%/89.0%/**91.6%**; the earlier prose rounds the final value to 0.92. These results compare two different training setups: GRPO uses 1,024 rollouts per step on 64 GPUs with Automodel, while PPO uses 360 on 80 GPUs with Megatron and spends its first 20 steps training only the critic. The curves do not establish an algorithm or compute-efficiency advantage.

PPO training points are exact saved W&B history. GRPO training traces are approximate digitizations of the original figure; GRPO validation points use its rounded labels, with no inferred integer success counts. Reward, generated tokens and turns show trailing five-step means with faint raw traces; KL and token probability mismatch are unsmoothed. Missing PPO policy diagnostics in steps 1–20 remain missing. The [training CSV](../../../assets/nemotron/nemotron-3.5-super-vl-workplace-ppo-b360-training-metrics.csv), [validation CSV](../../../assets/nemotron/nemotron-3.5-super-vl-workplace-ppo-b360-validation-metrics.csv), [provenance and evaluation links](../../../assets/nemotron/nemotron-3.5-super-vl-workplace-ppo-b360-provenance.json), and [plot script](../../../assets/nemotron/plot_super_vl_workplace_ppo.py) make the comparison reproducible without model checkpoints.

The measured PPO run used NeMo RL [`da067f13`](https://github.com/NVIDIA-NeMo/RL/commit/da067f1331683b136022ab39172673fc05702dfe), launch configuration, and a Ray initializer workaround that explicitly passed the worker Python executable. The recipe port preserves the measured hyperparameters, but has not been rerun on GPUs at this documentation revision. These figures describe the historical run.

Regenerate the comparison figures from the retained CSVs:

```bash
uv run --no-project --with matplotlib \
  docs/assets/nemotron/plot_super_vl_workplace_ppo.py
```
