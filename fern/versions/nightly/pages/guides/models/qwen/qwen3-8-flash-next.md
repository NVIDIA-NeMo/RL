---
title: "Qwen3.8-Flash-Next"
---
This page collects NeMo RL guidance for post-training [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (180B total parameters, including a 51.2B owner-sharded N-gram / PLE embedding table, with 6B active parameters per token).
Use it to choose a starting SingleController recipe, understand the model-specific topology constraints, and review reference results.

> [!IMPORTANT]
> **Early access.** Qwen3.8-Flash-Next 180B runs end-to-end on the SingleController path with AutoModel training and disaggregated vLLM inference.
> The documented 4K GRPO configuration has been validated through 150 training steps (including async DCP checkpoint save and resume) and offline AIME-2024 evaluation.
> Longer context lengths have not yet been validated.

## Support Status

Model support is tracked in two stages:

| Stage | Meaning |
| --- | --- |
| **Functionally Ready** | Runnable end-to-end and numerically validated with an initial training run. |
| **Long-Run Convergence Validated** | Trains stably over a full-length run with a healthy, reproducible reward curve. |

Qwen3.8-Flash-Next 180B is **Functionally Ready**, with convergence evidence at a 4K context length.

<span id="what-s-supported"></span>

## What's Supported

| Model | Modality | Runtime | Training backend | Parallelism | Inference | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| `Qwen/Qwen3.8-Flash-Next` | LLM (text-only path) | SingleController | AutoModel (FSDP2 + EP) | TP1 / EP32 | Disaggregated async vLLM (`TEP4`) | BF16 |

Notes:

- **Training** runs on 8 GB200 nodes (32 GPUs, `EP=32`, `TP=1`, `CP=1`) with `FusedAdam` (`master_weights=true`, `store_param_remainders=true`).
- **Inference** runs on 1 GB200 node (4 GPUs, `TP=4`, `EP=4`) with CUDA graphs enabled (`enforce_eager=false`) and vLLM's default Engram CPU offload (`EngramConfig(cpu_offload=True)`).
- **Weight refit** uses `CollectiveWeightSynchronizer`. Each owner broadcasts its physical shards (~763 MiB each) in order, so no rank needs to materialize the full 51.2B PLE table (`split_ngram_parts=128`).

<span id="topology-memory-constraints"></span>

## Topology & Memory Constraints

- **Training world size (`EP` / owner mesh):** must divide both `split_ngram_parts=128` (so each rank owns complete physical PLE checkpoint shards) and `num_experts=512`.
  On 4-GPU GB200 nodes, valid training pool sizes include 4 nodes (`EP=16`), 8 nodes (`EP=32`), or 16 nodes (`EP=64`).
  Eight training nodes (`EP=32`) are recommended so async DCP checkpointing and optimizer resume stay comfortably within GPU and host `/dev/shm` memory limits.
- **Inference parallelism:** the model has 24 attention heads, so vLLM `TP` must divide 24.
  The validated single-node GB200 setup uses `tensor_parallel_size=4` and `expert_parallel_size=4` (`TEP4`), which gives vLLM one data-parallel rank.
- **Checkpoint storage:** each full checkpoint (BF16 weights + FusedAdam optimizer state) is ~1.6 TiB; the recipe defaults to `keep_top_k: 1`.

## Example Recipes

The recipe is DAPO-style GRPO on `DAPOMath17K` with overlong reward shaping, asymmetric clipping, and truncated importance sampling (`tis`) on 9 GB200 nodes (8 training nodes + 1 inference node).
Recipe YAML files under `examples/configs/recipes/` are the source of truth.

| Validated seq | Train pool | Inference pool | `max_new_tokens` | Recipe |
| --- | --- | --- | --- | --- |
| 4096 | 8n4g (EP32) | 1n4g (TEP4) | 3072 | [`grpo-qwen3.8-flash-next-9n4g-automodel-ep32-single-controller.yaml`](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/recipes/qwen/qwen3.8/grpo-qwen3.8-flash-next-9n4g-automodel-ep32-single-controller.yaml) |

> [!IMPORTANT]
> Keep `policy.generation.max_new_tokens == policy.max_total_sequence_length - data.max_input_seq_length` (4096 - 1024 = 3072).
> If `max_new_tokens` exceeds the remaining context window, vLLM caps generation per sample at `max_model_len - input_length`, making the effective response budget vary with prompt length.

## Launch

```bash
uv run examples/run_single_controller.py \
  --config examples/configs/recipes/qwen/qwen3.8/grpo-qwen3.8-flash-next-9n4g-automodel-ep32-single-controller.yaml
```

To point at a pre-downloaded local checkpoint directory instead of downloading from Hugging Face:

```bash
uv run examples/run_single_controller.py \
  --config examples/configs/recipes/qwen/qwen3.8/grpo-qwen3.8-flash-next-9n4g-automodel-ep32-single-controller.yaml \
  policy.model_name=/path/to/Qwen3.8-Flash-Next \
  policy.tokenizer.name=/path/to/Qwen3.8-Flash-Next
```

On Slurm, keep `cluster.num_nodes` in step with the job allocation (9 nodes by default: 8 training + 1 inference).

<span id="optional-lookahead-1-with-streaming-training"></span>

### Optional: lookahead=1 with streaming training

To overlap rollout generation with policy training on the same recipe without adding a separate YAML, pass `max_lookahead_versions=1`, double the inflight/buffer capacity (`2 * num_prompts_per_step = 64`), and set a streaming chunk size aligned to the DP32 microbatch multiple (`DP32 * MBS1 / 8 generations = 4` prompt groups; `8` groups yields 4 streaming dispatches per step):

```bash
uv run examples/run_single_controller.py \
  --config examples/configs/recipes/qwen/qwen3.8/grpo-qwen3.8-flash-next-9n4g-automodel-ep32-single-controller.yaml \
  async_rl.sampler.max_lookahead_versions=1 \
  async_rl.max_inflight_prompts=64 \
  async_rl.max_buffered_rollouts=64 \
  async_rl.min_groups_for_streaming_train=8 \
  +async_rl.max_groups_for_streaming_train=8
```

## Reference Results

### Training curves (150 steps, 4K context)

The curves below compare two 150-step SingleController runs on 9 GB200 nodes (thin lines: raw per-step metrics; bold lines: EMA with `alpha=0.15`):

- **LA=0 full-batch (default):** The run completed steps 1–148 and resumed from the default async DCP checkpoint through step 150. Steady-state steps took ~95–105 s. Collective refit of the text model, including its 128 PLE shards, took ~18.6–20.5 s.
- **LA=1 streaming-8:** the same recipe launched with the `max_lookahead_versions=1` and 8-group streaming CLI overrides above (including checkpoint resume from step 30 through step 150). Rollout latency is almost completely hidden behind training (`exposed_generation ~0.01 s/step`), reducing median steady-state step time to **~65.8 s/step** while tracking the same reward and KL trajectory (`gen_kl_error` ~0.0007–0.0011).

![150-step 4K GRPO SingleController training curves for Qwen3.8-Flash-Next comparing LA=0 full-batch and LA=1 streaming-8: unfiltered pass rate, mean generated tokens per sample, approximate entropy, training loss, generation KL error, and shaped training reward](../../../assets/qwen3-8/qwen3.8-flash-next-4k-grpo-sc-training-curves.png)

### Offline AIME-2024 evaluation (4K context)

Because SingleController online validation is not yet enabled on `main`, checkpoints from both runs were consolidated offline with AutoModel's `tools/offline_hf_consolidation.py` and evaluated against the base checkpoint under the exact training context constraints (`BytedTsinghua-SIA/AIME-2024`, 960 samples = 30 problems × 32 trials, `enable_thinking=False`, `max_model_len=4096`, `max_tokens=3072`, `dapo_math_verify`):

| Metric | Base (`step 0`) | LA=0 Full-Batch (`step 148`) | LA=1 Streaming-8 (`step 150`) |
| --- | --- | --- | --- |
| AIME-2024 avg@32 (`temp=1.0`) | 40.42% (388/960) | **73.13%** (702/960) | **71.04%** (682/960) |
| AIME-2024 pass@32 (`temp=1.0`) | 56.67% (17/30) | **90.00%** (27/30) | **90.00%** (27/30) |
| AIME-2024 greedy (`temp=0.0`) | 43.33% (13/30) | **83.33%** (25/30) | **83.33%** (25/30) |
| Mean generated tokens (`temp=1.0`) | 2,566 | **1,372** | **1,468** |
| Truncation rate (`temp=1.0`) | 57.81% | **0.83%** | **0.73%** |

## Known Issues

- **Validation scope is currently limited to 4K context.** Longer context lengths (for example, 16K–32K) have not yet been validated.
- **No online validation in SingleController yet.** Set `grpo.val_period: 0` (inherited from the AutoModel SingleController exemplar) and run offline evaluation after consolidating checkpoints with `3rdparty/Automodel-workspace/Automodel/tools/offline_hf_consolidation.py`.

