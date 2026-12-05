# Qwen4-35B-A3B

This page describes NeMo RL support for [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): how to build the environment, which recipe to start from, the settings specific to this model, and the results of the validation run.

> [!IMPORTANT]
> **Early access.** Validated scope: text-only GRPO for 100 steps, plus a resume from the step-100 checkpoint, with a 1,024-token prompt and 3,072-token response limit (4,096 total), on 4 nodes x 4 GB200 GPUs, with the 4n4g recipe below. Everything outside that scope is listed under [Known Issues](#known-issues).

## Support Status

| Stage | Meaning |
| --- | --- |
| **Functionally Ready** | Runnable end-to-end and numerically validated with an initial training run. |
| **Long-Run Convergence Validated** | Trains stably over a full-length run with a healthy, reproducible reward curve. |

Qwen4-35B-A3B is **Functionally Ready**.

## What's Supported

| Model | Modality | Training backend | Parallelism | Inference | Precision |
| --- | --- | --- | --- | --- | --- |
| Qwen4-35B-A3B | LLM (text-only path of a multimodal checkpoint) | AutoModel (DTensor) | FSDP2 + EP16, 16 GPUs | vLLM, colocated, eight TP2/EP2 replicas, router replay (R3) on | BF16 |

Notes:

- The checkpoint is a multimodal MoE (`model_type: qwen4_moe`, `Qwen4MoeForConditionalGeneration`) with 40 layers, 256 experts (top-8), Gated DeltaNet and Qwen Sparse Attention layers in a 3:1 pattern, HyperConnections, an N-gram (PLE) embedding table of about 20B parameters, and a 1-layer MTP module.
- The recipes train and generate on the **text-only path** (`hf_config_overrides.language_model_only: true` for AutoModel and `vllm_kwargs.language_model_only: true` for vLLM). Image-text RL is not covered.
- The MTP module and speculative decoding are not used.

## Build the Environment

Qwen4-35B-A3B needs an AutoModel and a vLLM that include its support. Both are open pull requests at the time of writing, so this branch pins them by commit:

| Dependency | Pull request | Commit | How it is pinned |
| --- | --- | --- | --- |
| AutoModel | [NVIDIA-NeMo/Automodel#5064](https://github.com/NVIDIA-NeMo/Automodel/pull/5064) | `2d86c21` | AutoModel submodule |
| vLLM | [vllm-project/vllm#71659](https://github.com/vllm-project/vllm/pull/71659) | `dae9b50` | build from source; not in `uv.lock` |
| xgrammar | | `0.2.9` | install into the driver and AutoModel worker environments |

The vLLM pull request adds CUDA kernels, so it needs a vLLM built from that commit rather than a nightly wheel. Install it, and AutoModel, into the existing environments without resolving dependencies again (`--no-deps`), so the rest of the NeMo RL environment stays as locked.

The checkpoint's tokenizer code names `xgrammar`, and Transformers checks every import named in remote code before it loads the tokenizer, so every environment that loads the tokenizer needs it: the driver environment and the AutoModel policy worker environment.

```bash
git submodule update --init 3rdparty/Automodel-workspace/Automodel
```

Ray worker virtual environments are cached. After changing either pin, refresh them, and raise uv's lock timeout on multi-node runs:

```bash
export NRL_FORCE_REBUILD_VENVS=true
export UV_LOCK_TIMEOUT=3600
```

NeMo RL loads the checkpoint config through vLLM's config resolver when the installed Transformers does not register `qwen4_moe`.

## Get the Weights

The recipes ship with a placeholder checkpoint path. Download `Qwen/Qwen4-35B-A3B` (BF16) and point the model and tokenizer at it:

```bash
uv run examples/run_grpo.py \
  --config examples/configs/recipes/llm/grpo-qwen4-35b-a3b-dapo-4n4g-automodel.yaml \
  policy.model_name=/path/to/Qwen4-35B-A3B \
  policy.tokenizer.name=/path/to/Qwen4-35B-A3B
```

## Example Recipes

Both recipes are DAPO-style GRPO on DAPO-Math-17K with AIME-2024 validation, on 16 GPUs with AutoModel training (EP16) and colocated vLLM generation (eight TP2/EP2 replicas). Recipe YAML files under `examples/configs/recipes/` are the source of truth.

| Layout | Validated sequence length | Training EP | Rollout TP/EP | `max_new_tokens` | Recipe |
|---|---|---|---|---|---|
| 4 nodes x 4 GPUs | 1,024 prompt + 3,072 response (GB200) | 16 | 2/2 | 3072 | [`grpo-qwen4-35b-a3b-dapo-4n4g-automodel.yaml`](../../../../examples/configs/recipes/llm/grpo-qwen4-35b-a3b-dapo-4n4g-automodel.yaml) |
| 2 nodes x 8 GPUs | not validated | 16 | 2/2 | 3072 | [`grpo-qwen4-35b-a3b-dapo-2n8g-automodel.yaml`](../../../../examples/configs/recipes/llm/grpo-qwen4-35b-a3b-dapo-2n8g-automodel.yaml) |

Settings specific to this model:

- **Optimizer parameter groups.** `optimizer.param_group_overrides` gives the N-gram embedding table a 5x learning rate and no weight decay.
- **Refit dtype.** `automodel_cfg.refit_preserve_param_dtype: true` sends tensors in the dtype AutoModel exports, so FP32 Gated DeltaNet `A_log` and `dt_bias` are not rounded to BF16 before reaching vLLM.
- **N-gram table refit.** The table is owner-sharded across the training ranks and is never gathered with `full_tensor()`. Refit broadcasts its checkpoint views one at a time so every rollout rank receives the complete key set; keep `refit_buffer_size_gb` small.
- **Router aux loss** is disabled (`router_aux_loss_coef: 0.0`).
- **Router replay (R3)** is on, which requires `enable_prefix_caching: true`.
- **Checkpoints.** A checkpoint with optimizer state is about 620 GB. The recipe keeps only the latest one, chosen by step, and saves every 10 steps.

> [!IMPORTANT]
> `max_new_tokens` should equal `max_total_sequence_length - data.max_input_seq_length` (4096 - 1024 = 3072). If it is larger, vLLM silently caps generation per sample at the remaining context.

## Choose a Recipe

Use the 4n4g recipe; it is the validated one. The 2n8g recipe is the same configuration on 8-GPU nodes (for example 80 GB H100 or H200) with `gpu_memory_utilization` lowered to 0.5, and it has not been run.

## Launch

```bash
export NRL_FORCE_REBUILD_VENVS=true

uv run examples/run_grpo.py \
  --config examples/configs/recipes/llm/grpo-qwen4-35b-a3b-dapo-4n4g-automodel.yaml \
  policy.model_name=/path/to/Qwen4-35B-A3B \
  policy.tokenizer.name=/path/to/Qwen4-35B-A3B
```

On Slurm, keep `cluster.num_nodes` in step with what you request from the scheduler; a mismatch wedges Ray placement instead of failing cleanly. The recipe saves a checkpoint by 3 hours 30 minutes into each job (`checkpoint_must_save_by`), so a 4-hour allocation ends with a checkpoint; resubmit with the same `checkpointing.checkpoint_dir` to resume.

Expect about 20 minutes from job start to the first rollout: each vLLM engine compiles the sparse-attention kernels on first use.

## Reference Results

One 100-step run of the 4n4g recipe from the base checkpoint, on 4 nodes x 4 GB200 GPUs, in one 4-hour job (2 hours 56 minutes, including startup).

![Qwen4-35B-A3B GRPO training curves](../../../assets/qwen4-35b-a3b/qwen4-35b-a3b-grpo-curves.png)

| Metric | Start | End |
| --- | --- | --- |
| Validation accuracy, AIME 2024 | 52.2% (step 0) | 69.6% (step 100); 69.7% at step 90 |
| Average reward, 10-step mean | 0.08 (steps 1-10) | 0.38 (steps 91-100) |
| Mean generation length, 10-step mean | 1,771 tokens (steps 1-10) | 1,331 tokens (steps 91-100) |
| Token entropy, 10-step mean | 0.30 (steps 1-10) | 0.26 (steps 91-100) |
| `gen_kl_error`, mean | 3.7e-4 (steps 1-50) | 3.5e-4 (steps 51-100) |

- `gen_kl_error` stays between 2.6e-4 and 4.4e-4 for all 100 steps, with no upward trend over the last 50 steps.
- Loss stays between 0.02 and 0.16 and the gradient norm between 0.14 and 0.73; both are finite at every step.
- The median step takes 85 seconds: 19 seconds of generation and 33 seconds of training. Steps that run validation take 141 to 162 seconds.

A second job resumed from the step-100 checkpoint (weights, optimizer state and dataloader state) and ran step 101. Validation accuracy after step 101 was 69.5%, and reward, `gen_kl_error`, loss and generation length stayed within the range of steps 81 to 100. The first training step of a job takes about 2 minutes instead of 33 seconds, in a fresh run and after a resume alike.

## Known Issues

- **Validated scope only.** The 2n8g recipe, longer sequence lengths, other parallel layouts and other GPU types have not been run.
- **Dependencies are open pull requests.** AutoModel#5064 and vLLM#71659 can change before they merge; re-run a short proxy GRPO run when moving either pin.
- **Startup time.** vLLM spends about 20 minutes compiling sparse-attention kernels before the first rollout of every job.
- **Host memory.** Each vLLM engine keeps the N-gram embedding table (about 38 GiB in BF16) in host memory; the 4n4g recipe runs two engines per node.
- **KV cache precision.** The model is trained for an NVFP4 KV cache (`--kv-cache-dtype nvfp4` in vLLM's serving recipe). The RL recipes keep the default KV cache dtype; NVFP4 has not been tried.
- **Chat template.** Thinking is controlled through `reasoning_effort`, not `enable_thinking`; the recipes keep the checkpoint's default chat template.
