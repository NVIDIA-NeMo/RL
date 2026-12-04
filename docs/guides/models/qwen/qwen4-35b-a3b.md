# Qwen4-35B-A3B

This page collects NeMo RL guidance for post-training
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). Use it to set up
the environment, choose a starting recipe, and understand the settings that are
specific to this model.

> [!IMPORTANT]
> **Early access, not yet validated.** The recipes below are adapted from the
> validated Qwen3.8-Flash-Next 180B recipe, which uses the same architecture
> family. They have not yet been run end to end on Qwen4-35B-A3B in NeMo RL, so
> this page makes no claims about convergence, memory headroom, or step time.

## Support Status

| Stage | Meaning |
| --- | --- |
| **Functionally Ready** | Runnable end-to-end and numerically validated with an initial training run. |
| **Long-Run Convergence Validated** | Trains stably over a full-length run with a healthy, reproducible reward curve. |

Qwen4-35B-A3B has not reached **Functionally Ready** yet.

## What's Supported

| Model | Modality | Training backend | Parallelism | Inference | Precision |
| --- | --- | --- | --- | --- | --- |
| Qwen4-35B-A3B | LLM (text-only path of a multimodal checkpoint) | AutoModel (DTensor) | FSDP2 + EP | vLLM | BF16 |

Notes:

- The checkpoint is a multimodal MoE (`model_type: qwen4_moe`,
  `Qwen4MoeForConditionalGeneration`) with 40 layers, 256 experts (top-8),
  Gated DeltaNet and Qwen Sparse Attention layers in a 3:1 pattern,
  HyperConnections, an N-gram (PLE) embedding table, and a 1-layer MTP module.
- The recipes train and generate on the **text-only path**
  (`hf_config_overrides.language_model_only: true` for AutoModel and
  `vllm_kwargs.language_model_only: true` for vLLM). Image-text RL is not covered.
- The MTP module and speculative decoding are not used.

## Build the Environment

Qwen4-35B-A3B needs an AutoModel and a vLLM that include its support. Both are
open pull requests at the time of writing, so this branch pins them by commit:

- **AutoModel** — [NVIDIA-NeMo/Automodel#5064](https://github.com/NVIDIA-NeMo/Automodel/pull/5064),
  pinned through the AutoModel submodule (`2d86c21`).
- **vLLM** — [vllm-project/vllm#71659](https://github.com/vllm-project/vllm/pull/71659)
  (`[Model] Add Qwen4 MoE`). The PR adds CUDA kernels, so it needs a vLLM built
  from the PR commit rather than a stock nightly. The lock file does not carry
  this pin yet.

```bash
git submodule update --init 3rdparty/Automodel-workspace/Automodel
```

Ray worker virtual environments are cached. After changing either pin, refresh
them, and raise uv's lock timeout on multi-node runs:

```bash
export NRL_FORCE_REBUILD_VENVS=true
export UV_LOCK_TIMEOUT=3600
```

NeMo RL loads the checkpoint config through vLLM's config resolver when the
installed Transformers does not register `qwen4_moe`.

## Get the Weights

The recipes ship with a placeholder checkpoint path. Download
`Qwen/Qwen4-35B-A3B` (BF16) and point the model and tokenizer at it:

```bash
uv run examples/run_grpo.py \
  --config examples/configs/recipes/llm/grpo-qwen4-35b-a3b-dapo-4n4g-automodel.yaml \
  policy.model_name=/path/to/Qwen4-35B-A3B \
  policy.tokenizer.name=/path/to/Qwen4-35B-A3B
```

## Example Recipes

Both recipes are DAPO-style GRPO on DAPO-Math-17K with AIME-2024 validation, on
16 GPUs with AutoModel training (EP16) and colocated vLLM generation (eight
TP2/EP2 replicas). Recipe YAML files under `examples/configs/recipes/` are the
source of truth.

| Layout | Training EP | Rollout TP/EP | `max_new_tokens` | Recipe |
|---|---|---|---|---|
| 4 nodes x 4 GPUs | 16 | 2/2 | 3072 | [`grpo-qwen4-35b-a3b-dapo-4n4g-automodel.yaml`](../../../../examples/configs/recipes/llm/grpo-qwen4-35b-a3b-dapo-4n4g-automodel.yaml) |
| 2 nodes x 8 GPUs | 16 | 2/2 | 3072 | [`grpo-qwen4-35b-a3b-dapo-2n8g-automodel.yaml`](../../../../examples/configs/recipes/llm/grpo-qwen4-35b-a3b-dapo-2n8g-automodel.yaml) |

Settings specific to this model:

- **Optimizer parameter groups.** `optimizer.param_group_overrides` gives the
  N-gram embedding table a 5x learning rate and no weight decay.
- **Refit dtype.** `automodel_cfg.refit_preserve_param_dtype: true` sends tensors
  in the dtype AutoModel exports, so FP32 Gated DeltaNet `A_log` and `dt_bias`
  are not rounded to BF16 before reaching vLLM.
- **N-gram table refit.** The table is owner-sharded across the training ranks
  and is never gathered with `full_tensor()`. Refit broadcasts its checkpoint
  views one at a time so every rollout rank receives the complete key set; keep
  `refit_buffer_size_gb` small.
- **Router aux loss** is disabled (`router_aux_loss_coef: 0.0`).
- **Router replay (R3)** is on, which requires `enable_prefix_caching: true`.
  This combination has not been exercised on Qwen4 yet; if vLLM or the trainer
  rejects it, set `policy.router_replay.enabled: false` and state that in your
  results.
- **Memory.** AutoModel reports about 32 GiB per GPU of parameters, gradients and
  optimizer state on 16 GPUs for full-parameter training. FusedAdam with FP32
  master weights stored as BF16 plus int16 remainders and BF16 moments keeps the
  optimizer state small; `reshard_after_forward: true` is set for the logprob
  passes.

> [!IMPORTANT]
> `max_new_tokens` should equal `max_total_sequence_length -
> data.max_input_seq_length` (4096 - 1024 = 3072). If it is larger, vLLM
> silently caps generation per sample at the remaining context.

## Launch

```bash
export NRL_FORCE_REBUILD_VENVS=true

uv run examples/run_grpo.py \
  --config examples/configs/recipes/llm/grpo-qwen4-35b-a3b-dapo-4n4g-automodel.yaml \
  policy.model_name=/path/to/Qwen4-35B-A3B \
  policy.tokenizer.name=/path/to/Qwen4-35B-A3B
```

On Slurm, keep `cluster.num_nodes` in step with what you request from the
scheduler; a mismatch wedges Ray placement instead of failing cleanly.

## Known Issues

- **Not validated.** No end-to-end run, `gen_kl_error` baseline, or reward curve
  exists yet for this model in NeMo RL.
- **Dependencies are open PRs.** AutoModel#5064 and vLLM#71659 can change before
  they merge; re-run a proxy smoke test when moving either pin.
- **KV cache precision.** The model is trained for an NVFP4 KV cache
  (`--kv-cache-dtype nvfp4` in vLLM's serving recipe). The RL recipes keep the
  default KV cache dtype.
- **Chat template.** Thinking is controlled through `reasoning_effort`, not
  `enable_thinking`; the recipes keep the checkpoint's default chat template.
