---
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved. SPDX-License-Identifier: Apache-2.0
title: "Flint 4K GRPO"
---
This guide covers post-training [RecursiveSI/flint](https://huggingface.co/RecursiveSI/flint), a 49-layer mixture-of-experts model with 39.8B total parameters and 2.5B active parameters per token.
Use it to launch 4K GRPO training on three GB200 nodes and review the reference results.

> [!IMPORTANT]
> **Early access.** Flint runs end-to-end on SingleController with AutoModel training and disaggregated vLLM inference.
> The 4K GRPO recipe has been validated through 100 training steps and offline AIME-2024 evaluation.

## Support Status

| Stage | Meaning |
| --- | --- |
| **Functionally Ready** | Runnable end-to-end and numerically validated with an initial training run. |
| **Long-Run Convergence Validated** | Trains stably over a full-length run with a healthy, reproducible reward curve. |

Flint is **Functionally Ready** at a 4K context length.

## What's Supported

| Model | Modality | Runtime | Training backend | Parallelism | Inference | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| `RecursiveSI/flint` | Text | SingleController | AutoModel (FSDP2 + EP) | TP1 / CP1 / EP2 | Disaggregated async vLLM (4 × TP1) | BF16 |

- **Training** uses Transformer Engine attention, HybridEP token dispatch and PyTorch grouped GEMMs (`experts: torch_mm`). The residual stream, learned attention sinks and output head use FP32.
- **Inference** runs four independent single-GPU vLLM engines with FlashInfer attention and the `flashinfer_trtllm` MoE backend.
- **Weight refit** transfers BF16 weights to the rollout engines. The default full-batch sampler uses `max_lookahead_versions: 0`, so each training batch comes from the current policy version.

## Example Recipes

The recipe runs DAPO-style GRPO on `DAPOMath17K` with asymmetric clipping, truncated importance sampling (`tis`) and an overlong reward penalty over the last 512 response tokens.
Each update samples eight responses for each of 32 prompts, with up to 1,024 prompt tokens and 3,072 response tokens.

| Validated seq | Train pool | Inference pool | `max_new_tokens` | Recipe |
| --- | --- | --- | --- | --- |
| 4096 | 2n4g (EP2) | 1n4g (4 × TP1) | 3072 | [Full training](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/recipes/llm/grpo-flint-3n4g-automodel-ep2-single-controller.yaml) |

## Launch

Start a [Ray cluster](/environment-start/cluster) with three nodes of four GB200 GPUs each. Run the command from the repository root on the head node:

```bash
uv run examples/run_grpo_single_controller.py \
  --config examples/configs/recipes/llm/grpo-flint-3n4g-automodel-ep2-single-controller.yaml
```

To use a pre-downloaded BF16 Hugging Face checkpoint, point both the model and tokenizer at the shared directory:

```bash
uv run examples/run_grpo_single_controller.py \
  --config examples/configs/recipes/llm/grpo-flint-3n4g-automodel-ep2-single-controller.yaml \
  policy.model_name=/path/to/flint \
  policy.tokenizer.name=/path/to/flint
```

## Reference Results

### Training curves (100 steps, 4K context)

The three-node run completed 100 steps in 3h04m31s. Median step time was 102.5 s, including a median of 5.86 s for weight synchronization. Maximum weight-version lag was zero at every step.
Thin lines show per-step values and bold lines show an exponential moving average with `alpha=0.15`.

![Flint 4K GRPO training over 100 steps: unfiltered reward, generated tokens per sample, approximate entropy, training loss, generation KL error and shaped reward](../../../assets/flint/flint-4k-grpo-sc-training-curves.png)

### Offline AIME-2024 evaluation (4K context)

We consolidated the step-100 checkpoint with AutoModel's `tools/offline_hf_consolidation.py` and evaluated it alongside the base model on [BytedTsinghua-SIA/AIME-2024](https://huggingface.co/datasets/BytedTsinghua-SIA/AIME-2024).
Both models used the Flint chat template, BF16 vLLM inference, `max_model_len=4096`, `max_tokens=3072` and `dapo_math_verify`.

For each of the 30 problems, we sampled 32 responses (`temperature=1.0`, `top_p=1.0`) and generated one greedy response (`temperature=0`). The same sampling seeds were used for both models. Length and truncation statistics cover the 960 sampled responses per model.

| Metric | Base (step 0) | Full training (step 100) |
| --- | ---: | ---: |
| AIME-2024 avg@32 | 16.35% (157/960) | **51.35%** (493/960) |
| AIME-2024 pass@32 | 33.33% (10/30) | **80.00%** (24/30) |
| AIME-2024 greedy | 26.67% (8/30) | **40.00%** (12/30) |
| Mean generated tokens | 2,898 | **1,909** |
| Truncation rate | 84.06% (807/960) | **32.81%** (315/960) |

## Known Issues

- **Context length:** The Flint SingleController recipe has only been tested with a 4K context window (4,096 tokens).
