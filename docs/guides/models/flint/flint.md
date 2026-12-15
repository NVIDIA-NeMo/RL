<!-- Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved. SPDX-License-Identifier: Apache-2.0 -->

# Flint

This guide covers post-training [RecursiveSI/flint](https://huggingface.co/RecursiveSI/flint), a 49-layer mixture-of-experts model with 39.8B total parameters and 2.5B active parameters per token.
Use the two-node recipe to check generation, training and weight refit, or the three-node recipe to train with checkpointing.

> [!IMPORTANT]
> **Early access.** The 4K SingleController GRPO recipe completed 100 training steps on GB200 and resumed from the step-100 checkpoint for two more steps.
> The results below are training metrics, not a held-out benchmark or a multi-run convergence study.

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

## Topology & Memory Constraints

- **Training:** EP2 splits the 256 routed experts into 128 per rank in each expert-parallel group. The training pool has four GPUs for the smoke test or eight for the full recipe. Both use activation checkpointing, a microbatch size of one and Transformer Engine `FusedAdam` with BF16 moments and `store_param_remainders: true`.
- **Inference:** Reserve one four-GPU GB200 node for rollout. Each TP1 engine loads the full BF16 model, not just the experts active for a token. The recipes use `gpu_memory_utilization: 0.85`.
- **Checkpoints:** The full recipe saves every ten steps and retains the latest two checkpoints. Use storage shared by all nodes for the model, optimizer and data-plane state. The smoke test disables checkpointing.

## Example Recipes

Both recipes run DAPO-style GRPO on `DAPOMath17K` with asymmetric clipping, truncated importance sampling (`tis`) and an overlong reward penalty over the last 512 response tokens.

| Recipe | Train pool | Inference pool | Prompts × responses per step | Steps |
| --- | --- | --- | --- | --- |
| [Full training](../../../../examples/configs/recipes/llm/grpo-flint-3n4g-automodel-ep2-single-controller.yaml) | 2n4g (EP2) | 1n4g (4 × TP1) | 32 × 8 = 256 | 100 |
| [Nightly smoke](../../../../examples/configs/recipes/llm/grpo-flint-2n4g-automodel-ep2-single-controller-quick.yaml) | 1n4g (EP2) | 1n4g (4 × TP1) | 4 × 8 = 32 | 3 |

The [release test](../../../../tests/test_suites/llm/grpo-flint-3n4g-automodel-ep2-single-controller.sh) runs the full recipe with `grpo.max_num_steps=20` and checks for both policy weights and optimizer state at step 20.

> [!IMPORTANT]
> Keep `policy.generation.max_new_tokens` equal to `policy.max_total_sequence_length - data.max_input_seq_length` (4096 − 1024 = 3072). Otherwise, a longer response budget can cause vLLM to cap generation differently depending on prompt length.

## Launch

Start a [Ray cluster](../../../cluster.md) with four GB200 GPUs per node. On Slurm, match the allocation to `cluster.num_nodes`. Run the command from the repository root on the head node.

For full training on three nodes:

```bash
uv run examples/run_grpo_single_controller.py \
  --config examples/configs/recipes/llm/grpo-flint-3n4g-automodel-ep2-single-controller.yaml
```

For a three-step smoke test on two nodes:

```bash
uv run examples/run_grpo_single_controller.py \
  --config examples/configs/recipes/llm/grpo-flint-2n4g-automodel-ep2-single-controller-quick.yaml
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

| Training metric | Steps 1–10 (mean) | Steps 91–100 (mean) |
| --- | ---: | ---: |
| Unfiltered reward | 0.244 | 0.675 |
| Shaped reward | −1.291 | +0.134 |
| Generated tokens per sample | 2,770 | 1,404 |
| Generation KL error | 0.002163 | 0.002527 |

### Nightly and release checks

The [nightly smoke test](../../../../tests/test_suites/llm/grpo-flint-2n4g-automodel-ep2-single-controller-quick.sh) completed in 6m30s. For release coverage, the same eight metric checks were replayed on steps 1–20 of the full run. The logs confirm that the asynchronous policy and optimizer saves completed at step 20. This was not a separate 20-step release job.

| Validation | Metric checks | Median `train/gen_kl_error` | Maximum weight-version lag |
| --- | --- | ---: | ---: |
| Nightly (3 steps) | 8/8 passed | 0.002310 | 0 |
| Release (20-step replay) | 8/8 passed | 0.002199 | 0 |

### Checkpoint save and resume

The full run saved an asynchronous distributed checkpoint at step 100. A separate job restored the policy, optimizer and scheduler, trained through step 102 and saved another checkpoint. Generation KL error was 0.002844 at step 101 and 0.002554 at step 102.
The resume job failed a post-training `token_mult_prob_error` check used at the time, after the checkpoint had been saved.

## Known Issues

- **Per-token differences:** The BF16 rollout path does not preserve the training head and sinks in FP32. A single token can dominate `train/token_mult_prob_error`, which reached or exceeded 1.1 on 31 of 100 steps. Both tests log this diagnostic and require finite `train/gen_kl_error` values with a median below 0.005. This check does not establish per-token parity.
- **Validation scope:** Only the 4K BF16 SingleController configuration was tested. Online validation is disabled (`grpo.val_period: 0`). The [early-access SGLang results](https://github.com/NVIDIA-NeMo/RL/blob/flint-support/docs/guides/models/flint/flint.md) use a different training and generation topology.
