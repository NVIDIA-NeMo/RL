<!-- Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved. SPDX-License-Identifier: Apache-2.0 -->

# Flint

The [Flint SingleController recipe](../../../../examples/configs/recipes/llm/grpo-flint-3n4g-automodel-ep2-single-controller.yaml) trains [RecursiveSI/flint](https://huggingface.co/RecursiveSI/flint) on DAPO-Math-17K with GRPO. It targets the 49-layer BF16 checkpoint, not the NVFP4 GGUF variant.

## Run on GB200

Start a [Ray cluster](../../../cluster.md) with four GB200 GPUs per node. Use two nodes for the nightly smoke test or three for the full recipe. One node runs four independent single-GPU vLLM engines with FlashInfer attention. The remaining GPUs train the policy with AutoModel FSDP2, HybridEP (EP2) and Transformer Engine attention.

Run the [three-step smoke test](../../../../examples/configs/recipes/llm/grpo-flint-2n4g-automodel-ep2-single-controller-quick.yaml) from the repository root on the head node:

```bash
uv run examples/run_grpo_single_controller.py \
  --config examples/configs/recipes/llm/grpo-flint-2n4g-automodel-ep2-single-controller-quick.yaml
```

For the 100-step recipe with checkpointing, use `grpo-flint-3n4g-automodel-ep2-single-controller.yaml` in the same directory. To use a shared local checkpoint, pass `policy.model_name=/path/to/flint`.

## Training and refit

The full recipe samples eight responses for each of 32 prompts per optimizer update. The smoke test uses four prompts and disables checkpointing. Both allow up to 1,024 prompt tokens and 3,072 response tokens, with an overlong reward penalty over the last 512 response tokens.

AutoModel keeps the learned attention sinks and output head in FP32 during training. The standard BF16 refit rounds these weights for rollout. The vLLM output projection uses the model's BF16 precision.

The smoke and release tests require a median `train/gen_kl_error` below 0.005 across all steps. They log `train/token_mult_prob_error` for diagnosis only, because a single token with a large log-probability difference can dominate a step's multiplicative error.

The [early-access results](https://github.com/NVIDIA-NeMo/RL/blob/flint-support/docs/guides/models/flint/flint.md) used colocated SGLang generation and a different training topology. They are not validation results for this recipe.
