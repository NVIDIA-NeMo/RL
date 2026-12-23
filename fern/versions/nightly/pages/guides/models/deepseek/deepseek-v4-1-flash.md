---
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved. SPDX-License-Identifier: Apache-2.0
title: "DeepSeek V4.1 Flash"
---
Train [DeepSeek V4.1 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) on DAPOMath17K with text-only SingleController GRPO and expert LoRA.

## Example recipe

The [eight-node MoE LoRA recipe](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/recipes/llm/grpo-deepseek-v4.1-flash-8n4g-automodel-ep24-lora-single-controller.yaml) uses 32 GB200 GPUs.

| Pool | Nodes | Configuration |
| --- | --- | --- |
| Training | 6 × 4 GPUs | AutoModel FSDP2, HybridEP with EP24, TP1, CP1 |
| Rollout | 2 × 4 GPUs | One asynchronous vLLM replica with TP8 and EP8 |

Keep all 24 training GPUs in one NVLink domain. Each step samples eight responses per prompt for 24 prompts, with up to 1,024 prompt tokens and 2,048 response tokens. Training streams two groups of 96 completions per step and allows one version of lookahead.

The recipe trains `*.ffn.experts` and `*.ffn.shared_experts.*_proj` at a learning rate of `1e-5` with LoRA alpha 32. Shared experts use rank 24. With six active routed experts per token, `moe_rank_scaling: true` divides 24 by six to give rank 4 per routed expert. Attention and Engram stay frozen.

Merged refit sends the full policy to vLLM. The rollout engine loads BF16 projections and experts, then quantizes locally owned Engram rows to MXFP8. The initial refit populates the frozen tables because vLLM starts with dummy weights.

## Launch

Start a [Ray cluster](/environment-start/cluster) with four GPUs per node and run the following command on the head node.

```bash
uv run examples/run_single_controller.py \
  --config examples/configs/recipes/llm/grpo-deepseek-v4.1-flash-8n4g-automodel-ep24-lora-single-controller.yaml \
  grpo.max_num_steps=100 checkpointing.enabled=true checkpointing.save_period=10 \
  checkpointing.checkpoint_dir="${DS41_LORA_CHECKPOINT_DIR:?Set a shared checkpoint directory}"
```

Keep the original base checkpoint available when resuming. Checkpoints contain the LoRA adapters and training state. To continue training, reuse the checkpoint directory and increase `grpo.max_num_steps`.

## Reference results

An earlier GB200 run resumed from step 67 and reached step 100. It used vLLM 0.33 with a local 32-byte KV cache stride alignment fix for CuTeDSL and a chunked expert merge. The current recipe uses the repository's pinned vLLM and AutoModel's merged refit path. GPU validation of this combination is pending.

Offline AIME 2024 evaluation used all 30 problems, eight fixed-seed samples per problem, non-thinking mode, temperature 1, top-p 1, and a 2,048-token response limit. Avg@8 is the fraction of all 240 samples accepted by the DAPO math verifier.

| Checkpoint | Correct samples | Avg@8 | Truncated samples |
| --- | --- | --- | --- |
| Base | 98 | 40.83% | 133 |
| Step 67 | 132 | 55.00% | 88 |
| Step 100 | 148 | 61.67% | 54 |
