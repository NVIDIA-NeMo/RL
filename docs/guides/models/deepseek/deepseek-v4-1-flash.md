<!--
Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# DeepSeek V4.1 Flash

**Validation pending.** The [SingleController GRPO recipe](../../../../examples/configs/recipes/llm/grpo-deepseek-v4.1-flash-18n4g-automodel-ep64-single-controller.yaml) targets text-only training of [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) on `DAPOMath17K`.
Use the AutoModel submodule and vLLM version pinned by this NeMo RL checkout.

On GB200, the vLLM 0.33 CuTeDSL gather requires a 32-byte-aligned KV cache stride. For builds that compute the stride in `vllm/models/deepseek_v41/attention.py` from only the SWA and compressed token sizes, include `32` as a third argument to `math.lcm` before starting the workers. The recipe selects `FLASHMLA_SPARSE_DSV41` for BF16 projections.

## Validate a proxy first

Use a slice of the released checkpoint with the original tokenizer, both Engram layers and the attention layers that produce and reuse shared state.
For example, keep layers 0–3, 14–15, 20–21, 24–25 and 28–29, remap the layer references, reduce the routed experts to 32 and resize the n-gram tables consistently with their hash configuration.
Verify AutoModel forward/backward and vLLM prefill/decode independently before running the two-step SC check.

For this slice on two eight-GPU nodes, set `DS41_SLICE_CHECKPOINT` to the shared checkpoint directory. One node trains with EP8 and one serves with TP8/EP8:

```bash
uv run examples/run_grpo_single_controller.py \
  --config examples/configs/recipes/llm/grpo-deepseek-v4.1-flash-18n4g-automodel-ep64-single-controller.yaml \
  policy.model_name="${DS41_SLICE_CHECKPOINT:?Set the slice checkpoint directory}" \
  cluster.num_nodes=2 cluster.gpus_per_node=8 cluster.segment_size=1 \
  policy.automodel_cfg.expert_parallel_size=8 \
  policy.generation.colocated.resources.num_nodes=1 \
  policy.generation.colocated.resources.gpus_per_node=8 \
  grpo.num_prompts_per_step=2 grpo.num_generations_per_prompt=4 grpo.max_num_steps=2
```

Check that both steps run without a skipped update and that the initial and post-update refits complete. The slice is a functional test, not an accuracy baseline.

## Attention LoRA on the full model

The [LoRA recipe](../../../../examples/configs/recipes/llm/grpo-deepseek-v4.1-flash-6n4g-automodel-ep16-lora-single-controller.yaml) targets six four-GPU GB200 nodes: four train with EP16 and two run asynchronous vLLM with TP8/EP8. It trains rank-16 adapters on `attn.wq_a`, `attn.wq_b`, `attn.wkv` and `attn.wo_b` only. The base model, including the experts and Engram tables, stays frozen.

Each step streams two batches of 96 completions (12 prompts × 8) with one version of lookahead. Merged refit still transfers full weights to vLLM. A training checkpoint stores the adapters and training state; keep the original base checkpoint available for resume.

```bash
uv run examples/run_grpo_single_controller.py \
  --config examples/configs/recipes/llm/grpo-deepseek-v4.1-flash-6n4g-automodel-ep16-lora-single-controller.yaml \
  grpo.max_num_steps=2 checkpointing.enabled=true checkpointing.save_period=2 \
  checkpointing.checkpoint_dir="${DS41_LORA_CHECKPOINT_DIR:?Set a shared checkpoint directory}"
```

To test resume, repeat the command with the same directory and `grpo.max_num_steps=4`.

For the LoRA proxy check on four GB200 nodes (two training, two rollout), append these overrides to both commands and use a separate checkpoint directory:

```bash
  policy.model_name="${DS41_SLICE_CHECKPOINT:?Set the slice checkpoint directory}" \
  cluster.num_nodes=4 cluster.segment_size=2 policy.automodel_cfg.expert_parallel_size=8 \
  grpo.num_prompts_per_step=2 async_rl.min_groups_for_streaming_train=1 \
  async_rl.max_groups_for_streaming_train=1 async_rl.max_buffered_rollouts=4
```

## Full-parameter smoke test

Allocate 18 GB200 nodes with four GPUs each. The [three-step driver](../../../../tests/test_suites/llm/grpo-deepseek-v4.1-flash-18n4g-automodel-ep64-single-controller.sh) requests one NVL72 domain:

- **Training:** 16 nodes, AutoModel FSDP2 with TP1, CP1 and HybridEP EP64. Transformer Engine FusedAdam uses FP32 master weights with parameter remainders and BF16 moments.
- **Generation:** two dedicated nodes, one asynchronous vLLM replica with TP8 and EP8. vLLM starts with dummy weights and receives BF16 weights through refit, with native MXFP8 storage for the Engram tables.

Each update uses a full batch of eight prompts with eight completions each, with zero policy-version lag. The 3,072-token context allows up to 1,024 prompt tokens and 2,048 response tokens.
Router replay (R3), the reference-policy KL penalty, online evaluation, checkpoint saving and training CPU offload are disabled.

From the repository root on the allocated cluster, run:

```bash
uv run examples/run_grpo_single_controller.py \
  --config examples/configs/recipes/llm/grpo-deepseek-v4.1-flash-18n4g-automodel-ep64-single-controller.yaml \
  grpo.max_num_steps=3
```

The driver checks for finite loss, gradient norm and generation KL error at every step, plus zero lag. Generation KL compares rollout and recomputed log probabilities; it does not require a reference policy.

## Freeze the Engram tables

The full-parameter recipe trains the Engram embeddings by default. To freeze only those tables, append this argument to the command:

```bash
"policy.automodel_cfg.automodel_kwargs.freeze_config.freeze_modules=[{glob: 'model.layers.*.engram.embed'}]"
```

Both modes send logical embedding rows on every refit. Freezing excludes the embeddings from optimizer updates, but vLLM still needs their rows to initialize its dummy-loaded tables. The Engram projections and normalization weights remain trainable.
