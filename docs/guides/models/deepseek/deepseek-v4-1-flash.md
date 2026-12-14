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

Check that the initial and post-update refits complete and that `train/gen_kl_error` stays finite without a large step-two jump. Compare against the same slice, not the full model.

## Full-model smoke test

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

The Engram embeddings are trainable by default. To freeze only those tables, append this argument to the command:

```bash
"policy.automodel_cfg.automodel_kwargs.freeze_config.freeze_modules=[{glob: 'model.layers.*.engram.embed'}]"
```

Both modes send logical embedding rows on every refit. Freezing excludes the embeddings from optimizer updates, but vLLM still needs their rows to initialize its dummy-loaded tables. The Engram projections and normalization weights remain trainable.
