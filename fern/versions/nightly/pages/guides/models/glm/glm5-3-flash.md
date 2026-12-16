---
title: "GLM-5.3-Flash"
---
This guide describes text-only GRPO training of GLM-5.3-Flash with the AutoModel training backend, non-colocated FP8 vLLM generation, and the SingleController runtime.

> [!IMPORTANT]
> **Status: Functionally Ready.** The reference recipe has been validated with a 20-step full-batch SingleController run on 30 H100 nodes, and its 10-step functional test is registered in [`release.txt`](https://github.com/NVIDIA-NeMo/RL/blob/main/tests/test_suites/release.txt). Long-run convergence has not been established; see [Known Limitations](#known-limitations) for precision alignment and validation coverage.

## Support Status

| Model | Training backend | Validated training parallelism | Generation backend | Runtime | Status |
| --- | --- | --- | --- | --- | --- |
| `zai-org/GLM-5.3-Flash` | AutoModel | TP1 + CP1 + EP72 (FSDP2) | vLLM with TP16 + EP1 (FP8) | SingleController (full-batch) | Functionally Ready |

## Validated Scope

- **Model**: `zai-org/GLM-5.3-Flash`.
- **Algorithm**: GRPO on `DAPOMath17K` through the [SingleController](/guides/single-controller) full-batch path.
- **Training backend**: AutoModel with BF16 training, activation checkpointing, SDPA attention, Transformer Engine linear layers, and the HybridEP expert dispatcher.
- **Training parallelism**: TP1, CP1, and EP72 across 18 nodes (144 GPUs).
- **Generation backend**: Non-colocated async vLLM with TP16, EP1, FP8 weights, and eager execution across 12 nodes (96 GPUs, six replicas).
- **Sequence length**: Up to 2,048 prompt tokens plus up to 2,048 response tokens, for a maximum total sequence length of 4,096.
- **Reference allocation**: 30 nodes with 8 H100 GPUs per node.
- **Modality**: Text-only generation (`policy.generation.vllm_kwargs.language_model_only: true`) with frozen vision and audio towers.
- **MTP**: Disabled by setting `policy.hf_config_overrides.text_config.num_mtp_modules: 0`.

Recipe YAML files under `examples/configs/recipes/` are the source of truth for resource, parallelism, dataset, and checkpointing settings.

## How to Run

### 1. Prepare the Environment

Use an environment built from the NeMo RL checkout and lockfile containing GLM-5.3-Flash support in AutoModel and vLLM, Transformer Engine, and multi-node HybridEP. See the [installation guide](/about/installation) and [Dependency Management](/design-docs/dependency-management) for container and setup details.

Set `HF_HOME` to a shared cache visible from every node:

```bash
export HF_HOME=<path-to-shared-huggingface-cache>
export WANDB_API_KEY=<your-wandb-api-key>
```

The reference recipe enables W&B logging. If W&B is not configured, pass `logger.wandb_enabled=false` when launching.

### 2. Choose the Reference Recipe

| Model | Algorithm | Backend | Scale | Recipe |
| --- | --- | --- | --- | --- |
| GLM-5.3-Flash | GRPO (SingleController) | AutoModel | 30n8g | [`grpo-glm-5.3-flash-30n8g-automodel-ep72-single-controller-full-batch.yaml`](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/recipes/llm/grpo-glm-5.3-flash-30n8g-automodel-ep72-single-controller-full-batch.yaml) |

The associated [`grpo-glm-5.3-flash-30n8g-automodel-ep72-single-controller-full-batch.sh`](https://github.com/NVIDIA-NeMo/RL/blob/main/tests/test_suites/llm/grpo-glm-5.3-flash-30n8g-automodel-ep72-single-controller-full-batch.sh) test runs 10 training steps and is registered in [`release.txt`](https://github.com/NVIDIA-NeMo/RL/blob/main/tests/test_suites/release.txt).

### 3. Launch

From the repository root in a 30-node allocation with 8 H100 GPUs per node, launch the SingleController GRPO entry point:

```bash
uv run examples/run_grpo_single_controller.py \
  --config examples/configs/recipes/llm/grpo-glm-5.3-flash-30n8g-automodel-ep72-single-controller-full-batch.yaml
```

See the [SingleController guide](/guides/single-controller) and [Cluster Setup](/environment-start/cluster) for runtime and multi-node launch details. Before changing the node count, review `policy.automodel_cfg.expert_parallel_size`, `policy.generation.vllm_cfg.tensor_parallel_size`, and `policy.generation.colocated.resources.num_nodes` instead of changing `cluster.num_nodes` alone.

## Important Recipe Settings

- `policy.dequantize_base_checkpoint: true` dequantizes the FP8 checkpoint into BF16 weights for training.
- `policy.automodel_cfg.moe_parallelizer.reshard_after_forward: true` reshards expert weights after each forward pass to avoid backward-pass OOMs across 42 MoE layers.
- `policy.make_sequence_length_divisible_by: 1024` aligns forward batches for the HybridEP dispatcher.
- The optimizer is Transformer Engine `FusedAdam` with `master_weights: true`, `store_param_remainders: true`, and BF16 moments; `policy.offload_optimizer_for_logprob: true` offloads optimizer states during log-probability computation.
- `async_rl.generation_fleet_health.refit_timeout_s: 900.0` accommodates full-parameter NCCL weight broadcast across 240 GPUs (~260–300s per step).

## Reference Training Curves

The following curves show raw step-level metrics from a 20-step run of the reference 30-node H100 SingleController recipe (`train/reward` reaches `0.45` at step 20, matching the colocated V1 `grpo_train` baseline over the same horizon).

![GLM-5.3-Flash AutoModel SingleController GRPO training reward, mean response length, loss, generation KL error, approximate entropy, and gradient norm across 20 steps](../../../assets/glm/glm-5.3-flash-sc-grpo-20steps.png)

## Known Limitations

- Only text-only GRPO with frozen vision and audio towers is covered; multimodal training and generation have not been validated.
- Training uses dequantized BF16 weights while vLLM generation uses FP8 weights, producing a baseline `train/gen_kl_error` around `0.010`. Training-side quantization-aware training (QAT) is not enabled in this recipe; for extended QAT precision alignment details, see the [`jqizhang/glm-5.3-flash-support` guide](https://github.com/NVIDIA-NeMo/RL/blob/jqizhang/glm-5.3-flash-support/docs/guides/models/glm/glm5-3-flash.md).
- Online validation, sequence packing, dynamic batching, Context Parallelism, Pipeline Parallelism, MTP, and colocated execution are outside the validated AutoModel SingleController scope.
- Long-run convergence has not been established beyond the 20-step functional validation.
