# MiniMax-M3.1-Flash

This guide describes text-only GRPO training of [`MiniMaxAI/MiniMax-M3.1-Flash`](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) with the AutoModel training backend, non-colocated BF16 vLLM generation, and the [SingleController](../../single-controller.md) runtime.

> [!IMPORTANT]
> **Status: Functionally Ready.** The reference recipe has been validated through step 100 on 32 H100 nodes using the SingleController full-batch runtime, and its 5-step smoke test is registered in [`release.txt`](../../../../tests/test_suites/release.txt). Long-run convergence has not been established; see [Known Limitations](#known-limitations) for validation coverage.

## Support Status

| Model | Training backend | Validated training parallelism | Generation backend | Runtime | Status |
| --- | --- | --- | --- | --- | --- |
| `MiniMaxAI/MiniMax-M3.1-Flash` | AutoModel | TP1 + CP1 + EP128 (FSDP2) | vLLM with TP16 + EP16 (BF16) | SingleController (full-batch) | Functionally Ready |

## Validated Scope

- **Model**: `MiniMaxAI/MiniMax-M3.1-Flash` (60 layers, text-only generation with frozen vision and audio towers).
- **Algorithm**: Full-batch GRPO on `DAPOMath17K` with `in_order` sampling (`max_lookahead_versions: 0`) and global batch size 512 (32 prompts × 16 generations).
- **Training**: AutoModel BF16 training (dequantized on load from the mixed MXFP8/NVFP4 base checkpoint) across 16 nodes (128 H100 GPUs) with `TP=1, CP=1, EP=128`, activation checkpointing, SDPA attention, Transformer Engine linears, and the HybridEP expert dispatcher.
- **Generation**: Non-colocated async vLLM across 16 nodes (128 H100 GPUs, 8 replicas) with `TP=16, EP=16`, BF16 weights, and eager execution.
- **Sequence length**: Up to 2,048 prompt tokens and 2,048 generated tokens (`max_total_sequence_length: 4096`).
- **MTP**: Disabled (`policy.hf_config_overrides.text_config.num_mtp_modules: 0`).

Recipe YAML files under `examples/configs/recipes/` are the source of truth for resource, parallelism, dataset, and checkpointing settings.

## Reference Recipe and Launch

| Model | Algorithm | Backend | Scale | Recipe |
| --- | --- | --- | --- | --- |
| MiniMax-M3.1-Flash | GRPO (SingleController) | AutoModel | 32n8g | [`grpo-minimax-m3-1-32n8g-automodel-ep128-single-controller-full-batch.yaml`](../../../../examples/configs/recipes/llm/grpo-minimax-m3-1-32n8g-automodel-ep128-single-controller-full-batch.yaml) |

Use the standard NeMo RL environment described in the [installation guide](../../../about/installation.md) and [Dependency Management](../../../design-docs/dependency-management.md). Set `HF_HOME` to a shared cache visible from every node, and launch from a 32-node (8 H100 GPUs per node) allocation:

```bash
export HF_HOME=<path-to-shared-huggingface-cache>
export WANDB_API_KEY=<your-wandb-api-key>  # or pass logger.wandb_enabled=false

uv run examples/run_grpo_single_controller.py \
  --config examples/configs/recipes/llm/grpo-minimax-m3-1-32n8g-automodel-ep128-single-controller-full-batch.yaml
```

See the [SingleController guide](../../single-controller.md) and [Cluster Setup](../../../cluster.md) for multi-node launch and checkpoint recovery details. Before changing the node count, update `policy.automodel_cfg.expert_parallel_size`, `policy.generation.vllm_cfg.{tensor_parallel_size,expert_parallel_size}`, and `policy.generation.colocated.resources.num_nodes` together with `cluster.num_nodes`.

## Key Recipe Settings

- `policy.hf_config_overrides.quantization_config: null` makes vLLM allocate BF16 weights for refit, while AutoModel still dequantizes the mixed MXFP8/NVFP4 base checkpoint from `config.json` into BF16 training weights.
- `policy.automodel_cfg.moe_parallelizer.reshard_after_forward: true` reshards expert parameters after each forward pass to fit full-parameter BF16 training at `CP=1, EP=128`.
- `policy.make_sequence_length_divisible_by: 128` aligns padded forward batches with the 128-token sparse-attention block size and HybridEP's chunk granularity.
- Transformer Engine `FusedAdam` runs with `master_weights: true`, `store_param_remainders: true`, and BF16 moments, paired with `policy.offload_optimizer_for_logprob: true`.
- `async_rl.generation_fleet_health.refit_timeout_s: 900.0` accommodates the ~330 s full-parameter BF16 NCCL weight broadcast across 256 GPUs (above the 300 s default).
- `policy.generation.vllm_kwargs.language_model_only: true` and `freeze_config` restrict generation and training to the text backbone.

## Reference Training Curves

The EMA-smoothed curves below were produced by running [`grpo-minimax-m3-1-32n8g-automodel-ep128-single-controller-full-batch.yaml`](../../../../examples/configs/recipes/llm/grpo-minimax-m3-1-32n8g-automodel-ep128-single-controller-full-batch.yaml) for 100 steps on 32 H100 nodes (256 GPUs) across chained Slurm jobs resuming from checkpoints at steps 21, 43, 64, and 85. Over 100 steps:

- `train/reward` increases from `0.505` (steps 1–10 mean) to `0.727` (steps 91–100 mean), while `train/mean_gen_tokens_per_sample` decreases from `1,565` to `1,052`.
- Train/inference numerical alignment stays tight throughout: `train/gen_kl_error` averages `0.0025` (`0.0019`–`0.0036`), median `train/token_mult_prob_error` is `1.033`, `train/grad_norm` stays within `0.06`–`0.18`, and `train/weight_version_lag_max` remains `0` at every step.

![MiniMax-M3.1-Flash SingleController GRPO curves over 100 steps: train/reward, train/mean_gen_tokens_per_sample, train/loss, train/gen_kl_error, train/grad_norm, and train/approx_entropy](../../../assets/minimax/minimax-m3.1-grpo-100steps.png)

## Known Limitations

- Only text-only GRPO with frozen vision and audio towers is covered; multimodal training and generation have not been validated.
- Sequences beyond `max_total_sequence_length: 4096` and quantized rollout generation (`precision: fp8`) have not been validated.
- Online validation (`val_period > 0`), sequence packing, dynamic batching, Context Parallelism (`context_parallel_size > 1`), Pipeline Parallelism, MTP, and colocated execution are outside the validated AutoModel SingleController scope.
- Long-run convergence beyond 100 steps has not been established.
