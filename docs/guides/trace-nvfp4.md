# Rollout-guided NVFP4 quantization-aware training (TRACE)

TRACE uses scales and rounding decisions recorded during vLLM rollout to guide NVFP4 fake quantization of routed experts during training. Megatron keeps the master weights in BF16.

## Enable TRACE in SingleController

If your [per-token NVFP4 recipe](../design-docs/te-nvfp4-per-token-rollout.md#singlecontroller) uses Megatron and router replay, add the two `++policy` overrides below to your SingleController command. The BF16 Transformer Engine recipe lets TRACE handle fake quantization.

To try the Qwen3 example, run this two-step check from the repository root on 8 nodes with 4 Blackwell GPUs each.

```bash
uv run examples/run_grpo_single_controller.py \
  --config examples/configs/recipes/llm/grpo-qwen3-30ba3b-base-8n4g-megatron-te-nvfp4-pertoken-single-controller.yaml \
  ++policy.generation.nvfp4_pertoken_rollout.trace.enabled=true \
  ++policy.megatron_cfg.te_precision_config_file=examples/te_precision/all_bf16_trace_qat.yaml \
  grpo.max_num_steps=2 checkpointing.enabled=false logger.wandb_enabled=false
```

Check the vLLM logs for `[trace] rollout capture active`. In the trainer logs, `[trace] QAT fake quantization on … MoE layers, rollout guidance on …` reports the layer counts. Confirm that both training steps complete.

**Starting from BF16?** Before adding the two overrides, apply the [NVFP4 recipe settings](../../examples/configs/recipes/llm/grpo-qwen3-30ba3b-base-8n4g-megatron-te-nvfp4-pertoken.yaml) for `fp4_cfg`, worker environment variables and the rollout backend. Enable `policy.router_replay.enabled` and `policy.generation.nvfp4_pertoken_rollout.enabled`.

## Requirements and limitations

| Component | Required settings |
| --- | --- |
| vLLM | Use `async_engine=true`, `async_scheduling=false`, PP=1, DP=1 and one HTTP server. When TP exceeds 1, set rollout EP equal to TP. Keep `async_rl.recompute_kv_cache_after_weight_updates=true`. |
| Hardware and kernels | Use Blackwell GPUs and FlashInfer with native `fc2_input_out` support. The vLLM 0.35.0 environment includes FlashInfer 0.7.6.post1. |
| NeMo Gym (optional) | Set `token_capture.enabled=true` and `token_capture.defer_routed_experts_to_policy=false`. Use non-streaming chat with `n=1`. Dynamo and generation prefix recovery are unsupported. |
| Megatron | Use `TEGroupedMLP` with `moe_grouped_gemm=true`, `expert_tensor_parallel_size=1` and all-to-all or HybridEP dispatch. Disable `moe_shared_expert_overlap` and `moe_apply_probs_on_input`. For all-to-all, disable `moe_pad_expert_input_to_capacity`. |

By default (`trace.layers=latter_half`), TRACE guides the latter half of the NVFP4 MoE layers and rounds to nearest in the others. To change the selection, set `policy.generation.nvfp4_pertoken_rollout.trace.layers` to `all` or a list of decoder layer indices. BF16 boundary layers remain excluded.

### Memory and missing records

Each vLLM engine can cache up to 16 GiB of prompt records in host memory. The trainer can cache up to 2 GiB of guidance per GPU rank.

If vLLM reuses a KV prefix after its TRACE records expire, the trainer keeps the tokens and their routes and rounds to nearest for those positions. The `missing` counter in the rollout log counts rows without guidance, including prompt tokens.
