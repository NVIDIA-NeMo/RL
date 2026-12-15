# Rollout-guided NVFP4 quantization-aware training (TRACE)

TRACE uses scales and rounding decisions from vLLM rollout to guide NVFP4 fake quantization of routed experts during training.

## Enable TRACE in SingleController

For [per-token NVFP4](../design-docs/te-nvfp4-per-token-rollout.md#singlecontroller) with Megatron and router replay, add the two `++policy` lines below to your launch command. The BF16 precision file lets TRACE handle fake quantization.

Run this Qwen3 example from the repository root for two steps on 8 nodes with 4 Blackwell GPUs each.

```bash
uv run examples/run_grpo_single_controller.py \
  --config examples/configs/recipes/llm/grpo-qwen3-30ba3b-base-8n4g-megatron-te-nvfp4-pertoken-single-controller.yaml \
  ++policy.generation.nvfp4_pertoken_rollout.trace.enabled=true \
  ++policy.megatron_cfg.te_precision_config_file=examples/te_precision/all_bf16_trace_qat.yaml \
  grpo.max_num_steps=2 checkpointing.enabled=false logger.wandb_enabled=false
```

Check for `[trace] rollout capture active` in the vLLM logs. The trainer should report `rollout guidance on` followed by a nonzero layer count.

**Starting from BF16?** First configure `fp4_cfg`, worker environment variables and the rollout backend as in the [per-token NVFP4 recipe](../../examples/configs/recipes/llm/grpo-qwen3-30ba3b-base-8n4g-megatron-te-nvfp4-pertoken.yaml). Enable `policy.router_replay.enabled` and `policy.generation.nvfp4_pertoken_rollout.enabled` before applying the two overrides.

## Requirements and limitations

### vLLM rollout

**Each vLLM engine requires PP=1 and internal DP=1.** You can run multiple independent engines. Megatron training has separate parallelism settings.

- Set rollout EP equal to rollout TP.
- Set `vllm_cfg.async_engine=true`. Leave `vllm_kwargs.async_scheduling` unset or set it to `false`.
- Keep `async_rl.recompute_kv_cache_after_weight_updates=true`.
- Use Blackwell GPUs and FlashInfer with native `fc2_input_out` support (included with vLLM 0.35.0 in this branch).

### Megatron training

- Use `TEGroupedMLP` with `moe_grouped_gemm=true` and `expert_tensor_parallel_size=1`.
- Use HybridEP or all-to-all dispatch. For all-to-all, disable `moe_pad_expert_input_to_capacity`.
- Disable `moe_shared_expert_overlap` and `moe_apply_probs_on_input`.

### If you use NeMo Gym

- Use one HTTP server per engine and non-streaming chat requests with `n=1`.
- Set `token_capture.enabled=true` and `token_capture.defer_routed_experts_to_policy=false`.
- TRACE does not support Dynamo or `rollout_recovery.target_level=prefix`.

## Defaults and memory

**Layers.** All NVFP4 MoE layers use fake quantization. `policy.generation.nvfp4_pertoken_rollout.trace.layers` selects which receive rollout guidance. It accepts `latter_half` (default), `all` or a list of decoder layer indices. BF16 boundary layers stay excluded.

**TRACE cache limits.** Up to 16 GiB of host memory per vLLM engine for prompt records and 2 GiB of GPU memory per training rank for guidance.

**Missing records.** If a KV prefix outlasts its TRACE records, the trainer keeps the tokens and routes and rounds to nearest for those positions. The `missing` count includes prompt tokens.
