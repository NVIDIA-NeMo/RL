# Rollout-guided NVFP4 quantization-aware training (TRACE)

TRACE uses rounding information from the rollout to guide fake quantization of routed experts during training. The rollout records the least significant mantissa bit of each FP4 value together with token and block scales for the two expert projections. SingleController carries these records alongside router replay IDs. Megatron separates them before replay and keeps the master weights in BF16.

## Try the public SingleController example

Use Blackwell GPUs with the [per-token NVFP4 environment](../design-docs/te-nvfp4-per-token-rollout.md#singlecontroller). The vLLM worker needs FlashInfer's native `fc2_input_out` argument. The CUDA dependencies for vLLM 0.35.0 include FlashInfer 0.7.6.post1.

The repository's Qwen3 8-node recipe already enables router replay, asynchronous vLLM and per-token NVFP4. Run this two-step smoke test inside the same allocation from the repository root.

```bash
uv run examples/run_grpo_single_controller.py \
  --config examples/configs/recipes/llm/grpo-qwen3-30ba3b-base-8n4g-megatron-te-nvfp4-pertoken-single-controller.yaml \
  ++policy.generation.nvfp4_pertoken_rollout.trace.enabled=true \
  ++policy.megatron_cfg.te_precision_config_file=examples/te_precision/all_bf16_trace_qat.yaml \
  grpo.max_num_steps=2 checkpointing.enabled=false logger.wandb_enabled=false
```

Check the resolved TRACE layer lists, the initial quantized refit and the two training updates. At each prefix-cache reset, the output worker logs `[trace] rollout rows=… missing=… prefix_filled=…` for requests collected since the previous reset. The row count excludes the final token that never ran through the model. Missing rows fall back to round-to-nearest after prefix recovery. These counts measure row availability, which does not establish that every layer used valid guidance.

## Adapt an existing recipe

If your SingleController recipe already uses Megatron, per-token NVFP4 and router replay, append the two policy overrides from the example to your usual driver command. Keep the original dataset, allocation and judge services.

For a BF16 recipe, configure per-token NVFP4 first. See the [per-token recipe](../../examples/configs/recipes/llm/grpo-qwen3-30ba3b-base-8n4g-megatron-te-nvfp4-pertoken.yaml) for the Megatron `fp4_cfg`, worker environment variables and rollout backend. Enable `policy.router_replay.enabled` and `policy.generation.nvfp4_pertoken_rollout.enabled`, then apply the TRACE overrides. For vLLM TP=4, set `policy.generation.vllm_cfg.expert_parallel_size=4`. This setting only affects rollout.

The BF16 Transformer Engine recipe lets the TRACE hooks control fake quantization. By default, `trace.layers=latter_half` guides the latter half of eligible MoE layers. Other eligible layers use round-to-nearest fake quantization. Use `all` or a list of decoder layer indices to change the selection. The BF16 boundary layers remain excluded. When reference log probabilities are needed for KL, the reference model uses round-to-nearest fake quantization without replaying the policy's routes or rounding information.

- Use async vLLM with PP=1, DP=1, one HTTP server and `async_scheduling=false`. Set EP equal to TP when TP exceeds one. Keep `async_rl.recompute_kv_cache_after_weight_updates=true`.
- For NeMo Gym, enable `token_capture.enabled=true` and keep `token_capture.defer_routed_experts_to_policy=false`. Use non-streaming single-output chat calls. Dynamo and generation prefix recovery are unsupported. Direct async generation does not require Gym.
- Use Megatron grouped experts (`TEGroupedMLP` with `moe_grouped_gemm=true`), expert tensor parallelism of one and the all-to-all or HybridEP dispatcher. Disable shared-expert overlap, applying routing probabilities to the input, and capacity padding for all-to-all.

## Prompt coverage

When vLLM reuses a KV prefix it skips the forward pass for those tokens. TRACE can recover guidance from matching prompt records for the same weight version. Each engine's output worker keeps up to 16 GiB of completed prompt row data in host memory, allocated on demand. Allow additional memory for live requests and temporary copies.

KV blocks and prompt records have independent eviction policies. If guidance has expired, training keeps the token and its route and uses round-to-nearest fake quantization for that position. The `missing` counter includes prompt positions and repeated requests. Use it to investigate capture gaps separately from the fraction of loss-bearing tokens affected.

## Streaming replay

With direct Gym capture, TRACE chooses the smallest signed carrier that fits the model's expert IDs and the missing-route sentinel. Reassembly packs each sequence at its actual length.

Megatron scatters guidance by packed token order when a replica spans multiple ranks with PP=1 and either TP=1 or sequence parallelism. The first reusable scoring and training pair compares local guidance against the full column. Later training calls can reuse the preceding scoring batch when all ranks agree on the samples and packing. The cache holds at most one batch with up to 2 GiB of local GPU records per rank. A cache miss fetches the column again.

Set `policy.generation.nvfp4_pertoken_rollout.trace.shard_guidance=false` to use full-column transport without reuse. Other topologies and batches without eligible jagged routes use the regular transport.
