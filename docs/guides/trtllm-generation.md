# TensorRT-LLM Generation Backend

NeMo RL integrates [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) (`AsyncLLM` with the PyTorch backend) as a generation backend for synchronous and asynchronous RL training, MoE FP8/MXFP8 rollouts, multi-turn NeMo-Gym environments, and prefill/decode (PD) disaggregation.

Enable it by setting `policy.generation.backend: trtllm` with `policy.generation.trtllm_cfg.async_engine: true`:

```yaml
policy:
  generation:
    backend: trtllm
    trtllm_cfg:
      async_engine: true
      tensor_parallel_size: 2
      precision: bfloat16
      max_model_len: 4096
      max_batch_size: 64
      max_num_tokens: 16384
      gpu_memory_utilization: 0.7
```

## Architecture and Key APIs

The TensorRT-LLM backend lives under `nemo_rl/models/generation/trtllm/` and implements {py:class}`~nemo_rl.models.generation.interfaces.GenerationInterface`:

- **{py:class}`~nemo_rl.models.generation.trtllm.trtllm_generation.TrtllmGeneration`** (`trtllm_generation.py`): Driver-side coordinator that plans engine placement across nodes and NVLink segments, creates Ray placement groups (per-node for node-local TP, unified for cross-node TP), dispatches batched and streaming rollouts (`generate`, `generate_async`, `generate_text`), orchestrates weight refit, and manages sleep/wake, prefix-cache resets, and PD disaggregation frontends.
- **{py:class}`~nemo_rl.models.generation.trtllm.trtllm_worker_async.TrtllmAsyncGenerationWorker`** (`trtllm_worker_async.py`): Outer Ray actor wrapping `tensorrt_llm.AsyncLLM` (`orchestrator_type="ray"`). Runs inside the isolated `trtllm` virtual environment (`uv run --locked --extra trtllm`) so its PyTorch/CUDA/TRT-LLM stack stays decoupled from the training backend's environment.
- **{py:class}`~nemo_rl.models.generation.trtllm.trtllm_backend.NcclExtension`** (`trtllm_backend.py`): Worker extension loaded into TRT-LLM's internal `RayGPUWorker` ranks via `ray_worker_extension_cls`. Implements collective NCCL refit, colocated ZMQ CUDA-IPC refit, shard-to-shard `nccl_reshard` MoE expert refit, online routed-expert FP8/MXFP8 conversion, and post-refit KV-cache recomputation / prefix-cache invalidation.
- **`trtllm_http_server.py`**: Per-engine OpenAI-compatible HTTP server (`expose_http_server: true`) for NeMo-Gym and multi-turn agent rollouts, including chat-template rendering, tool/reasoning parsers, token-ID capture, and `ConversationParams.conversation_id` forwarding for attention-DP prefix affinity.
- **{py:class}`~nemo_rl.models.generation.trtllm.trtllm_disagg_server.DisaggServerActor`** (`trtllm_disagg_server.py`): CPU-only Ray actor hosting TensorRT-LLM's `OpenAIDisaggServer` frontends when PD disaggregation is enabled.
- **`config.py`**: Typed config schemas (`TrtllmConfig`, `TrtllmSpecificArgs`, `TrtllmEngineArgs`, `TrtllmDisaggServerConfig`), per-role override merging (`resolve_role_overrides`), replica width accounting (`replica_width`), and KV-cache manager compatibility checks (`validate_kv_cache_v2_compatibility`).

## Key Features

### Topologies and Parallelism

- **Colocated (`colocated.enabled: true`)**: Policy and TRT-LLM workers share GPUs. Weights transfer over CUDA IPC (`ZMQ`), and sleep/wake (`sleep_async` / `wake_up_async`) releases KV cache and weight buffers between generation and training.
- **Non-colocated (`colocated.enabled: false`)**: Dedicated generation nodes run alongside policy training nodes, supporting both synchronous and asynchronous GRPO.
- **Tensor and Expert Parallelism**: Supports single-node and cross-node TP (`tensor_parallel_size`, `pp == 1`), plus MoE partitioning via `moe_tensor_parallel_size` and `moe_expert_parallel_size` (`moe_tp * moe_ep == tensor_parallel_size`).

### Weight Refit Transports

Choose a transport with `policy.generation.refit_transport` (see [Weight Refit: Choosing a Transport](refit.md) and [NCCL Reshard Refit](../design-docs/nccl-reshard-refit.md)):

- **Colocated CUDA IPC** (`colocated.enabled: true`, `refit_transport: null`): Zero-copy CUDA IPC handles sent over per-GPU ZMQ sockets. Supports Megatron and Automodel policy backends.
- **Non-colocated NCCL broadcast** (`colocated.enabled: false`, `refit_transport: null`): Packed full-weight collective broadcast from Megatron or Automodel policy ranks to TRT-LLM engines.
- **NCCL Reshard** (`colocated.enabled: false`, `refit_transport: nccl_reshard`): Shard-to-shard routed MoE expert transfer from Megatron policy ranks (`expert_tensor_parallel_size: 1`) directly to pure-EP TRT-LLM engines (`moe_expert_parallel_size == tensor_parallel_size`), avoiding full-expert gathering. Works with both aggregated and PD-disaggregated rollouts and with `offload_policy_before_refit: true`.

### Online Routed-Expert FP8 and MXFP8 Rollouts

Policy training stays in BF16 while routed MoE experts are quantized on the fly during each refit (see [TensorRT-LLM Routed-Expert FP8](refit.md#tensorrt-llm-routed-expert-fp8)):

- **Block-FP8**: Set `trtllm_cfg.precision: fp8` (default `is_mx: false`) for E4M3 128x128 block scaling with FP32 scales (`moe_config.backend: TRTLLM`).
- **MXFP8**: Set `trtllm_cfg.precision: fp8` and `trtllm_cfg.is_mx: true` for E4M3 1x32 UE8M0 block scaling on Blackwell (`sm_100` / `sm_103`) using the CUTLASS MoE backend (default) or `CUTEDSL`.
- Supported model architectures: Qwen3.5 MoE (`qwen3_5_moe`) and Qwen3 MoE (`qwen3_moe`). Training initializes generation with `load_format: dummy` so weights come straight from the first policy refit.

### Async GRPO and In-Flight Weight Updates

With `grpo.async_grpo.enabled: true`, TensorRT-LLM supports asynchronous rollout collection with in-flight weight updates (`in_flight_weight_updates: true`) and optional post-refit KV-cache recomputation (`recompute_kv_cache_after_weight_updates: true`, which invokes `engine.recompute_active_requests()`).

> [!NOTE]
> TensorRT-LLM `v1.4.0rc6` defaults `KvCacheConfig.use_kv_cache_manager_v2=True`, whose `clear_reusable_blocks()` asserts zero open KV caches during weight refit. When `in_flight_weight_updates` (or disaggregated `recompute_kv_cache_after_weight_updates`) is enabled, NeMo RL automatically defaults engines to KV cache manager V1 (`use_kv_cache_manager_v2: false`) and, under disaggregation, `cache_transceiver_config.transceiver_runtime: "CPP"`. Explicitly forcing `use_kv_cache_manager_v2: true` / `"auto"` (or a non-`"CPP"` transceiver runtime under disaggregation) with in-flight refit raises a `ValueError` at setup. Non-in-flight runs (such as synchronous MXFP8 Qwen3.5) use KV cache manager V2 unchanged.

### Prefill/Decode (PD) Disaggregation

TensorRT-LLM supports disaggregated prefill and decode pools over the NeMo-Gym HTTP rollout path via `policy.generation.disaggregation` and `OpenAIDisaggServer`. Each replica composes `num_prefill_engines` prefill engines and `num_decode_engines` decode engines with independent per-role overrides (`trtllm_cfg.prefill_engine`, `trtllm_cfg.decode_engine`), fronted by `num_frontend_workers` CPU-only `DisaggServerActor` instances with optional `frontend_tokenize: true` and NIXL/UCX KV transfer (`cache_transceiver_config.backend: NIXL`).

See the [PD Disaggregation Rollout design doc](../design-docs/pd-disaggregation-rollout.md) for topology, node/segment affinity, routing, and sizing details.

### NeMo-Gym, Tool Calling, and Reasoning Parsers

Set `trtllm_cfg.expose_http_server: true` to serve OpenAI-compatible endpoints to NeMo-Gym or SWE agents. Configure parsing and prompt templates with:

- `tool_parser`: TRT-LLM registered tool parser name (for example `qwen3` for JSON `<tool_call>` format or `qwen3_coder` for XML `<function=...>` format).
- `reasoning_parser`: TRT-LLM reasoning parser name (for example `deepseek-r1`).
- `chat_template` and `default_chat_template_kwargs`: Custom Jinja chat template and rendering kwargs (such as `enable_thinking: true`), mirrored across frontend tokenization and engine adapters.

## Configuration Reference

### `policy.generation.trtllm_cfg` and `trtllm_kwargs`

| Key | Scope | Description |
|---|---|---|
| `async_engine` | Shared (`trtllm_cfg`) | Must be `true`; selects `TrtllmAsyncGenerationWorker` (`AsyncLLM`). |
| `tensor_parallel_size` | Shared or per-role | Tensor parallel width of one engine (`pp` is always 1). |
| `moe_tensor_parallel_size` | Shared or per-role | MoE TP split; `moe_tp * moe_ep` must equal the engine's `tensor_parallel_size`. |
| `moe_expert_parallel_size` | Shared or per-role | MoE EP split; for `refit_transport: nccl_reshard`, must equal `tensor_parallel_size`. |
| `precision` | Shared (`trtllm_cfg`) | Engine dtype (`bfloat16`, `float16`, or `fp8` for online routed-expert FP8/MXFP8). |
| `is_mx` | Shared (`trtllm_cfg`) | With `precision: fp8`, enables MXFP8 (UE8M0 1x32 scales) instead of 128x128 block-FP8. |
| `load_format` | Shared (`trtllm_cfg`) | `dummy` (default for training) or `auto` (default for evaluation). |
| `max_model_len` | Shared (`trtllm_cfg`) | Maximum sequence length (`max_seq_len` and `max_input_len`). |
| `max_batch_size` | Shared or per-role | Maximum concurrent sequences per engine. |
| `max_num_tokens` | Shared or per-role | Maximum batched tokens per step (bounds prefill chunk size when `enable_chunked_prefill: true`). |
| `gpu_memory_utilization` | Shared or per-role | Maps to `kv_cache_config.free_gpu_memory_fraction` unless explicitly set in `kv_cache_config`. |
| `expose_http_server` | Shared (`trtllm_cfg`) | Starts an OpenAI-compatible HTTP endpoint on each engine (required for NeMo-Gym and PD disaggregation). |
| `in_flight_weight_updates` | Shared (`trtllm_cfg`) | Refit weights without draining active requests (typically interpolated from `grpo.async_grpo.in_flight_weight_updates`). |
| `recompute_kv_cache_after_weight_updates` | Shared (`trtllm_cfg`) | Re-prefill in-flight requests under updated weights after refit (typically interpolated from `grpo.async_grpo.recompute_kv_cache_after_weight_updates`). |
| `tool_parser`, `reasoning_parser` | Shared (`trtllm_cfg`) | TRT-LLM HTTP server parser names (`qwen3`, `qwen3_coder`, `deepseek-r1`, etc.). |
| `chat_template`, `default_chat_template_kwargs` | Shared (`trtllm_cfg`) | Custom Jinja template override and template kwargs passed during chat rendering. |
| `prefill_engine`, `decode_engine` | Disagg (`trtllm_cfg`) | Per-role engine overrides (`tensor_parallel_size`, `moe_tensor_parallel_size`, `moe_expert_parallel_size`, `gpu_memory_utilization`, `max_batch_size`, `max_num_tokens`, `trtllm_kwargs`). |
| `disagg_server` | Disagg (`trtllm_cfg`) | Forwarded to `DisaggServerConfig`: `ctx_router` (`conversation` \| `kv_cache_aware`), `gen_router` (`load_balancing` \| `round_robin`), `gen_tokids_ctxbytes`, `gen_strip_message_history`. |
| `trtllm_kwargs` | Shared (`generation`) or per-role | Escape hatch spread directly into `AsyncLLM(...)` (e.g. `kv_cache_config`, `moe_config`, `cuda_graph_config`, `cache_transceiver_config`, `model_kwargs`, `enable_chunked_prefill`). Role-level `trtllm_kwargs` deep-merge over shared `trtllm_kwargs`. |

### `policy.generation.disaggregation`

| Key | Default | Description |
|---|---|---|
| `enabled` | `false` | Enables PD disaggregation via `OpenAIDisaggServer` frontends. Requires `colocated.enabled: false` and `expose_http_server: true`. |
| `num_prefill_engines` | `1` | Prefill engines per replica (`M`). |
| `num_decode_engines` | `1` | Decode engines per replica (`K`). |
| `num_frontend_workers` | `1` | CPU-only `DisaggServerActor` frontends per replica (`F`; total `num_replicas * F <= 256`). |
| `frontend_tokenize` | `false` | Moves chat-template rendering and tokenization onto the CPU frontends instead of the prefill engine adapter. |
| `frontend_base_port` | `8300` | Base TCP port for deterministic per-frontend binding (`base + replica_idx * F + frontend_idx`; must stay below `9000`). |

## Building and Containers

The NeMo RL release container builds TensorRT-LLM (with UCX and NIXL support) and prefetches the `TrtllmAsyncGenerationWorker` virtual environment by default. See [Build Docker Images](../docker.md) for container build instructions:

- Set `--build-arg SKIP_TRTLLM_BUILD=1` to omit TensorRT-LLM when building images that do not use it.
- Set `BUILD_CUSTOM_TRTLLM_ARCH` (default `90-real;100-real` in `tools/build-custom-trtllm.sh`) when targeting other GPU architectures (for example `100-real;103-real` for GB200/GB300).

## Recipes

Recipe YAML files under `examples/configs/recipes/llm/` are the authoritative reference for tested configurations:

| Model | Policy Backend | Rollout Mode | Scale | Recipe |
|---|---|---|---|---|
| Qwen3.5-35B-A3B-Base | Megatron | Colocated, MXFP8 | 4n4g | [`grpo-qwen3.5-35ba3b-4n4g-megatron-ep16tp2-mxfp8-trtllm.yaml`](../../examples/configs/recipes/llm/grpo-qwen3.5-35ba3b-4n4g-megatron-ep16tp2-mxfp8-trtllm.yaml) |
| Qwen3.5-35B-A3B-Base | Megatron | Non-colocated, MXFP8 | 4n4g | [`grpo-qwen3.5-35ba3b-4n4g-megatron-trtllm-mxfp8-noncolocated.yaml`](../../examples/configs/recipes/llm/grpo-qwen3.5-35ba3b-4n4g-megatron-trtllm-mxfp8-noncolocated.yaml) |
| Qwen3.5-35B-A3B-Base | Megatron | Non-colocated, MXFP8, `nccl_reshard` | 4n4g | [`grpo-qwen3.5-35ba3b-4n4g-megatron-trtllm-mxfp8-noncolocated-reshard.yaml`](../../examples/configs/recipes/llm/grpo-qwen3.5-35ba3b-4n4g-megatron-trtllm-mxfp8-noncolocated-reshard.yaml) |
| Qwen3.5-35B-A3B-Base | Megatron | Non-colocated, Async GRPO (BF16) | 6n4g | [`grpo-qwen3.5-35ba3b-6n4g-async-1off-bf16-trtllm.yaml`](../../examples/configs/recipes/llm/grpo-qwen3.5-35ba3b-6n4g-async-1off-bf16-trtllm.yaml) |
| Qwen3-1.7B | Megatron | Async GRPO, PD Disagg, NeMo-Gym (SWE1) | 2n4g | [`grpo-qwen3-1.7b-2n4g-megatron-trtllm-disagg-swe1.yaml`](../../examples/configs/recipes/llm/grpo-qwen3-1.7b-2n4g-megatron-trtllm-disagg-swe1.yaml) |
| Qwen3-30B-A3B-Thinking-2507 | Megatron | Async GRPO, PD Disagg, `nccl_reshard`, NeMo-Gym (SWE1) | 4n4g | [`grpo-qwen3-30ba3b-thinking-swe1-4n4g-megatron-trtllm-bf16-async-disagg-reshard-gym.yaml`](../../examples/configs/recipes/llm/grpo-qwen3-30ba3b-thinking-swe1-4n4g-megatron-trtllm-bf16-async-disagg-reshard-gym.yaml) |
| Qwen3-30B-A3B-Thinking-2507 | Megatron | Non-colocated, Async GRPO, NeMo-Gym (SWE1) | 4n4g | [`grpo-qwen3-30ba3b-thinking-swe1-4n4g-megatron-trtllm-noncolocated-gym.yaml`](../../examples/configs/recipes/llm/grpo-qwen3-30ba3b-thinking-swe1-4n4g-megatron-trtllm-noncolocated-gym.yaml) |
| Qwen3-30B-A3B-Thinking-2507 | Megatron | Non-colocated, Async GRPO, SWE-bench Stage 2 | 16n8g | [`grpo_qwen3_30b_async_swe_trtllm.yaml`](../../examples/swe_bench/grpo_qwen3_30b_async_swe_trtllm.yaml) |
| Qwen3-1.7B | Automodel | Non-colocated, Sync GRPO | 2n4g | [`grpo-qwen3-1.7b-2n4g-automodel-trtllm.yaml`](../../examples/configs/recipes/llm/grpo-qwen3-1.7b-2n4g-automodel-trtllm.yaml) |
| Qwen2.5-0.5B | Megatron | Non-colocated, Async GRPO | 1n4g | [`grpo-qwen2.5-0.5b-1n4g-megatron-trtllm-noncolocated-async.yaml`](../../examples/configs/recipes/llm/grpo-qwen2.5-0.5b-1n4g-megatron-trtllm-noncolocated-async.yaml) |
| Nemotron-3 Nano-30B-A3B | Megatron | Non-colocated, DAPO-Math-17k | 8n4g | [`grpo-dapomath17k-nanov3-30BA3B-8n4g-megatron-trtllm.yaml`](../../examples/configs/recipes/llm/grpo-dapomath17k-nanov3-30BA3B-8n4g-megatron-trtllm.yaml) |

## Related Documentation

- [PD Disaggregation Rollout](../design-docs/pd-disaggregation-rollout.md)
- [Weight Refit: Choosing a Transport](refit.md)
- [NCCL Reshard Refit](../design-docs/nccl-reshard-refit.md)
- [Generation Interface](../design-docs/generation.md)
- [Two-Stage SWE RL (Qwen3 Thinking)](swe-rl-qwen3.md)
- [Qwen3.5 Model Guide](models/qwen/qwen3-5.md)
