# Generation Interface

This document explains the token generation interface and various backends for the NeMo RL framework. The generation system is designed with a unified interface that allows different backends (like VLLM, Megatron, Hugging Face, SGLang, and TRT-LLM) to provide token generation capabilities while adhering to the same API.

## Generation Interface

The core of the generation system is defined in `interfaces.py`, which establishes an abstract interface that all generation backends must implement. This ensures consistency across different implementations and makes it easy to swap backends without changing the calling code.

### Key Components

1. **GenerationConfig**: A TypedDict that defines the configuration for generation:
   ```python
   class GenerationConfig(TypedDict):
       """Configuration for generation."""
       backend: str              # The backend to use (e.g., "vllm", "megatron", "hf")
       max_new_tokens: int       # Maximum number of tokens to generate
       temperature: float        # Sampling temperature
       top_p: float              # Top-p sampling parameter
       top_k: int | None         # Top-k sampling parameter
       model_name: str           # Name or path of the model
   ```

2. **GenerationDatumSpec**: A TypedDict that defines the input data format:
   ```python
   class GenerationDatumSpec(TypedDict):
       input_ids: torch.Tensor         # Input token IDs
       attention_mask: torch.Tensor    # Attention mask
       __extra__: Any                  # Additional data specific to the backend
   ```

3. **GenerationOutputSpec**: A TypedDict that defines output data format:
   ```python
   class GenerationOutputSpec(TypedDict):
       output_ids: torch.Tensor
       generation_lengths: torch.Tensor  # Length of just the generated response part
       unpadded_sequence_lengths: torch.Tensor  # Length of full valid sequence (input + generated response)
       logprobs: torch.Tensor
       __extra__: Any                  # Additional output data specific to the backend
   ```

4. **GenerationInterface**: An abstract base class that all generation backends must implement:
   ```python
   class GenerationInterface(ABC):
       """Abstract base class defining the interface for RL policies."""

       @abstractmethod
       def generate(
           self, data: BatchedDataDict["GenerationDatumSpec"], greedy: bool
       ) -> BatchedDataDict["GenerationOutputSpec"]:
           pass

       @abstractmethod
       def prepare_for_generation(self, *args, **kwargs):
           pass

       @abstractmethod
       def finish_generation(self, *args, **kwargs):
           pass
   ```

A key design principle for generation backends is that they process tokens directly, without involving the tokenizer. By ensuring that only tokens are exchanged, we eliminate the risk of inconsistencies arising from different tokenizer versions or specifications between the training and generation frameworks.

## Generation Backends

NeMo RL supports multiple generation backends that implement the {py:class}`GenerationInterface <nemo_rl.models.generation.interfaces.GenerationInterface>` to provide efficient text generation for different use cases.

## SGLang Fault Tolerance

SGLang fault tolerance is opt-in. Its serving-health monitor checks engines during generation; a separate bounded actor/process liveness probe covers the training and offloaded windows. The latter does not detect a live-but-wedged server, so both detectors are necessary. Replacements wait until the next refit to receive current policy weights before rollout resumes. Failure after a weight transfer starts is outside this recovery boundary.

The SGLang exemplar documents the defaults below. Fault-tolerance and client defaults are centralized in `SGLangFaultToleranceConfig` and `SGLangHttpClientConfig`, respectively:

```yaml
policy:
  generation:
    sglang_cfg:
      sglang_fault_tolerance_config:
        use_fault_tolerance: false
        rollout_health_check_interval: 60
        rollout_health_check_timeout: 60
        rollout_health_check_first_wait: 60
        rollout_max_restart_attempts: 3
      sglang_router_config:
        use_external_router: false
        retry_max_retries: 5
        cb_failure_threshold: 10
      sglang_http_client_config:
        max_retries: 3
```

Health intervals and timeouts are positive, finite seconds; the first-wait grace can be zero. The restart limit is a nonnegative integer per logical engine over the run's lifetime. Exhaustion aborts refit; zero disables restarts. The `sglang_fault_tolerance_config` block is required and inherited from the SGLang exemplar. An empty block uses the defaults above, including disabled recovery.

The two router knobs require positive integers and configure only a router launched by NeMo-RL. Omitting them retains the pinned router's defaults. An external router owns its own retry/circuit configuration. The independent client budget still applies with `use_external_router: true`.

Despite their names, `retry_max_retries` and client `max_retries` count **total attempts including the first**, not additional retries. A client attempt can therefore contain several router attempts. Distributed HTTP dispatch uses the client budget, and its existing local fallback gets that budget again if the actor call fails. These settings permit tuning bounded nonstreaming recovery; they do not guarantee survival after fleet loss or retry exhaustion. A streaming response that has already started cannot be replayed.

## VLLM Backend

The VLLM backend (`models/generation/vllm/vllm_generation.py`) implements the {py:class}`GenerationInterface <nemo_rl.models.generation.interfaces.GenerationInterface>` to provide efficient text generation using the VLLM library, which is optimized for large language models.

### VllmGeneration Class

The {py:class}`VllmGeneration <nemo_rl.models.generation.vllm.VllmGeneration>` class is the main implementation of the {py:class}`GenerationInterface <nemo_rl.models.generation.interfaces.GenerationInterface>` for VLLM. It performs the following functions:

1. Sets up VLLM workers in a distributed environment using Ray.
2. Manages the lifecycle of these workers (initialization, generation, shutdown).
3. Distributes inputs to workers and collects outputs.
4. Handles weight updates and synchronization.

### VllmGenerationWorker

The {py:class}`VllmGenerationWorker <nemo_rl.models.generation.vllm.VllmGenerationWorker>` is a Ray actor that:

1. Initializes and manages a VLLM model instance.
2. Performs the actual generation on a GPU.
3. Supports dynamic weight updates through IPC handles.
4. Implements sleep/wake mechanisms for efficient resource utilization.

### Custom VLLM Extensions

The {py:class}`UpdatableVllmInternalWorker <nemo_rl.models.generation.vllm_backend.UpdatableVllmInternalWorker>` class in `vllm_backend.py` extends the VLLM worker with additional capabilities:

1. Reporting device IDs to allow mapping of workers to specific GPUs.
2. Updating weights from IPC handles for efficient weight sharing.
3. Checking if weights have been updated correctly.

## Megatron Backend

The Megatron backend provides native Megatron-Core inference capabilities, eliminating the need for weight conversion between training and generation. This backend is particularly beneficial when using Megatron for training, as it enables seamless integration and optimal performance.

### Key Features

1. **No Weight Conversion**: Uses the same Megatron model format for both training and generation, eliminating conversion overhead and potential inconsistencies.
2. **CUDA Graph Support**: Leverages CUDA graphs for optimized inference performance.
3. **Dynamic Inference Engine**: Utilizes Megatron Core's `DynamicInferenceEngine` for efficient batched generation.
4. **Integrated with Training**: The generation capability is built directly into the `MegatronPolicyWorker`, enabling efficient co-located training and generation.

### MegatronPolicyWorker Generation

The Megatron generation backend is implemented within the {py:class}`MegatronPolicyWorker <nemo_rl.models.policy.megatron_policy_worker.MegatronPolicyWorker>` class. The `generate <nemo_rl.models.policy.megatron_policy_worker.MegatronPolicyWorker.generate>` method performs the following:

1. Wraps the Megatron model with `GPTInferenceWrapper` for inference optimization.
2. Creates a `DynamicInferenceContext` to manage inference state and memory.
3. Initializes a `DynamicInferenceEngine` with CUDA graph support enabled.
4. Processes batched requests with proper sampling parameters (temperature, top_k, top_p).
5. Returns outputs conforming to {py:class}`GenerationOutputSpec <nemo_rl.models.generation.interfaces.GenerationOutputSpec>`.

### Configuration

To use the Megatron generation backend, configure your YAML file as follows:

```yaml
policy:
  megatron_cfg:
    enabled: true
  generation:
    backend: megatron
    max_new_tokens: 512
    temperature: 1.0
    top_p: 1.0
    top_k: null
    mcore_generation_config:
      buffer_size_gb: 10               # On-GPU KV-cache block pool shared by all active requests
      num_cuda_graphs: -1              # Number of CUDA graphs to build; -1 autotunes
      max_tokens: 16384                # Maximum number of tokens for inference
      cuda_graph_sizing_distribution: hybrid
      cuda_graph_max_tokens: 512
      prefix_caching_mamba_gb: null
      prefix_caching_eviction_policy: lru
      prefix_caching_coordinator_policy: longest_prefix
      prefix_cache_ttl_seconds: 300.0
      prefix_caching_routing_alpha: 1.0
      http_server_num_replicas: 8
```

### Configuration Parameters

The `mcore_generation_config` section controls Megatron Core inference engine behavior:

- **buffer_size_gb**: Size of the on-GPU KV-cache block pool shared by all active requests. When `max_requests` is unset, Megatron-Core derives it from this pool.
- **num_cuda_graphs**: Number of CUDA graphs to build; `-1` autotunes, `null` disables inference CUDA graphs.
- **max_tokens**: Maximum total number of tokens (across all requests) that can be processed simultaneously. This limits the maximum batch size and sequence length combinations. Increasing this might throw OOM depending on vocab size and buffer size allocated. 

#### CUDA-graph capture

- **cuda_graph_sizing_distribution** (`hybrid`) and **cuda_graph_max_tokens** (`512`) bound graph-capture cost while keeping decode graphs dense and prefill graphs compact. Use `exponential` or `linear` when one layout is a better fit for a known workload.
- **inference_cuda_graph_scope** controls where local inference graphs live: `layer` owns them per Transformer/Mamba layer and `block` owns them per enclosing block. `none` runs eagerly. This setting only applies with `cuda_graph_impl: local`.

#### Prefix-cache routing and HTTP frontends

- **prefix_caching_mamba_gb** (`null`) leaves Mamba-state prefix caching disabled until a hybrid Mamba model has an explicit GPU budget.
- **prefix_caching_eviction_policy** (`lru`), **prefix_caching_coordinator_policy** (`longest_prefix`), **prefix_cache_ttl_seconds** (`300.0`), and **prefix_caching_routing_alpha** (`1.0`) retain useful prefixes while steering requests toward cache hits without ignoring an overloaded inference rank.
- **http_server_num_replicas** (`8`) sets the number of CPU HTTP frontends per model-parallel coordinator. These frontends spread request parsing, prompt processing, and cache-key work across CPU cores.

### Multimodal Megatron Generation

Megatron inference supports image and video inputs in NeMo-RL. Enable multimodal processing with `policy.is_vlm: true`, use the `megatron` generation backend, and provide a `megatron_inference_wrapper`. The wrapper must subclass `megatron.core.inference.model_inference_wrappers.abstract_model_inference_wrapper.AbstractModelInferenceWrapper` in Megatron-Core and declare `supports_<modality> = True` for each supported modality.

```yaml
policy:
  is_vlm: true
  generation:
    backend: megatron
    mcore_generation_config:
      megatron_inference_wrapper: megatron.core.inference.model_inference_wrappers.multimodal.nemotron_omni_inference_wrapper.NemotronOmniInferenceWrapper
      image_dynamic_resolution: true
      video_num_frames: 16
      video_temporal_patch_size: 2
      video_target_num_patches: 2048
      video_maintain_aspect_ratio: true
      vision_embedding_cache_max_bytes: 0
      allow_stale_multimodal_embeddings: false
data:
  default:
    num_frames: 16
    video_temporal_patch_size: 2
    video_target_num_patches: 2048
    video_maintain_aspect_ratio: true
```

- `image_dynamic_resolution` preserves variable image shapes instead of forcing one fixed resolution; for example, a wide image uses a wider patch grid than a square image.
- `image_dynamic_resolution_model_length`, `image_dynamic_resolution_rounding_mode`, and `image_dynamic_resolution_resize_mode` must match the HF processor that vLLM and training use, or Megatron inference produces a different patch grid for the same image. `model_length` overrides the processor's `max_model_len` token budget. `rounding_mode` is `ceil` (MCore default) or `round_plus_half` (HF's `round(x + 0.5)`); for a 48-px side and 16-px patches they give 3 and 4 patches. `resize_mode` is `pil` (MCore default) or `torch_bicubic_antialias` for torch-based HF processors. Nemotron Super VL uses `round_plus_half` and `torch_bicubic_antialias`.
- `vision_model_type` optionally selects the MCore vision encoder type used by image and video preprocessing. Set it to the encoder expected by the inference wrapper; when omitted, MCore uses its default (`radio`).
- `num_frames` controls uniform video-frame sampling. Use `video_num_frames` for the corresponding MCore key.
- `video_temporal_patch_size` groups sampled frames into temporal tubelets; for example, size `2` turns 16 frames into 8 temporal groups.
- `video_target_num_patches` sets `num_patches_per_frame = patch_height * patch_width <= video_target_num_patches`, which produces `num_patches_per_frame * num_frames / video_temporal_patch_size` total video patches prior to spatial merging (i.e. further grouped / concatenated into MxM patch blocks) that are provided to the vision encoder.
- `video_maintain_aspect_ratio=true` keeps `patch_width / patch_height ~= source_width / source_height`; `false` uses `patch_width = patch_height ~= sqrt(video_target_num_patches)` (for example, `sqrt(256) = 16`).
- `vision_embedding_cache_max_bytes` limits GPU memory used to reuse vision embeddings for repeated media; `0` disables the cache, while `1073741824` permits up to 1 GiB.
- `allow_stale_multimodal_embeddings` controls whether cached embeddings survive model-weight changes. Keep it `false` for RL refits; use `true` only when weights remain fixed.
- `expose_http_server` should be `true` for NeMo Gym.

Keep the video preprocessing values identical in `data.default` and `mcore_generation_config` to avoid disparity between the training policy and inference generation.

#### Multimodal prompt contracts

`multimodal_prompt_config` controls how structured image and video content is lowered into model prompt tokens. It contains optional `image_spec` and `video_spec` mappings. Each mapping may override the Megatron inference wrapper's defaults:

```yaml
policy:
  generation:
    mcore_generation_config:
      megatron_inference_wrapper: path.to.MultimodalInferenceWrapper
      multimodal_prompt_config:
        image_spec:
          model_token: "<image>"
          prefix: ""
          suffix: ""
          input_marker: null
          content_part_separator: ""
          expansion_mode: single
        video_spec:
          model_token: "<video>"
          content_part_separator: "\n"
          expansion_mode: temporal_patch
          include_frame_timestamps_for_nemotron_vl: true
```

The mappings are partial overrides: omitted values come from the selected wrapper's `multimodal_prompt_config`. Consequently, `multimodal_prompt_config` requires a `megatron_inference_wrapper`, and that wrapper must define a default prompt contract.

- `model_token` is the model-specific placeholder that is later replaced by multimodal embeddings.
  - Example: `model_token: "<image>"` lowers one structured image block to `<image>` before tokenization.
- `prefix` and `suffix` wrap each model placeholder.
  - Example: `prefix: "<img>"`, `model_token: "<image>"`, and `suffix: "</img>"` produce `<img><image></img>`.
- `content_part_separator` joins adjacent structured content parts before the chat template is applied.
  - Example: Given a text part `Describe this` followed by an image block, `content_part_separator: "\n"` produces `Describe this\n<img><image></img>` instead of `Describe this<img><image></img>`.
- `input_marker` removes a marker already present in incoming text when the same message also contains structured media. Current built-in wrappers leave this setting unset.
  - Example: For a custom contract with `input_marker: "<video>"`, incoming text `Describe this: <video>` plus a structured video block becomes `Describe this: ` plus the configured video prompt, rather than retaining two video markers.
- `expansion_mode` controls how compact media placeholders are expanded.
  - `single` emits one compact model placeholder per structured media item.
    - Example: A video block initially becomes one `<img><image></img>` span; the `<image>` token is expanded internally to the number of projected video features.
  - `temporal_patch` rewrites one compact video placeholder into one placeholder per temporal tubelet before feature expansion.
    - Example: Four frames with temporal patch size `2` form two tubelets, so the compact video span is rewritten as `<img><image></img> <img><image></img>`: one span for frames 1–2 and one for frames 3–4.
- `include_frame_timestamps_for_nemotron_vl: true` adds the sampled-frame times to each temporal-patch span. This option is valid only with `expansion_mode: temporal_patch`.
  - Example: For frame indices `[0, 1, 2, 3]`, FPS `1`, and temporal patch size `2`, the prompt fragment becomes:

    ```text
    Frame 1 sampled at 0.00 seconds and frame 2 sampled at 1.00 seconds: <img><image></img>
    Frame 3 sampled at 2.00 seconds and frame 4 sampled at 3.00 seconds: <img><image></img>
    ```

Omitting `data.default.video_sampling_style` keeps the default/simple video path. To opt into Nemotron-VL sampling, set the style explicitly:

```yaml
data:
  default:
    video_sampling_style: nemotron_vl
```

Nemotron-VL video preprocessing always uses timestamped `temporal_patch` expansion, the only video format Nemotron checkpoints are trained on, so keep the Megatron inference `video_spec` on that format.

These settings control NeMo-RL's video preprocessing only. They do not change the Megatron inference prompt, which comes from the selected `megatron_inference_wrapper`. The Nemotron Omni wrapper already defaults to timestamped temporal-patch video prompts. For other wrappers, or to change these values, set them explicitly:

```yaml
policy:
  generation:
    mcore_generation_config:
      multimodal_prompt_config:
        video_spec:
          content_part_separator: "\n"
          expansion_mode: temporal_patch
          include_frame_timestamps_for_nemotron_vl: true
```

The current engine has one prompt contract for all requests. Supporting different prompt styles in one engine would require a future per-request endpoint or engine configuration.

## TensorRT-LLM Backend

The TensorRT-LLM backend (`nemo_rl/models/generation/trtllm/`) implements {py:class}`GenerationInterface <nemo_rl.models.generation.interfaces.GenerationInterface>` on top of [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM)'s PyTorch `AsyncLLM` engine (`orchestrator_type="ray"`). It supports synchronous and asynchronous GRPO, colocated and non-colocated topologies, online routed-expert FP8/MXFP8 rollouts, `nccl_reshard` MoE refit, NeMo-Gym HTTP serving, and prefill/decode (PD) disaggregation.

### Architecture and Key APIs

- **{py:class}`~nemo_rl.models.generation.trtllm.trtllm_generation.TrtllmGeneration`** (`trtllm_generation.py`): Driver-side coordinator that plans engine placement across nodes and NVLink segments, creates Ray placement groups (per-node for node-local TP, unified for cross-node TP), dispatches batched and streaming rollouts (`generate`, `generate_async`, `generate_text`), orchestrates weight refit, and manages sleep/wake, prefix-cache resets, and PD disaggregation frontends.
- **{py:class}`~nemo_rl.models.generation.trtllm.trtllm_worker_async.TrtllmAsyncGenerationWorker`** (`trtllm_worker_async.py`): Outer Ray actor wrapping `tensorrt_llm.AsyncLLM` inside the isolated `trtllm` virtual environment (`uv run --locked --extra trtllm`).
- **{py:class}`~nemo_rl.models.generation.trtllm.trtllm_backend.NcclExtension`** (`trtllm_backend.py`): Worker extension loaded into TRT-LLM's internal `RayGPUWorker` ranks via `ray_worker_extension_cls`. Implements collective NCCL refit, colocated ZMQ CUDA-IPC refit, shard-to-shard `nccl_reshard` MoE expert refit, online routed-expert FP8/MXFP8 conversion, and post-refit KV-cache recomputation / prefix-cache invalidation.
- **`trtllm_http_server.py`**: Per-engine OpenAI-compatible HTTP server (`expose_http_server: true`) for NeMo-Gym and multi-turn agent rollouts, including chat-template rendering, tool/reasoning parsers, token-ID capture, and `ConversationParams.conversation_id` forwarding for attention-DP prefix affinity.
- **{py:class}`~nemo_rl.models.generation.trtllm.trtllm_disagg_server.DisaggServerActor`** (`trtllm_disagg_server.py`): CPU-only Ray actor hosting TensorRT-LLM's `OpenAIDisaggServer` frontends when PD disaggregation is enabled.
- **`config.py`**: Typed config schemas (`TrtllmConfig`, `TrtllmSpecificArgs`, `TrtllmEngineArgs`, `TrtllmDisaggServerConfig`), per-role override merging (`resolve_role_overrides`), replica width accounting (`replica_width`), and KV-cache manager compatibility checks (`validate_kv_cache_v2_compatibility`).

### Key Features

- **Colocated and non-colocated topologies**: Colocated runs (`colocated.enabled: true`) share GPUs with the policy via sleep/wake (`sleep_async` / `wake_up_async`) and CUDA IPC refit over ZMQ. Non-colocated runs (`colocated.enabled: false`) use dedicated generation nodes with single-node or cross-node TP (`pp == 1`) and MoE partitioning (`moe_tensor_parallel_size * moe_expert_parallel_size == tensor_parallel_size`).
- **Weight refit transports**: Supports colocated CUDA IPC (`refit_transport: null`, Megatron or Automodel), non-colocated NCCL collective broadcast (`refit_transport: null`, Megatron or Automodel), and shard-to-shard `nccl_reshard` MoE refit (`refit_transport: nccl_reshard`, Megatron with `expert_tensor_parallel_size: 1` to pure-EP TRT-LLM engines). See [Weight Refit: Choosing a Transport](../guides/refit.md) and [NCCL Reshard Refit](nccl-reshard-refit.md).
- **Online routed-expert FP8 and MXFP8 rollouts**: Policy training stays in BF16 while routed MoE experts are quantized during refit — block-FP8 (`precision: fp8`, `is_mx: false`, E4M3 128x128 with FP32 scales on `moe_config.backend: TRTLLM`) or MXFP8 (`precision: fp8`, `is_mx: true`, E4M3 1x32 UE8M0 scales on Blackwell `sm_100`/`sm_103` with CUTLASS or `CUTEDSL`). Supported on Qwen3.5 MoE and Qwen3 MoE; training initializes generation with `load_format: dummy`. See [TensorRT-LLM Routed-Expert FP8](../guides/refit.md#tensorrt-llm-routed-expert-fp8).
- **Async GRPO and in-flight weight updates**: Supports `in_flight_weight_updates: true` and optional post-refit KV-cache recomputation (`recompute_kv_cache_after_weight_updates: true`, calling `engine.recompute_active_requests()`). On TensorRT-LLM `v1.4.0rc6`, KV cache manager V2 asserts zero open KV caches in `clear_reusable_blocks()`, so NeMo RL defaults in-flight / disaggregated-recompute engines to KV cache manager V1 (`use_kv_cache_manager_v2: false`) and, under disaggregation, `cache_transceiver_config.transceiver_runtime: "CPP"`; explicitly setting `use_kv_cache_manager_v2: true`/`"auto"` or a non-`"CPP"` transceiver runtime with in-flight refit raises `ValueError` at setup. Non-in-flight runs (such as synchronous MXFP8 Qwen3.5) use KV cache manager V2 unchanged.
- **Prefill/Decode (PD) disaggregation**: Supports disaggregated prefill/decode pools over NeMo-Gym HTTP rollouts (`policy.generation.disaggregation`), independent per-role overrides (`trtllm_cfg.prefill_engine`, `trtllm_cfg.decode_engine`), multi-frontend `OpenAIDisaggServer` routing with `frontend_tokenize: true`, and NIXL/UCX KV transfer. See [NemoRL<>TRTLLM Disaggregation Rollout](pd-disaggregation-rollout.md).
- **NeMo-Gym HTTP serving and parsers**: With `expose_http_server: true`, supports TRT-LLM tool parsers (`qwen3`, `qwen3_coder`), reasoning parsers (`deepseek-r1`), custom `chat_template`, and `default_chat_template_kwargs`.
- **Container builds**: The release container builds TensorRT-LLM with UCX and NIXL by default (`SKIP_TRTLLM_BUILD=1` skips it; `BUILD_CUSTOM_TRTLLM_ARCH` in `tools/build-custom-trtllm.sh` defaults to `90-real;100-real` and can be set to e.g. `100-real;103-real` for GB200/GB300). See [Build Docker Images](../docker.md).

### Configuration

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

For `policy.generation.disaggregation` (`enabled`, `num_prefill_engines`, `num_decode_engines`, `num_frontend_workers`, `frontend_tokenize`, `frontend_base_port`), see [NemoRL<>TRTLLM Disaggregation Rollout](pd-disaggregation-rollout.md#configuration).

### Example Recipes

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

## Usage Examples

### Using VLLM Backend

To use the VLLM generation backend:

```python
from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.distributed.virtual_cluster import RayVirtualCluster
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.generation.interfaces import configure_generation_config
from nemo_rl.models.generation.vllm import VllmGeneration, VllmConfig

# Set up the configuration
config = VllmConfig(
    model_name="Qwen/Qwen2.5-1.5B",
    max_new_tokens=100,
    temperature=0.7,
    top_p=1,
    top_k=None,
    backend="vllm",
    vllm_cfg={
        "tensor_parallel_size": 1,
        "gpu_memory_utilization": 0.8,
        "max_model_len": 2048,
    }
)

# Configure config with tokenizer
tokenizer = get_tokenizer(config["model_name"])
config = configure_generation_config(config, tokenizer)

# Initialize the cluster and generation backend
cluster = RayVirtualCluster(...)
generator = VllmGeneration(cluster, config)

# Prepare input data
input_data = BatchedDataDict(...)

# Generate text
generator.prepare_for_generation()
output = generator.generate(input_data, greedy=False)
generator.finish_generation()
```

### Using Megatron Backend

To use the Megatron generation backend, configure your YAML file:

```yaml
policy:
  model_name: meta-llama/Llama-3.2-1B-Instruct
  megatron_cfg:
    enabled: true
  generation:
    backend: megatron
    max_new_tokens: 512
    temperature: 1.0
    top_p: 1.0
    top_k: null
    mcore_generation_config:
      buffer_size_gb: 10
      num_cuda_graphs: -1
      max_tokens: 16384
      cuda_graph_sizing_distribution: hybrid
      cuda_graph_max_tokens: 512
      prefix_caching_mamba_gb: null
      prefix_caching_eviction_policy: lru
      prefix_caching_coordinator_policy: longest_prefix
      prefix_cache_ttl_seconds: 300.0
      prefix_caching_routing_alpha: 1.0
      http_server_num_replicas: 8
```

For a complete example, see `examples/configs/recipes/llm/grpo-llama3.2-1b-instruct-1n8g-megatron_generation.yaml`.

## Extend with New Backends

To add a new generation backend:

1. Create a new class that implements {py:class}`GenerationInterface <nemo_rl.models.generation.interfaces.GenerationInterface>`.
2. Implement the required methods: {py:meth}`generate <nemo_rl.models.generation.interfaces.GenerationInterface.generate>`, {py:meth}`prepare_for_generation <nemo_rl.models.generation.interfaces.GenerationInterface.prepare_for_generation>`, and {py:meth}`finish_generation <nemo_rl.models.generation.interfaces.GenerationInterface.finish_generation>`.
3. Ensure your implementation works with the standard {py:class}`GenerationConfig <nemo_rl.models.generation.interfaces.GenerationConfig>` and {py:class}`GenerationDatumSpec <nemo_rl.models.generation.interfaces.GenerationDatumSpec>` structures.
4. Register your backend with the system (if needed) to make it accessible.

This modular design allows for easy extension with new backends while maintaining a consistent interface for the rest of the system.
