# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import warnings
from collections.abc import Mapping
from typing import Annotated, Any, Literal, NotRequired, TypedDict, cast, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
)

from nemo_rl.models.generation.dynamo.config import DynamoCfg
from nemo_rl.models.generation.interfaces import (
    GenerationConfig,
    get_num_routed_experts,
)
from nemo_rl.models.generation.vllm.lora_utils import LoraRefitMode
from nemo_rl.models.generation.vllm.quantization.nvfp4_pertoken_config import (
    MCORE_DEFAULT_NUM_LAYERS_AT_END_IN_BF16,
    MCORE_DEFAULT_NUM_LAYERS_AT_START_IN_BF16,
    NvFp4PerTokenRolloutConfig,
    resolve_boundary_ignore_patterns,
)
from nemo_rl.models.generation.vllm.worker_utils import resolve_vllm_dp_size

VllmRefitTransportName = Literal["s3", "zmq"]
VllmRefitSelector = Literal["vllm_s3_sparse", "vllm_zmq_sparse", "nixl", "nccl_reshard"]
VLLM_SPARSE_REFIT_TRANSPORTS = frozenset({"vllm_s3_sparse", "vllm_zmq_sparse"})
REFITTABLE_FP8_KV_CACHE_DTYPES = frozenset({"fp8", "fp8_e4m3"})


# TODO(rohitrango): Move model-specific video fields behind ProcessorInterface.
class VllmVideoConfig(BaseModel):
    """Video sampling contract shared by policy preprocessing and vLLM."""

    model_config = ConfigDict(extra="forbid")

    sampling_style: Literal["nemotron_vl"]
    num_frames: PositiveInt
    temporal_patch_size: PositiveInt


class VllmSpecificArgs(TypedDict):
    tensor_parallel_size: int
    pipeline_parallel_size: int
    expert_parallel_size: int
    gpu_memory_utilization: float
    max_model_len: int
    # Additional arguments for vLLM inserted by nemo rl based on the context of when vllm is used
    skip_tokenizer_init: bool
    async_engine: bool
    # Release colocated vLLM weights during sleep in legacy synchronous GRPO,
    # which refits the full weights before the next generation.
    discard_weights_on_sleep: NotRequired[bool]
    # Optional video contract. When present, NeMo RL registers its TorchCodec
    # loader and uses these exact sampling values on both sides of GRPO.
    video: NotRequired[VllmVideoConfig]
    load_format: NotRequired[str]
    precision: NotRequired[str]
    # Whether vLLM returns logprobs before or after temperature, top-k/top-p
    # filtering and other generation-time logit processors. The trainer replays
    # top-k/top-p (not penalties, logit bias or bad words) on its
    # temperature-scaled logits, so training with a filter requires
    # ``processed_logprobs``.
    logprobs_mode: NotRequired[Literal["processed_logprobs", "raw_logprobs"]]
    # Compute the logits with an fp32 LM head: bf16 operands, fp32 GEMM output,
    # via vLLM's head_dtype="float32" hf_override (any model whose lm_head is
    # unquantized). Pair this with policy.megatron_cfg.fp32_lm_head when using
    # a Megatron trainer.
    fp32_lm_head: NotRequired[bool]
    # Cap each request's generated tokens so the training prompt plus response
    # fits within max_model_len. This is needed when multimodal processing makes
    # the training prompt longer than its text-only representation.
    cap_max_tokens_to_context: NotRequired[bool]
    # Media placeholder token that the learner prompt keeps as one token while
    # vLLM expands it into a contiguous run (for example, one audio token that
    # becomes an encoder-length run). When set, rollout prompt validation accepts
    # exactly that one expansion; any other prompt difference still fails.
    # Absent or null: generation and learner prompts must be token-identical.
    expanded_placeholder_token: NotRequired[str | None]
    # Use ModelOpt MXFP8 quantization when precision is fp8.
    is_mx: NotRequired[bool]
    # With is_mx, quantize weights to MXFP8 on the trainer during refit and
    # stream E4M3 data plus scales (~47% smaller payload) instead of BF16;
    # the vLLM worker then skips its per-refit re-quantization. Requires the
    # Megatron policy backend.
    refit_prequantize: NotRequired[bool]
    # Deprecated in 0.8. Use quantization_ignore_patterns instead.
    quantization_ignored_layer_kws: NotRequired[list[str]]
    # MXFP8 exclusion patterns forwarded through vLLM's quantization config.
    # Supports exact names, substrings, and fnmatch wildcards.
    quantization_ignore_patterns: NotRequired[list[str]]
    # Dynamic per-(token, head) scales require FP8 precision and Triton attention.
    kv_cache_dtype: Literal[
        "auto", "fp8", "fp8_e4m3", "fp8_ds_mla", "fp8_per_token_head"
    ]
    enforce_eager: NotRequired[bool]
    enable_return_routed_experts: NotRequired[bool]
    # Collect vLLM request, cache, and cumulative token counters in a model-owner
    # background thread for performance diagnostics.
    enable_vllm_metrics_logger: NotRequired[bool]
    # Store each request's logprobs in vLLM's FlatLogprobs (a few flat lists per
    # request) instead of a dict plus one Logprob object per generated token. Same
    # values; avoids long full GC pauses on the generation actor when many requests
    # with logprobs are in flight. Applies to requests through the exposed HTTP
    # server that ask for logprobs but not prompt logprobs, so it requires
    # async_engine: true and expose_http_server: true. Default false.
    flat_logprobs: NotRequired[bool]
    # Pack sample-logprob histories (sampled token plus top-k) for captured
    # FINAL_ONLY HTTP requests; each HTTP frontend packs the requests it serves.
    # Requires flat_logprobs; off when absent.
    packed_capture_logprobs: NotRequired[bool]
    # Bound how long vLLM's front-end output loops may hold the generation actor's
    # event loop under a backlog: output_handler yields once per engine step and the
    # output-socket reader after this many ms of continuous work (20 is a good value).
    # Keeps refit and other control calls responsive. Requires async_engine: true.
    # None (default) disables it.
    output_loop_yield_budget_ms: NotRequired[float | None]
    # NeMo-Gym only. Schedule the later turns of rollouts already in flight
    # before the first turns of new ones: vLLM runs with
    # vllm_kwargs.scheduling_policy="priority", and Gym's policy model server
    # sends each model call's priority as minus its assistant turns
    # (vllm_model priority_by_turn), also through the Dynamo frontend. Not
    # supported with another vllm_kwargs.scheduling_policy. Default false.
    prioritize_later_turns: NotRequired[bool]
    # With prioritize_later_turns: a waiting request gains one turn of priority
    # per this many seconds in the queue, so the first turns of new rollouts are
    # not starved while later turns keep arriving. NeMo RL's chat server serves
    # each call at priority * aging + arrival time (ms), the order of the aged
    # priority at any instant. None (default) keeps strict turn priority.
    turn_priority_aging_s: NotRequired[float | None]
    # GIL switch interval of the async generation actor's process, in ms (Python's
    # default is 5). vLLM's output loop holds the GIL most of the time under a large
    # backlog, so a thread that releases it for a native call (the TransferQueue
    # client loop, the HTTP server) can wait up to this long to get it back, once per
    # call. 0.5 is a good value with token capture. Requires async_engine: true.
    # None (default) keeps Python's default.
    actor_gil_switch_interval_ms: NotRequired[float | None]
    # After the engine starts, collect once and freeze the surviving objects out of
    # later garbage collections, so a full collection scans only what serving
    # allocates. Requires async_engine: true. Default false.
    actor_gc_freeze: NotRequired[bool]
    # gc.set_threshold for the async generation actor's process, as
    # [gen0, gen1, gen2]. [50000, 50, 100] collects far less often than Python's
    # defaults when many requests are in flight. Requires async_engine: true.
    # None (default) keeps Python's defaults.
    actor_gc_threshold: NotRequired[list[int] | None]
    # Sampling cadence for the optional vLLM metrics logger.
    vllm_metrics_logger_interval: NotRequired[float]
    # Whether to show a tqdm progress bar during generation. Defaults to vLLM's own default (True) when absent. Only applies when async_engine is False.
    use_tqdm: NotRequired[bool]
    # By default, NeMo RL only has a Python handle to the vllm.LLM generation engine. The expose_http_server flag here will expose that generation engine as an HTTP server.
    # Exposing vLLM as a server is useful in instances where the multi-turn rollout is performed with utilities outside of NeMo RL, but the user still wants to take advantage of the refit logic in NeMo RL that keeps the policy and generation up to date.
    # Currently it will expose the /tokenize and /v1/chat/completions endpoints. Later on we may expose /v1/completions or /v1/responses.
    expose_http_server: NotRequired[bool]
    # Positive frontend process count sharing one engine and socket; 1
    # keeps a single frontend. Multiple processes require async HTTP serving.
    http_api_server_count: NotRequired[int]
    # Require `Authorization: Bearer <key>` on the exposed server's OpenAI routes
    # (/v1/* and /tokenize). VllmGeneration generates one random key per job, hands
    # it to the workers, and exposes it as `http_server_api_key` for the NeMo-Gym
    # model server. Needs expose_http_server; refused at setup without it.
    # Absent or false: the routes accept unauthenticated requests.
    http_server_api_key_required: NotRequired[bool]
    # The generated key. Filled by VllmGeneration in the copy of the config the
    # workers receive; never set in a YAML.
    http_server_api_key: NotRequired[str]
    # Environment variable containing the internal refit API key.
    http_refit_api_key_env_var: NotRequired[str | None]
    # Invalidate weight-dependent multimodal encoder outputs after a successful
    # async refit. Enable only when generation is quiesced during weight updates.
    reset_encoder_cache_after_weight_update: NotRequired[bool]
    # Fixed internal refit endpoint port for stable Kubernetes targetPorts.
    http_refit_server_port: NotRequired[int | None]
    # Fixed ZeroMQ relay port for stable Kubernetes targetPorts.
    zmq_refit_server_port: NotRequired[int | None]
    # These kwargs are passed to the vllm.LLM HTTP server Chat Completions endpoint config. Typically this will include things like tool parser, chat template, etc
    http_server_serving_chat_kwargs: NotRequired[dict[str, Any]]
    # Miscellaneous top level vLLM HTTP server arguments.
    # A filepath that can be imported to register a vLLM tool parser
    tool_parser_plugin: NotRequired[str]
    # Extra environment variables forwarded to every vLLM worker process. Useful
    # for per-recipe knobs (e.g. forcing a specific fused-MoE backend) without
    # affecting other test cases.
    env_vars: NotRequired[dict[str, str]]
    # Opt into vLLM's native reload_weights API for generic refit. The default
    # stays False so existing IPC/NCCL refit behavior keeps using NeMo-RL's
    # legacy loader path. Per-token NVFP4 rollout (nvfp4_pertoken_rollout)
    # uses native reload automatically over the default transport (CUDA IPC
    # when colocated, NCCL otherwise) regardless of this flag.
    refit_with_reload_api: NotRequired[bool]
    # A filepath that can be imported to register a vLLM reasoning parser
    reasoning_parser_plugin: NotRequired[str]


# Read by the removed Nemotron-H fp32 LM-head source patch. Rejected in configs
# so recipes that still set it fail instead of silently running a bf16 head.
LEGACY_VLLM_FP32_LM_HEAD_ENV_VAR = "NRL_VLLM_FP32_LM_HEAD"


def vllm_fp32_lm_head_enabled(
    vllm_cfg: VllmSpecificArgs | dict[str, Any],
) -> bool:
    """Return whether vLLM should compute logits with an fp32 LM head."""
    return bool(vllm_cfg.get("fp32_lm_head"))


def _merge_hf_overrides(
    generation: Mapping[str, Any],
    policy: Mapping[str, Any],
    path: str,
    conflicts: list[str],
) -> dict[str, Any]:
    merged = dict(generation)
    for key, value in policy.items():
        existing = generation.get(key)
        if isinstance(existing, Mapping) and isinstance(value, Mapping):
            merged[key] = _merge_hf_overrides(
                existing, value, f"{path}{key}.", conflicts
            )
        elif key in generation and existing != value:
            conflicts.append(f"{path}{key}")
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def merge_vllm_hf_overrides(
    vllm_kwargs: dict[str, Any], policy_config: Mapping[str, Any]
) -> None:
    """Sync ``vllm_kwargs["hf_overrides"]`` with ``policy.hf_config_overrides`` in place.

    The trainer and vLLM must load the same HF config, so a leaf set to different
    values in both dicts raises a ``ValueError`` naming its full path. Keys only set
    under ``policy.generation.vllm_kwargs.hf_overrides`` survive, including sub-keys
    of a nested config such as ``text_config``: they exist to correct the generation
    engine's view of the HF config without touching the trainer.
    """
    generation_overrides = vllm_kwargs.get("hf_overrides") or {}
    if not isinstance(generation_overrides, Mapping):
        raise ValueError("policy.generation.vllm_kwargs.hf_overrides must be a mapping")

    # Recurse into nested mappings: vLLM merges a nested PreTrainedConfig such as
    # text_config key by key (ModelConfig._apply_dict_overrides), and so does
    # AutoConfig.from_pretrained on the trainer side, so disjoint sub-keys agree.
    conflicts: list[str] = []
    merged = _merge_hf_overrides(
        generation_overrides,
        policy_config.get("hf_config_overrides") or {},
        "",
        conflicts,
    )
    if conflicts:
        raise ValueError(
            f"policy.generation.vllm_kwargs.hf_overrides sets {sorted(conflicts)} to "
            "values that differ from policy.hf_config_overrides. The trainer and vLLM "
            "must load the same HF config; remove these keys from "
            "vllm_kwargs.hf_overrides or make both values equal."
        )

    vllm_kwargs["hf_overrides"] = merged


class VllmDeltaCompressionConfig(BaseModel, extra="allow"):
    encoding: Literal["xor", "overwrite"] = "xor"
    sparse_bucket_size_bytes: PositiveInt = 512 * 1024**2
    export_chunk_bytes: dict[str, PositiveInt] = Field(
        default_factory=lambda: {"s3": 64 * 1024**2, "zmq": 256 * 1024**2}
    )
    zstd_threads: dict[str, NonNegativeInt] = Field(
        default_factory=lambda: {"s3": 0, "zmq": 0}
    )


class VllmRefitStorageConfig(BaseModel, extra="allow"):
    s3_bucket: str | None = None
    s3_region: str = "us-east-1"
    s3_prefix: str = "nemo-rl-refit"
    staging_dir: str = "/dev/shm"


class VllmRefitBaselineConfig(BaseModel, extra="allow"):
    in_memory: bool = False
    mmap_dir: str | None = None


class VllmRefitTuningConfig(BaseModel, extra="allow"):
    encode_workers: dict[str, PositiveInt] = Field(
        default_factory=lambda: {"s3": 8, "zmq": 8}
    )
    transfer_workers: dict[str, PositiveInt] = Field(
        default_factory=lambda: {"s3": 32, "zmq": 4}
    )
    zmq_retries: NonNegativeInt = 3
    zmq_relay_payload_workers: PositiveInt = 16
    zmq_relay_forward_workers: PositiveInt = 8
    apply_queue_depth: PositiveInt = 32
    apply_batch_size: PositiveInt = 8
    partition_workers: PositiveInt = 8


class VllmSparseRefitConfig(BaseModel, extra="allow"):
    delta_compression: VllmDeltaCompressionConfig = Field(
        default_factory=VllmDeltaCompressionConfig
    )
    storage: VllmRefitStorageConfig = Field(default_factory=VllmRefitStorageConfig)
    baseline: VllmRefitBaselineConfig = Field(default_factory=VllmRefitBaselineConfig)
    tuning: VllmRefitTuningConfig = Field(default_factory=VllmRefitTuningConfig)
    verify_samples_per_payload: NonNegativeInt = 0
    request_timeout_s: PositiveFloat = 600.0


class VllmNixlRefitConfig(BaseModel, extra="forbid"):
    update_weights_bucket_memory_ratio: Annotated[float, Field(gt=0, lt=1)] = 0.05
    device: str = "cuda"
    backend_name: str = "UCX"
    backend_init_params: dict[str, Any] | None = None
    release_after_refit: bool = False
    shard_expert_weights: bool = False


class VllmCheckpointEnginePluginConfig(BaseModel, extra="allow"):
    update_weights_bucket_memory_ratio: Annotated[float, Field(gt=0, lt=1)] = 0.05
    release_after_refit: bool = False


class VllmRefitConfig(BaseModel, extra="allow"):
    sparse: VllmSparseRefitConfig = Field(default_factory=VllmSparseRefitConfig)
    nixl: VllmNixlRefitConfig = Field(default_factory=VllmNixlRefitConfig)


class VllmConfig(GenerationConfig):
    vllm_cfg: VllmSpecificArgs
    vllm_kwargs: NotRequired[dict[str, Any]]
    # Per-token NVFP4 W4A4 rollout (TE-training flow; no ModelOpt training).
    # Mutually exclusive with quant_cfg/real_quant below. Defaults and validation
    # live in NvFp4PerTokenRolloutConfig.
    nvfp4_pertoken_rollout: NotRequired[NvFp4PerTokenRolloutConfig]
    # Null uses the topology default (IPC colocated, NCCL non-colocated).
    # Built-ins select sparse delta over S3/ZeroMQ or NIXL.
    # A custom checkpoint engine may use a ``module:ClassName`` selector.
    refit_transport: NotRequired[VllmRefitSelector | str | None]
    refit_cfg: NotRequired[VllmRefitConfig | None]
    # LoRA policies use vLLM's factorized adapter runtime by default. Set to
    # ``merged`` to opt into materializing and refitting full ``W + BA`` weights.
    lora_refit_mode: NotRequired[LoraRefitMode]

    # ModelOpt recipe used for simulated quantization in vLLM.
    quant_cfg: NotRequired[str | None]
    # Initialize vLLM from the policy-produced ModelOpt deployment config and
    # stream canonical packed weights instead of simulated-quant tensors.
    real_quant: NotRequired[bool]
    # Required when real_quant is true. Disabling CPU offload keeps packed export
    # tensors on GPU for default CUDA-IPC or collective refit.
    real_quant_export_cpu_offload: NotRequired[bool]

    # FQN of a worker extension class to use instead of the backend default.
    # Must subclass the backend worker and be in ACTOR_ENVIRONMENT_REGISTRY.
    # With quant_cfg or real_quant, this must name the sync/async ModelOpt worker;
    # when unset, it is filled automatically with a warning.
    worker_extension_cls_fqn: NotRequired[str | None]

    # Serve these same workers behind Dynamo's frontend (OpenAI API and KV-aware
    # router). Every other vLLM setting keeps its meaning. Implies
    # vllm_cfg.async_engine, since Dynamo drives the engine's AsyncLLM.
    dynamo: NotRequired[bool]
    # Optional frontend and registration settings; DynamoCfg holds the defaults.
    dynamo_cfg: NotRequired[DynamoCfg]


def resolve_vllm_logprobs_mode(config: VllmConfig) -> str | None:
    """The engine's logprobs_mode; vllm_cfg overrides vllm_kwargs as in the worker.

    None means vLLM's default, raw_logprobs.
    """
    logprobs_mode = (config.get("vllm_cfg") or {}).get("logprobs_mode")
    if logprobs_mode is None:
        logprobs_mode = (config.get("vllm_kwargs") or {}).get("logprobs_mode")
    return logprobs_mode


def resolve_vllm_kv_cache_dtype(vllm_cfg: VllmSpecificArgs) -> str:
    """Return the selected cache format and validate dynamic FP8 precision."""
    kv_cache_dtype = vllm_cfg["kv_cache_dtype"]
    if kv_cache_dtype == "fp8_per_token_head" and vllm_cfg.get("precision") != "fp8":
        raise ValueError("fp8_per_token_head requires precision='fp8'")
    return kv_cache_dtype


def validate_vllm_quantization_config(config: VllmConfig) -> None:
    """Reject quantization options that would otherwise be silently ignored."""
    vllm_cfg = config.get("vllm_cfg")
    if vllm_cfg is None:
        return
    if vllm_cfg.get("kv_cache_dtype") == "fp8_per_token_head":
        resolve_vllm_kv_cache_dtype(vllm_cfg)
        if config.get("real_quant"):
            raise ValueError("fp8_per_token_head does not support real_quant")
        vllm_kwargs = config.get("vllm_kwargs") or {}
        attention_config = vllm_kwargs.get("attention_config") or {}
        for backend in (
            vllm_kwargs.get("attention_backend"),
            attention_config.get("backend"),
        ):
            if backend is not None and backend != "TRITON_ATTN":
                raise ValueError(
                    "kv_cache_dtype='fp8_per_token_head' requires TRITON_ATTN; "
                    "set vllm_kwargs.attention_backend or "
                    "vllm_kwargs.attention_config.backend to 'TRITON_ATTN'. "
                    f"Got {backend!r}."
                )
    refit_prequantize = vllm_cfg.get("refit_prequantize")
    if refit_prequantize is not None and not isinstance(refit_prequantize, bool):
        raise ValueError(
            "policy.generation.vllm_cfg.refit_prequantize must be a boolean."
        )
    if refit_prequantize and not (
        vllm_cfg.get("precision") == "fp8" and vllm_cfg.get("is_mx") is True
    ):
        raise ValueError(
            "policy.generation.vllm_cfg.refit_prequantize requires "
            "precision='fp8' and is_mx=true."
        )
    if refit_prequantize and config.get("refit_transport") == "nccl_reshard":
        raise ValueError(
            "policy.generation.vllm_cfg.refit_prequantize is not supported with "
            "nccl_reshard; that transport owns its weight-format conversion."
        )
    if refit_prequantize and vllm_cfg.get("refit_with_reload_api"):
        raise ValueError(
            "policy.generation.vllm_cfg.refit_prequantize is not supported with "
            "refit_with_reload_api; prequantized refit uses receiver scale names "
            "that are not accepted by vLLM's native reload path."
        )


def validate_vllm_async_actor_settings(config: VllmConfig) -> None:
    """Reject async-actor options that would otherwise be silently ignored."""
    vllm_cfg = config.get("vllm_cfg")
    if vllm_cfg is None:
        return
    api_server_count = vllm_cfg.get("http_api_server_count", 1)
    if api_server_count < 1:
        raise ValueError("http_api_server_count must be a positive integer")
    if api_server_count > 1:
        if not (vllm_cfg.get("async_engine") and vllm_cfg.get("expose_http_server")):
            raise ValueError(
                "Multiple API servers require async_engine=true and expose_http_server=true"
            )
        if config.get("refit_transport") in VLLM_SPARSE_REFIT_TRANSPORTS:
            raise ValueError("Multiple HTTP API servers do not support sparse refit")
        vllm_kwargs = config.get("vllm_kwargs") or {}
        data_parallel_size = vllm_kwargs.get("data_parallel_size")
        tp_size = vllm_cfg.get("tensor_parallel_size")
        ep_size = vllm_cfg.get("expert_parallel_size")
        if (
            (data_parallel_size is not None and data_parallel_size != 1)
            or vllm_kwargs.get("data_parallel_backend") == "ray"
            or (
                tp_size is not None
                and ep_size is not None
                and resolve_vllm_dp_size(tp_size, ep_size) != 1
            )
        ):
            raise ValueError(
                "Multiple HTTP API servers require local vLLM DP=1 and "
                "data_parallel_backend other than 'ray'"
            )
    if vllm_cfg.get("flat_logprobs") and not (
        vllm_cfg.get("async_engine") and vllm_cfg.get("expose_http_server")
    ):
        raise ValueError(
            "policy.generation.vllm_cfg.flat_logprobs only applies to requests "
            "through the async engine's HTTP server; it requires async_engine: true "
            "and expose_http_server: true."
        )
    scheduling_policy = (config.get("vllm_kwargs") or {}).get("scheduling_policy")
    if vllm_cfg.get("prioritize_later_turns") and scheduling_policy != "priority":
        raise ValueError(
            "policy.generation.vllm_cfg.prioritize_later_turns requires "
            "policy.generation.vllm_kwargs.scheduling_policy='priority', which "
            f"NeMo-Gym setup sets; got {scheduling_policy!r}."
        )
    aging_s = vllm_cfg.get("turn_priority_aging_s")
    if aging_s is not None:
        if not vllm_cfg.get("prioritize_later_turns"):
            raise ValueError(
                "policy.generation.vllm_cfg.turn_priority_aging_s ages the turn "
                "priorities of prioritize_later_turns, which is not set. Set "
                "prioritize_later_turns: true or unset turn_priority_aging_s."
            )
        if aging_s <= 0:
            raise ValueError(
                "policy.generation.vllm_cfg.turn_priority_aging_s must be positive, "
                f"got {aging_s}."
            )
    if vllm_cfg.get("packed_capture_logprobs") and not vllm_cfg.get("flat_logprobs"):
        raise ValueError(
            "policy.generation.vllm_cfg.packed_capture_logprobs requires "
            f"flat_logprobs: true, got {vllm_cfg.get('flat_logprobs')!r}"
        )
    budget_ms = vllm_cfg.get("output_loop_yield_budget_ms")
    if budget_ms is not None:
        if not vllm_cfg.get("async_engine"):
            raise ValueError(
                "policy.generation.vllm_cfg.output_loop_yield_budget_ms requires "
                "async_engine: true."
            )
        if budget_ms <= 0:
            raise ValueError(
                "policy.generation.vllm_cfg.output_loop_yield_budget_ms must be "
                f"positive (or null to disable), got {budget_ms}."
            )
    interval_ms = vllm_cfg.get("actor_gil_switch_interval_ms")
    threshold = vllm_cfg.get("actor_gc_threshold")
    for key, set_ in (
        ("actor_gil_switch_interval_ms", interval_ms is not None),
        ("actor_gc_freeze", bool(vllm_cfg.get("actor_gc_freeze"))),
        ("actor_gc_threshold", threshold is not None),
    ):
        if set_ and not vllm_cfg.get("async_engine"):
            raise ValueError(
                f"policy.generation.vllm_cfg.{key} requires async_engine: true."
            )
    if interval_ms is not None and interval_ms <= 0:
        raise ValueError(
            "policy.generation.vllm_cfg.actor_gil_switch_interval_ms must be "
            f"positive (or null for Python's default), got {interval_ms}."
        )
    if threshold is not None and (
        len(threshold) != 3
        or any(
            not isinstance(x, int) or isinstance(x, bool) or x < 0 for x in threshold
        )
    ):
        raise ValueError(
            "policy.generation.vllm_cfg.actor_gc_threshold must be three "
            f"non-negative integers [gen0, gen1, gen2] (or null), got {threshold}."
        )


def enable_vllm_turn_priority(config: VllmConfig) -> None:
    """Serve vLLM with the priority scheduling policy for ``prioritize_later_turns``.

    NeMo-Gym setup calls this; Gym's policy model server sends the priorities.
    """
    vllm_kwargs = config.setdefault("vllm_kwargs", {})
    if vllm_kwargs.get("scheduling_policy") not in (None, "priority"):
        raise ValueError(
            "policy.generation.vllm_cfg.prioritize_later_turns runs vLLM with "
            "scheduling_policy='priority', but policy.generation.vllm_kwargs."
            f"scheduling_policy is {vllm_kwargs['scheduling_policy']!r}. Remove "
            "vllm_kwargs.scheduling_policy, or set prioritize_later_turns to false."
        )
    vllm_kwargs["scheduling_policy"] = "priority"


def aged_turn_priority(priority: int, *, aging_s: float, arrival_ms: int) -> int:
    """The vLLM priority that serves ``priority`` with ``turn_priority_aging_s`` aging.

    A request that has waited ``w`` seconds has aged priority
    ``priority - w / aging_s``. Between two waiting requests the current time
    cancels, so their order is that of ``priority + arrival / aging_s``, fixed
    at arrival; scaled by ``aging_s`` in milliseconds it is an integer vLLM's
    static priority heap can order (smaller first, as vLLM serves them).
    """
    return priority * round(aging_s * 1000) + arrival_ms


def resolve_vllm_video_config(config: VllmConfig) -> VllmVideoConfig | None:
    """Validate and return the optional vLLM video sampling contract."""
    vllm_config = cast(dict[str, Any], config["vllm_cfg"])
    if "video_loader" in vllm_config:
        raise ValueError(
            "policy.generation.vllm_cfg.video_loader is not supported; "
            "use policy.generation.vllm_cfg.video"
        )

    raw_video_config = vllm_config.get("video")
    if raw_video_config is None:
        return None
    return VllmVideoConfig.model_validate(raw_video_config)


def materialize_vllm_video_config(
    policy_config: dict[str, Any], data_config: dict[str, Any]
) -> None:
    """Apply one video contract to tokenizer, data, and vLLM request config."""
    generation_config = policy_config["generation"]
    if generation_config["backend"] != "vllm":
        return

    video_config = resolve_vllm_video_config(generation_config)
    if video_config is None:
        return

    # Keep the normalized value dict-shaped for OmegaConf/Ray serialization.
    generation_config["vllm_cfg"]["video"] = video_config.model_dump()

    tokenizer_video_config = policy_config["tokenizer"].setdefault("video", {})
    tokenizer_video_config["num_frames"] = video_config.num_frames

    # TODO(rohitrango): Let ProcessorInterface materialize model-specific data keys.
    data_defaults = data_config.setdefault("default", {})
    data_defaults.update(
        {
            "num_frames": video_config.num_frames,
            "video_sampling_style": video_config.sampling_style,
            "video_temporal_patch_size": video_config.temporal_patch_size,
        }
    )

    vllm_kwargs = generation_config.get("vllm_kwargs")
    if vllm_kwargs is None:
        raise ValueError(
            "policy.generation.vllm_kwargs is required when vllm_cfg.video is set"
        )
    limit_mm_per_prompt = vllm_kwargs.get("limit_mm_per_prompt")
    if not isinstance(limit_mm_per_prompt, dict):
        raise ValueError(
            "policy.generation.vllm_kwargs.limit_mm_per_prompt must configure video"
        )
    video_limit = limit_mm_per_prompt.get("video")
    if not isinstance(video_limit, dict):
        raise ValueError(
            "policy.generation.vllm_kwargs.limit_mm_per_prompt.video must be a mapping"
        )
    video_limit["num_frames"] = video_config.num_frames

    media_io_kwargs = vllm_kwargs.setdefault("media_io_kwargs", {})
    if not isinstance(media_io_kwargs, dict):
        raise ValueError(
            "policy.generation.vllm_kwargs.media_io_kwargs must be a mapping"
        )
    video_media_io_kwargs = media_io_kwargs.setdefault("video", {})
    if not isinstance(video_media_io_kwargs, dict):
        raise ValueError(
            "policy.generation.vllm_kwargs.media_io_kwargs.video must be a mapping"
        )
    # VideoMediaIO otherwise defaults to 32 independently of the policy-side
    # frame count. Materializing the value here makes a mismatch impossible.
    video_media_io_kwargs["num_frames"] = video_config.num_frames


# Entry points with end-to-end coverage for the per-token NVFP4 rollout.
# Every other entry point shares the same Megatron training worker and vLLM
# refit path, so the mode is expected to work there, but is unvalidated.
NVFP4_PERTOKEN_VALIDATED_ENTRY_POINTS = frozenset({"grpo", "single_controller"})


def parse_nvfp4_pertoken_rollout(
    config: VllmConfig,
) -> NvFp4PerTokenRolloutConfig | None:
    """Parse the optional per-token rollout block under its strict schema."""
    raw = config.get("nvfp4_pertoken_rollout")
    if raw is None:
        return None
    parsed = NvFp4PerTokenRolloutConfig.model_validate(raw)
    return parsed if parsed.enabled else None


def normalize_nvfp4_pertoken_policy_config(
    policy_config: Mapping[str, Any],
    *,
    entry_point: str = "grpo",
) -> None:
    """Derive rollout BF16 exclusions from the policy's Megatron boundary.

    This runs on the driver before generation workers are created so trainer
    and rollout actors receive one normalized precision contract.

    ``entry_point`` names the calling algorithm so an unvalidated one warns
    instead of appearing supported; see
    ``NVFP4_PERTOKEN_VALIDATED_ENTRY_POINTS``.
    """
    generation_config = policy_config.get("generation") or {}
    if generation_config.get("backend") != "vllm":
        return
    rollout = parse_nvfp4_pertoken_rollout(cast(VllmConfig, generation_config))
    if rollout is None:
        return
    if entry_point not in NVFP4_PERTOKEN_VALIDATED_ENTRY_POINTS:
        warnings.warn(
            "generation.nvfp4_pertoken_rollout has end-to-end coverage on "
            f"{sorted(NVFP4_PERTOKEN_VALIDATED_ENTRY_POINTS)} only. {entry_point} "
            "reuses the same Megatron training worker and vLLM refit path, so the "
            "mode is expected to work, but it has not been validated there.",
            UserWarning,
            stacklevel=2,
        )

    from transformers import AutoConfig

    model_name = policy_config.get("model_name")
    if not model_name:
        raise ValueError(
            "NVFP4 per-token boundary resolution requires policy.model_name"
        )
    overrides = policy_config.get("hf_config_overrides") or {}
    hf_config = AutoConfig.from_pretrained(
        model_name, trust_remote_code=True, **overrides
    )
    text_config = getattr(hf_config, "text_config", None)
    num_hidden_layers = overrides.get("num_hidden_layers")
    if num_hidden_layers is None:
        num_hidden_layers = getattr(hf_config, "num_hidden_layers", None)
    if num_hidden_layers is None and text_config is not None:
        num_hidden_layers = getattr(text_config, "num_hidden_layers", None)
    if num_hidden_layers is None:
        raise ValueError(
            "NVFP4 per-token boundary resolution requires num_hidden_layers "
            "in the HF config"
        )

    megatron_cfg = policy_config.get("megatron_cfg") or {}
    first_last_layers_bf16 = bool(megatron_cfg.get("first_last_layers_bf16", False))
    num_start = int(
        megatron_cfg.get(
            "num_layers_at_start_in_bf16",
            MCORE_DEFAULT_NUM_LAYERS_AT_START_IN_BF16,
        )
        or 0
    )
    num_end = int(
        megatron_cfg.get(
            "num_layers_at_end_in_bf16",
            MCORE_DEFAULT_NUM_LAYERS_AT_END_IN_BF16,
        )
        or 0
    )
    raw_rollout = generation_config.setdefault("nvfp4_pertoken_rollout", {})
    # A user-written value is only cross-checked; the Megatron boundary below
    # is what the rollout ends up using.
    expected_ignore = (
        rollout.additional_ignore if "additional_ignore" in raw_rollout else None
    )
    resolved = resolve_boundary_ignore_patterns(
        num_hidden_layers=int(num_hidden_layers),
        first_last_layers_bf16=first_last_layers_bf16,
        num_layers_at_start_in_bf16=num_start,
        num_layers_at_end_in_bf16=num_end,
        expected_additional_ignore=expected_ignore,
    )
    raw_rollout["additional_ignore"] = resolved
    print(
        "[nvfp4_pertoken] derived rollout BF16 decoder layers from Megatron: "
        f"{resolved}",
        flush=True,
    )
    _apply_trace_config(policy_config, rollout, hf_config, resolved, entry_point)


# Entry points whose rollout path returns TRACE rows to the trainer.
TRACE_ENTRY_POINTS = frozenset({"single_controller"})


def _apply_trace_config(
    policy_config: Mapping[str, Any],
    rollout: NvFp4PerTokenRolloutConfig,
    hf_config: Any,
    bf16_ignore: list[str],
    entry_point: str,
) -> None:
    """Export TRACE settings to the rollout and trainer workers' env."""
    from nemo_rl.models.generation.vllm.quantization.nvfp4_pertoken_config import (
        boundary_layer_indices,
    )
    from nemo_rl.quantization.trace.config import resolve_trace_env

    env = resolve_trace_env(
        rollout.trace, hf_config, boundary_layer_indices(bf16_ignore)
    )
    generation_config = cast(dict[str, Any], policy_config["generation"])
    if not env:
        for cfg in (
            generation_config.get("vllm_cfg"),
            policy_config.get("megatron_cfg"),
        ):
            env_vars = cfg.get("env_vars") if isinstance(cfg, dict) else None
            if isinstance(env_vars, dict):
                env_vars.pop("NRL_TRACE_LAYERS", None)
                env_vars.pop("NRL_TRACE_QAT_LAYERS", None)
        return
    vllm_cfg = generation_config["vllm_cfg"]
    megatron_cfg = cast(dict[str, Any], policy_config["megatron_cfg"])
    if entry_point not in TRACE_ENTRY_POINTS:
        raise ValueError(
            "nvfp4_pertoken_rollout.trace supports "
            f"{sorted(TRACE_ENTRY_POINTS)} only, got {entry_point}"
        )
    if not vllm_cfg.get("async_engine"):
        raise ValueError(
            "nvfp4_pertoken_rollout.trace requires vllm_cfg.async_engine=true"
        )
    if (vllm_cfg.get("http_api_server_count") or 1) != 1:
        raise ValueError(
            "nvfp4_pertoken_rollout.trace requires vllm_cfg.http_api_server_count=1"
        )
    if (vllm_cfg.get("pipeline_parallel_size") or 1) != 1:
        raise ValueError(
            "nvfp4_pertoken_rollout.trace requires vllm_cfg.pipeline_parallel_size=1"
        )
    vllm_kwargs = generation_config.setdefault("vllm_kwargs", {})
    if (vllm_kwargs.get("data_parallel_size") or 1) != 1:
        raise ValueError(
            "nvfp4_pertoken_rollout.trace requires vllm_kwargs.data_parallel_size=1"
        )
    tp = vllm_cfg.get("tensor_parallel_size", 1)
    if tp != 1 and vllm_cfg.get("expert_parallel_size", 1) != tp:
        # TP-sharded experts quantize each fc2 slice with its own per-token
        # scale; expert parallel keeps every expert whole on one rank.
        raise ValueError(
            "nvfp4_pertoken_rollout.trace with vLLM tensor_parallel_size>1 requires "
            "expert_parallel_size == tensor_parallel_size"
        )
    if not (policy_config.get("router_replay") or {}).get("enabled"):
        raise ValueError(
            "nvfp4_pertoken_rollout.trace rides on router replay; set "
            "policy.router_replay.enabled=true"
        )
    if (megatron_cfg.get("expert_tensor_parallel_size") or 1) != 1:
        raise ValueError(
            "nvfp4_pertoken_rollout.trace requires "
            "megatron_cfg.expert_tensor_parallel_size=1"
        )
    if megatron_cfg.get("moe_shared_expert_overlap"):
        raise ValueError(
            "nvfp4_pertoken_rollout.trace does not support "
            "megatron_cfg.moe_shared_expert_overlap=true"
        )
    if megatron_cfg.get("moe_apply_probs_on_input"):
        raise ValueError(
            "nvfp4_pertoken_rollout.trace does not support "
            "megatron_cfg.moe_apply_probs_on_input=true"
        )
    if vllm_kwargs.get("async_scheduling") is True:
        raise ValueError(
            "nvfp4_pertoken_rollout.trace requires vllm_kwargs.async_scheduling=false"
        )
    # Router replay's aux output asserts when a refit reset meets an in-flight async step.
    vllm_kwargs["async_scheduling"] = False
    for cfg in (vllm_cfg, megatron_cfg):
        env_vars = cfg.get("env_vars") or {}
        env_vars.update(env)
        cfg["env_vars"] = env_vars
    print(f"[trace] resolved TRACE env: {env}", flush=True)


def validate_nvfp4_pertoken_generation(
    config: VllmConfig, *, is_eval: bool
) -> NvFp4PerTokenRolloutConfig | None:
    """Reject topology and rollout combinations unsupported by per-token NVFP4."""
    rollout = parse_nvfp4_pertoken_rollout(config)
    if rollout is None:
        return None
    if is_eval:
        raise ValueError(
            "generation.nvfp4_pertoken_rollout does not support standalone evaluation"
        )
    if config.get("quant_cfg") is not None or config.get("real_quant"):
        raise ValueError(
            "generation.nvfp4_pertoken_rollout is mutually exclusive with "
            "generation.quant_cfg and generation.real_quant"
        )
    if config.get("refit_transport") not in (None, "nccl_reshard"):
        raise ValueError(
            "generation.nvfp4_pertoken_rollout supports refit_transport=null or "
            f"'nccl_reshard', got {config.get('refit_transport')!r}"
        )
    vllm_cfg = config["vllm_cfg"]
    if vllm_cfg["pipeline_parallel_size"] > 1:
        raise ValueError(
            "generation.nvfp4_pertoken_rollout does not support vLLM PP>1 yet: "
            "a stage that owns quantized layers rejects another stage's expert "
            "weights during refit. Set generation.vllm_cfg.pipeline_parallel_size=1."
        )
    tp = vllm_cfg.get("tensor_parallel_size", 1)
    ep = vllm_cfg.get("expert_parallel_size")
    if config.get("refit_transport") == "nccl_reshard" and tp > 1 and ep != tp:
        raise ValueError(
            "generation.nvfp4_pertoken_rollout with nccl_reshard requires "
            "vLLM EP=TP when TP>1"
        )
    if ep not in (1, tp):
        raise ValueError(
            "generation.nvfp4_pertoken_rollout requires vLLM EP=1 or EP=TP "
            f"(got EP={ep}, TP={tp})"
        )
    if vllm_cfg.get("kv_cache_dtype") != "auto":
        raise ValueError(
            "generation.nvfp4_pertoken_rollout requires kv_cache_dtype=auto"
        )
    if vllm_cfg.get("precision") != "bfloat16":
        raise ValueError(
            "generation.nvfp4_pertoken_rollout requires vLLM precision=bfloat16"
        )
    speculative_config = (config.get("vllm_kwargs") or {}).get("speculative_config")
    if speculative_config and not (
        isinstance(speculative_config, dict)
        and speculative_config.get("num_speculative_tokens") == 0
    ):
        raise ValueError(
            "generation.nvfp4_pertoken_rollout does not support speculative decoding"
        )
    return rollout


def validate_nvfp4_pertoken_model(hf_config: Any) -> None:
    """Preflight the model before vLLM performs constructed-model validation."""
    if get_num_routed_experts(hf_config) is None:
        architectures = getattr(hf_config, "architectures", []) or []
        raise ValueError(
            "generation.nvfp4_pertoken_rollout requires a model with routed "
            f"experts; no routed-expert count was found for {architectures or 'the HF config'}."
        )


NATIVE_MXFP8_LINEAR_KERNELS = {
    "flashinfer_cutedsl": "FlashInferCutedslMxfp8LinearKernel",
    "flashinfer_trtllm": "FlashInferTrtllmMxfp8LinearKernel",
}


def _requested_linear_backend(config: VllmConfig) -> str | None:
    vllm_kwargs = config.get("vllm_kwargs") or {}
    kernel_config = vllm_kwargs.get("kernel_config") or {}
    backend = vllm_kwargs.get("linear_backend")
    if isinstance(backend, str):
        backend = backend.lower().replace("-", "_")
    if backend in (None, "auto") and isinstance(kernel_config, Mapping):
        backend = kernel_config.get("linear_backend") or backend
    return backend.lower().replace("-", "_") if isinstance(backend, str) else None


def _reject_native_mxfp8_linear_refit_transport(
    config: VllmConfig, transport: str
) -> None:
    """Reject native MXFP8 linear kernels on refit transports that bypass reload."""
    vllm_cfg = config.get("vllm_cfg") or {}
    if not (vllm_cfg.get("precision") == "fp8" and vllm_cfg.get("is_mx") is True):
        return
    linear_backend = _requested_linear_backend(config)
    if linear_backend not in NATIVE_MXFP8_LINEAR_KERNELS:
        return
    raise ValueError(
        f"refit_transport={transport!r} does not support native MXFP8 linear "
        f"kernels (linear_backend={linear_backend!r}). Use refit_transport=null "
        "(collective/IPC) or a non-native linear_backend."
    )


def normalize_vllm_refit_config(config: VllmConfig) -> VllmRefitConfig | None:
    """Validate the selected refit transport and resolve its scoped defaults."""
    validate_vllm_quantization_config(config)
    rollout = parse_nvfp4_pertoken_rollout(config)
    if cast(dict[str, Any], config).get("checkpoint_engine") is not None:
        raise ValueError(
            "policy.generation.checkpoint_engine was replaced by "
            "policy.generation.refit_transport='nixl' and "
            "policy.generation.refit_cfg.nixl."
        )
    transport = config.get("refit_transport")
    if rollout is not None and transport not in (None, "nccl_reshard"):
        raise ValueError(
            "generation.nvfp4_pertoken_rollout supports refit_transport=null or "
            f"'nccl_reshard', got {transport!r}"
        )
    if transport is None:
        return None
    _reject_native_mxfp8_linear_refit_transport(config, transport)
    if transport == "nccl_reshard":
        # nccl_reshard doesn't takes refit_cfg.
        return None
    if transport not in get_args(VllmRefitSelector) and ":" not in transport:
        raise ValueError(
            f"Unknown vLLM refit transport {transport!r}: expected null, "
            "'nccl_reshard', 'vllm_s3_sparse', 'vllm_zmq_sparse', 'nixl', or a "
            "'module:ClassName' checkpoint-engine path."
        )
    # The encoder-cache reset is implemented only on the collective/IPC and
    # nccl_reshard async refit paths (both returned above). Fail loudly rather
    # than let other transports silently keep stale multimodal encoder outputs
    # across weight updates. Some callers re-validate partial generation
    # configs (e.g. worker-side NIXL setup), so vllm_cfg may be absent here.
    vllm_cfg = config.get("vllm_cfg")
    if vllm_cfg and vllm_cfg.get("reset_encoder_cache_after_weight_update"):
        raise ValueError(
            "vllm_cfg.reset_encoder_cache_after_weight_update is not supported "
            f"with refit_transport={transport!r}: this transport's refit path "
            "does not reset the multimodal encoder cache, so stale multimodal "
            "embeddings would silently survive weight updates. Supported "
            "transports: null (collective/IPC) and 'nccl_reshard'."
        )
    refit_config = VllmRefitConfig.model_validate(config.get("refit_cfg") or {})
    if ":" in transport:
        plugin_config = (refit_config.model_extra or {}).get(transport)
        if plugin_config is None:
            raise ValueError(
                f"Custom checkpoint-engine transport {transport!r} requires "
                f"policy.generation.refit_cfg[{transport!r}]."
            )
        VllmCheckpointEnginePluginConfig.model_validate(plugin_config)
    config["refit_cfg"] = refit_config
    return refit_config
