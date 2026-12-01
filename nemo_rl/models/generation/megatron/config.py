# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

from collections.abc import Mapping
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    NotRequired,
    Optional,
    TypedDict,
    cast,
)

from pydantic import BaseModel, ConfigDict, PositiveInt

from nemo_rl.models.generation.interfaces import GenerationConfig
from nemo_rl.models.policy import Fp8Config, PolicyConfig
from nemo_rl.utils.packed_tensor import get_target_packed_tensor_size

if TYPE_CHECKING:
    from nemo_rl.models.generation.dynamo.config import DynamoCfg


# Ray fixes a concurrency group's size when it registers the worker class.
MAX_GENERATION_CALLS = 1 << 16


def check_generation_calls(
    max_inflight_prompts: int, generations_per_prompt: int
) -> None:
    """Validate the maximum number of streaming calls sent to generation rank zero."""
    calls = max_inflight_prompts * generations_per_prompt
    if calls > MAX_GENERATION_CALLS:
        raise ValueError(
            f"async_rl.max_inflight_prompts x num_generations_per_prompt = {calls} "
            f"generation calls in flight, above the Megatron worker limit of {MAX_GENERATION_CALLS}"
        )


def resolve_refit_execution_batch_bytes(configured_bytes: int | None) -> int:
    """Resolve native MCore staging bytes using NeMo-RL's collective default."""
    if configured_bytes is None:
        return get_target_packed_tensor_size()
    if configured_bytes <= 0:
        raise ValueError(
            "policy.generation.mcore_generation_config."
            "refit_execution_batch_bytes must be positive or null."
        )
    return configured_bytes


def resolve_mamba_memory_ratio(
    *, is_hybrid_model: bool, max_requests: int | None, num_speculative_tokens: int
) -> float | None:
    """Let native inference budget exact state sizes for an explicit request limit."""
    if not is_hybrid_model or max_requests is not None:
        return None
    return 0.1 + 0.1 * num_speculative_tokens


class MediaPromptSpecOverrides(BaseModel):
    """Partial MCore `MediaPromptSpec`. Omitted fields keep the wrapper's defaults."""

    model_config = ConfigDict(extra="forbid")

    model_token: Optional[str] = None
    prefix: Optional[str] = None
    suffix: Optional[str] = None
    input_marker: Optional[str] = None
    content_part_separator: Optional[str] = None
    expansion_mode: Optional[Literal["single", "temporal_patch"]] = None
    include_frame_timestamps_for_nemotron_vl: Optional[bool] = None


class MultimodalPromptConfigOverrides(BaseModel):
    """Partial MCore `MultimodalPromptConfig`. Omitted fields keep the wrapper's defaults."""

    model_config = ConfigDict(extra="forbid")

    image_spec: Optional[MediaPromptSpecOverrides] = None
    video_spec: Optional[MediaPromptSpecOverrides] = None
    content_part_order: Optional[Literal["preserve", "media_first"]] = None


class EngineLayoutOverrides(BaseModel, extra="forbid"):
    """Parallel layout a prefill or decode engine uses instead of the shared one.

    A field left ``None`` keeps the shared layout for that dimension. The KV
    handoff reshards the cache between the two sides, so prefill and decode
    engines may span different numbers of GPUs.
    """

    tensor_model_parallel_size: PositiveInt | None = None
    pipeline_model_parallel_size: PositiveInt | None = None


# Per-role layout keys of mcore_generation_config: they size one prefill or
# decode engine behind Dynamo and never reach a model's megatron_cfg.
ENGINE_ROLE_KEYS = ("prefill_engine", "decode_engine")


class MCoreGenerationSpecificArgs(TypedDict):
    """Megatron fields related only to inference.

    Any fields not declared here but declared in the training-side config can be overwritten.
    For example, Megatron inference might want `transformer_impl: "inference_optimized"`,
    while Megatron training might want `transformer_impl: "transformer_engine"`.
    `prefill_engine` and `decode_engine` are the exception: they are popped before
    the merge and never reach `megatron_cfg`.
    """

    expose_http_server: bool
    http_server_num_replicas: NotRequired[int]
    parsers: list[str]
    buffer_size_gb: int
    block_size_tokens: int
    max_tokens: int
    # Optional cap on concurrent requests; MCore derives it from the KV pool when unset.
    max_requests: NotRequired[int]
    max_model_len: int

    # None disables CUDA-graph bucket construction; -1 selects automatic
    # sizing; positive values request a fixed maximum bucket count.
    num_cuda_graphs: int | None
    use_cuda_graphs_for_non_decode_steps: bool
    cuda_graph_impl: str
    # How the captured CUDA-graph token-count sizes are spaced. Options:
    # - 'exponential': log-spaced graphs for all request types.
    # - 'linear': densely spaced graphs for all request types.
    # - 'hybrid': exponential prefill/mixed graphs and linear decode graphs (MCore default).
    cuda_graph_sizing_distribution: NotRequired[
        Literal["exponential", "linear", "hybrid"]
    ]
    # Token ceiling for captured prefill/mixed CUDA graphs. MCore default: 512.
    cuda_graph_max_tokens: NotRequired[int]
    # Inference CUDA-graph scope. Options:
    # - 'none': inference runs in eager mode (no CUDA graphs).
    # - 'layer': graphs are owned at the per-layer boundary (TransformerLayer / MambaLayer).
    # - 'block': graphs are owned at the enclosing block (TransformerBlock / HybridBlock).
    # Only meaningful when cuda_graph_impl='local'.
    inference_cuda_graph_scope: NotRequired[str]
    # Required for EP>1 + inference CUDA graphs, except when using the
    # `inference_optimized` transformer implementation.
    moe_pad_experts_for_cuda_graph_inference: NotRequired[bool]

    materialize_only_last_token_logits: bool
    enable_chunked_prefill: bool
    enable_prefix_caching: bool

    # Dynamic-batching scheduler mode. Options:
    # - 'legacy': resolve the previous forward pass before preparing the next one.
    # - 'async': overlap the scheduling phases by preparing the next forward pass
    #   before resolving the previous one, hiding scheduler CPU time behind GPU
    #   compute. For any step it cannot overlap (prefill, paused requests,
    #   KV-cache pressure) mcore drops to a non-overlapped async ordering --
    #   not to legacy.
    async_sched_mode: NotRequired[Literal["legacy", "async"]]

    vision_embedding_cache_max_bytes: NotRequired[int]
    allow_stale_multimodal_embeddings: NotRequired[bool]

    # Copy-service backend used only when refit_transport="mcore".
    refit_backend: NotRequired[Literal["gloo", "nccl", "nccl_m2n", "nvshmem"] | None]
    # Soft per-rank staging limit for native MCore refit. None uses the same
    # dynamic packed-buffer target as NeMo-RL's existing collective refit.
    refit_execution_batch_bytes: int | None
    num_speculative_tokens: int

    # Hybrid (Mamba) inference state dtypes; None keeps the model dtype.
    mamba_inference_ssm_states_dtype: NotRequired[str | None]
    mamba_inference_conv_states_dtype: NotRequired[str | None]
    # GPU budget for cached Mamba states; null disables it (MCore default).
    prefix_caching_mamba_gb: NotRequired[float | None]

    # Prefix-cache block eviction policy. MCore default: 'lru'.
    prefix_caching_eviction_policy: NotRequired[Literal["ref_zero", "lru"]]
    # DP coordinator routing policy. MCore default: 'longest_prefix'.
    prefix_caching_coordinator_policy: NotRequired[
        Literal["load_balanced", "longest_prefix", "first_prefix_block"]
    ]
    # Coordinator cache-entry lifetime in seconds. MCore default: 300.0.
    prefix_cache_ttl_seconds: NotRequired[float]
    # Prefix-affinity versus load routing penalty. MCore default: 1.0.
    prefix_caching_routing_alpha: NotRequired[float]

    # Raw media preprocessing corresponding with Megatron's
    # ImageProcessingConfig / VideoProcessingConfig.
    # `video_num_frames` is required for video.
    vision_model_type: NotRequired[str]
    image_dynamic_resolution: NotRequired[bool]
    # Image token budget; overrides the HF processor's `max_model_len`.
    image_dynamic_resolution_model_length: NotRequired[int]
    # MCore default: 'ceil'. HF processors use 'round_plus_half'.
    image_dynamic_resolution_rounding_mode: NotRequired[
        Literal["ceil", "round_plus_half"]
    ]
    # MCore default: 'pil'. Torch-based HF processors use 'torch_bicubic_antialias'.
    image_dynamic_resolution_resize_mode: NotRequired[
        Literal["pil", "torch_bicubic_antialias"]
    ]
    video_num_frames: NotRequired[int]  # Frames sampled per video.
    video_temporal_patch_size: NotRequired[int]  # Frames per temporal patch.
    video_target_num_patches: NotRequired[int]  # Overrides the image max-patch budget.
    video_maintain_aspect_ratio: NotRequired[bool]

    # Fully-qualified class path of the MCore inference wrapper, e.g.
    # "megatron.core.inference.model_inference_wrappers.multimodal.
    # nemotron_omni_inference_wrapper.NemotronOmniInferenceWrapper".
    # Resolved by `_get_megatron_inference_wrapper_cls`; its `supports_*`
    # attributes gate which modalities are preprocessed. Not media preprocessing
    # itself, and used on the direct generate path as well as the HTTP endpoint.
    megatron_inference_wrapper: NotRequired[str]
    # Partial MultimodalPromptConfig overrides applied on top of the wrapper's
    # default image/video prompt contracts.
    multimodal_prompt_config: NotRequired[MultimodalPromptConfigOverrides]

    # KV cache lifecycle across suspend/resume:
    # - "persist": cache stays allocated; CUDA graphs remain valid
    # - "offload": cache is moved off-GPU between iterations
    # - "recompute": cache is dropped and rebuilt on resume (default)
    kv_cache_management_mode: Literal["persist", "offload", "recompute"]

    logging_step_interval: NotRequired[int]
    # Whether MCore returns selected-token log-probs before or after sampling
    # processors. Policy recomputation uses raw model logits, so numerical
    # parity checks should select raw_logprobs explicitly.
    logprobs_mode: Literal["processed_logprobs", "raw_logprobs"]

    # FP8/MXFP8 for the dedicated (non-colocated) inference model;
    # merged into its `megatron_cfg` by `merged_inference_megatron_cfg`.
    fp8_cfg: NotRequired[Fp8Config]
    # Megatron Bridge provider fields without a first-class NeMo-RL setting.
    model_overrides: NotRequired[dict[str, Any]]
    # Per-role layouts of the prefill and decode engines behind Dynamo
    # (policy.generation.dynamo=true), on top of the layout above; as
    # trtllm_cfg keeps its own prefill_engine / decode_engine.
    prefill_engine: NotRequired[EngineLayoutOverrides]
    decode_engine: NotRequired[EngineLayoutOverrides]


class MCoreGenerationConfig(GenerationConfig):
    """Generation config for Megatron Inference."""

    # None uses NeMo-RL's packed collective, mcore uses Megatron Core's native
    # refit, and nccl_reshard selects the non-colocated NCCL M-to-N transport.
    refit_transport: NotRequired[Literal["mcore", "nccl_reshard", "ipc"] | None]
    mcore_generation_config: MCoreGenerationSpecificArgs
    # Serve prefill/decode engines through a managed Dynamo frontend. The
    # engines are dedicated inference policies, one per role per replica, laid
    # out by `disaggregation` and sized by mcore_generation_config's
    # prefill_engine / decode_engine; `dynamo_cfg` tunes the frontend and the
    # timeouts.
    dynamo: NotRequired[bool]
    dynamo_cfg: NotRequired["DynamoCfg"]
    # Not a user key: the Dynamo engine fleet sets it on each engine's own copy
    # of the config, as TrtllmGeneration injects trtllm_cfg._engine_roles. A
    # worker whose config carries it builds the prefill/decode handoff engine.
    _dynamo_role: NotRequired[Literal["prefill", "decode"]]


def merged_inference_megatron_cfg(
    policy_config: PolicyConfig, overrides: Optional[Mapping[str, Any]] = None
) -> dict[str, Any]:
    """The `megatron_cfg` a dedicated inference model runs with.

    Args:
        policy_config: The policy config whose ``megatron_cfg`` is the base and
            whose ``generation.mcore_generation_config`` overrides it.
        overrides: Layout keys applied on top of ``mcore_generation_config``,
            for an inference model whose layout differs from the shared one
            (a prefill or decode worker with its own TP or PP). Applied before
            the keys this merge pins, so context parallelism stays off.
    """
    generation_config = cast(MCoreGenerationConfig, policy_config["generation"])
    gen_overrides: dict[str, Any] = {
        **(generation_config.get("mcore_generation_config") or {}),
        **(overrides or {}),
    }
    for role_key in ENGINE_ROLE_KEYS:
        gen_overrides.pop(role_key, None)
    overrides = dict(gen_overrides)
    explicit_cp = overrides.pop("context_parallel_size", None)
    if explicit_cp is not None and explicit_cp != 1:
        raise ValueError(
            "Megatron generation does not support context parallelism: remove "
            "policy.generation.mcore_generation_config.context_parallel_size or set it to 1."
        )
    merged: dict[str, Any] = {
        **cast(dict[str, Any], policy_config["megatron_cfg"]),
        **overrides,
        "activation_checkpointing": False,
        "context_parallel_size": 1,
    }
    # inference_optimized layers hard-require SP with TP>1. Raise with the
    # config key: the colocated build bypasses validate_and_set_config, so this
    # merge is the only spot the inference cfg gets a named error instead of a
    # raw MCore assert at model build.
    if (
        merged.get("transformer_impl") == "inference_optimized"
        and merged["tensor_model_parallel_size"] > 1
        and not merged["sequence_parallel"]
    ):
        raise ValueError(
            "transformer_impl=inference_optimized requires sequence parallelism "
            "with TP>1 on the generation model: set "
            "policy.generation.mcore_generation_config.sequence_parallel=true."
        )

    # inference_optimized MoE layers do not implement expert tensor parallelism:
    # MCore raises whenever the *resolved* ETP exceeds 1, and an omitted ETP
    # resolves to TP. Pin the generation-side ETP to 1 so that TP>1 generation
    # keeps working without the caller having to know that rule (ETP is inert
    # for dense models). An explicitly requested gen-side ETP>1 is unsatisfiable,
    # so name the config key rather than letting MCore assert at model build.
    if merged.get("transformer_impl") == "inference_optimized":
        explicit_etp = cast(
            Optional[int], gen_overrides.get("expert_tensor_parallel_size")
        )
        if explicit_etp is not None and explicit_etp > 1:
            raise ValueError(
                "transformer_impl=inference_optimized does not support expert "
                "tensor parallelism on the generation model: set "
                "policy.generation.mcore_generation_config."
                f"expert_tensor_parallel_size=1 (got {explicit_etp})."
            )
        merged["expert_tensor_parallel_size"] = 1
    return merged


def dedicated_inference_megatron_cfg(
    policy_config: PolicyConfig,
) -> Optional[dict[str, Any]]:
    """The `megatron_cfg` for a dedicated colocated inference model, or None.

    Colocated Megatron generation shares the training model unless the resolved
    inference layout or `transformer_impl` differs from training; then the worker
    builds a second model and reshards into it on every wake. Inference never
    uses CP, and CP is already pinned to 1 (CP>1 training therefore always differs).

    Returns None when the resolved config matches training (reshardless:
    generate directly on the shared training model).
    """
    inference_mcfg = merged_inference_megatron_cfg(policy_config)

    train_mcfg = cast(dict[str, Any], policy_config["megatron_cfg"])
    layout_keys = (
        "tensor_model_parallel_size",
        "pipeline_model_parallel_size",
        "expert_model_parallel_size",
        "expert_tensor_parallel_size",
        "context_parallel_size",
    )
    layout_differs = any(inference_mcfg[k] != train_mcfg[k] for k in layout_keys)
    impl_differs = inference_mcfg.get("transformer_impl") != train_mcfg.get(
        "transformer_impl"
    )
    if not (layout_differs or impl_differs):
        return None
    return inference_mcfg
