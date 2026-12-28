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

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast, get_args

from pydantic import BaseModel

from nemo_rl.config.constants import GYM_RETRY_STATUSES
from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.utils import (
    get_algo_config,
    get_env_config,
    get_generation_config,
    get_policy_config,
    is_async_grpo_enabled,
    is_async_ppo_enabled,
    is_megatron_enabled,
    uses_async_rollouts,
)
from nemo_rl.modelopt.utils import validate_real_quant_policy_config
from nemo_rl.models.generation.disagg_layout import (
    ROLES,
    as_dict,
    resolve_disagg_layout,
)
from nemo_rl.models.generation.dynamo.config import dynamo_cfg
from nemo_rl.models.generation.interfaces import (
    ROUTED_EXPERT_COUNT_FIELDS,
    DisaggConfig,
)
from nemo_rl.models.generation.nvfp4_pertoken_config import parse_nvfp4_pertoken_rollout
from nemo_rl.models.generation.trtllm.config import (
    requires_kv_cache_manager_v1,
    resolve_role_overrides,
    role_engine_config,
)
from nemo_rl.models.generation.trtllm.quantization.fp8 import (
    build_quant_config,
    supported_fp8_moe_backends,
)
from nemo_rl.models.generation.vllm.config import (
    VllmCheckpointEnginePluginConfig,
    VllmRefitConfig,
    VllmRefitSelector,
    resolve_vllm_logprobs_mode,
)

if TYPE_CHECKING:
    from nemo_rl.models.generation.interfaces import GenerationConfig
    from nemo_rl.models.generation.megatron.config import MCoreGenerationConfig
    from nemo_rl.models.generation.sglang.config import SGLangConfig
    from nemo_rl.models.generation.trtllm.config import TrtllmConfig
    from nemo_rl.models.generation.vllm.config import VllmConfig


def _check_vllm(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check vLLM generation prerequisites."""
    generation = cast("VllmConfig", get_generation_config(config))
    if generation.get("vllm_cfg") is None:
        raise ValueError("vLLM generation requires generation.vllm_cfg.")

    # resolve config
    vllm = generation["vllm_cfg"]
    kv_cache_dtype = vllm.get("kv_cache_dtype", "auto")
    rollout = parse_nvfp4_pertoken_rollout(generation)
    is_mx = vllm.get("is_mx")
    patterns = vllm.get("quantization_ignore_patterns")
    policy = get_policy_config(config)
    env = get_env_config(config)
    transport = generation.get("refit_transport")
    vllm_kwargs = generation.get("vllm_kwargs") or {}
    enable_nemo_gym = bool(env and env.get("should_use_nemo_gym"))
    async_engine = uses_async_rollouts(config, generation)
    async_ppo_enabled = is_async_ppo_enabled(config, entrypoint=entrypoint)
    expose_http_server = enable_nemo_gym or vllm.get("expose_http_server")
    api_server_count = vllm.get("http_api_server_count", 1)
    hf_overrides = vllm_kwargs.get("hf_overrides")
    scheduling_policy = vllm_kwargs.get("scheduling_policy")
    aging_s = vllm.get("turn_priority_aging_s")
    budget_ms = vllm.get("output_loop_yield_budget_ms")
    interval_ms = vllm.get("actor_gil_switch_interval_ms")
    threshold = vllm.get("actor_gc_threshold")
    refit_prequantize = vllm.get("refit_prequantize")
    colocated = generation.get("colocated")
    tp_size = vllm.get("tensor_parallel_size")
    ep_size = vllm.get("expert_parallel_size")
    pp_size = vllm.get("pipeline_parallel_size", 1)
    top_k = generation.get("top_k")
    top_p = generation.get("top_p")
    if entrypoint == EntryPoint.EVAL:
        path = "generation"
    else:
        path = "policy.generation"

    # async ppo generation
    if async_ppo_enabled and not async_engine:
        raise ValueError(
            f"Async PPO with vLLM requires {path}.vllm_cfg.async_engine=true."
        )

    # standalone fp32 lm head
    if (
        policy is None
        and vllm.get("fp32_lm_head")
        and isinstance(hf_overrides, dict)
        and hf_overrides.get("head_dtype", "float32") != "float32"
    ):
        raise ValueError(
            "generation.vllm_cfg.fp32_lm_head=true conflicts with hf_overrides.head_dtype="
            f"{hf_overrides['head_dtype']!r}. Remove generation.vllm_kwargs.hf_overrides.head_dtype."
        )

    # fp8 importance sampling
    if (
        entrypoint in (EntryPoint.GRPO, EntryPoint.PPO)
        and vllm.get("precision") == "fp8"
        and not config.loss_fn.use_importance_sampling_correction
    ):
        raise ValueError(
            "vLLM FP8 generation requires loss_fn.use_importance_sampling_correction=true."
        )

    # fp8 kv cache
    if vllm.get("precision") == "fp8":
        kv_cache_dtypes = [
            "auto",
            "fp8",
            "fp8_e4m3",
            "fp8_ds_mla",
            "fp8_per_token_head",
        ]
        if kv_cache_dtype not in kv_cache_dtypes:
            raise ValueError(
                f"kv_cache_dtype must be one of {kv_cache_dtypes}, but got {kv_cache_dtype}"
            )

    # fp8 cache precision
    if kv_cache_dtype.startswith("fp8") and vllm.get("precision") != "fp8":
        raise ValueError(f"kv_cache_dtype='{kv_cache_dtype}' requires precision='fp8'.")

    # real quantization
    if (
        entrypoint
        in (EntryPoint.GRPO, EntryPoint.DISTILLATION, EntryPoint.SINGLE_CONTROLLER)
        and generation.get("real_quant")
        and policy is not None
    ):
        validate_real_quant_policy_config(policy)

    # per-token fp8 kv cache
    if kv_cache_dtype == "fp8_per_token_head":
        attention = vllm_kwargs.get("attention_config") or {}
        for backend in (
            vllm_kwargs.get("attention_backend"),
            attention.get("backend"),
        ):
            if backend is not None and backend != "TRITON_ATTN":
                raise ValueError(
                    "kv_cache_dtype='fp8_per_token_head' requires TRITON_ATTN; "
                    "set vllm_kwargs.attention_backend or "
                    "vllm_kwargs.attention_config.backend to 'TRITON_ATTN'. "
                    f"Got {backend!r}."
                )

    # prequantized refit
    if refit_prequantize is not None and not isinstance(refit_prequantize, bool):
        raise ValueError(f"{path}.vllm_cfg.refit_prequantize must be a boolean.")

    # prequantized refit precision
    if refit_prequantize and not (vllm.get("precision") == "fp8" and is_mx is True):
        raise ValueError(
            f"{path}.vllm_cfg.refit_prequantize requires "
            "precision='fp8' and is_mx=true."
        )

    # mxfp8 precision
    if is_mx and vllm.get("precision") != "fp8":
        raise ValueError("vllm_cfg.is_mx=True requires precision='fp8'")

    # quantization exclusions
    if patterns is not None:
        # mxfp8 requirement
        if not is_mx:
            raise ValueError("quantization_ignore_patterns requires is_mx=True")

        # exclusion patterns
        if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Sequence):
            raise ValueError("quantization_ignore_patterns must be a list of strings")
        if any(
            not isinstance(pattern, str) or not pattern.strip() for pattern in patterns
        ):
            raise ValueError(
                "quantization_ignore_patterns must contain non-empty strings"
            )

    # export offload
    if generation.get("real_quant"):
        export_cpu_offload = generation.get("real_quant_export_cpu_offload")
        if not isinstance(export_cpu_offload, bool):
            raise ValueError(
                "generation.real_quant_export_cpu_offload must be a boolean"
            )

        # refit transport
        if not export_cpu_offload and (colocated is None or transport is not None):
            raise ValueError(
                "generation.real_quant_export_cpu_offload=false requires "
                "colocated CUDA-IPC or non-colocated collective refit "
                "with no explicit refit_transport"
            )

    # per-token nvfp4 rollout
    if rollout is not None:
        # kv cache
        if vllm.get("kv_cache_dtype") != "auto":
            raise ValueError(
                "generation.nvfp4_pertoken_rollout requires kv_cache_dtype=auto"
            )

        # rollout precision
        if vllm.get("precision") != "bfloat16":
            raise ValueError(
                "generation.nvfp4_pertoken_rollout requires vLLM precision=bfloat16"
            )

    # pipeline parallelism
    if pp_size > 1 and not async_engine:
        raise ValueError(
            "When pipeline_parallel_size > 1, async_engine must be set to True in the vLLM configuration."
        )

    # expert parallelism
    if (
        ep_size is not None
        and ep_size > 1
        and tp_size is not None
        and (tp_size <= 0 or ep_size % tp_size)
    ):
        raise ValueError(
            "When EP > 1, EP must be a multiple of TP since vLLM's EP = DP * TP."
        )

    # top-k sampling
    if top_k is not None and top_k != -1 and top_k < 1:
        raise ValueError(
            f"top_k valid values: i) None or -1: no filtering. ii) >= 1: top-k filtering. Got top_k={top_k}."
        )

    # top-p sampling
    if top_p is not None and (top_p <= 0 or top_p > 1.0):
        raise ValueError(
            f"top_p valid values: i) 1.0: no filtering. ii) (0, 1]: top-p filtering. Got top_p={top_p}."
        )

    # discard weights on sleep
    if (
        vllm.get("discard_weights_on_sleep") is True
        and colocated is not None
        and not colocated["enabled"]
    ):
        raise ValueError(
            "generation.vllm_cfg.discard_weights_on_sleep has no effect when generation.colocated.enabled is false."
        )

    # a configured key would leak into logs and leave Gym requests failing with HTTP 401
    if "http_server_api_key" in vllm:
        raise ValueError(
            f"{path}.vllm_cfg.http_server_api_key is filled by "
            "VllmGeneration and must not be set in the configuration; set "
            "vllm_cfg.http_server_api_key_required: true instead."
        )

    # http server authentication
    if vllm.get("http_server_api_key_required") and not expose_http_server:
        raise ValueError(
            f"{path}.vllm_cfg.http_server_api_key_required requires "
            "vllm_cfg.expose_http_server: true"
        )

    # http servers
    if api_server_count < 1:
        raise ValueError("http_api_server_count must be a positive integer")

    # multiple http servers
    if api_server_count > 1:
        if not (async_engine and expose_http_server):
            raise ValueError(
                "Multiple API servers require async_engine=true and expose_http_server=true"
            )

    # flat_logprobs
    if vllm.get("flat_logprobs") and not (async_engine and expose_http_server):
        raise ValueError(
            f"{path}.vllm_cfg.flat_logprobs only applies to requests "
            "through the async engine's HTTP server; it requires async_engine: true "
            "and expose_http_server: true."
        )

    # turn priority
    if (
        entrypoint
        in (
            EntryPoint.GRPO,
            EntryPoint.DISTILLATION,
            EntryPoint.SINGLE_CONTROLLER,
        )
        and vllm.get("prioritize_later_turns")
        and not enable_nemo_gym
    ):
        raise ValueError(
            f"{path}.vllm_cfg.prioritize_later_turns requires NeMo-Gym rollouts (env.should_use_nemo_gym=true)."
        )

    # scheduling policy
    if (
        vllm.get("prioritize_later_turns")
        and scheduling_policy != "priority"
        and not (enable_nemo_gym and scheduling_policy is None)
    ):
        raise ValueError(
            f"{path}.vllm_cfg.prioritize_later_turns requires "
            f"{path}.vllm_kwargs.scheduling_policy='priority', which "
            f"NeMo-Gym setup sets; got {scheduling_policy!r}."
        )

    # turn priority aging
    if aging_s is not None:
        if not vllm.get("prioritize_later_turns"):
            raise ValueError(
                f"{path}.vllm_cfg.turn_priority_aging_s ages the turn "
                "priorities of prioritize_later_turns, which is not set. Set "
                "prioritize_later_turns: true or unset turn_priority_aging_s."
            )
        if aging_s <= 0:
            raise ValueError(
                f"{path}.vllm_cfg.turn_priority_aging_s must be positive, "
                f"got {aging_s}."
            )

    # packed_capture_logprobs
    if vllm.get("packed_capture_logprobs") and not vllm.get("flat_logprobs"):
        raise ValueError(
            f"{path}.vllm_cfg.packed_capture_logprobs requires "
            f"flat_logprobs: true, got {vllm.get('flat_logprobs')!r}"
        )

    # output loop yield budget
    if budget_ms is not None:
        if not async_engine:
            raise ValueError(
                f"{path}.vllm_cfg.output_loop_yield_budget_ms requires "
                "async_engine: true."
            )
        if budget_ms <= 0:
            raise ValueError(
                f"{path}.vllm_cfg.output_loop_yield_budget_ms must be "
                f"positive (or null to disable), got {budget_ms}."
            )

    # actor runtime settings
    for key, set_ in (
        ("actor_gil_switch_interval_ms", interval_ms is not None),
        ("actor_gc_freeze", bool(vllm.get("actor_gc_freeze"))),
        ("actor_gc_threshold", threshold is not None),
    ):
        if set_ and not async_engine:
            raise ValueError(f"{path}.vllm_cfg.{key} requires async_engine: true.")

    # actor gil switch interval
    if interval_ms is not None and interval_ms <= 0:
        raise ValueError(
            f"{path}.vllm_cfg.actor_gil_switch_interval_ms must be "
            f"positive (or null for Python's default), got {interval_ms}."
        )

    # actor garbage collection thresholds
    if threshold is not None and (
        len(threshold) != 3
        or any(
            not isinstance(x, int) or isinstance(x, bool) or x < 0 for x in threshold
        )
    ):
        raise ValueError(
            f"{path}.vllm_cfg.actor_gc_threshold must be three "
            f"non-negative integers [gen0, gen1, gen2] (or null), got {threshold}."
        )

    # refit transport
    if transport not in (None, "nccl_reshard"):
        if transport not in get_args(VllmRefitSelector) and ":" not in transport:
            raise ValueError(
                f"Unknown vLLM refit transport {transport!r}: expected null, "
                "'nccl_reshard', 'vllm_s3_sparse', 'vllm_zmq_sparse', 'nixl', or a "
                "'module:ClassName' checkpoint-engine path."
            )
        refit = VllmRefitConfig.model_validate(generation.get("refit_cfg") or {})

        # custom checkpoint engines
        if ":" in transport:
            plugin = (refit.model_extra or {}).get(transport)
            if plugin is None:
                raise ValueError(
                    f"Custom checkpoint-engine transport {transport!r} requires "
                    f"{path}.refit_cfg[{transport!r}]."
                )
            VllmCheckpointEnginePluginConfig.model_validate(plugin)

        # sparse storage
        if entrypoint == EntryPoint.GRPO and transport == "vllm_s3_sparse":
            bucket = refit.sparse.storage.s3_bucket
            if not bucket or not bucket.strip():
                raise ValueError(
                    f"vllm_s3_sparse requires {path}.refit_cfg.sparse.storage.s3_bucket."
                )


def _check_megatron_generation(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check Megatron generation prerequisites."""
    generation = cast("MCoreGenerationConfig", get_generation_config(config))
    if generation.get("mcore_generation_config") is None:
        raise ValueError(
            "Megatron generation requires generation.mcore_generation_config."
        )

    # megatron generation imports PolicyConfig while policy imports config
    from nemo_rl.models.generation.megatron.dynamo_config import (
        reject_role_layouts_without_dynamo,
        role_overrides,
    )

    # resolve config
    policy = get_policy_config(config)
    mcore = generation["mcore_generation_config"]
    megatron = policy.get("megatron_cfg") if policy else None
    megatron_enabled = is_megatron_enabled(megatron)
    layout: dict[str, Any] = {**(megatron or {}), **mcore}
    refit_transport = generation.get("refit_transport")
    refit_backend = mcore.get("refit_backend")
    batch_bytes = mcore.get("refit_execution_batch_bytes")
    colocated = generation.get("colocated")
    async_grpo_enabled = is_async_grpo_enabled(config, entrypoint=entrypoint)

    # megatron trainer
    if policy is not None and not megatron_enabled:
        raise ValueError(
            "policy.generation.backend='megatron' requires the Megatron trainer "
            "(policy.megatron_cfg.enabled=true)."
        )

    # engine role
    if "_disaggregation_role" in generation:
        raise ValueError(
            "policy.generation._disaggregation_role is set per engine by "
            "MegatronDynamoGeneration. Remove it from the config."
        )

    # colocated single controller training
    if (
        entrypoint == EntryPoint.SINGLE_CONTROLLER
        and colocated
        and colocated["enabled"]
    ):
        min_groups = config.async_rl.min_groups_for_streaming_train
        prompts = get_algo_config(config).num_prompts_per_step
        if min_groups != prompts:
            raise ValueError(
                "colocated megatron generation requires async_rl.min_groups_for_streaming_train "
                f"({min_groups}) == num_prompts_per_step ({prompts})."
            )

    # kv cache recomputation
    if async_grpo_enabled or entrypoint == EntryPoint.SINGLE_CONTROLLER:
        if entrypoint == EntryPoint.SINGLE_CONTROLLER:
            path = "async_rl"
            recompute_kv_cache = config.async_rl.recompute_kv_cache_after_weight_updates
        else:
            path = "grpo.async_grpo"
            recompute_kv_cache = (
                config.grpo.async_grpo.recompute_kv_cache_after_weight_updates
            )
        kv_cache_mode = mcore["kv_cache_management_mode"]
        if recompute_kv_cache != (kv_cache_mode == "recompute"):
            raise ValueError(
                f"{path}.recompute_kv_cache_after_weight_updates="
                f"{recompute_kv_cache} conflicts with policy.generation."
                f"mcore_generation_config.kv_cache_management_mode={kv_cache_mode!r}: "
                "with policy.generation.backend='megatron' the two must agree. "
                "Either set the flag to true with kv_cache_management_mode="
                "'recompute', or leave the flag false with 'persist'/'offload'."
            )

    # inference-optimized layers
    if layout.get("transformer_impl") == "inference_optimized" and not layout.get(
        "sequence_parallel"
    ):
        tp_size = layout.get("tensor_model_parallel_size", 1)
        if generation.get("dynamo"):
            tp_size = max(
                role_overrides(generation, role).get(
                    "tensor_model_parallel_size", tp_size
                )
                for role in ROLES
            )
        if tp_size > 1:
            raise ValueError(
                "transformer_impl=inference_optimized requires sequence parallelism "
                "with TP>1 on the generation model: set "
                "policy.generation.mcore_generation_config.sequence_parallel=true."
            )

    # native mcore refit
    if refit_transport == "mcore":
        if refit_backend not in ("gloo", "nccl", "nccl_m2n", "nvshmem"):
            raise ValueError(
                "policy.generation.mcore_generation_config.refit_backend "
                "must be 'gloo', 'nccl', 'nccl_m2n', or 'nvshmem' when "
                f"refit_transport='mcore', got {refit_backend!r}."
            )
    elif refit_backend is not None:
        raise ValueError(
            "policy.generation.mcore_generation_config.refit_backend="
            f"{refit_backend!r} is "
            f"invalid when refit_transport={refit_transport!r}; it is only "
            "read by the native MCore refit (refit_transport='mcore')."
        )

    # colocated wake-reshard
    if colocated and colocated["enabled"] and refit_transport != "mcore":
        raise ValueError(
            "policy.generation.refit_transport must be 'mcore' with colocated Megatron generation. "
            "Set colocated.enabled=false to use the packed collective or nccl_reshard transport."
        )

    # refit staging
    if batch_bytes is not None and batch_bytes <= 0:
        raise ValueError(
            "policy.generation.mcore_generation_config.refit_execution_batch_bytes must be positive or null."
        )

    # megatron engine layouts
    if entrypoint in (
        EntryPoint.GRPO,
        EntryPoint.DISTILLATION,
        EntryPoint.SINGLE_CONTROLLER,
    ) and not generation.get("dynamo"):
        if resolve_disagg_layout(generation).enabled:
            raise ValueError(
                "policy.generation.disaggregation.enabled=true with Megatron generation "
                "requires policy.generation.dynamo=true."
            )
        reject_role_layouts_without_dynamo(generation)


def _check_sglang(config: BaseModel) -> None:
    """Check SGLang generation prerequisites."""
    generation = cast("SGLangConfig", get_generation_config(config))
    if generation.get("sglang_cfg") is None:
        raise ValueError("SGLang generation requires generation.sglang_cfg.")

    # resolve config
    sglang = generation["sglang_cfg"]
    policy = get_policy_config(config)
    megatron = policy.get("megatron_cfg") if policy else None
    runner = sglang.get("moe_runner_backend")
    router = sglang.get("sglang_router_config") or {}
    quantization = sglang.get("quantization")
    quantization_scheme = quantization.get("scheme") if quantization else None

    # weight synchronization
    if quantization_scheme != "bf16":
        raise ValueError(
            f"generation.sglang_cfg.quantization.scheme must be 'bf16', got {quantization_scheme!r}."
        )

    # per-token nvfp4 rollout
    if parse_nvfp4_pertoken_rollout(generation) is not None:
        path = "policy.generation.sglang_cfg"
        sizes = ("tp_size", "pp_size", "dp_size", "ep_size")
        missing = [name for name in sizes if sglang.get(name) is None]
        if missing:
            raise ValueError(
                f"Missing or null {path} settings {missing}. Set each size to 1 "
                "for SGLang nvfp4_online."
            )
        if sglang.get("dtype") not in (None, "bfloat16"):
            raise ValueError(
                f"Got {path}.dtype={sglang['dtype']!r}. "
                "Set dtype=bfloat16 for SGLang nvfp4_online."
            )
        if sglang.get("kv_cache_dtype") not in (None, "auto"):
            raise ValueError(
                f"Got {path}.kv_cache_dtype={sglang['kv_cache_dtype']!r}. "
                "Set kv_cache_dtype=auto for SGLang nvfp4_online."
            )
        if (
            policy
            and "model_path" in sglang
            and sglang["model_path"] != policy.get("model_name")
        ):
            raise ValueError(
                f"Got {path}.model_path={sglang['model_path']!r}. Omit model_path "
                f"to use policy.model_name={policy.get('model_name')!r} for SGLang nvfp4_online."
            )

        # SGLang reads the checkpoint's layout and routing rules without policy overrides.
        overrides = policy.get("hf_config_overrides") if policy else None
        layout_keys = {
            "num_hidden_layers",
            "hidden_size",
            "moe_intermediate_size",
            *ROUTED_EXPERT_COUNT_FIELDS,
            "num_experts_per_tok",
            "norm_topk_prob",
            "first_k_dense_replace",
            "moe_layer_freq",
            "mlp_only_layers",
            "mlp_layer_types",
            "decoder_sparse_step",
            "text_config",
        }
        conflicts = sorted(layout_keys.intersection(overrides or {}))
        if conflicts:
            raise ValueError(
                "SGLang nvfp4_online requires the original checkpoint layout and routing. "
                f"Remove {conflicts} from policy.hf_config_overrides."
            )

        if runner not in (
            None,
            "auto",
            "flashinfer_trtllm",
            "flashinfer_trtllm_routed",
        ):
            raise ValueError(
                f"Got {path}.moe_runner_backend={runner!r}. Use auto, flashinfer_trtllm "
                "or flashinfer_trtllm_routed for SGLang nvfp4_online."
            )
        # Only the routed runner restores the BF16 expert shapes for refit.
        # MCore defaults each omitted boundary count to one.
        if (
            runner == "flashinfer_trtllm"
            and is_megatron_enabled(megatron)
            and megatron.get("first_last_layers_bf16")
            and (
                megatron.get("num_layers_at_start_in_bf16") != 0
                or megatron.get("num_layers_at_end_in_bf16") != 0
            )
        ):
            raise ValueError(
                f"Got {path}.moe_runner_backend={runner!r}. "
                "BF16 boundary layers require moe_runner_backend=auto or "
                "flashinfer_trtllm_routed for SGLang nvfp4_online refit."
            )

        extra_keys = sorted(set(quantization or {}) - {"scheme"})
        if extra_keys:
            raise ValueError(
                f"Remove {extra_keys} from {path}.quantization. Keep this block "
                "limited to scheme=bf16 and configure NVFP4 through "
                "policy.generation.nvfp4_pertoken_rollout."
            )
        server = sglang.get("sglang_server_config") or {}
        pause_mode = server.get("pause_generation_mode")
        if pause_mode not in ("retract", "abort"):
            raise ValueError(
                f"Got {path}.sglang_server_config.pause_generation_mode={pause_mode!r}. "
                "SGLang nvfp4_online refit requires pause_generation_mode=retract or abort."
            )

    # managed router retry budgets
    if not router.get("use_external_router"):
        for key in ("retry_max_retries", "cb_failure_threshold"):
            if key in router:
                value = router[key]
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise ValueError(f"{key} must be a positive integer, got {value!r}")


def _check_trtllm(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check TRT-LLM generation prerequisites."""
    generation = cast("TrtllmConfig", get_generation_config(config))
    if generation.get("trtllm_cfg") is None:
        raise ValueError("TRT-LLM generation requires generation.trtllm_cfg.")

    # resolve config
    trtllm = generation["trtllm_cfg"]
    async_grpo_enabled = is_async_grpo_enabled(config, entrypoint=entrypoint)
    in_flight_weight_updates = bool(trtllm.get("in_flight_weight_updates"))
    logprobs_mode = trtllm.get("logprobs_mode")
    disagg_server = as_dict(trtllm.get("disagg_server"))
    resolved = resolve_role_overrides(generation)
    async_engine = uses_async_rollouts(config, generation)
    colocated = generation.get("colocated")
    disagg_enabled = resolve_disagg_layout(resolved).enabled
    if disagg_enabled:
        engines = [
            (f"trtllm_cfg.{role}_engine", role_engine_config(resolved, role))
            for role in ("prefill", "decode")
        ]
    else:
        engines = [("trtllm_cfg", cast(dict[str, Any], resolved["trtllm_cfg"]))]

    # logprobs mode
    if logprobs_mode not in (None, "processed_logprobs", "raw_logprobs"):
        raise ValueError(
            f"Unsupported generation.trtllm_cfg.logprobs_mode={logprobs_mode!r}. "
            "Use processed_logprobs or raw_logprobs."
        )

    # async engine
    if not async_engine:
        raise ValueError("TRT-LLM backend requires trtllm_cfg.async_engine=true.")

    # in-flight weight updates
    if async_grpo_enabled:
        grpo_in_flight = config.grpo.async_grpo.in_flight_weight_updates
        if grpo_in_flight != in_flight_weight_updates:
            raise ValueError(
                f"grpo.async_grpo.in_flight_weight_updates={grpo_in_flight} conflicts "
                f"with policy.generation.trtllm_cfg.in_flight_weight_updates={in_flight_weight_updates}. "
                "Set both to the same value."
            )

    # kv cache recomputation
    if in_flight_weight_updates and (
        async_grpo_enabled or entrypoint == EntryPoint.SINGLE_CONTROLLER
    ):
        if entrypoint == EntryPoint.SINGLE_CONTROLLER:
            path = "async_rl"
            async_recompute = config.async_rl.recompute_kv_cache_after_weight_updates
        else:
            path = "grpo.async_grpo"
            async_recompute = (
                config.grpo.async_grpo.recompute_kv_cache_after_weight_updates
            )
        trtllm_recompute = bool(trtllm.get("recompute_kv_cache_after_weight_updates"))
        if trtllm_recompute != async_recompute:
            raise ValueError(
                f"{path}.recompute_kv_cache_after_weight_updates={async_recompute} "
                "conflicts with policy.generation.trtllm_cfg."
                f"recompute_kv_cache_after_weight_updates={trtllm_recompute}. "
                "Set both to the same value when trtllm_cfg.in_flight_weight_updates=true."
            )

    # disaggregation layout
    misplaced = sorted(disagg_server.keys() & DisaggConfig.model_fields.keys())
    if misplaced:
        raise ValueError(
            f"{misplaced} set in trtllm_cfg.disagg_server, which only carries "
            "this backend's OpenAIDisaggServer settings. The disaggregation "
            "layout belongs in generation.disaggregation."
        )

    # disaggregated engines must stay resident during training
    if disagg_enabled and colocated and colocated["enabled"]:
        raise ValueError(
            "PD disaggregation requires non-colocated generation. Set colocated.enabled=false "
            "or generation.disaggregation.enabled=false."
        )

    # each role can override parallelism and cache settings
    for label, engine in engines:
        moe_tp = engine.get("moe_tensor_parallel_size")
        moe_ep = engine.get("moe_expert_parallel_size")
        kwargs = (
            engine.get("trtllm_kwargs")
            if disagg_enabled
            else resolved.get("trtllm_kwargs")
        ) or {}

        # mxfp8 precision
        is_mx = bool(engine.get("is_mx"))
        if is_mx and engine.get("precision") != "fp8":
            raise ValueError(f"{label}.is_mx=True requires precision='fp8'")

        # fp8 overrides
        if engine.get("precision") == "fp8":
            load_format = kwargs.get("load_format", engine.get("load_format"))
            if load_format not in (None, "dummy"):
                raise ValueError(
                    f"{label}.precision='fp8' requires load_format='dummy'; the initial "
                    "BF16 trainer refit populates the FP8 weights and scales."
                )

            # quantization overrides
            quantization = (kwargs.get("model_kwargs") or {}).get("quantization_config")
            if quantization is not None:
                if quantization != build_quant_config(is_mx):
                    raise ValueError(
                        f"{label}.precision='fp8' requires NeMo RL's quantization_config. "
                        "Remove the model_kwargs.quantization_config override."
                    )

            # fp8 moe backend
            moe = kwargs.get("moe_config")
            if moe is not None:
                allowed = supported_fp8_moe_backends(is_mx)
                if isinstance(moe, dict):
                    backend = moe.get("backend", allowed[0])
                else:
                    backend = getattr(moe, "backend", allowed[0])
                if str(backend).upper() not in allowed:
                    expected = " or ".join(
                        f"trtllm_kwargs.moe_config.backend={name!r}" for name in allowed
                    )
                    raise ValueError(
                        f"{label}.precision='fp8' with is_mx={is_mx} requires "
                        f"{expected}, got {backend!r}."
                    )

        # moe parallelism
        if moe_tp is not None or moe_ep is not None:
            product = (moe_tp or 1) * (moe_ep or 1)
            engine_tp = int(engine["tensor_parallel_size"])
            if product != engine_tp:
                raise ValueError(
                    f"{label}: moe_tensor_parallel_size ({moe_tp}) * "
                    f"moe_expert_parallel_size ({moe_ep}) = {product} must equal "
                    f"tensor_parallel_size ({engine_tp})."
                )

        # in-flight weight updates
        if requires_kv_cache_manager_v1(engine):
            kv_cache = kwargs.get("kv_cache_config")
            if isinstance(kv_cache, dict):
                use_v2 = kv_cache.get("use_kv_cache_manager_v2")
                if use_v2 is not None and use_v2 is not False:
                    raise ValueError(
                        f"TRT-LLM in-flight weight updates do not support "
                        f"kv_cache_config.use_kv_cache_manager_v2={use_v2!r} "
                        f"({label}). KV cache manager V2 asserts zero open KV caches "
                        f"in clear_reusable_blocks() during weight refit; omit "
                        f"use_kv_cache_manager_v2 or set it to False."
                    )

            # disaggregated cache transfer
            if disagg_enabled:
                transceiver = kwargs.get("cache_transceiver_config")
                if isinstance(transceiver, dict):
                    runtime = transceiver.get("transceiver_runtime")
                    if runtime is not None and runtime != "CPP":
                        raise ValueError(
                            f"TRT-LLM PD disaggregation with in-flight weight updates "
                            f"does not support "
                            f"cache_transceiver_config.transceiver_runtime={runtime!r} "
                            f"({label}). Disaggregated engines use KV cache manager V1, "
                            f"which requires transceiver_runtime='CPP'; omit "
                            f"transceiver_runtime or set it to 'CPP'."
                        )


def _check_dynamo(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check Dynamo settings for each generation backend."""
    # resolve config
    generation = cast("GenerationConfig", get_generation_config(config))
    backend = generation["backend"]
    if entrypoint == EntryPoint.EVAL:
        path = "generation"
    else:
        path = "policy.generation"
    extra_cli_args = dynamo_cfg(generation).frontend_args.extra_cli_args

    # frontend chat processing
    for flag in (
        "--dyn-chat-processor",
        "--dyn-chat-processor-config",
        "--custom-jinja-template",
    ):
        if any(arg.split("=", 1)[0] == flag for arg in extra_cli_args):
            raise ValueError(
                f"dynamo_cfg.frontend_args.extra_cli_args may not set {flag}: "
                "NeMo RL's chat engine renders and parses chat calls with "
                "vllm_cfg.http_server_serving_chat_kwargs, as the native server "
                "does."
            )

    if backend == "megatron" and entrypoint == EntryPoint.SINGLE_CONTROLLER:
        # megatron generation imports PolicyConfig while policy imports config
        from nemo_rl.models.generation.megatron.dynamo_config import (
            validate_megatron_dynamo_generation,
        )

        if generation.get("mcore_generation_config") is not None:
            validate_megatron_dynamo_generation(generation)

    elif backend == "vllm":
        # dynamo frontend
        vllm = cast("VllmConfig", generation).get("vllm_cfg")
        if vllm is not None:
            api_server_count = vllm.get("http_api_server_count", 1)
            colocated = generation.get("colocated")

            # http server authentication
            if vllm.get("http_server_api_key_required"):
                raise ValueError(
                    f"{path}.vllm_cfg.http_server_api_key_required is not "
                    f"supported with {path}.dynamo=true: the Dynamo "
                    "frontend serves the same engines on 0.0.0.0 and checks no "
                    "bearer token."
                )

            # multiple http servers
            if api_server_count > 1:
                raise ValueError(
                    f"{path}.vllm_cfg.http_api_server_count > 1 is not "
                    f"supported with {path}.dynamo=true: NeMo-Gym's calls "
                    "go through the Dynamo frontend, so the extra vLLM HTTP "
                    "frontends would serve none of them. Size "
                    "dynamo_cfg.frontend_args.render_workers instead."
                )

            # colocation
            if colocated is not None and colocated["enabled"]:
                raise ValueError(
                    f"{path}.dynamo=true requires non-colocated generation "
                    f"({path}.colocated.enabled=false): a colocated engine "
                    "sleeps while the policy trains, and the Dynamo frontend would "
                    "keep routing requests to it."
                )

            if entrypoint == EntryPoint.SINGLE_CONTROLLER:
                # generation router
                if config.async_rl.generation_router.enabled:
                    raise ValueError(
                        "Disable async_rl.generation_router.enabled with policy.generation.dynamo=true. "
                        "NeMo-Gym calls the Dynamo frontends, each of which routes to the whole fleet."
                    )


def check_generation(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check generation settings and backend prerequisites."""
    generation = get_generation_config(config)
    if generation is None or not generation.get("backend"):
        if entrypoint == EntryPoint.EVAL:
            raise ValueError("generation.backend is required.")
        if entrypoint in (
            EntryPoint.GRPO,
            EntryPoint.PPO,
            EntryPoint.DISTILLATION,
            EntryPoint.SINGLE_CONTROLLER,
        ):
            raise ValueError("policy.generation.backend is required.")
        return

    # resolve config
    backend = generation["backend"]
    dynamo = generation.get("dynamo")
    policy = get_policy_config(config)
    env = get_env_config(config)
    enable_nemo_gym = bool(env and env.get("should_use_nemo_gym"))
    disaggregation = generation.get("disaggregation")
    replay = generation.get("sampler_replay")
    replay_enabled = replay is not None and replay.enabled
    top_k = generation.get("top_k")
    top_p = generation.get("top_p")
    top_k_enabled = top_k is not None and top_k > 0
    top_p_enabled = top_p is not None and top_p != 1.0
    filtered = top_k_enabled or top_p_enabled
    transport = generation.get("refit_transport")
    checkpoint_engine = transport == "nixl" or (
        isinstance(transport, str) and ":" in transport
    )
    buffer_size = policy.get("refit_buffer_size_gb") if policy else None
    async_grpo_enabled = is_async_grpo_enabled(config, entrypoint=entrypoint)
    if entrypoint == EntryPoint.EVAL:
        path = "generation"
    else:
        path = "policy.generation"

    # Both per-token engines consume the default BF16 refit stream.
    if parse_nvfp4_pertoken_rollout(generation) is not None:
        # quantization
        if generation.get("quant_cfg") is not None or generation.get("real_quant"):
            raise ValueError(
                "generation.nvfp4_pertoken_rollout is mutually exclusive with "
                "generation.quant_cfg and generation.real_quant"
            )

        # refit transport
        if transport is not None:
            raise ValueError(
                "generation.nvfp4_pertoken_rollout requires refit_transport=null"
            )

    # dispatch checks
    if dynamo:
        _check_dynamo(config, entrypoint=entrypoint)
    if backend == "megatron":
        _check_megatron_generation(config, entrypoint=entrypoint)
    elif backend == "sglang":
        _check_sglang(config)
    elif backend == "trtllm":
        _check_trtllm(config, entrypoint=entrypoint)
    elif backend == "vllm":
        _check_vllm(config, entrypoint=entrypoint)

    # single controller generation
    if entrypoint == EntryPoint.SINGLE_CONTROLLER:
        # resolve config
        async_rl = config.async_rl
        top_logprobs = generation.get("top_logprobs", 0)
        score_centering = config.loss_fn.score_centering
        fleet_health = async_rl.generation_fleet_health
        router = async_rl.generation_router
        rollout_timeout_s = async_rl.rollout_failure.nemo_gym.rollout_timeout_s

        # refit actor placement
        if async_rl.refit_actor.enabled and generation["colocated"]["enabled"]:
            raise ValueError(
                "async_rl.refit_actor.enabled requires non-colocated generation. "
                "Set policy.generation.colocated.enabled=false or disable the refit actor."
            )

        # captured sampler head
        if top_logprobs > 0 and not (score_centering or replay_enabled):
            raise ValueError(
                "policy.generation.top_logprobs > 0 is only read by loss_fn.score_centering "
                "and policy.generation.sampler_replay.enabled; set it to 0 or enable one"
            )
        if top_logprobs > 0 and not config.token_capture.enabled:
            raise ValueError(
                "policy.generation.top_logprobs requires token_capture.enabled=true"
            )

        # score centering
        if score_centering and top_logprobs == 0:
            raise ValueError(
                "loss_fn.score_centering requires policy.generation.top_logprobs > 0"
            )

        # vllm sampler distribution
        if score_centering and backend == "vllm":
            temperature = generation["temperature"]
            logprobs_mode = resolve_vllm_logprobs_mode(cast("VllmConfig", generation))
            if temperature <= 0 or not math.isfinite(temperature):
                raise ValueError(
                    "loss_fn.score_centering requires a finite positive sampling temperature"
                )
            if logprobs_mode not in (None, "raw_logprobs", "processed_logprobs"):
                raise ValueError(
                    "loss_fn.score_centering requires log probabilities, not raw/processed logits"
                )
            if logprobs_mode != "processed_logprobs" and temperature != 1.0:
                raise ValueError(
                    "loss_fn.score_centering requires policy.generation.vllm_cfg.logprobs_mode="
                    "processed_logprobs when policy.generation.temperature != 1.0"
                )

        # sampler head size
        if (
            (score_centering or replay_enabled)
            and top_k is not None
            and top_logprobs < top_k
        ):
            raise ValueError(
                "loss_fn.score_centering and policy.generation.sampler_replay.enabled "
                "with top-k sampling require policy.generation.top_logprobs >= "
                "policy.generation.top_k, so the captured head holds the kept set. "
                "See docs/guides/sampler-replay.md#head-size-and-top-p"
            )

        # score centering with filtered sampling
        if score_centering and filtered and not replay_enabled:
            raise ValueError(
                "loss_fn.score_centering with top-k/top-p sampling requires "
                "policy.generation.sampler_replay.enabled=true: the estimator is "
                "exact only over the support the sampler drew from"
            )

        # fleet health probes
        if fleet_health.probe_timeout_s >= fleet_health.probe_interval_s:
            raise ValueError(
                f"async_rl.generation_fleet_health.probe_timeout_s ({fleet_health.probe_timeout_s}) "
                f"must be < probe_interval_s ({fleet_health.probe_interval_s}) to avoid overlapping probes."
            )

        # router rollout path
        if router.enabled and not enable_nemo_gym:
            raise ValueError(
                "async_rl.generation_router.enabled=true has no effect on the native rollout path. "
                "Set env.should_use_nemo_gym=true or disable the router."
            )

        # router port range
        if router.port_range_low >= router.port_range_high:
            raise ValueError(
                f"async_rl.generation_router.port_range_low ({router.port_range_low}) must be "
                f"< port_range_high ({router.port_range_high})."
            )

        # router timeouts
        if router.connect_timeout_s > router.backend_timeout_s:
            raise ValueError(
                f"async_rl.generation_router.connect_timeout_s ({router.connect_timeout_s}) "
                f"exceeds backend_timeout_s ({router.backend_timeout_s})."
            )
        if (
            router.enabled
            and rollout_timeout_s is not None
            and router.backend_timeout_s > rollout_timeout_s
        ):
            raise ValueError(
                f"async_rl.generation_router.backend_timeout_s ({router.backend_timeout_s}) exceeds "
                f"async_rl.rollout_failure.nemo_gym.rollout_timeout_s ({rollout_timeout_s})."
            )

        # router retry status
        if router.no_healthy_backend_status in GYM_RETRY_STATUSES:
            raise ValueError(
                f"async_rl.generation_router.no_healthy_backend_status={router.no_healthy_backend_status} "
                f"is a status NeMo-Gym retries internally ({GYM_RETRY_STATUSES}). "
                "Use a 4xx outside that set, e.g. 409."
            )

    # async grpo generation
    if (
        async_grpo_enabled
        and backend in ("vllm", "trtllm")
        and not uses_async_rollouts(config, generation)
    ):
        raise ValueError(
            "Async GRPO requires Megatron, or an async vLLM or TRT-LLM generation engine. Set async_engine=true."
        )

    # unused dynamo config
    if generation.get("dynamo_cfg") is not None and not dynamo:
        raise ValueError(
            f"{path}.dynamo_cfg is set but {path}.dynamo is not "
            f"true, so it would be ignored. Set {path}.dynamo=true to "
            "serve generation through Dynamo, or remove dynamo_cfg."
        )

    # sampler replay
    if entrypoint != EntryPoint.EVAL and backend == "vllm" and replay_enabled:
        # top-p replay
        if top_p_enabled and not top_k_enabled:
            raise ValueError(
                "top-p replay requires top_k: top_p < 1 requires a positive top_k "
                f"(got top_p={top_p}, top_k={top_k}), since top-p alone does not bound "
                "the set of tokens the trainer replays. See "
                "docs/guides/sampler-replay.md#head-size-and-top-p"
            )

        # sampling filters
        if not filtered:
            raise ValueError(
                "policy.generation.sampler_replay.enabled needs top-k/top-p "
                "sampling (policy.generation.top_k/top_p)"
            )

        # captured logprobs
        if not generation.get("top_logprobs"):
            raise ValueError(
                "policy.generation.sampler_replay.enabled reads the sampler's "
                "support from the captured sampler head: set "
                "policy.generation.top_logprobs >= top_k"
            )

    # training replays filtering on the policy logits
    if entrypoint != EntryPoint.EVAL and filtered and backend in ("vllm", "trtllm"):
        if backend == "vllm":
            mode = resolve_vllm_logprobs_mode(cast("VllmConfig", generation))
        else:
            mode = cast("TrtllmConfig", generation)["trtllm_cfg"].get("logprobs_mode")
        if mode != "processed_logprobs":
            raise ValueError(
                "generation.top_k/top_p filtering requires "
                f"generation.{backend}_cfg.logprobs_mode=processed_logprobs, since the "
                "trainer replays the filters on the policy logits "
                f"(got {mode!r}; unset means raw_logprobs)."
            )

    # only NeMo-Gym reaches disaggregated frontends over HTTP
    if (
        entrypoint == EntryPoint.GRPO
        and disaggregation is not None
        and disaggregation.enabled
        and not enable_nemo_gym
    ):
        raise ValueError(
            "policy.generation.disaggregation.enabled requires NeMo-Gym rollouts (env.should_use_nemo_gym=true)."
        )

    # refit buffer
    if not checkpoint_engine and buffer_size is not None and buffer_size <= 0:
        raise ValueError("policy.refit_buffer_size_gb must be > 0")

    # offload before refit
    if (
        entrypoint
        in (
            EntryPoint.GRPO,
            EntryPoint.PPO,
            EntryPoint.DISTILLATION,
            EntryPoint.SINGLE_CONTROLLER,
        )
        and policy
        and policy.get("offload_policy_before_refit")
        and generation["colocated"]["enabled"]
    ):
        raise ValueError(
            "offload_policy_before_refit applies only to non-colocated refit."
        )
