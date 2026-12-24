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

import warnings
from typing import Any, cast

from nemo_rl.config.constants import (
    MEGATRON_ENGINE_ROLE_KEYS,
    NATIVE_LORA_CONFIG_KEY,
    NATIVE_LORA_DTYPE_BY_PRECISION,
    SFT_V2_WORKER,
    VLLM_SPARSE_REFIT_TRANSPORTS,
)
from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.models.generation.disagg_layout import ROLES
from nemo_rl.models.generation.trtllm.config import TrtllmConfig, resolve_role_overrides
from nemo_rl.models.generation.vllm.config import (
    VllmConfig,
    VllmRefitConfig,
    merge_vllm_hf_overrides,
    parse_nvfp4_pertoken_rollout,
    resolve_vllm_video_config,
)
from nemo_rl.models.policy.draft_config import draft_refit_enabled


def apply_data_overrides(config: dict[str, Any]) -> None:
    """Fill missing train and validation dataset fields from data.default."""
    data = config.get("data")
    if not isinstance(data, dict) or data.get("backend") == "energon":
        return

    data_default = data.get("default")
    if not isinstance(data_default, dict):
        return

    for split in ("train", "validation"):
        datasets = data.get(split)
        for dataset in datasets if isinstance(datasets, list) else [datasets]:
            if not isinstance(dataset, dict):
                continue
            for key, value in data_default.items():
                dataset.setdefault(key, value)


def apply_opd_teacher_overrides(config: dict[str, Any]) -> None:
    """Resolve resources and Megatron overrides once per physical OPD teacher."""
    raw_opd = config.get("on_policy_distillation")
    if not raw_opd:
        return

    # Importing opd at module scope would cycle through config.utils and config.__init__.
    from nemo_rl.algorithms.opd import OnPolicyDistillationConfig, TeacherResourceConfig

    opd = OnPolicyDistillationConfig.model_validate(raw_opd)
    teachers = opd.non_colocated_teachers
    if not opd.enabled or teachers is None or not teachers.enabled:
        return

    policy = config.get("policy") or {}
    student = policy.get("megatron_cfg") or {}
    generation = policy.get("generation") or {}
    nvfp4_enabled = (
        generation.get("backend", "vllm") == "vllm"
        and parse_nvfp4_pertoken_rollout(cast(VllmConfig, generation)) is not None
    )
    defaults = teachers.default_teacher_cfg.model_dump(exclude_none=True)
    seen = set()
    resolved = []
    for alias, model_name in opd.teacher_model_by_agent_name.items():
        # The first alias owns the resources for a shared checkpoint.
        if opd.deduplicate_shared_teacher_checkpoints and model_name in seen:
            continue
        seen.add(model_name)

        # An explicit Megatron block replaces the default block as a whole.
        override = teachers.teacher_overrides.get(alias)
        resources = teachers.default_teacher_cfg
        if override is not None:
            resources = TeacherResourceConfig.model_validate(
                {**defaults, **override.model_dump(exclude_none=True)}
            )
        explicit = {**(resources.model_extra or {}), **resources.megatron_cfg_overrides}

        # Teachers never train. Reset student GC before applying teacher settings.
        megatron: dict[str, Any] = {
            **student,
            "enabled": True,
            "tensor_model_parallel_size": resources.tensor_model_parallel_size,
            "pipeline_model_parallel_size": resources.pipeline_model_parallel_size,
            "context_parallel_size": resources.context_parallel_size,
            "expert_model_parallel_size": resources.expert_model_parallel_size,
            "manual_gc": False,
            "mtp_num_layers": 0,
            **explicit,
            "freeze_params_regex": None,
            # The checkpoint owns the architecture unless the teacher overrides it.
            "_provider_override_allowlist": sorted(set(explicit) | {"mtp_num_layers"}),
        }
        # Frozen teachers do not inherit student PEFT or rollout precision.
        if "peft" in megatron:
            megatron["peft"] = {**megatron["peft"], "enabled": False}
        if nvfp4_enabled:
            for key in ("fp4_cfg", "te_precision_config_file"):
                if key not in explicit:
                    megatron.pop(key, None)

        resolved.append(
            {
                **resources.model_dump(include=set(TeacherResourceConfig.model_fields)),
                "alias": alias,
                "model_name": model_name,
                "megatron_cfg_overrides": explicit,
                "megatron_cfg": megatron,
            }
        )
    raw_opd["non_colocated_teachers"]["resolved_teachers"] = resolved


def apply_nemo_gym_overrides(config: dict[str, Any]) -> None:
    """Expose the generation backend's HTTP server for NeMo-Gym rollouts."""
    env = config.get("env")
    if not env or not env.get("should_use_nemo_gym"):
        return

    generation = (config.get("policy") or {}).get("generation")
    if not generation:
        return

    backend = generation.get("backend")
    if backend in ("vllm", "trtllm"):
        engine = generation.get(f"{backend}_cfg")
        if engine is not None:
            engine["async_engine"] = True
            engine["expose_http_server"] = True
    elif backend == "megatron":
        # Megatron inference is always asynchronous.
        mcore_generation = generation.get("mcore_generation_config")
        if mcore_generation is not None:
            mcore_generation["expose_http_server"] = True


def apply_dynamo_overrides(config: dict[str, Any]) -> None:
    """Enable the async vLLM engine served by Dynamo."""
    generation = (config.get("policy") or config).get("generation")
    if not generation or not generation.get("dynamo"):
        return

    vllm = generation.get("vllm_cfg")
    if generation.get("backend") == "vllm" and vllm is not None:
        vllm["async_engine"] = True


def apply_vllm_overrides(config: dict[str, Any], *, entrypoint: EntryPoint) -> None:
    """Resolve vLLM sampling, tokenizer, turn priority, refit and weight loading."""
    policy = config.get("policy") or {}
    generation = (policy or config).get("generation")
    if not generation or generation.get("backend") != "vllm":
        return
    vllm = generation.get("vllm_cfg")
    if vllm is None:
        return

    # video sampling
    video = (
        resolve_vllm_video_config(cast(VllmConfig, generation))
        if policy and entrypoint in (EntryPoint.GRPO, EntryPoint.SINGLE_CONTROLLER)
        else None
    )
    if video is not None:
        # Keep the normalized settings serializable by OmegaConf and Ray.
        vllm["video"] = video.model_dump()

        tokenizer = policy.get("tokenizer")
        if isinstance(tokenizer, dict):
            tokenizer_video = tokenizer.setdefault("video", {})
            if isinstance(tokenizer_video, dict):
                tokenizer_video["num_frames"] = video.num_frames

        # TODO(rohitrango): Let ProcessorInterface materialize model-specific data keys.
        data = config.get("data")
        if isinstance(data, dict):
            if data.get("default") is None:
                data["default"] = {}
            data_default = data["default"]
            if isinstance(data_default, dict):
                data_default.update(
                    num_frames=video.num_frames,
                    video_sampling_style=video.sampling_style,
                    video_temporal_patch_size=video.temporal_patch_size,
                )

        vllm_kwargs = generation.get("vllm_kwargs")
        if isinstance(vllm_kwargs, dict):
            limit = vllm_kwargs.get("limit_mm_per_prompt")
            if isinstance(limit, dict) and isinstance(limit.get("video"), dict):
                limit["video"]["num_frames"] = video.num_frames

            # VideoMediaIO otherwise uses its own 32-frame default.
            media_io = vllm_kwargs.setdefault("media_io_kwargs", {})
            if isinstance(media_io, dict):
                video_io = media_io.setdefault("video", {})
                if isinstance(video_io, dict):
                    video_io["num_frames"] = video.num_frames

    # tokenizer initialization
    # Evaluation, stop strings and HTTP requests require the tokenizer. Preserve
    # explicit settings such as skip_tokenizer_init=false for VLMs.
    if "skip_tokenizer_init" not in vllm:
        vllm["skip_tokenizer_init"] = (
            entrypoint != EntryPoint.EVAL
            and generation.get("stop_strings") is None
            and not vllm.get("expose_http_server")
        )

    # turn priority
    env = config.get("env")
    if (
        policy
        and env
        and env.get("should_use_nemo_gym")
        and vllm.get("prioritize_later_turns")
    ):
        # Leave conflicting scheduling policies for compatibility validation.
        vllm_kwargs = generation.setdefault("vllm_kwargs", {})
        if vllm_kwargs.get("scheduling_policy") is None:
            vllm_kwargs["scheduling_policy"] = "priority"

        # Each Gym actor applies turn_priority to its own composed policy model config.
        env.setdefault("nemo_gym", {})["turn_priority"] = True

    # draft and mtp weight sources
    refit = entrypoint in (EntryPoint.GRPO, EntryPoint.SINGLE_CONTROLLER)
    megatron = policy.get("megatron_cfg") or {}
    automodel = policy.get("automodel_cfg") or {}
    generation["_draft_weights_from_refit"] = refit and draft_refit_enabled(
        policy.get("draft")
    )

    # Untrained MTP layers load their weights from the checkpoint.
    generation["_mtp_weights_from_refit"] = refit and bool(
        megatron.get("enabled") and int(megatron.get("mtp_num_layers") or 0)
    )

    # Automodel sends the entire drafter, including embeddings and the LM head.
    # Megatron Eagle3 sends a partial set and relies on module sharing.
    generation["_draft_full_refit"] = generation["_draft_weights_from_refit"] and bool(
        automodel.get("enabled")
    )

    # checkpoint loading
    # Training relies on the first refit to supply all weights, including
    # frozen vision parameters. Evaluation loads the checkpoint directly.
    is_eval = entrypoint == EntryPoint.EVAL
    vllm.setdefault("load_format", "auto" if is_eval else "dummy")

    # sparse refits need a complete baseline and share one transport config
    if generation.get("refit_transport") in VLLM_SPARSE_REFIT_TRANSPORTS:
        vllm["load_format"] = "auto"
        if entrypoint == EntryPoint.GRPO:
            generation["refit_cfg"] = VllmRefitConfig.model_validate(
                generation.get("refit_cfg") or {}
            )

    # speculative decoding
    # MTP can load its own layers. Other drafters need checkpoint weights
    # at startup unless the trainer sends them during refit.
    speculative = (generation.get("vllm_kwargs") or {}).get("speculative_config")
    if (
        speculative
        and speculative.get("num_speculative_tokens") != 0
        and not is_eval
        and not generation["_draft_weights_from_refit"]
        and speculative.get("method") not in ("deepseek_mtp", "mtp")
    ):
        warnings.warn(
            "Speculative decoding is enabled without draft refit sync. "
            "Setting vllm_cfg.load_format to 'auto' so the drafter does not start from dummy weights.",
            stacklevel=2,
        )
        vllm["load_format"] = "auto"

    # shared hugging face settings
    if entrypoint in (
        EntryPoint.GRPO,
        EntryPoint.PPO,
        EntryPoint.DISTILLATION,
        EntryPoint.SINGLE_CONTROLLER,
    ):
        vllm_kwargs = generation.get("vllm_kwargs") or {}
        if policy.get("hf_config_overrides") or "hf_overrides" in vllm_kwargs:
            merge_vllm_hf_overrides(generation.setdefault("vllm_kwargs", {}), policy)

    # router replay
    router_replay = policy.get("router_replay")
    if (
        entrypoint in (EntryPoint.GRPO, EntryPoint.SINGLE_CONTROLLER)
        and router_replay
        and router_replay.get("enabled")
    ):
        vllm_kwargs = generation.setdefault("vllm_kwargs", {})
        vllm_kwargs["enable_return_routed_experts"] = True

    # sampler logprobs
    top_logprobs = generation.get("top_logprobs", 0)
    if (
        entrypoint == EntryPoint.SINGLE_CONTROLLER
        and isinstance(top_logprobs, int)
        and top_logprobs > 0
    ):
        vllm_kwargs = generation.setdefault("vllm_kwargs", {})
        cap = vllm_kwargs.get("max_logprobs")
        if cap is None or (cap != -1 and cap < top_logprobs):
            vllm_kwargs["max_logprobs"] = top_logprobs


def apply_nemo_gym_actor_overrides(
    config: dict[str, Any], *, entrypoint: EntryPoint
) -> None:
    """Prepare Gym actors after vLLM resolves video sampling for the tokenizer."""
    if entrypoint not in (
        EntryPoint.GRPO,
        EntryPoint.DISTILLATION,
        EntryPoint.SINGLE_CONTROLLER,
    ):
        return
    env = config.get("env")
    if not env or not env.get("should_use_nemo_gym"):
        return
    policy = config.get("policy") or {}
    generation = policy.get("generation")
    if not generation:
        return

    # gym handles stopping
    generation["stop_strings"] = None
    generation["stop_token_ids"] = None

    # dynamo frontend
    # Each actor applies the dialect after composing its shard's policy model.
    if generation.get("dynamo"):
        env.setdefault("nemo_gym", {})["dynamo_dialect"] = True

    # vlm actors rebuild the processor for multi-turn postprocessing
    tokenizer = policy.get("tokenizer")
    if policy.get("is_vlm") and tokenizer is not None:
        env.setdefault("nemo_gym", {}).setdefault("tokenizer_config", dict(tokenizer))


def apply_trtllm_overrides(config: dict[str, Any], *, entrypoint: EntryPoint) -> None:
    """Resolve shared weight loading before copying settings to each engine role."""
    generation = (config.get("policy") or config).get("generation")
    if not generation or generation.get("backend") != "trtllm":
        return
    trtllm = generation.get("trtllm_cfg")
    if trtllm is None:
        return

    # fp8 engines build weights and scales from the first bf16 refit
    load_checkpoint = entrypoint == EntryPoint.EVAL and trtllm.get("precision") != "fp8"
    trtllm.setdefault("load_format", "auto" if load_checkpoint else "dummy")

    # prefill and decode engines
    resolved = resolve_role_overrides(cast(TrtllmConfig, generation))
    generation["trtllm_cfg"] = resolved["trtllm_cfg"]


def apply_megatron_generation_overrides(config: dict[str, Any]) -> None:
    """Merge training settings into the shared and per-engine inference configs.

    Inference uses CP=1 and inference-optimized layers use ETP=1. Preserve
    explicit generation requests so support checks can report invalid values.
    """
    policy = config.get("policy") or {}
    generation = policy.get("generation")
    if not generation or generation.get("backend") != "megatron":
        return
    megatron = policy.get("megatron_cfg")
    mcore_generation_overrides = generation.get("mcore_generation_config")
    if (
        not megatron
        or not megatron.get("enabled")
        or mcore_generation_overrides is None
    ):
        return

    # shared generation model
    mcore_generation = {**megatron, **mcore_generation_overrides}
    mcore_generation["activation_checkpointing"] = False
    mcore_generation["freeze_params_regex"] = None
    if mcore_generation_overrides.get("context_parallel_size") is None:
        mcore_generation["context_parallel_size"] = 1

    # setup computes train_iters after validation
    if "train_iters" not in mcore_generation_overrides:
        mcore_generation.pop("train_iters", None)

    # MCore otherwise defaults ETP to TP.
    if mcore_generation.get("transformer_impl") == "inference_optimized":
        mcore_generation["expert_tensor_parallel_size"] = (
            mcore_generation_overrides.get("expert_tensor_parallel_size") or 1
        )

    # dynamo engine layouts
    if generation.get("dynamo"):
        # Megatron imports PolicyConfig while policy imports config.
        from nemo_rl.models.generation.megatron.dynamo_config import role_overrides

        shared = {
            key: value
            for key, value in mcore_generation.items()
            if key not in MEGATRON_ENGINE_ROLE_KEYS
        }
        for role in ROLES:
            key = f"{role}_engine"
            if key in mcore_generation_overrides:
                mcore_generation[key] = {**shared, **role_overrides(generation, role)}

    generation["mcore_generation_config"] = mcore_generation


def apply_policy_overrides(config: dict[str, Any], *, entrypoint: EntryPoint) -> None:
    """Forward the initial checkpoint and select the SFT v2 training worker."""
    policy = config.get("policy")
    if policy is None:
        return

    # initial weights
    if entrypoint in (
        EntryPoint.DISTILLATION,
        EntryPoint.DPO,
        EntryPoint.GRPO,
        EntryPoint.MPO,
        EntryPoint.RM,
        EntryPoint.SFT,
        EntryPoint.SFT_V2,
        EntryPoint.SINGLE_CONTROLLER,
    ):
        checkpointing = config.get("checkpointing") or {}
        pretrained = checkpointing.get("pretrained_checkpoint")
        if pretrained is not None:
            policy["pretrained_checkpoint"] = pretrained

    # leave conflicting worker extensions for compatibility validation
    if (
        entrypoint == EntryPoint.SFT_V2
        and policy.get("worker_extension_cls_fqn") is None
    ):
        policy["worker_extension_cls_fqn"] = SFT_V2_WORKER


def apply_generation_overrides(
    config: dict[str, Any], *, entrypoint: EntryPoint
) -> None:
    """Use the training policy's model for rollouts unless SGLang has a separate path."""
    if entrypoint not in (
        EntryPoint.GRPO,
        EntryPoint.PPO,
        EntryPoint.DISTILLATION,
        EntryPoint.SINGLE_CONTROLLER,
    ):
        return
    policy = config.get("policy") or {}
    generation = policy.get("generation")
    if not generation or "model_name" not in policy:
        return

    generation["model_name"] = policy["model_name"]
    if generation.get("backend") == "sglang" and entrypoint != EntryPoint.DISTILLATION:
        sglang = generation.get("sglang_cfg")
        if sglang is not None:
            sglang.setdefault("model_path", policy["model_name"])


def apply_grpo_overrides(config: dict[str, Any], *, entrypoint: EntryPoint) -> None:
    """Resolve legacy GRPO settings before logging or building the policy."""
    grpo = config.get("grpo")
    if entrypoint != EntryPoint.GRPO or grpo is None:
        return

    # reference policy logprobs
    loss_fn = config.get("loss_fn") or {}
    if loss_fn.get("reference_policy_kl_penalty") == 0:
        grpo["skip_reference_policy_logprobs_calculation"] = True

    # generation payload metrics
    generation = (config.get("policy") or {}).get("generation")
    if generation is not None and "debug_payload_metrics" in grpo:
        generation["_debug_payload_metrics"] = grpo["debug_payload_metrics"]


def apply_lora_refit_overrides(
    config: dict[str, Any], *, entrypoint: EntryPoint
) -> None:
    """Pass the training adapter settings to vLLM for native LoRA refit."""
    if entrypoint not in (
        EntryPoint.GRPO,
        EntryPoint.PPO,
        EntryPoint.DISTILLATION,
        EntryPoint.SINGLE_CONTROLLER,
    ):
        return
    policy = config.get("policy") or {}
    generation = policy.get("generation")
    if (
        not generation
        or generation.get("backend") != "vllm"
        or generation.get("lora_refit_mode") != "native"
        or generation.get("vllm_cfg") is None
    ):
        return
    automodel = policy.get("automodel_cfg") or {}
    lora = automodel.get("lora_cfg") or {}
    if (
        not automodel.get("enabled")
        or not lora.get("enabled")
        or "dim" not in lora
        or "alpha" not in lora
    ):
        return

    # preserve explicit settings for compatibility checks
    rank = int(lora["dim"])
    vllm_kwargs = generation.setdefault("vllm_kwargs", {})
    vllm_kwargs.setdefault("enable_lora", True)
    vllm_kwargs.setdefault("max_lora_rank", rank)
    max_loras = int(vllm_kwargs.setdefault("max_loras", 1))
    vllm_kwargs.setdefault("max_cpu_loras", max_loras)
    precision = policy.get("precision")
    if precision in NATIVE_LORA_DTYPE_BY_PRECISION:
        vllm_kwargs.setdefault("lora_dtype", NATIVE_LORA_DTYPE_BY_PRECISION[precision])

    # vLLM skips embedding and LM head adapters unless requested. The trainer
    # can include both when match_all_linear is enabled.
    vllm_kwargs.setdefault("enable_lora_embedding_modules", True)
    additional = dict(vllm_kwargs.get("additional_config") or {})
    additional[NATIVE_LORA_CONFIG_KEY] = {
        "rank": rank,
        "alpha": int(lora["alpha"]),
    }
    vllm_kwargs["additional_config"] = additional
    generation["vllm_cfg"]["load_format"] = "auto"


def apply_config_overrides(config: dict[str, Any], *, entrypoint: EntryPoint) -> None:
    """Apply overrides in place so all checks see the same effective settings.

    Group overrides by feature or backend in one apply_<feature>_overrides
    function. Check applicability inside each function and call it once here
    after any overrides it depends on.
    """
    apply_nemo_gym_overrides(config)
    # need run after apply_nemo_gym_overrides
    apply_vllm_overrides(config, entrypoint=entrypoint)
    apply_trtllm_overrides(config, entrypoint=entrypoint)
    apply_megatron_generation_overrides(config)
    # need run after apply_vllm_overrides
    apply_lora_refit_overrides(config, entrypoint=entrypoint)
    apply_data_overrides(config)
    apply_nemo_gym_actor_overrides(config, entrypoint=entrypoint)

    # independent overrides
    apply_dynamo_overrides(config)
    apply_opd_teacher_overrides(config)
    apply_policy_overrides(config, entrypoint=entrypoint)
    apply_generation_overrides(config, entrypoint=entrypoint)
    apply_grpo_overrides(config, entrypoint=entrypoint)
