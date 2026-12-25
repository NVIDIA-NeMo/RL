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

from typing import TYPE_CHECKING

from pydantic import BaseModel

from nemo_rl.config.constants import BLOCK_DRAFT_ALGOS
from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.utils import (
    get_draft_config,
    get_policy_configs,
    is_automodel_enabled,
    is_hybridep_prepadding_enabled,
    is_megatron_enabled,
)
from nemo_rl.config.validation.unsupported_checks.utils import (
    raise_unsupported_feature,
)
from nemo_rl.models import policy as policy_schema

if TYPE_CHECKING:
    from nemo_rl.models.policy import PolicyConfig


def _check_automodel(
    policy: PolicyConfig, *, path: str, entrypoint: EntryPoint
) -> None:
    """Reject unsupported Automodel training configurations."""
    automodel = policy["automodel_cfg"]
    assert is_automodel_enabled(automodel)

    # resolve config
    pp_enabled = automodel.get("pipeline_parallel_size", 1) > 1
    cp_enabled = automodel["context_parallel_size"] > 1
    tp_enabled = automodel.get("tensor_parallel_size", 1) > 1
    sp_enabled = automodel.get("sequence_parallel", False)
    packing = policy.get("sequence_packing")
    packing_enabled = bool(packing and packing["enabled"])
    generation = policy.get("generation")
    draft = get_draft_config(policy)
    lora = automodel.get("lora_cfg")
    lora_enabled = bool(lora and lora["enabled"])
    router_replay = policy.get("router_replay")
    is_router_replay_enabled = router_replay is not None and router_replay["enabled"]
    reward_model = policy.get("reward_model_cfg")
    hf_config_overrides = policy.get("hf_config_overrides")
    rope_scaling = (
        hf_config_overrides.get("rope_scaling") if hf_config_overrides else None
    )

    # deterministic training
    if path == "value" and automodel.get("deterministic"):
        raise_unsupported_feature(
            feature="value.automodel_cfg.deterministic",
            suggestion="enable deterministic mode only on the policy.",
        )

    # router replay
    if is_router_replay_enabled:
        # generation backend
        if not generation or generation["backend"] != "vllm":
            raise_unsupported_feature(
                feature=f"{path}.router_replay.enabled with non-vLLM generation",
                condition=f"using Automodel for {path}",
                suggestion=f"set {path}.generation.backend=vllm.",
            )

        # token layout
        if packing_enabled or sp_enabled:
            raise_unsupported_feature(
                feature=f"{path}.router_replay.enabled",
                condition="using Automodel with sequence packing or sequence parallelism",
                suggestion=f"disable {path}.router_replay or use unpacked sequences with sequence parallelism disabled.",
            )

    # single controller lora refit
    if (
        entrypoint == EntryPoint.SINGLE_CONTROLLER
        and path == "policy"
        and lora_enabled
        and generation is not None
        and generation.get("lora_refit_mode") != "merged"
    ):
        raise_unsupported_feature(
            feature="native LoRA refit",
            condition="using an Automodel policy with SingleController",
            suggestion="set policy.generation.lora_refit_mode=merged.",
        )

    # sft v2 policy backend
    if entrypoint == EntryPoint.SFT_V2 and path == "policy":
        raise_unsupported_feature(
            feature="non-Megatron training",
            condition="using SFT v2",
            suggestion="use the Megatron policy backend.",
        )

    # yarn
    if rope_scaling and rope_scaling.get("rope_type") == "yarn":
        raise_unsupported_feature(
            feature="YaRN RoPE scaling",
            condition=f"using Automodel for {path}",
            suggestion="use the Megatron backend.",
        )

    # context parallelism
    if entrypoint == EntryPoint.RM and path == "policy" and cp_enabled:
        raise_unsupported_feature(
            feature="context parallelism",
            condition="using Automodel RM",
            suggestion="set policy.automodel_cfg.context_parallel_size=1.",
            tracking_url="https://github.com/NVIDIA-NeMo/RL/issues/2482",
        )

    # reward models
    if reward_model and reward_model["enabled"]:
        # context parallelism
        if cp_enabled and reward_model.get("reward_model_type") == "bradley_terry":
            raise_unsupported_feature(
                feature="context parallelism",
                condition="training Bradley-Terry reward models",
                suggestion=f"set {path}.automodel_cfg.context_parallel_size=1.",
            )

        # sequence packing
        if packing_enabled and reward_model.get("reward_model_type") != "regression":
            raise_unsupported_feature(
                feature="sequence packing",
                condition="training non-regression reward models",
                suggestion=f"set {path}.sequence_packing.enabled=false.",
            )

    # context parallel + sequence parallel
    if cp_enabled and tp_enabled and sp_enabled:
        raise_unsupported_feature(
            feature="context parallelism with sequence parallelism",
            condition=f"using Automodel with tensor parallelism for {path}",
            suggestion=f"set {path}.automodel_cfg.sequence_parallel=false.",
            tracking_url="https://github.com/NVIDIA-NeMo/RL/issues/659",
        )

    # triton lora
    if tp_enabled and lora and lora["enabled"] and lora.get("use_triton"):
        raise_unsupported_feature(
            feature="Triton LoRA with tensor parallelism",
            suggestion=f"set {path}.automodel_cfg.lora_cfg.use_triton=false.",
        )

    # sequence parallel + sequence packing
    if (
        entrypoint == EntryPoint.DISTILLATION
        and path in ("policy", "teacher")
        and sp_enabled
        and packing_enabled
    ):
        if path == "policy":
            who = "student"
        else:
            who = "teacher"
        raise_unsupported_feature(
            feature="sequence parallel + sequence packing",
            condition=f"distilling with an Automodel {who}",
            suggestion=f"set {path}.automodel_cfg.sequence_parallel=false.",
            tracking_url="https://github.com/NVIDIA-NeMo/RL/issues/1178",
        )

    # context parallel + sequence packing
    if cp_enabled and packing_enabled:
        raise_unsupported_feature(
            feature="context parallel + sequence packing",
            condition=f"using Automodel for {path}",
            suggestion=f"set {path}.automodel_cfg.context_parallel_size=1 or disable sequence packing.",
            tracking_url="https://github.com/NVIDIA/NeMo-RL/blob/main/docs/model-quirks.md#context-parallel-with-automodel",
        )

    # draft training
    if draft is not None and draft.enabled:
        unsupported_draft_options = [
            name
            for name, enabled in (
                # Capture hooks cannot gather sequence-sharded local tensors.
                (f"{path}.automodel_cfg.sequence_parallel", sp_enabled),
                (f"{path}.automodel_cfg.lora_cfg.enabled", lora_enabled),
                (f"{path}.sequence_packing.enabled", packing_enabled),
                # Offload leaves draft optimizer state on CPU and gradients on CUDA.
                (f"{path}.automodel_cfg.cpu_offload", automodel["cpu_offload"]),
            )
            if enabled
        ]
        if unsupported_draft_options:
            raise_unsupported_feature(
                feature=", ".join(unsupported_draft_options),
                condition=f"using Automodel draft training ({draft.speculator_type})",
                suggestion=f"disable these options or set {path}.draft.enabled=false.",
            )

    # pipeline_parallel_size
    if pp_enabled:
        # DPO and MPO double the microbatch size for chosen/rejected pairs.
        # Teachers need get_topk_logits or get_full_logits_ipc, which lack PP support.
        if (
            path == "value"
            or (path == "policy" and entrypoint in (EntryPoint.DPO, EntryPoint.MPO))
            or (path == "teacher" and entrypoint == EntryPoint.DISTILLATION)
            or (
                path.startswith("teachers.")
                and entrypoint == EntryPoint.XTOKEN_OFF_POLICY_DISTILLATION
            )
        ):
            if path != "value":
                condition = f"using {entrypoint.value}"
            else:
                condition = None
            raise_unsupported_feature(
                feature=f"Automodel pipeline parallelism for {path}",
                condition=condition,
                suggestion=f"set {path}.automodel_cfg.pipeline_parallel_size=1.",
            )

        # unsupported features with pipeline parallelism
        unsupported = {
            "sequence_packing.enabled": packing_enabled,
            "automodel_cfg.sequence_parallel": sp_enabled,
            "automodel_cfg.cpu_offload": automodel["cpu_offload"],
            "automodel_cfg.clear_cache_every_n_steps": automodel.get(
                "clear_cache_every_n_steps"
            ),
            "automodel_cfg.lora_cfg.enabled": lora_enabled,
            "draft.enabled": draft is not None and draft.enabled,
            "router_replay.enabled": is_router_replay_enabled,
            "reward_model_cfg.enabled": reward_model and reward_model["enabled"],
            "quant_cfg": policy.get("quant_cfg") is not None,
            "generation.refit_transport": generation is not None
            and generation.get("refit_transport") is not None,
        }
        enabled = [f"{path}.{key}" for key, active in unsupported.items() if active]
        if enabled:
            raise_unsupported_feature(
                feature=", ".join(enabled),
                condition="using Automodel pipeline parallelism",
                suggestion=f"set {path}.automodel_cfg.pipeline_parallel_size=1 or disable these options.",
            )


def check_megatron_support(policy: PolicyConfig, *, path: str) -> None:
    """Check Megatron feature support for policies and non-colocated teachers.

    TODO: Remove the check_megatron_support call in TeacherWorkerGroup
    once startup resolves teacher overrides.
    Temporary WAR until startup applies overrides before validation. Once it
    does, inline these checks in _check_megatron and remove this helper.
    Do not copy this pattern. Follow the contributing skill and add checks
    to the existing backend function without creating standalone helpers.
    """
    megatron = policy["megatron_cfg"]
    assert is_megatron_enabled(megatron)

    # resolve config
    packing = policy.get("sequence_packing")
    packing_enabled = bool(packing and packing["enabled"])
    pp_enabled = megatron.get("pipeline_model_parallel_size", 1) > 1
    hybridep_prepadding_enabled = is_hybridep_prepadding_enabled(megatron)

    # hybridep input prepadding
    if hybridep_prepadding_enabled:
        # pipeline parallelism
        if pp_enabled:
            raise_unsupported_feature(
                feature="HybridEP input prepadding",
                condition="using pipeline parallelism",
                suggestion=f"set {path}.megatron_cfg.pipeline_model_parallel_size=1.",
            )

        # multi-token prediction
        if megatron.get("mtp_num_layers"):
            raise_unsupported_feature(
                feature="HybridEP input prepadding",
                condition="using MTP",
                suggestion=f"set {path}.megatron_cfg.mtp_num_layers=0.",
            )

    # fused linear logprobs
    if packing_enabled and megatron.get("use_fused_linear_logprobs"):
        raise_unsupported_feature(
            feature="fused linear logprobs + sequence packing",
            suggestion=f"set {path}.megatron_cfg.use_fused_linear_logprobs=false or {path}.sequence_packing.enabled=false.",
        )


def _check_megatron(policy: PolicyConfig, *, path: str, entrypoint: EntryPoint) -> None:
    """Reject unsupported Megatron training configurations."""
    megatron = policy["megatron_cfg"]
    assert is_megatron_enabled(megatron)

    # resolve config
    packing = policy.get("sequence_packing")
    generation = policy.get("generation")
    draft = get_draft_config(policy)
    ddp = megatron.get("distributed_data_parallel_config")
    pp_enabled = megatron["pipeline_model_parallel_size"] > 1
    packing_enabled = bool(packing and packing["enabled"])
    use_fused_linear_logprobs = megatron.get("use_fused_linear_logprobs", False)
    use_megatron_fsdp = bool(ddp and ddp["use_megatron_fsdp"])
    grad_reduce_in_fp32 = bool(ddp and ddp["grad_reduce_in_fp32"])
    reward_model = policy.get("reward_model_cfg")
    router_replay = policy.get("router_replay")
    fp4 = megatron.get("fp4_cfg")
    if isinstance(fp4, dict):
        fp4 = policy_schema.Fp4Config.model_validate(fp4)

    # dispatch checks
    check_megatron_support(policy, path=path)

    # the Megatron critic builds its own regression head
    if path != "value" and reward_model and reward_model["enabled"]:
        raise_unsupported_feature(
            feature="reward model training",
            condition=f"using Megatron for {path}",
            suggestion="use Automodel.",
            tracking_url="https://github.com/NVIDIA-NeMo/RL/issues/720",
        )

    # refit has no FP4 parameter-and-scale export path
    if fp4 and fp4.enabled and fp4.fp4_param and generation is not None:
        raise_unsupported_feature(
            feature=f"{path}.megatron_cfg.fp4_cfg.fp4_param=true",
            condition=f"{path}.generation is configured",
            suggestion=f"set {path}.megatron_cfg.fp4_cfg.fp4_param=false.",
        )

    # router replay
    if router_replay and router_replay["enabled"]:
        backend = generation.get("backend") if generation else None
        if backend not in ("vllm", "megatron"):
            raise_unsupported_feature(
                feature=f"{path}.router_replay.enabled",
                condition=f"using Megatron training with {path}.generation.backend={backend}",
                suggestion="use vLLM or Megatron generation.",
            )

        # inference inherits training pp and routing indices stay local to each stage
        if generation and backend == "megatron":
            mcore = generation.get("mcore_generation_config") or {}
            inference_pp = mcore.get(
                "pipeline_model_parallel_size",
                megatron.get("pipeline_model_parallel_size", 1),
            )
            if inference_pp != 1:
                raise_unsupported_feature(
                    feature=f"{path}.router_replay.enabled",
                    condition=f"using Megatron generation with pipeline_model_parallel_size={inference_pp}",
                    suggestion=f"set {path}.generation.mcore_generation_config.pipeline_model_parallel_size=1.",
                )

        # virtual pipeline parallelism
        if megatron.get("virtual_pipeline_model_parallel_size") not in (None, 1):
            raise_unsupported_feature(
                feature=f"{path}.router_replay.enabled with virtual pipeline parallelism",
                suggestion=f"set {path}.megatron_cfg.virtual_pipeline_model_parallel_size=1.",
            )

    # xtoken student and teachers
    if entrypoint == EntryPoint.XTOKEN_OFF_POLICY_DISTILLATION and (
        path == "policy" or path.startswith("teachers.")
    ):
        raise_unsupported_feature(
            feature="Megatron",
            condition=f"using XToken distillation with {path}",
            suggestion=f"set {path}.automodel_cfg.enabled=true and {path}.megatron_cfg.enabled=false.",
        )

    # draft training
    if draft is not None and draft.enabled:
        # block drafters
        if draft.speculator_type in BLOCK_DRAFT_ALGOS:
            raise_unsupported_feature(
                feature=f"{path}.draft.speculator_type={draft.speculator_type}",
                condition="using Megatron",
                suggestion="use Automodel or switch to eagle3.",
            )

        # draft shifts need each complete sequence on one rank
        if megatron["context_parallel_size"] > 1:
            raise_unsupported_feature(
                feature="draft training + context parallel",
                condition=f"using Megatron for {path}",
                suggestion=f"set {path}.megatron_cfg.context_parallel_size=1 or disable {path}.draft.",
            )

        # packed drafts need the first stage's embedding on the last stage
        if packing_enabled and pp_enabled:
            raise_unsupported_feature(
                feature="pipeline parallelism",
                condition=f"training a packed Megatron draft for {path}",
                suggestion=f"set {path}.megatron_cfg.pipeline_model_parallel_size=1 or disable {path}.sequence_packing.",
            )

        # the fused path never materializes the teacher logits
        if use_fused_linear_logprobs:
            raise_unsupported_feature(
                feature="fused linear logprobs",
                condition=f"training a Megatron draft for {path}",
                suggestion=f"set {path}.megatron_cfg.use_fused_linear_logprobs=false.",
            )

    # use_fused_linear_logprobs
    if use_fused_linear_logprobs:
        # reading the weight directly skips the output layer's gather hook
        if ddp and ddp.get("overlap_param_gather"):
            raise_unsupported_feature(
                feature="fused linear logprobs + overlap_param_gather",
                suggestion=f"set {path}.megatron_cfg.distributed_data_parallel_config.overlap_param_gather=false.",
            )

        # top_k, top_p
        if generation is not None and (
            (generation["top_k"] is not None and generation["top_k"] > 0)
            or (generation["top_p"] is not None and generation["top_p"] != 1.0)
        ):
            raise_unsupported_feature(
                feature="fused linear logprobs + top-k/top-p filtering",
                suggestion=f"set {path}.megatron_cfg.use_fused_linear_logprobs=false or disable filtering ({path}.generation.top_k=null, {path}.generation.top_p=1.0).",
            )

        # temperature scaling would divide logprobs instead of logits
        if (
            path == "policy"
            and entrypoint in (EntryPoint.GRPO, EntryPoint.SINGLE_CONTROLLER)
            and generation is not None
            and generation["temperature"] != 1.0
        ):
            raise_unsupported_feature(
                feature="policy.generation.temperature != 1.0",
                condition="using fused linear logprobs",
                suggestion="set policy.generation.temperature=1.0 or policy.megatron_cfg.use_fused_linear_logprobs=false.",
            )

    # megatron fsdp training
    if use_megatron_fsdp and path in ("policy", "value"):
        # fp16 unscaling fails on empty fsdp grad shards and fsdp_dtensor drops the loss scale;
        # fp32 fsdp_dtensor checkpoints fail to save or load
        if policy["precision"] != "bfloat16":
            raise_unsupported_feature(
                feature=f"{path}.precision={policy['precision']}",
                condition="training with Megatron-FSDP",
                suggestion=f"set {path}.precision=bfloat16 or {path}.megatron_cfg.distributed_data_parallel_config.use_megatron_fsdp=false.",
            )

        # fsdp grad precision comes from megatron_fsdp_main_grads_dtype, which nemo-rl leaves unset,
        # so bridge clears grad_reduce_in_fp32 and fsdp grads accumulate and reduce in bf16
        if grad_reduce_in_fp32:
            raise_unsupported_feature(
                feature=f"{path}.megatron_cfg.distributed_data_parallel_config.grad_reduce_in_fp32=true",
                condition="training with Megatron-FSDP",
                suggestion=f"set {path}.megatron_cfg.distributed_data_parallel_config.grad_reduce_in_fp32=false or {path}.megatron_cfg.distributed_data_parallel_config.use_megatron_fsdp=false.",
            )

        # fsdp_dtensor checkpoints save fp16 Adam moments without their scales
        optimizer = megatron["optimizer"]
        fp16_moments = {
            f"{path}.megatron_cfg.optimizer.{key}": optimizer[key]
            for key in ("exp_avg_dtype", "exp_avg_sq_dtype")
            if key in optimizer
            and optimizer[key].lower().removeprefix("torch.") in ("fp16", "float16")
        }
        if fp16_moments:
            raise_unsupported_feature(
                feature=", ".join(
                    f"{key}={dtype}" for key, dtype in fp16_moments.items()
                ),
                condition="training with Megatron-FSDP",
                suggestion=f"set {' and '.join(fp16_moments)} to fp32 or bf16.",
            )


def check_policy(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Reject unsupported configurations for each training backend."""
    for path, policy in get_policy_configs(config):
        megatron = policy.get("megatron_cfg")
        automodel = policy.get("automodel_cfg")
        if (
            entrypoint in (EntryPoint.EVAL, EntryPoint.NONE)
            and megatron is None
            and automodel is None
        ):
            continue

        # resolve config
        megatron_enabled = is_megatron_enabled(megatron)
        dynamic_batching = policy.get("dynamic_batching")
        packing = policy.get("sequence_packing")

        # dispatch checks
        if megatron_enabled:
            pp_enabled = megatron["pipeline_model_parallel_size"] > 1
            _check_megatron(policy, path=path, entrypoint=entrypoint)
        else:
            pp_enabled = automodel.get("pipeline_parallel_size", 1) > 1
            _check_automodel(policy, path=path, entrypoint=entrypoint)

        # quant_cfg
        if (
            entrypoint == EntryPoint.SFT_V2
            and path == "policy"
            and policy.get("quant_cfg") is not None
        ):
            raise_unsupported_feature(
                feature="policy.quant_cfg",
                condition="using SFT v2",
                suggestion="set policy.quant_cfg=null.",
            )

        # dynamic batching
        if dynamic_batching and dynamic_batching["enabled"]:
            # dpo and mpo rely on stable chosen/rejected pair ordering
            if path == "policy" and entrypoint in (EntryPoint.DPO, EntryPoint.MPO):
                if entrypoint == EntryPoint.DPO:
                    tracking_url = "https://github.com/NVIDIA-NeMo/RL/issues/719"
                else:
                    tracking_url = None
                raise_unsupported_feature(
                    feature="dynamic batching",
                    condition=f"using {entrypoint.value.upper()}",
                    suggestion="set policy.dynamic_batching.enabled=false.",
                    tracking_url=tracking_url,
                )

            # pipeline parallelism
            if pp_enabled:
                if megatron_enabled:
                    pp_key = "megatron_cfg.pipeline_model_parallel_size"
                else:
                    pp_key = "automodel_cfg.pipeline_parallel_size"
                raise_unsupported_feature(
                    feature="dynamic batching + pipeline parallel",
                    condition=f"training {path}",
                    suggestion=f"disable {path}.dynamic_batching or set {path}.{pp_key}=1.",
                )

        # sequence packing
        if path == "policy" and packing and packing["enabled"]:
            # packing can separate chosen and rejected samples in dpo
            if entrypoint == EntryPoint.DPO:
                raise_unsupported_feature(
                    feature="sequence packing",
                    condition="using DPO",
                    suggestion="set policy.sequence_packing.enabled=false.",
                    tracking_url="https://github.com/NVIDIA-NeMo/RL/issues/719",
                )

            # mpo without megatron
            if entrypoint == EntryPoint.MPO and not megatron_enabled:
                raise_unsupported_feature(
                    feature="sequence packing without Megatron",
                    condition="using MPO",
                    suggestion="use the Megatron backend or disable sequence packing.",
                )
