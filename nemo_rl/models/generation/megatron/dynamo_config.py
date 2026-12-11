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

"""Configuration for serving Megatron engines behind Dynamo.

``policy.generation.dynamo: true`` on a ``backend: megatron`` config is the
switch. ``policy.generation.dynamo_cfg`` is the same block as for vLLM
(``nemo_rl.models.generation.dynamo.config.DynamoCfg``): it tunes the frontend
and the timeouts, and every field carries its default. The backend-neutral
``policy.generation.disaggregation`` block picks the engines: with it off, every
engine is an aggregated engine that prefills and decodes its own requests and
is sized by the shared ``mcore_generation_config``; with it on, each replica is
prefill and decode engines, each role sized by
``mcore_generation_config.prefill_engine`` / ``decode_engine``.
"""

from collections.abc import Mapping
from typing import Any, Literal, cast

from nemo_rl.models.generation.disagg_layout import (
    ROLES,
    Role,
    plan_engines,
    resolve_disagg_layout,
)
from nemo_rl.models.generation.dynamo.config import dynamo_cfg, dynamo_enabled
from nemo_rl.models.generation.megatron.config import (
    ENGINE_ROLE_KEYS,
    EngineLayoutOverrides,
    merged_inference_megatron_cfg,
)

# What a Megatron engine behind Dynamo serves: a whole request (aggregated), or
# one leg of a prefill/decode request.
EngineRole = Literal["aggregated", "prefill", "decode"]

# Dynamo component each role registers under: the frontend's prefill router
# sends the prefill leg to "prefill" and the decode leg to "backend"; with no
# "prefill" component registered it sends whole requests to "backend".
DYNAMO_COMPONENT_BY_ROLE: dict[EngineRole, str] = {
    "aggregated": "backend",
    "prefill": "prefill",
    "decode": "backend",
}

# How the engines take new weights. None is NeMo RL's packed collective: train
# rank zero exports HF tensors and broadcasts them to every engine rank, which
# imports them into Megatron. "mcore" is Megatron-Core's native refit, where
# each training rank sends its own shards straight to the engine ranks that
# hold them, as Megatron engines without Dynamo do.
DYNAMO_REFIT_TRANSPORTS: tuple[str | None, ...] = (None, "mcore")
# Copy services the native refit may use behind Dynamo.
DYNAMO_MCORE_REFIT_BACKENDS: tuple[str, ...] = ("nccl", "gloo")


def role_overrides(
    generation_cfg: Mapping[str, Any], role: EngineRole
) -> dict[str, int]:
    """Keys an engine of ``role`` sets on top of ``mcore_generation_config``.

    Read from ``mcore_generation_config.{role}_engine``; an absent block keeps
    the shared values. Aggregated engines have no block of their own.
    """
    if role == "aggregated":
        return {}
    raw = generation_cfg["mcore_generation_config"].get(f"{role}_engine")
    overrides = EngineLayoutOverrides.model_validate(raw or {})
    return {
        key: value for key, value in overrides.model_dump().items() if value is not None
    }


def engine_width(policy_config: Mapping[str, Any], role: EngineRole) -> int:
    """Ranks one engine of ``role`` spans.

    Engines are dedicated inference policies, so their width is the layout
    those policies are built with: ``policy.megatron_cfg`` with the
    ``mcore_generation_config`` overrides applied, then, for a prefill or decode
    engine, the role's ``mcore_generation_config.prefill_engine`` /
    ``decode_engine`` overrides. This is the only place
    that computes an engine width.

    Raises:
        ValueError: When the role's expert-parallel grid does not fit inside
            one engine.
    """
    overrides = role_overrides(policy_config["generation"], role)
    # The same merged layout the role's workers are built with (its
    # context_parallel_size is pinned to 1 by the merge).
    layout = merged_inference_megatron_cfg(
        policy_config,  # type: ignore[arg-type]
        overrides=overrides,
    )
    tp = layout["tensor_model_parallel_size"]
    pp = layout["pipeline_model_parallel_size"]
    width = int(tp * pp * layout["context_parallel_size"])
    # MCore lays the expert grid (ETP x EP x PP) over the same ranks and
    # requires the world size to be divisible by it
    # (megatron/core/parallel_state.py, initialize_model_parallel). One engine
    # is sized by the dense layout, so an expert grid wider than that cannot be
    # built; refuse it here instead of at model build.
    etp = layout["expert_tensor_parallel_size"]
    ep = layout["expert_model_parallel_size"]
    if width % (etp * ep * pp) != 0:
        layout_key = (
            f"policy.generation.mcore_generation_config.{role}_engine or "
            "policy.generation.mcore_generation_config"
            if overrides
            else "policy.generation.mcore_generation_config"
        )
        raise ValueError(
            f"Megatron {role} engines behind Dynamo span {width} ranks "
            f"(tensor_model_parallel_size={tp} x pipeline_model_parallel_size={pp}), "
            f"which is not divisible by expert_tensor_parallel_size={etp} x "
            f"expert_model_parallel_size={ep} x pipeline_model_parallel_size={pp}. "
            f"Set {layout_key} so that tensor_model_parallel_size is a multiple "
            "of expert_tensor_parallel_size x expert_model_parallel_size."
        )
    return width


def engine_widths(policy_config: Mapping[str, Any]) -> dict[Role, int]:
    """Ranks one engine spans, per role: ``{"prefill": w_p, "decode": w_d}``."""
    return {
        "prefill": engine_width(policy_config, "prefill"),
        "decode": engine_width(policy_config, "decode"),
    }


def reject_megatron_dynamo_outside_single_controller(
    generation_config: Mapping[str, Any],
) -> None:
    """Refuse Megatron-behind-Dynamo keys on an entrypoint that cannot serve them.

    Only the SingleController builds Megatron engines behind Dynamo and runs
    ``MegatronGeneration.validate_settings``; on the other entrypoints these keys
    would be ignored and the run would train plain Megatron generation.

    Raises:
        NotImplementedError: ``backend: megatron`` with ``dynamo: true``.
        ValueError: ``mcore_generation_config.prefill_engine`` / ``decode_engine``
            with ``dynamo`` off.
    """
    if generation_config["backend"] != "megatron":
        return
    if dynamo_enabled(generation_config):
        raise NotImplementedError(
            "policy.generation.dynamo=true with backend=megatron runs only under "
            "the SingleController (examples/run_grpo_single_controller.py); use "
            "that entrypoint or remove policy.generation.dynamo"
        )
    reject_role_layouts_without_dynamo(generation_config)


def reject_role_layouts_without_dynamo(generation_config: Mapping[str, Any]) -> None:
    """Refuse per-role engine layouts on a Megatron config with ``dynamo`` off.

    Only Megatron engines behind Dynamo read them; without it they are dropped
    from the inference layout without a word.

    Raises:
        ValueError: ``mcore_generation_config.prefill_engine`` / ``decode_engine``
            is set.
    """
    mcore_generation_config = generation_config.get("mcore_generation_config") or {}
    if any(key in mcore_generation_config for key in ENGINE_ROLE_KEYS):
        raise ValueError(
            "policy.generation.mcore_generation_config.prefill_engine / "
            "decode_engine size Megatron engines behind Dynamo and are ignored "
            "without it. Set policy.generation.dynamo=true, or remove them."
        )


def plan_megatron_engines(
    policy_config: Mapping[str, Any], world_size: int
) -> tuple[list[EngineRole], list[int]]:
    """Role and width of every engine, in launch (refit rank) order.

    As ``disagg_layout.plan_engines`` lays them out: without disaggregation,
    aggregated engines of the shared layout's width tile ``world_size``; with
    it, each replica contributes its prefill engines, then its decode engines,
    and the replica count follows from ``world_size``.

    Args:
        policy_config: The full ``policy`` config, already checked by
            :func:`validate_megatron_dynamo_generation`.
        world_size: GPUs in the inference cluster.

    Returns:
        ``(roles, widths)``, one entry per engine.

    Raises:
        ValueError: When the engines do not tile ``world_size`` GPUs.
    """
    layout = resolve_disagg_layout(policy_config["generation"])
    if layout.enabled:
        widths = engine_widths(policy_config)
        # The planner reads only the role widths under disaggregation.
        aggregated_width = widths["prefill"]
    else:
        aggregated_width = engine_width(policy_config, "aggregated")
        # The planner reads only the aggregated width without disaggregation.
        widths = {"prefill": aggregated_width, "decode": aggregated_width}
    roles, per_engine_widths, _ = plan_engines(
        world_size,
        layout=layout,
        aggregated_width=aggregated_width,
        prefill_width=widths["prefill"],
        decode_width=widths["decode"],
        backend_cfg_key="policy.generation.mcore_generation_config",
    )
    for role in roles:
        assert role in DYNAMO_COMPONENT_BY_ROLE, role
    return cast(list[EngineRole], roles), per_engine_widths


def validate_megatron_dynamo_generation(generation_cfg: Mapping[str, Any]) -> None:
    """What Megatron engines behind Dynamo can and cannot carry.

    Raises:
        ValueError: For a config whose shape the engines cannot serve.
    """
    assert generation_cfg["backend"] == "megatron" and dynamo_enabled(generation_cfg)
    # The same schema as vLLM behind Dynamo: one managed frontend for both.
    dynamo_cfg(generation_cfg)
    # Validates both blocks; one whose fields are all null keeps the shared layout.
    role_layouts_set = any([role_overrides(generation_cfg, role) for role in ROLES])
    disaggregation = resolve_disagg_layout(generation_cfg)
    if not disaggregation.enabled:
        if role_layouts_set:
            raise ValueError(
                "policy.generation.mcore_generation_config.prefill_engine / "
                "decode_engine size prefill/decode engines; with "
                "policy.generation.disaggregation.enabled=false every engine is "
                "aggregated and sized by the shared mcore_generation_config. Set "
                "disaggregation.enabled=true, or remove them."
            )
    elif (
        disaggregation.num_prefill_engines < 1 or disaggregation.num_decode_engines < 1
    ):
        raise ValueError(
            "policy.generation.disaggregation needs at least one prefill and one "
            "decode engine per replica when policy.generation.dynamo=true"
        )
    # One managed frontend routes the whole fleet and tokenizes itself.
    if disaggregation.num_frontend_workers != 1 or disaggregation.frontend_tokenize:
        raise ValueError(
            "policy.generation.disaggregation.num_frontend_workers must be 1 and "
            "frontend_tokenize false when policy.generation.dynamo=true; the "
            "managed Dynamo frontend routes every replica"
        )
    colocated = generation_cfg.get("colocated")
    if colocated is not None and colocated["enabled"]:
        raise ValueError(
            "policy.generation.colocated.enabled must be false when "
            "policy.generation.dynamo=true; the engines are dedicated inference "
            "policies"
        )
    refit_transport = generation_cfg.get("refit_transport")
    if refit_transport not in DYNAMO_REFIT_TRANSPORTS:
        raise ValueError(
            "policy.generation.refit_transport must be null (packed collective) "
            "or 'mcore' (native Megatron-Core refit) when "
            f"policy.generation.dynamo=true, got {refit_transport!r}"
        )
    refit_backend = generation_cfg["mcore_generation_config"].get("refit_backend")
    if refit_transport == "mcore" and refit_backend not in DYNAMO_MCORE_REFIT_BACKENDS:
        # nccl_m2n and nvshmem are left out: neither has been run against
        # engines of different widths, and nvshmem also needs a pre-transfer
        # initialization step these engines do not have.
        raise ValueError(
            "policy.generation.mcore_generation_config.refit_backend must be "
            f"one of {list(DYNAMO_MCORE_REFIT_BACKENDS)} when "
            "policy.generation.dynamo=true and refit_transport='mcore', got "
            f"{refit_backend!r}"
        )
    for quantization_field in ("quant_cfg", "real_quant"):
        if generation_cfg.get(quantization_field):
            raise ValueError(
                f"policy.generation.{quantization_field} is not supported when "
                "policy.generation.dynamo=true"
            )
    mcore = generation_cfg["mcore_generation_config"]
    if not mcore["enable_prefix_caching"]:
        raise ValueError(
            "mcore_generation_config.enable_prefix_caching must be true for "
            "Megatron engines behind Dynamo: the engines publish the KV events "
            "the frontend's KV router routes by only with it on, and decode "
            "admission reuses the prefix-cache allocator"
        )
    if mcore["kv_cache_management_mode"] != "persist":
        raise ValueError(
            "mcore_generation_config.kv_cache_management_mode must be 'persist' "
            "for Megatron engines behind Dynamo: offload and recompute invalidate "
            "the registered KV transfer buffers of prefill/decode engines, and "
            "are not supported yet for aggregated engines behind Dynamo"
        )
