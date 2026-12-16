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
"""Build one policy or generation host using the existing runtime factories."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
from contextlib import ExitStack
from functools import partial
from typing import TYPE_CHECKING, Any, cast

from nemo_rl.runtime.component import ComponentAllocation, ComponentFacade

if TYPE_CHECKING:
    from nemo_rl.algorithms.single_controller_utils.config import MasterConfig
    from nemo_rl.models.generation.vllm.config import VllmConfig
    from nemo_rl.models.policy import MegatronConfig


def load_component_config(
    config_path: str, overrides: list[str], *, role: str
) -> MasterConfig:
    """Resolve the shared recipe schema and reject unsupported host lifecycles."""
    # Configuration validation needs the common schemas, but no backend workers.
    from omegaconf import OmegaConf

    from nemo_rl.algorithms.single_controller_utils.config import MasterConfig
    from nemo_rl.models.generation.vllm.config import materialize_vllm_video_config
    from nemo_rl.utils.config import (
        load_config,
        parse_hydra_overrides,
        register_omegaconf_resolvers,
    )
    from nemo_rl.utils.outdated_config_checks import check_outdated_config

    register_omegaconf_resolvers()
    resolved = load_config(config_path)
    if overrides:
        resolved = parse_hydra_overrides(resolved, overrides)
    raw = cast(dict[str, Any], OmegaConf.to_container(resolved, resolve=True))
    check_outdated_config(raw)
    config = MasterConfig.model_validate(raw)
    materialize_vllm_video_config(
        cast(dict[str, Any], config.policy), cast(dict[str, Any], config.data)
    )
    validate_component_config(config, role=role)
    return config


def validate_component_config(config: MasterConfig, *, role: str) -> None:
    """Require an independent, fresh component with explicit training budget."""
    if role not in G_BUILDERS:
        raise ValueError(f"Unsupported component role: {role!r}")
    generation = config.policy["generation"]
    if generation["colocated"]["enabled"]:
        raise ValueError(
            "Standalone components require generation.colocated.enabled=false"
        )
    if config.checkpointing.enabled:
        raise ValueError(
            "Standalone hosts require checkpointing disabled; coordinated resume is not connected"
        )
    if config.token_capture.enabled and role == "policy":
        raise ValueError(
            "Standalone token capture requires the cross-cluster TQ adapter, which is not connected"
        )
    if (
        role == "generation"
        and config.token_capture.enabled
        and (
            not cast("VllmConfig", generation)["vllm_cfg"]["async_engine"]
            or not config.data_plane["enabled"]
            or config.data_plane["impl"] != "transfer_queue"
            or config.data_plane["backend"] != "simple"
        )
    ):
        raise ValueError(
            "Standalone capture requires async vLLM and enabled simple TransferQueue"
        )
    if role == "policy":
        if not config.data_plane["enabled"]:
            raise ValueError("Standalone policy requires data_plane.enabled=true")
        megatron = cast("MegatronConfig | None", config.policy.get("megatron_cfg"))
        if megatron is None or not megatron["enabled"]:
            raise ValueError(
                "Standalone policy currently requires the Megatron backend"
            )
        if "train_iters" not in megatron or megatron["train_iters"] < 1:
            raise ValueError(
                "Set policy.megatron_cfg.train_iters to a positive scheduler budget; the component host does not load a dataset"
            )
    elif generation["backend"] != "vllm":
        raise ValueError("Standalone generation currently requires the vLLM backend")
    elif cast("VllmConfig", generation)["vllm_cfg"].get("load_format") == "dummy":
        raise ValueError(
            "Standalone generation must load checkpoint weights; set vllm_cfg.load_format=auto"
        )

    elif cast("VllmConfig", generation)["vllm_cfg"].get("async_engine", False) and not (
        config.token_capture.enabled and config.data_plane["backend"] == "simple"
    ):
        raise ValueError(
            "Standalone batch commands require vllm_cfg.async_engine=false; streaming commands are not connected"
        )


def build_component(
    role: str, config: MasterConfig, allocation: ComponentAllocation
) -> ComponentFacade:
    """Own this component's placement groups and backend until facade shutdown."""
    # GPU placement and tokenizers are loaded only when starting a real host.
    import ray

    from nemo_rl.algorithms.utils import get_tokenizer
    from nemo_rl.distributed.virtual_cluster import (
        RayVirtualCluster,
        prepare_segment_topology,
    )

    validate_component_config(config, role=role)
    processor = None
    if config.policy.get("is_vlm"):
        processor = get_tokenizer(config.policy["tokenizer"], get_processor=True)
        tokenizer = processor.tokenizer
    else:
        tokenizer = get_tokenizer(config.policy["tokenizer"])
    settings = config.cluster
    constraints, _, _ = prepare_segment_topology(
        settings.segment_size, allocation.num_nodes, role=role
    )
    with ExitStack() as resources:
        cluster = RayVirtualCluster(
            name=f"{role}_component",
            bundle_ct_per_node_list=[allocation.gpus_per_node] * allocation.num_nodes,
            use_gpus=True,
            num_gpus_per_node=allocation.gpus_per_node,
            max_colocated_worker_groups=1,
            port_range_low=settings.master_port_range_low,
            port_range_high=settings.master_port_range_high,
            segment_size=settings.segment_size,
            node_resource_constraints=constraints,
        )
        resources.callback(cluster.shutdown)
        backend, operations = G_BUILDERS[role](
            config, cluster, tokenizer, processor, resources
        )
        metadata = {
            "role": role,
            "backend": backend,
            "model_name": config.policy["model_name"],
            "num_nodes": allocation.num_nodes,
            "gpus_per_node": allocation.gpus_per_node,
            "pid": os.getpid(),
            "python_executable": sys.executable,
            "ray_node_id": ray.get_runtime_context().get_node_id(),
            "ray_job_id": ray.get_runtime_context().get_job_id(),
        }
        if role == "generation":
            generation = cast("VllmConfig", config.policy["generation"])
            metadata["generation"] = {
                "tokenizer_name": config.policy["tokenizer"]["name"],
                "vocab_size": len(tokenizer),
                "pad_token_id": generation["_pad_token_id"],
                "max_model_len": generation["vllm_cfg"]["max_model_len"],
                "max_new_tokens": generation["max_new_tokens"],
                "config_digest": hashlib.sha256(
                    json.dumps(
                        config.model_dump(mode="json")["policy"], sort_keys=True
                    ).encode()
                ).hexdigest(),
            }
        owned = resources.pop_all()
        return ComponentFacade(
            operations=operations, metadata=metadata, cleanup=owned.close
        )


def _build_policy(
    config: MasterConfig,
    cluster: Any,
    tokenizer: Any,
    processor: Any,
    resources: ExitStack,
) -> tuple[str, dict[str, Any]]:
    # Generation-only hosts do not bootstrap policy-side TQ storage.
    from nemo_rl.data_plane.mooncake_storage_unit import (
        plan_storage_unit_nodes,
        start_storage_units,
        stop_storage_units,
    )
    from nemo_rl.runtime.policy import build_trainer

    nodes = plan_storage_unit_nodes(config.data_plane, {"train": cluster})
    policy, _ = build_trainer(
        cluster,
        config,
        tokenizer,
        processor,
        weights_path=None,
        optimizer_path=None,
        checkpointing=False,
        storage_unit_node_ids=nodes,
    )
    resources.callback(policy.shutdown)
    units = start_storage_units(config.data_plane, nodes)
    resources.callback(lambda: asyncio.run(stop_storage_units(units)))
    return "megatron", {
        "prepare_for_training": policy.prepare_for_training,
        "train": policy.train,
        "prepare_for_lp_inference": policy.prepare_for_lp_inference,
        "get_logprobs": policy.get_logprobs,
        "get_logprobs_from_meta": policy.get_logprobs_from_meta,
        "begin_train_step": policy.begin_train_step,
        "train_microbatches_from_meta": policy.train_microbatches_from_meta,
        "finish_train_step": policy.finish_train_step,
        "abort_train_step": policy.abort_train_step,
    }


def _build_generation(
    config: MasterConfig,
    cluster: Any,
    tokenizer: Any,
    processor: Any,
    resources: ExitStack,
) -> tuple[str, dict[str, Any]]:
    # Policy-only hosts do not configure or construct an inference backend.
    from nemo_rl.models.generation import configure_generation_config
    from nemo_rl.runtime.generation import build_generation
    from nemo_rl.runtime.generation_batch import generate_token_batch

    generation_config = configure_generation_config(
        config.policy["generation"], tokenizer, is_eval=True
    )
    config.policy["generation"] = generation_config
    generation, _ = build_generation(
        cluster, config, tokenizer=tokenizer, processor=processor
    )
    resources.callback(generation.shutdown)
    operations = {
        "prepare_for_generation": generation.prepare_for_generation,
        "generate": generation.generate,
        "generate_tokens": partial(
            generate_token_batch,
            generation,
            pad_token_id=generation_config["_pad_token_id"],
        ),
        "finish_generation": generation.finish_generation,
        "invalidate_kv_cache": generation.invalidate_kv_cache,
    }
    if cast("VllmConfig", generation_config)["vllm_cfg"]["async_engine"]:
        from nemo_rl.runtime.generation_control import generation_control_operations

        operations.pop("generate")
        operations.pop("generate_tokens")
        operations.update(generation_control_operations(generation, config, cluster))
    return "vllm", operations


G_BUILDERS = {"policy": _build_policy, "generation": _build_generation}
