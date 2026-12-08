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

"""Factory for creating WeightSynchronizer instances.

Selects the appropriate weight synchronizer based on the deployment
topology (colocated vs. non-colocated) and the generation backend:

- Megatron -> Megatron reshard synchronizer
- vLLM colocated -> IPC (ZMQ + CUDA IPC handles)
- vLLM non-colocated -> NCCL collective
- SGLang colocated -> Ray CUDA-IPC bucket transfer
- SGLang non-colocated -> NCCL broadcast over SGLang's own weight-update group
"""

from typing import Any, Optional

from nemo_rl.models.generation.constants import (
    MEGATRON_BACKEND,
    SGLANG_BACKEND,
    TRTLLM_BACKEND,
    VLLM_BACKEND,
)
from nemo_rl.models.generation.sglang.config import SGLangFaultToleranceConfig
from nemo_rl.weight_sync.checkpoint_engine_config import (
    checkpoint_engine_refit_config,
)
from nemo_rl.weight_sync.interfaces import WeightSynchronizer


def validate_offload_policy_before_refit(
    *,
    enabled: bool,
    megatron_enabled: bool,
    generation_backend: str,
    colocated: bool,
    refit_transport: Optional[str],
) -> None:
    """Validate the topology supported by policy offload before refit."""
    if not enabled:
        return
    if not megatron_enabled:
        raise ValueError(
            "offload_policy_before_refit requires the Megatron policy backend."
        )
    if colocated:
        raise ValueError(
            "offload_policy_before_refit applies only to non-colocated refit."
        )
    supported_transports = (
        (None, "nccl_reshard")
        if generation_backend in (VLLM_BACKEND, TRTLLM_BACKEND)
        else (None, "mcore", "nccl_reshard")
        if generation_backend == MEGATRON_BACKEND
        else ()
    )
    if refit_transport not in supported_transports:
        raise ValueError(
            "offload_policy_before_refit requires non-colocated vLLM or Megatron "
            "generation with a collective, mcore, or nccl_reshard refit transport, "
            "or non-colocated TensorRT-LLM generation with a collective or "
            "nccl_reshard refit transport."
        )


def validate_refit_actor_transport(
    *,
    generation_backend: str,
    colocated: bool,
    refit_transport: Optional[str],
) -> None:
    """Validate the topology supported by async_rl.refit_actor.

    The RefitActor runs the NCCL transports that ``create_weight_synchronizer`` builds
    for non-colocated vLLM or TensorRT-LLM generation: collective (``refit_transport``
    null) and nccl_reshard.
    """
    if colocated:
        raise ValueError(
            "async_rl.refit_actor.enabled requires non-colocated generation: a colocated "
            "refit is the engine's own wake-up and has to run where the engines are. "
            "Set policy.generation.colocated.enabled=false or disable the refit actor."
        )
    if generation_backend not in (VLLM_BACKEND, TRTLLM_BACKEND) or (
        refit_transport not in (None, "nccl_reshard")
    ):
        raise ValueError(
            "async_rl.refit_actor.enabled supports the NCCL refit transports of "
            "non-colocated vLLM or TensorRT-LLM generation (policy.generation."
            "refit_transport null for collective, or nccl_reshard), got backend "
            f"{generation_backend!r} with refit_transport {refit_transport!r}."
        )


def create_weight_synchronizer(
    policy: Any,
    generation: Any,
    generation_backend: str,
    colocated: bool,
    train_cluster: Optional[Any] = None,
    inference_cluster: Optional[Any] = None,
    refit_buffer_size_gb: Optional[float | int] = None,
    refit_timeout_s: Optional[float] = None,
) -> WeightSynchronizer:
    """Create the appropriate WeightSynchronizer for the given deployment.

    Args:
        policy: Policy object (ColocatablePolicyInterface).
        generation: Generation object (GenerationInterface).
        generation_backend: Name of the generation backend ("vllm", "sglang",
            "megatron", or "trtllm").
        colocated: Whether policy and generation share the same GPUs.
        train_cluster: RayVirtualCluster for training workers. Required for
            non-colocated deployments except SGLang, which owns its own group.
        inference_cluster: RayVirtualCluster for inference workers. Same
            requirement as ``train_cluster``.
        refit_buffer_size_gb: Optional fixed buffer size for weight staging.
        refit_timeout_s: Deadline for one refit collective, after which each participating
            worker aborts its own communicator so the controller can rebuild over the
            survivors. None disarms it.

    Returns:
        A WeightSynchronizer instance appropriate for the deployment topology.

    Raises:
        NotImplementedError: If the requested configuration is not supported.
        ValueError: If required arguments are missing.
    """
    _SUPPORTED_BACKENDS = {
        VLLM_BACKEND,
        SGLANG_BACKEND,
        MEGATRON_BACKEND,
        TRTLLM_BACKEND,
    }
    if generation_backend not in _SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unknown generation backend {generation_backend!r}. "
            f"Supported backends: {sorted(_SUPPORTED_BACKENDS)}"
        )

    policy_cfg = policy.cfg
    offload_policy_before_refit = policy_cfg["offload_policy_before_refit"]
    validate_offload_policy_before_refit(
        enabled=offload_policy_before_refit,
        megatron_enabled=bool(
            (policy_cfg.get("megatron_cfg") or {}).get("enabled", False)
        ),
        generation_backend=generation_backend,
        colocated=colocated,
        refit_transport=generation.cfg.get("refit_transport"),
    )

    # Megatron owns its refit selectors (including "mcore"); the vLLM-oriented
    # checkpoint-engine normalization rejects that valid Megatron value.
    checkpoint_engine_config = (
        None
        if generation_backend == MEGATRON_BACKEND
        else checkpoint_engine_refit_config(generation.cfg)
    )
    if checkpoint_engine_config is not None:
        if colocated:
            raise ValueError(
                "checkpoint-engine refit is only supported for non-colocated "
                "generation. Set policy.generation.colocated.enabled=false or "
                "set policy.generation.refit_transport=null."
            )
        if generation_backend not in {VLLM_BACKEND, SGLANG_BACKEND}:
            raise NotImplementedError(
                "checkpoint-engine non-colocated refit is only supported for "
                "the vLLM and SGLang generation backends, got "
                f"{generation_backend!r}. Support for other generation backends "
                "is tracked in "
                "https://github.com/NVIDIA-NeMo/RL/issues/3288."
            )
        engine_kwargs = checkpoint_engine_config["engine_kwargs"][
            checkpoint_engine_config["backend"]
        ]
        if generation_backend == SGLANG_BACKEND:
            sglang_cfg = generation.cfg["sglang_cfg"]
            if generation.num_gpus_per_engine > generation.num_gpus_per_node:
                raise NotImplementedError(
                    "SGLang checkpoint-engine refit currently requires each "
                    "logical engine to fit on one node."
                )
            if sglang_cfg["dp_size"] != 1:
                raise NotImplementedError(
                    "SGLang checkpoint-engine refit currently requires "
                    "sglang_cfg.dp_size=1."
                )
            if sglang_cfg["pp_size"] != 1:
                # One receiver is created per engine GPU, but SGLang indexes
                # ``serialized_named_tensors`` by TP rank, and with pp_size>1
                # the engine has tp_size = num_gpus_per_engine // pp_size TP
                # ranks. The payload list would be pp_size times too long.
                raise NotImplementedError(
                    "SGLang checkpoint-engine refit currently requires "
                    "sglang_cfg.pp_size=1."
                )
            if engine_kwargs.get("shard_expert_weights"):
                raise NotImplementedError(
                    "SGLang checkpoint-engine refit does not support "
                    "shard_expert_weights=true; use full-weight MoE refit instead."
                )
            if (
                SGLangFaultToleranceConfig.model_validate(
                    sglang_cfg["sglang_fault_tolerance_config"]
                ).use_fault_tolerance
                and checkpoint_engine_config["backend"] != "nixl"
            ):
                # Engine recovery rebinds receivers through the built-in NIXL
                # disconnect-before-connect path; custom checkpoint engines have
                # no reconnect contract, so a restart would silently reuse
                # stale transport state.
                raise NotImplementedError(
                    "SGLang checkpoint-engine refit with use_fault_tolerance=true "
                    "supports only the built-in 'nixl' backend, got "
                    f"{checkpoint_engine_config['backend']!r}. Disable fault "
                    "tolerance or use refit_transport=nixl."
                )
            from nemo_rl.models.generation.sglang.config import (
                get_sglang_quantization_scheme,
            )

            scheme = get_sglang_quantization_scheme(dict(sglang_cfg["quantization"]))
            if scheme != "bf16":
                # The checkpoint-engine sender streams raw BF16 tensors and does
                # not run the quantized weight-group expansion, so a quantized
                # scheme would silently ship wrong bytes.
                raise NotImplementedError(
                    "SGLang checkpoint-engine refit currently supports only the "
                    f"'bf16' quantization scheme, got {scheme!r}."
                )
            if generation.pause_generation_mode == "in_place":
                # Same reason the sibling SGLang synchronizer rejects it: the
                # refit pause has to drop in-flight decode state, and in_place
                # keeps KV entries produced by the outgoing weights.
                raise ValueError(
                    "pause_generation_mode='in_place' is unsafe for weight refit "
                    "because it preserves KV cache entries created by the "
                    "previous weights."
                )

        from nemo_rl.weight_sync.checkpoint_engine_weight_synchronizer import (
            CheckpointEngineWeightSynchronizer,
        )

        return CheckpointEngineWeightSynchronizer(
            policy, generation, checkpoint_engine_config
        )

    if refit_buffer_size_gb is not None and refit_buffer_size_gb <= 0:
        raise ValueError("refit_buffer_size_gb must be > 0")

    if generation_backend == MEGATRON_BACKEND:
        from nemo_rl.weight_sync.megatron_weight_synchronizer import (
            MegatronWeightSynchronizer,
        )

        # One synchronizer serves both colocation modes; colocated is the
        # degenerate path (no cross-group collective to wire).
        return MegatronWeightSynchronizer(
            policy=policy,
            generation=generation,
            colocated=colocated,
            train_cluster=train_cluster,
            inference_cluster=inference_cluster,
            refit_timeout_s=refit_timeout_s,
            offload_policy_before_refit=offload_policy_before_refit,
        )

    if generation_backend == SGLANG_BACKEND:
        # NOTE: this must stay *below* the checkpoint-engine guard above,
        # which rejects non-vLLM backends. Hoisting it would hand a
        # checkpoint-engine config to the SGLang synchronizer instead.
        #
        # SGLang owns its own weight-update process group, established
        # lazily on the first refit, so it needs neither cluster handle.
        if not colocated and not policy.cfg["megatron_cfg"]["enabled"]:
            raise NotImplementedError(
                "Disaggregated SGLang weight synchronization is currently "
                "supported only for the Megatron policy backend. See "
                "https://github.com/NVIDIA-NeMo/RL/issues/3745."
            )

        from nemo_rl.weight_sync.sglang_weight_synchronizer import (
            SGLangColocatedWeightSynchronizer,
            SGLangDisaggregatedWeightSynchronizer,
        )

        sglang_cls = (
            SGLangColocatedWeightSynchronizer
            if colocated
            else SGLangDisaggregatedWeightSynchronizer
        )
        return sglang_cls(
            policy=policy,
            generation=generation,
            refit_buffer_size_gb=refit_buffer_size_gb,
        )

    if not colocated:
        if train_cluster is None or inference_cluster is None:
            raise ValueError(
                "train_cluster and inference_cluster are required "
                "for non-colocated weight synchronization."
            )

        if generation.cfg.get("refit_transport") == "nccl_reshard":
            from nemo_rl.weight_sync.nccl_reshard_weight_synchronizer import (
                NcclReshardWeightSynchronizer,
            )

            return NcclReshardWeightSynchronizer(
                policy=policy,
                generation=generation,
                train_cluster=train_cluster,
                inference_cluster=inference_cluster,
                refit_timeout_s=refit_timeout_s,
                offload_policy_before_refit=offload_policy_before_refit,
            )

        from nemo_rl.weight_sync.collective_weight_synchronizer import (
            CollectiveWeightSynchronizer,
        )

        return CollectiveWeightSynchronizer(
            policy=policy,
            generation=generation,
            train_cluster=train_cluster,
            inference_cluster=inference_cluster,
            refit_timeout_s=refit_timeout_s,
            offload_policy_before_refit=offload_policy_before_refit,
        )

    from nemo_rl.weight_sync.ipc_weight_synchronizer import (
        IPCWeightSynchronizer,
    )

    return IPCWeightSynchronizer(
        policy=policy,
        generation=generation,
        refit_buffer_size_gb=refit_buffer_size_gb,
    )
