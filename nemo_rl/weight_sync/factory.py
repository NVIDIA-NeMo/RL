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
- vLLM non-colocated, sparse refit transport -> sparse delta-weight transfer
- SGLang colocated -> Ray CUDA-IPC bucket transfer
- SGLang non-colocated -> NCCL broadcast over SGLang's own weight-update group
"""

from collections.abc import Mapping
from typing import Any, Optional, cast

from nemo_rl.config.constants import VLLM_SPARSE_REFIT_TRANSPORTS
from nemo_rl.models.generation.constants import (
    MEGATRON_BACKEND,
    SGLANG_BACKEND,
    TRTLLM_BACKEND,
    VLLM_BACKEND,
)
from nemo_rl.models.generation.interfaces import GenerationConfig
from nemo_rl.models.generation.vllm.config import (
    VllmConfig,
    normalize_vllm_refit_config,
)
from nemo_rl.weight_sync.checkpoint_engine_config import (
    checkpoint_engine_refit_config,
)
from nemo_rl.weight_sync.interfaces import WeightSynchronizer


def create_weight_synchronizer(
    policy: Any,
    generation: Any,
    generation_backend: str,
    colocated: bool,
    train_cluster: Optional[Any] = None,
    inference_cluster: Optional[Any] = None,
    refit_buffer_size_gb: Optional[float | int] = None,
    refit_timeout_s: Optional[float] = None,
    generation_config: Optional[Mapping[str, Any]] = None,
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
        generation_config: The recipe's ``policy.generation``. Defaults to
            ``generation.cfg``; required when ``generation`` is a role-API client
            for a generator in another job, which exposes no configuration.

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

    gen_cfg = cast(
        GenerationConfig,
        generation_config if generation_config is not None else generation.cfg,
    )
    policy_cfg = policy.cfg
    offload_policy_before_refit = policy_cfg["offload_policy_before_refit"]

    if (
        generation_backend == VLLM_BACKEND
        and gen_cfg.get("refit_transport") in VLLM_SPARSE_REFIT_TRANSPORTS
    ):
        # Keep optional remote transport dependencies off the default path.
        from nemo_rl.weight_sync.vllm_remote_sparse_weight_synchronizer import (
            REMOTE_SPARSE_TRANSPORTS,
            VllmRemoteSparseWeightSynchronizer,
        )

        # validate_config already checked the topology and storage for this transport.
        vllm_gen_cfg = cast(VllmConfig, gen_cfg)
        refit_config = normalize_vllm_refit_config(vllm_gen_cfg)
        assert refit_config is not None
        return VllmRemoteSparseWeightSynchronizer(
            policy,
            generation,
            transport=REMOTE_SPARSE_TRANSPORTS[gen_cfg["refit_transport"]],
            api_key_env_var=vllm_gen_cfg["vllm_cfg"].get("http_refit_api_key_env_var"),
            request_timeout_s=refit_config.sparse.request_timeout_s,
        )

    checkpoint_engine_config = (
        checkpoint_engine_refit_config(gen_cfg)
        if generation_backend == VLLM_BACKEND
        else None
    )
    if checkpoint_engine_config is not None:
        from nemo_rl.weight_sync.checkpoint_engine_weight_synchronizer import (
            CheckpointEngineWeightSynchronizer,
        )

        return CheckpointEngineWeightSynchronizer(
            policy, generation, checkpoint_engine_config
        )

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
        # SGLang owns its own weight-update process group, established
        # lazily on the first refit, so it needs neither cluster handle.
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
        # A generator in another job (a role-API client) has no cluster here; the
        # collective synchronizer takes its world size from describe() instead.
        from nemo_rl.components.client import ComponentClient

        remote = isinstance(generation, ComponentClient)
        if train_cluster is None or (inference_cluster is None and not remote):
            raise ValueError(
                "train_cluster and inference_cluster are required "
                "for non-colocated weight synchronization."
            )

        if gen_cfg.get("refit_transport") == "nccl_reshard":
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
