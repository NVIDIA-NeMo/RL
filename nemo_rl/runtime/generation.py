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
"""Generation construction for component-local Ray runtimes."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Optional, cast

if TYPE_CHECKING:
    from transformers import AutoProcessor, PreTrainedTokenizerBase

    from nemo_rl.algorithms.single_controller_utils.config import MasterConfig
    from nemo_rl.distributed.virtual_cluster import RayVirtualCluster
    from nemo_rl.models.generation.sglang.config import SGLangConfig
    from nemo_rl.models.generation.vllm.config import VllmConfig


def apply_vllm_generation_config(master_config: MasterConfig) -> None:
    """Write the generation-config keys vLLM derives from the policy (idempotent)."""
    # Optional backend configuration is loaded only for vLLM construction.
    from nemo_rl.models.generation.vllm.config import merge_vllm_hf_overrides
    from nemo_rl.models.megatron.router_replay import configure_vllm_for_router_replay

    generation_config = master_config.policy["generation"]
    generation_config["model_name"] = master_config.policy["model_name"]
    vllm_config = cast("VllmConfig", generation_config)
    merge_vllm_hf_overrides(
        vllm_config.setdefault("vllm_kwargs", {}), master_config.policy
    )
    configure_vllm_for_router_replay(master_config.policy)


def build_generation(
    inference_cluster: RayVirtualCluster,
    master_config: MasterConfig,
    *,
    defer_model_load: bool = False,
    reserved_http_server_ports: Optional[dict[int, int]] = None,
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
    processor: Optional[AutoProcessor] = None,
    quantization_config: Optional[dict[str, Any]] = None,
) -> tuple[Any, float]:
    """Spin up the generation backend (vLLM, SGLang, TRT-LLM, or Megatron).

    Args:
        inference_cluster: Ray virtual cluster the generation workers run on.
        master_config: SC MasterConfig.
        defer_model_load: If True (for the NeMo-Gym flow), reserve OpenAI server URLs without loading weights; caller runs gen.load_and_start() later (vLLM only).
        reserved_http_server_ports: OpenAI server ports pre-published to NeMo-Gym,
            keyed by the distributed rank that adopts each one (Megatron only).
        tokenizer: Tokenizer for the dedicated Megatron inference policy (Megatron only).
        processor: Optional AutoProcessor for VLM paths (Megatron only).
        quantization_config: Trainer-produced ModelOpt config for real-quant
            rollout (vLLM only).

    Returns:
        A tuple of (generation object, wall time spent in this call). The
        generation object is a VllmGeneration, SGLangGeneration, TrtllmGeneration,
        or MegatronGeneration.
    """
    t0 = time.perf_counter()
    generation_config = master_config.policy["generation"]
    generation_config["model_name"] = master_config.policy["model_name"]
    backend = generation_config["backend"]

    if backend == "vllm":
        # Keep optional inference workers out of policy runtime imports.
        from nemo_rl.models.generation.vllm import VllmGeneration

        apply_vllm_generation_config(master_config)
        vllm_config = cast("VllmConfig", generation_config)
        if quantization_config is not None:
            from nemo_rl.modelopt.utils import prepare_real_quant_generation_config

            # After the merge above: merged later, a user quantization_config would be
            # deep-merged into this one without an error; injected now, any difference raises.
            prepare_real_quant_generation_config(vllm_config, quantization_config)
        gen = VllmGeneration(
            cluster=inference_cluster,
            config=vllm_config,
            defer_model_load=defer_model_load,
        )

    elif backend == "trtllm":
        # TRT-LLM is optional in the other component images.
        from nemo_rl.models.generation.trtllm import TrtllmGeneration
        from nemo_rl.models.generation.trtllm.config import TrtllmConfig

        assert not defer_model_load, (
            "defer_model_load is only supported for the vllm backend"
        )
        gen = TrtllmGeneration(
            cluster=inference_cluster,
            config=cast(TrtllmConfig, generation_config),
        )

    elif backend == "sglang":
        # SGLang is optional in the other component images.
        from nemo_rl.models.generation.sglang.sglang_generation import SGLangGeneration

        assert not defer_model_load, (
            "defer_model_load is only supported for the vllm backend"
        )
        sglang_config = cast("SGLangConfig", generation_config)
        sglang_config["sglang_cfg"].setdefault(
            "model_path", master_config.policy["model_name"]
        )
        gen = SGLangGeneration(
            cluster=inference_cluster,
            sglang_cfg=sglang_config,
        )

    elif backend == "megatron":
        # Megatron generation is optional in inference-only images.
        from nemo_rl.models.generation.megatron import megatron_generation_cls

        assert not defer_model_load, (
            "defer_model_load is only supported for the vllm backend"
        )
        assert tokenizer is not None, "Megatron generation requires a tokenizer"
        # Non-colocated only: colocated Megatron routes to `_build_trainer_then_megatron_generation`
        # at the dispatch and never reaches here.
        # The inference and trainer policies build in parallel;
        # the inference engine only becomes live at the initial refit, which delivers weights.
        # With policy.generation.dynamo=true this is MegatronDynamoGeneration, which
        # builds one engine per prefill/decode role instead of one inference policy.
        gen = megatron_generation_cls(generation_config)(
            config=master_config.policy,
            tokenizer=tokenizer,
            cluster=inference_cluster,
            reserved_http_server_ports=reserved_http_server_ports,
            processor=processor,
            skip_weight_load=True,
        )

    else:
        raise ValueError(
            "single_controller_utils.setup only supports vllm, sglang, trtllm, "
            f"or megatron generation; got {backend!r}"
        )

    if not defer_model_load:
        gen.finish_generation()

    return gen, time.perf_counter() - t0


def finish_deferred_generation(generation: Any) -> tuple[Any, float]:
    """Finish loading and starting the deferred generation.

    Args:
        generation: The deferred generation object.

    Returns:
        A tuple of (finished generation object, wall time spent in this call).
    """
    t0 = time.perf_counter()
    generation.load_and_start()
    generation.finish_generation()
    return generation, time.perf_counter() - t0
