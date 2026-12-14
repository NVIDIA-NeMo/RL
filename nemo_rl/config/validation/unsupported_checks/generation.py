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
"""Check feature support for generation backends."""

from pydantic import BaseModel

from nemo_rl.config.validation.interfaces import EntryPoint
from nemo_rl.config.validation.unsupported_checks.utils import (
    raise_unsupported_feature,
)


def _check_megatron_generation(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Reject unsupported Megatron generation configurations."""
    # resolve config
    policy_config = getattr(config, "policy", None)
    router_replay = (
        policy_config.get("router_replay") if policy_config is not None else None
    )

    # router_replay
    if (
        router_replay
        and router_replay.get("enabled")
        and entrypoint != EntryPoint.SINGLE_CONTROLLER
    ):
        raise_unsupported_feature(
            feature="Megatron-generation router replay outside SingleController",
            suggestion="use the SingleController token-capture path.",
        )


def check_generation(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Reject unsupported generation configurations."""
    # resolve config
    policy_config = getattr(config, "policy", None)
    generation = getattr(config, "generation", None)
    env_config = getattr(config, "env", None)
    if policy_config is not None:
        generation = policy_config.get("generation")
    if generation is None:
        return
    backend = generation["backend"]
    enable_nemo_gym = bool(env_config and env_config.get("should_use_nemo_gym"))
    refit_transport = generation.get("refit_transport")
    val_sampling_overridden = (
        generation["val_temperature"] != generation["temperature"]
        or generation["val_top_p"] != generation["top_p"]
        or generation["val_top_k"] != generation["top_k"]
    )

    # dispatch checks
    if backend == "megatron":
        _check_megatron_generation(config, entrypoint=entrypoint)

    # validation sampling
    if val_sampling_overridden:
        if backend not in ("vllm", "trtllm") or not enable_nemo_gym:
            raise_unsupported_feature(
                feature="validation sampling overrides without vLLM or TRT-LLM NeMo-Gym rollouts",
                suggestion="match validation sampling parameters to training or use vLLM or TRT-LLM NeMo-Gym rollouts.",
            )

        # val_top_k
        if (
            generation["val_temperature"] == generation["temperature"]
            and generation["val_top_p"] == generation["top_p"]
        ):
            raise_unsupported_feature(
                feature="generation.val_top_k overrides",
                condition="using NeMo-Gym",
                suggestion="match val_top_k to top_k or change val_temperature or val_top_p too.",
            )

    # refit_transport
    if refit_transport is not None and not (
        backend == "vllm"
        or (backend == "trtllm" and refit_transport == "nccl_reshard")
        or (backend == "megatron" and refit_transport in ("mcore", "nccl_reshard"))
    ):
        raise_unsupported_feature(
            feature=f"refit_transport={refit_transport!r}",
            condition=f"using generation backend={backend!r}",
            suggestion="set policy.generation.refit_transport=null, or use vLLM, TRT-LLM (nccl_reshard) or Megatron (mcore/nccl_reshard).",
        )
