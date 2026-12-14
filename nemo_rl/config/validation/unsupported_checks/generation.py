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
from nemo_rl.config.validation.utils import get_generation_config


def _check_megatron_generation(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Reject unsupported Megatron generation configurations."""
    # resolve config
    policy = getattr(config, "policy", None)
    router_replay = policy.get("router_replay") if policy is not None else None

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
    generation = get_generation_config(config)
    if generation is None:
        return
    backend = generation["backend"]
    refit_transport = generation.get("refit_transport")

    # dispatch checks
    if backend == "megatron":
        _check_megatron_generation(config, entrypoint=entrypoint)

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
