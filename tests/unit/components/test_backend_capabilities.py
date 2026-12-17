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
"""Keep each backend's declared capabilities in step with what it implements.

A backend declares a capability when it overrides any of that capability's
operations. Declared, its calls reach the backend; undeclared, the client
returns the fallback, which equals the ``GenerationInterface`` default the
backend would otherwise inherit. Either way the controller sees the same result
it saw before clients existed.
"""

import importlib

import pytest

from nemo_rl.components.api import GeneratorAPI, TrainerAPI, api_capabilities

GENERATION_BACKENDS = [
    ("nemo_rl.models.generation.vllm.vllm_generation", "VllmGeneration"),
    ("nemo_rl.models.generation.sglang.sglang_generation", "SGLangGeneration"),
    ("nemo_rl.models.generation.megatron.megatron_generation", "MegatronGeneration"),
    (
        "nemo_rl.models.generation.megatron.dynamo_generation",
        "MegatronDynamoGeneration",
    ),
    ("nemo_rl.models.generation.trtllm.trtllm_generation", "TrtllmGeneration"),
]

# Capabilities whose operations a backend may implement through other methods:
# drain_latest_logger_metrics' default returns get_logger_metrics(), and the
# collective weight operations are shims over init_collective and
# update_weights_from_collective (nemo_rl.components.local).
_ALSO_OVERRIDES = {
    "logger_metrics": {"get_logger_metrics"},
    "collective_weights": {"init_collective", "update_weights_from_collective"},
}


def _load(module: str, name: str) -> type:
    try:
        return getattr(importlib.import_module(module), name)
    except ImportError as error:  # backend framework absent from this image
        pytest.skip(f"{module} unavailable: {error}")


@pytest.mark.parametrize(("module", "name"), GENERATION_BACKENDS)
def test_generation_backend_declares_what_it_overrides(module: str, name: str) -> None:
    backend = _load(module, name)
    from nemo_rl.models.generation.interfaces import GenerationInterface

    overridden = {
        capability
        for capability, operations in api_capabilities(GeneratorAPI).items()
        if any(
            getattr(backend, op, None) is not getattr(GenerationInterface, op, None)
            for op in operations | _ALSO_OVERRIDES.get(capability, set())
        )
    }
    assert set(backend.GENERATOR_CAPABILITIES) == overridden


def test_policy_declares_its_trainer_capabilities() -> None:
    policy = _load("nemo_rl.models.policy.tq_policy", "TQPolicy")
    from nemo_rl.components.local import trainer_shims

    declared = set(policy.TRAINER_CAPABILITIES)
    assert declared <= set(api_capabilities(TrainerAPI))
    shims = trainer_shims()
    for capability in declared:
        for op in api_capabilities(TrainerAPI)[capability]:
            assert callable(getattr(policy, op, None)) or op in shims, op
