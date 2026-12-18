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
import inspect

import pytest

from nemo_rl.components.api import (
    ApiOperation,
    GeneratorAPI,
    TrainerAPI,
    api_capabilities,
    api_operations,
)
from nemo_rl.components.local import generator_shims, trainer_shims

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

# Optional operations existing classes provide through shims over these methods
# (nemo_rl.components.local).
_ALSO_OVERRIDES = {
    "token_capture": {"setup_token_capture", "set_rollout_weight_version"},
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


@pytest.mark.parametrize(("module", "name"), GENERATION_BACKENDS)
def test_generation_backend_provides_every_core_operation(
    module: str, name: str
) -> None:
    backend = _load(module, name)
    shims = generator_shims()
    for op, spec in api_operations(GeneratorAPI).items():
        if spec.capability is None:
            assert callable(getattr(backend, op, None)) or op in shims, op


def _mismatched_operations(backend: type, api: type) -> list[str]:
    """API operations the backend defines itself but cannot take by name.

    A backend method named like an API operation is called directly, instead of
    the shim, with the client's named inputs.
    """
    mismatched = []
    for op, spec in api_operations(api).items():
        method = getattr(backend, op, None)
        if not callable(method):
            continue
        if not _accepts(inspect.signature(method), spec):
            mismatched.append(op)
    return mismatched


def _accepts(signature: inspect.Signature, spec: ApiOperation) -> bool:
    variadic = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    params = list(signature.parameters.values())[1:]  # drop self
    named = [p for p in params if p.kind not in variadic]
    names = {p.name for p in named}
    required = {p.name for p in named if p.default is p.empty}
    takes_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params)
    inputs = {
        p.name
        for p in spec.signature.parameters.values()
        if p.kind is not inspect.Parameter.VAR_KEYWORD
    }
    return required <= inputs and (takes_any or inputs <= names)


@pytest.mark.parametrize(("module", "name"), GENERATION_BACKENDS)
def test_generation_backend_methods_match_the_api(module: str, name: str) -> None:
    assert _mismatched_operations(_load(module, name), GeneratorAPI) == []


def test_policy_methods_match_the_api() -> None:
    policy = _load("nemo_rl.models.policy.tq_policy", "TQPolicy")
    assert _mismatched_operations(policy, TrainerAPI) == []


def test_policy_provides_every_core_operation() -> None:
    policy = _load("nemo_rl.models.policy.tq_policy", "TQPolicy")
    shims = trainer_shims()
    for op, spec in api_operations(TrainerAPI).items():
        if spec.capability is None:
            assert callable(getattr(policy, op, None)) or op in shims, op


def test_policy_declares_its_trainer_capabilities() -> None:
    policy = _load("nemo_rl.models.policy.tq_policy", "TQPolicy")

    declared = set(policy.TRAINER_CAPABILITIES)
    assert declared <= set(api_capabilities(TrainerAPI))
    shims = trainer_shims()
    for capability in declared:
        for op in api_capabilities(TrainerAPI)[capability]:
            assert callable(getattr(policy, op, None)) or op in shims, op
