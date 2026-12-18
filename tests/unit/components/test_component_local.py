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
"""Check in-process clients for the existing trainer and generation classes."""

from types import SimpleNamespace
from typing import Any

import pytest

from nemo_rl.components.api import (
    GeneratorAPI,
    GeneratorInfo,
    api_capabilities,
)
from nemo_rl.components.client import (
    ComponentClient,
    LocalOnlyOperationError,
    LocalTransport,
    UnsupportedCapabilityError,
    client_for,
)
from nemo_rl.components.local import (
    describe_generation,
    describe_trainer,
    generator_api,
    generator_info,
    local_backend,
    local_generator,
    trainer_api,
)


class _Generation:
    """Shaped like a GenerationInterface backend that predates describe()."""

    GENERATOR_CAPABILITIES = ("refit_pause",)

    def __init__(self, *, colocated: bool = False) -> None:
        self.cfg = {"backend": "fake", "model_name": "m", "colocated": colocated}
        self.client_base_urls = ["http://a:1/v1", None]
        self.calls: list[str] = []

    @property
    def requires_kv_scale_sync(self) -> bool:
        return True

    def blocks_training(self) -> bool:
        return self.cfg["colocated"]

    def wake_carries_weight_updates(self) -> bool:
        return False

    def get_inference_world_size(self) -> int:
        return 4

    def pause_generation_for_refit(self, *, clear_cache: bool, timeout_s=None) -> bool:
        self.calls.append("pause")
        return True

    def captured_call_progress(self, *, timeout_s=None) -> list[dict[str, Any]]:
        raise AssertionError("not a declared capability; the client must not call it")

    def set_rollout_weight_version(self, version: int) -> None:
        raise AssertionError("not a declared capability; the client must not call it")


def test_generation_facts_come_from_the_existing_backend() -> None:
    info = describe_generation(_Generation(colocated=True))
    assert info == GeneratorInfo(
        backend="fake",
        model_name="m",
        capabilities=("refit_pause",),
        openai_base_urls=("http://a:1/v1", None),
        world_size=4,
        requires_kv_scale_sync=True,
        blocks_training=True,
        wake_carries_weight_updates=False,
    )


def test_declared_capabilities_route_calls_and_others_fall_back() -> None:
    backend = _Generation()
    gen = generator_api(backend)
    assert gen.pause_generation_for_refit(clear_cache=True) is True
    assert gen.captured_call_progress() == []
    with pytest.raises(UnsupportedCapabilityError):
        gen.set_rollout_weight_version(3)
    assert backend.calls == ["pause"]


def test_undeclared_backends_receive_every_call_as_before() -> None:
    fake = SimpleNamespace(
        captured_call_progress=lambda **_: [{"weight_version": 1, "calls": []}],
        blocks_training=lambda: True,
    )
    info = describe_generation(fake)
    assert set(info.capabilities) == set(api_capabilities(GeneratorAPI))
    assert info.blocks_training is True
    assert info.backend == "SimpleNamespace"
    gen = generator_api(fake)
    assert gen.captured_call_progress(timeout_s=1.0) == [
        {"weight_version": 1, "calls": []}
    ]


def test_a_backend_with_its_own_describe_is_used_as_is() -> None:
    class Byo:
        def describe(self) -> GeneratorInfo:
            return GeneratorInfo(backend="byo", model_name="m")

    assert generator_info(generator_api(Byo())).backend == "byo"


def test_trainer_backend_name_follows_the_policy_config() -> None:
    class Policy:
        TRAINER_CAPABILITIES = ("memory_phases",)

        def __init__(self, cfg: dict[str, Any]) -> None:
            self.cfg = cfg

    megatron = describe_trainer(
        Policy({"model_name": "m", "megatron_cfg": {"enabled": True}})
    )
    assert (megatron.backend, megatron.capabilities) == ("megatron", ("memory_phases",))
    automodel = describe_trainer(Policy({"automodel_cfg": {"enabled": True}}))
    assert automodel.backend == "automodel"
    assert describe_trainer(SimpleNamespace()).backend == "SimpleNamespace"


def test_controller_views_accept_backends_clients_and_none() -> None:
    backend = _Generation()
    client = local_generator(backend)
    assert generator_api(client) is client.api
    assert generator_api(None) is None
    assert trainer_api(None) is None
    view = generator_api(backend)
    assert client_for(view) is not None
    assert generator_info(view).backend == "fake"
    # Test doubles assigned directly to the controller still answer.
    assert generator_info(backend).backend == "fake"


def test_local_backend_reaches_through_in_process_clients_only() -> None:
    backend = _Generation()
    assert local_backend(generator_api(backend)) is backend
    assert local_backend(backend) is backend

    class Remote:
        in_process = False

        def call(self, operation: str, inputs: dict[str, Any]) -> Any:
            return GeneratorInfo(backend="remote", model_name="m")

        def submit(self, operation: str, inputs: dict[str, Any]) -> Any:
            raise AssertionError

        def close(self) -> None:
            pass

    remote = ComponentClient(GeneratorAPI, Remote()).api
    assert local_backend(remote, required=False) is None
    with pytest.raises(LocalOnlyOperationError):
        local_backend(remote)
    assert isinstance(LocalTransport(backend).target, _Generation)


def test_weight_shims_apply_only_where_a_class_lacks_the_operation() -> None:
    from nemo_rl.components.local import generator_shims, trainer_shims
    from nemo_rl.weight_sync import collective_weight_synchronizer as collective

    assert generator_shims()["receive_weights"] is collective.receive_collective_weights
    assert trainer_shims()["send_weights"] is collective.send_collective_weights

    class Native:
        """A backend that implements receive_weights itself."""

        def describe(self) -> GeneratorInfo:
            return GeneratorInfo(
                backend="native", model_name="m", capabilities=("collective_weights",)
            )

        def receive_weights(self, *, refit_timeout_s=None) -> bool:
            return refit_timeout_s == 5.0

    assert generator_api(Native()).receive_weights(refit_timeout_s=5.0) is True


def test_generator_client_reuses_an_existing_client() -> None:
    from nemo_rl.components.local import generator_client

    backend = _Generation()
    client = local_generator(backend)
    assert generator_client(client) is client
    assert generator_client(client.api) is client
    assert generator_client(backend).local() is backend


def test_a_host_reports_the_world_size_a_backend_leaves_unset() -> None:
    class Unsized(_Generation):
        def get_inference_world_size(self) -> None:
            return None

    assert describe_generation(Unsized()).world_size is None
    assert describe_generation(Unsized(), world_size=4).world_size == 4
    # A backend's own answer wins over the host's.
    assert describe_generation(_Generation(), world_size=8).world_size == 4
    assert local_generator(Unsized(), world_size=2).info.world_size == 2
