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

import json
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
    """Shaped like a GenerationInterface backend that predates the role API."""

    GENERATOR_CAPABILITIES = ("collective_weights",)

    def __init__(
        self, *, colocated: bool = False, resumed: bool = True, invalidated: bool = True
    ) -> None:
        self.cfg = {"backend": "fake", "model_name": "m", "colocated": colocated}
        self.client_base_urls = ["http://a:1/v1", None]
        self.calls: list[str] = []
        self.resumed, self.invalidated = resumed, invalidated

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
        self.calls.append(f"pause(clear_cache={clear_cache})")
        return True

    def captured_call_progress(self, *, timeout_s=None) -> list[dict[str, Any]]:
        self.calls.append("progress")
        return [{"weight_version": 1, "calls": [["c", 3]]}]

    def resume_generation_after_refit(self, *, timeout_s=None) -> bool:
        self.calls.append("resume")
        return self.resumed

    def invalidate_kv_cache(self) -> bool:
        self.calls.append("invalidate")
        return self.invalidated

    def set_rollout_weight_version(self, version: int) -> None:
        self.calls.append(f"version={version}")

    def get_step_metrics(self, *, keep_snapshot: bool = False) -> dict[str, float]:
        return {"kept": float(keep_snapshot)}

    def drain_latest_logger_metrics(self) -> dict[str, Any]:
        return {"logger": 1}

    def setup_token_capture(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("not a declared capability; the client must not call it")


def test_generation_facts_come_from_the_existing_backend() -> None:
    info = describe_generation(_Generation(colocated=True))
    assert info == GeneratorInfo(
        backend="fake",
        model_name="m",
        capabilities=("collective_weights",),
        openai_base_urls=("http://a:1/v1", None),
        world_size=4,
        requires_kv_scale_sync=True,
        blocks_training=True,
        wake_carries_weight_updates=False,
    )


def _end(gen: Any, **changes: Any) -> dict[str, Any]:
    kwargs = {"paused": True, "clear_cache": False, "read_progress": True, "version": 7}
    kwargs.update(changes)
    return gen.resume_after_weight_update(**kwargs)


@pytest.mark.parametrize(
    ("refit_transport", "delta"),
    [(None, False), ("vllm_zmq_sparse", True), ("vllm_s3_sparse", True)],
)
def test_delta_weights_follow_the_backends_own_refit_transport(
    refit_transport: str | None, delta: bool
) -> None:
    """A host whose recipe set no sparse transport has no delta receivers to offer."""

    class _DeltaGeneration(_Generation):
        GENERATOR_CAPABILITIES = ("collective_weights", "delta_weights")

    backend = _DeltaGeneration()
    backend.cfg["refit_transport"] = refit_transport
    capabilities = describe_generation(backend).capabilities
    assert ("delta_weights" in capabilities) is delta
    assert "collective_weights" in capabilities


def test_weight_update_bracket_runs_the_existing_steps_in_order() -> None:
    backend = _Generation()
    gen = generator_api(backend)
    assert gen.pause_for_weight_update(clear_cache=True) is True
    ended = _end(gen)
    assert ended == {
        "progress": [{"weight_version": 1, "calls": [["c", 3]]}],
        "progress_error": None,
        "resumed": True,
        "kv_cache_invalidated": None,
    }
    assert backend.calls == [
        "pause(clear_cache=True)",
        "progress",
        "resume",
        "version=7",
    ]


def test_resume_after_weight_update_stops_at_the_first_failure() -> None:
    # A failed resume after a real pause: no version is stamped.
    backend = _Generation(resumed=False)
    assert _end(generator_api(backend))["resumed"] is False
    assert backend.calls == ["progress", "resume"]
    # Not paused but asked to drop KV state, and the backend could not: stop there.
    backend = _Generation(invalidated=False)
    ended = _end(generator_api(backend), paused=False, clear_cache=True)
    assert ended["kv_cache_invalidated"] is False
    assert backend.calls == ["resume", "invalidate"]
    # No capture: no progress read and no version stamp.
    backend = _Generation()
    _end(generator_api(backend), read_progress=False, version=None)
    assert backend.calls == ["resume"]


def test_metrics_and_undeclared_capabilities() -> None:
    backend = _Generation()
    gen = generator_api(backend)
    assert gen.get_metrics("step", keep_snapshot=True) == {"kept": 1.0}
    assert gen.get_metrics("logger") == {"logger": 1}
    with pytest.raises(ValueError, match="metrics kind"):
        gen.get_metrics("unknown")
    with pytest.raises(UnsupportedCapabilityError):
        gen.start_token_capture(
            {},
            "staging",
            prefix_write_max_rows=1,
            prefix_write_max_tokens=1,
            prefix_writers=1,
            prefix_read_max_rows=1,
        )


# The smallest data-plane config start_token_capture accepts, in its JSON form.
_CAPTURE_DP_CFG = {
    "enabled": True,
    "impl": "transfer_queue",
    "backend": "simple",
    "claim_meta_poll_interval_s": 0.01,
}


def test_start_token_capture_hands_the_backend_a_typed_config() -> None:
    """Setup sends the JSON form in both modes; no backend has to convert it."""
    interfaces = pytest.importorskip("nemo_rl.data_plane.interfaces")
    received: dict[str, Any] = {}
    fake = SimpleNamespace(
        setup_token_capture=lambda dp_cfg, staging_partition, **_: received.update(
            dp_cfg=dp_cfg
        ),
        set_rollout_weight_version=lambda version: None,
    )
    generator_api(fake).start_token_capture(
        {**_CAPTURE_DP_CFG, "simple": {"num_storage_units": 2}},
        "staging",
        prefix_write_max_rows=1,
        prefix_write_max_tokens=1,
        prefix_writers=1,
        prefix_read_max_rows=1,
    )
    simple = received["dp_cfg"]["simple"]
    assert isinstance(simple, interfaces.SimpleStorageConfig)
    assert simple.num_storage_units == 2


def test_every_data_plane_config_survives_its_json_form() -> None:
    """Unified runs now take the same JSON round trip as a remote generator."""
    interfaces = pytest.importorskip("nemo_rl.data_plane.interfaces")
    from pydantic import TypeAdapter

    adapter = TypeAdapter(interfaces.DataPlaneConfig)
    endpoint = interfaces.TQEndpoint(
        role="TransferQueueStorage", server_id="s0", host="10.0.0.5", ports={"put": 1}
    )
    configs = [
        {
            **_CAPTURE_DP_CFG,
            "simple": interfaces.SimpleStorageConfig(num_storage_units=4),
        },
        {
            **_CAPTURE_DP_CFG,
            "backend": "mooncake_cpu",
            "mooncake_cpu": interfaces.MooncakeCpuConfig(),
        },
        {**_CAPTURE_DP_CFG, "backend": "nixl", "nixl": interfaces.NixlStoreConfig()},
        {
            **_CAPTURE_DP_CFG,
            "connection": interfaces.TQConnection(
                controller=endpoint,
                storage_units={"s0": endpoint},
                storage_config={"num_storage_units": 1},
            ),
        },
    ]
    for config in configs:
        typed = adapter.validate_python(config)
        sent = json.loads(json.dumps(adapter.dump_python(typed, mode="json")))
        assert adapter.validate_python(sent) == typed


def test_undeclared_backends_receive_every_call_as_before() -> None:
    fake = SimpleNamespace(
        setup_token_capture=lambda *a, **k: "media",
        set_rollout_weight_version=lambda version: None,
        blocks_training=lambda: True,
    )
    info = describe_generation(fake)
    assert set(info.capabilities) == set(api_capabilities(GeneratorAPI))
    assert info.blocks_training is True
    assert info.backend == "SimpleNamespace"
    gen = generator_api(fake)
    assert (
        gen.start_token_capture(
            _CAPTURE_DP_CFG,
            "staging",
            prefix_write_max_rows=1,
            prefix_write_max_tokens=1,
            prefix_writers=1,
            prefix_read_max_rows=1,
        )
        == "media"
    )


def test_compute_logprobs_picks_policy_or_reference() -> None:
    calls: list[tuple[str, Any]] = []
    fake = SimpleNamespace(
        get_logprobs_from_meta=lambda meta: calls.append(("policy", meta)),
        get_reference_policy_logprobs_from_meta=lambda meta, micro_batch_size=None: (
            calls.append(("reference", micro_batch_size))
        ),
    )
    trainer = trainer_api(fake)
    trainer.compute_logprobs("m")
    trainer.compute_logprobs("m", reference=True, micro_batch_size=2)
    assert calls == [("policy", "m"), ("reference", 2)]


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
