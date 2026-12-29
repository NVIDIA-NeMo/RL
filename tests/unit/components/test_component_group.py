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
"""Check that a generator group drives several generators as one."""

import dataclasses
import pickle
import threading
from typing import Any

import pytest

from nemo_rl.components.api import GeneratorAPI, GeneratorInfo, api_operations
from nemo_rl.components.client import (
    ComponentClient,
    LocalTransport,
    UnsupportedCapabilityError,
)
from nemo_rl.components.group import (
    _MERGE,
    _MERGED_FIELDS,
    _SHARED_FIELDS,
    _SPECIAL_OPERATIONS,
    GroupTransport,
    generator_group,
    merge_generator_infos,
)


class _Generator:
    """A generator backend that records what it was asked."""

    def __init__(self, name: str, **info: Any) -> None:
        self.name = name
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.paused = True
        self.barrier: threading.Barrier | None = None
        self.fail: Exception | None = None
        self.metrics: dict[str, Any] = {}
        self.media: Any = None
        self.info = GeneratorInfo(
            **{
                "backend": "vllm",
                "model_name": "m",
                "capabilities": ("token_capture", "delta_weights"),
                "openai_base_urls": (f"http://{name}:3000/v1",),
                "world_size": 2,
                **info,
            }
        )

    def _record(self, operation: str, **inputs: Any) -> None:
        self.calls.append((operation, inputs))
        if self.barrier is not None:
            self.barrier.wait(timeout=5)
        if self.fail is not None:
            raise self.fail

    def describe(self) -> GeneratorInfo:
        return self.info

    def prepare_for_generation(self) -> bool:
        self._record("prepare_for_generation")
        return True

    def finish_generation(self) -> bool:
        return True

    def pause_for_weight_update(self, *, clear_cache: bool, timeout_s=None) -> bool:
        self._record("pause_for_weight_update", clear_cache=clear_cache)
        return self.paused

    def resume_after_weight_update(self, **inputs: Any) -> dict[str, Any]:
        self._record("resume_after_weight_update", **inputs)
        return {
            "progress": [{"calls": [self.name], "weight_version": 0}],
            "progress_error": None,
            "resumed": True,
            "kv_cache_invalidated": None if inputs["paused"] else True,
        }

    def snapshot_metrics(self) -> None:
        self._record("snapshot_metrics")

    def get_metrics(self, kind: str, *, keep_snapshot: bool = False) -> dict[str, Any]:
        return self.metrics[kind]

    def shutdown(self) -> bool:
        return True

    def start_token_capture(self, dp_cfg, staging_partition, **options) -> Any:
        self._record("start_token_capture", dp_cfg=dp_cfg)
        return self.media

    def start_delta_receivers(self, transport: str) -> dict[str, list[Any]]:
        relays = [f"tcp://{self.name}:9000"] if transport == "zmq" else []
        return {
            "receiver_urls": [f"http://{self.name}:8000"],
            "relay_addresses": relays,
            "relay_groups": [relays] if relays else [],
        }

    def prepare_delta_update(self) -> bool:
        return True

    def stop_delta_receivers(self) -> None:
        self._record("stop_delta_receivers")


def _client(generator: _Generator) -> ComponentClient[GeneratorAPI]:
    # The fake implements every operation, so it needs no shims.
    return ComponentClient(GeneratorAPI, LocalTransport(generator))


def _group(*generators: _Generator):
    return generator_group(
        [_client(generator) for generator in generators],
        labels=[generator.name for generator in generators],
    )


def test_describe_lists_every_member() -> None:
    a = _Generator("a")
    b = _Generator("b", capabilities=("token_capture",), world_size=1)
    info = _group(a, b).info
    assert info.openai_base_urls == ("http://a:3000/v1", "http://b:3000/v1")
    assert info.world_size == 3
    # Only what every member supports.
    assert info.capabilities == ("token_capture",)


def test_members_must_agree_on_what_they_serve() -> None:
    with pytest.raises(ValueError, match="model_name"):
        _ = _group(_Generator("a"), _Generator("b", model_name="other")).info


def test_every_generator_operation_has_a_group_merge_rule() -> None:
    """A new operation without a rule fails here, not as a bool for groups only."""
    assert set(api_operations(GeneratorAPI)) == set(_MERGE) | _SPECIAL_OPERATIONS
    assert not set(_MERGE) & _SPECIAL_OPERATIONS


def test_every_info_field_is_merged_or_must_agree() -> None:
    names = {field.name for field in dataclasses.fields(GeneratorInfo)}
    assert _MERGED_FIELDS <= names
    assert set(_SHARED_FIELDS) == names - _MERGED_FIELDS


def _differs(value: Any) -> Any:
    if isinstance(value, bool):
        return not value
    if isinstance(value, str):
        return value + "-other"
    if isinstance(value, dict):
        return {**value, "other": 1}
    return "other"  # None


@pytest.mark.parametrize("name", _SHARED_FIELDS)
def test_members_must_agree_on_every_shared_field(name: str) -> None:
    a = GeneratorInfo(backend="vllm", model_name="m", collective_sender={"x": 1})
    b = dataclasses.replace(a, **{name: _differs(getattr(a, name))})
    with pytest.raises(ValueError, match=f"disagree on {name}"):
        merge_generator_infos([a, b], ["a", "b"])


def test_an_unreported_world_size_stays_unknown() -> None:
    assert (
        _group(_Generator("a"), _Generator("b", world_size=None)).info.world_size
        is None
    )


def test_every_member_runs_at_once() -> None:
    """Calls that block until all members join (a collective update) must not deadlock."""
    a, b = _Generator("a"), _Generator("b")
    a.barrier = b.barrier = threading.Barrier(2)
    assert _group(a, b).api.prepare_for_generation() is True


def test_the_first_member_error_names_its_member() -> None:
    a, b = _Generator("a"), _Generator("b")
    b.fail = RuntimeError("engine died")
    with pytest.raises(RuntimeError, match="engine died") as raised:
        _group(a, b).api.prepare_for_generation()
    assert "from b" in raised.value.__notes__
    # The healthy member still ran: nothing is left half-called.
    assert a.calls == [("prepare_for_generation", {})]


def test_each_member_resumes_as_it_paused() -> None:
    a, b = _Generator("a"), _Generator("b")
    b.paused = False
    group = _group(a, b).api
    paused = group.pause_for_weight_update(clear_cache=True)
    assert paused is False
    ended = group.resume_after_weight_update(
        paused=paused, clear_cache=True, read_progress=True, version=3
    )
    assert a.calls[-1][1]["paused"] is True
    assert b.calls[-1][1]["paused"] is False
    assert ended["resumed"] is True
    # a cleared its cache at pause time; b invalidated it now.
    assert ended["kv_cache_invalidated"] is True
    assert [item["calls"] for item in ended["progress"]] == [["a"], ["b"]]
    assert all(call[1]["version"] == 3 for call in (a.calls[-1], b.calls[-1]))


def test_metrics_keep_members_apart() -> None:
    a, b = _Generator("a"), _Generator("b")
    a.metrics = {
        "step": {"vllm/acceptance_rate": 0.5},
        "prefix_counts": {"cuts": 2},
        "logger": {"generation_tokens": {0: [10], 1: [20]}, "frontend": 1.0},
    }
    b.metrics = {
        "step": {"vllm/acceptance_rate": 0.7},
        "prefix_counts": {"cuts": 3},
        "logger": {"generation_tokens": {0: [30]}, "frontend": 2.0},
    }
    group = _group(a, b).api
    assert group.get_metrics("step") == {
        "generator0/vllm/acceptance_rate": 0.5,
        "generator1/vllm/acceptance_rate": 0.7,
    }
    assert group.get_metrics("prefix_counts") == {"cuts": 5}
    assert group.get_metrics("logger") == {
        # b's worker 0 follows a's workers 0 and 1.
        "generation_tokens": {0: [10], 1: [20], 2: [30]},
        "generator0/frontend": 1.0,
        "generator1/frontend": 2.0,
    }


def test_token_capture_starts_on_every_member_with_the_same_connection() -> None:
    a, b = _Generator("a"), _Generator("b")
    _group(a, b).api.start_token_capture(
        {"connection": "tq"},
        "staging",
        prefix_write_max_rows=1,
        prefix_write_max_tokens=1,
        prefix_writers=1,
        prefix_read_max_rows=1,
    )
    assert (
        a.calls[-1]
        == b.calls[-1]
        == (
            "start_token_capture",
            {"dp_cfg": {"connection": "tq"}},
        )
    )


def test_members_must_capture_the_same_media_columns() -> None:
    a, b = _Generator("a"), _Generator("b")
    b.media = {"images": "uint8"}
    with pytest.raises(ValueError, match="start_token_capture"):
        _group(a, b).api.start_token_capture(
            {},
            "staging",
            prefix_write_max_rows=1,
            prefix_write_max_tokens=1,
            prefix_writers=1,
            prefix_read_max_rows=1,
        )


def test_s3_delta_receivers_of_every_member_are_listed() -> None:
    receivers = _group(_Generator("a"), _Generator("b")).api.start_delta_receivers("s3")
    assert receivers == {
        "receiver_urls": ["http://a:8000", "http://b:8000"],
        "relay_addresses": [],
        "relay_groups": [],
    }


def test_each_member_joins_the_weight_group_after_the_previous_ones() -> None:
    collective = ("collective_weights",)
    a = _Generator("a", world_size=2, capabilities=collective)
    b = _Generator("b", world_size=3, capabilities=collective)
    c = _Generator("c", world_size=1, capabilities=collective)
    joined: list[tuple[str, dict[str, Any]]] = []
    for generator in (a, b, c):
        generator.join_weight_group = (  # type: ignore[attr-defined]
            lambda ip, port, world_size, *, generator=generator, **kw: joined.append(
                (generator.name, {"world_size": world_size, **kw})
            )
            or True
        )
    group = _group(a, b, c)
    assert group.info.world_size == 6
    assert group.api.join_weight_group("h", 1, 7, train_world_size=1) is True
    assert sorted(joined) == [
        ("a", {"world_size": 7, "train_world_size": 1, "rank_offset": 0}),
        ("b", {"world_size": 7, "train_world_size": 1, "rank_offset": 2}),
        ("c", {"world_size": 7, "train_world_size": 1, "rank_offset": 5}),
    ]


def test_zmq_delta_relays_stay_grouped_by_member() -> None:
    """Members with 2 and 3 relays, so grouping per relay would show."""
    a, b = _Generator("a"), _Generator("b")
    for generator, count in ((a, 2), (b, 3)):
        relays = [f"tcp://{generator.name}:{9000 + i}" for i in range(count)]
        generator.start_delta_receivers = (  # type: ignore[method-assign]
            lambda transport, name=generator.name, relays=relays: {
                "receiver_urls": [f"http://{name}:8000"],
                "relay_addresses": relays,
                "relay_groups": [relays],
            }
        )
    receivers = _group(a, b).api.start_delta_receivers("zmq")
    assert receivers["relay_addresses"] == [
        "tcp://a:9000",
        "tcp://a:9001",
        "tcp://b:9000",
        "tcp://b:9001",
        "tcp://b:9002",
    ]
    # The trainer sends to one relay per group; each group forwards internally.
    assert receivers["relay_groups"] == [
        ["tcp://a:9000", "tcp://a:9001"],
        ["tcp://b:9000", "tcp://b:9001", "tcp://b:9002"],
    ]


def test_a_capability_one_member_lacks_is_unavailable() -> None:
    a, b = _Generator("a"), _Generator("b", capabilities=("token_capture",))
    group = _group(a, b).api
    with pytest.raises(UnsupportedCapabilityError):
        group.start_delta_receivers("s3")
    # The declared fallback: no member is called.
    assert group.stop_delta_receivers() is None
    assert ("stop_delta_receivers", {}) not in a.calls


def test_the_group_crosses_into_the_controller_actor() -> None:
    a, b = _Generator("a"), _Generator("b")
    copy = pickle.loads(pickle.dumps(_group(a, b)))
    assert copy.info.world_size == 4
    assert copy.api.prepare_for_generation() is True


def test_a_group_needs_two_members() -> None:
    with pytest.raises(ValueError, match="two"):
        GroupTransport([_client(_Generator("a"))])
