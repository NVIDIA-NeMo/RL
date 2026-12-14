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

"""MegatronDynamoGeneration: the prefill/decode engines behind the frontend and their refit side."""

import asyncio
import copy
import inspect
import pickle
import threading
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
import ray
import torch
from ray.exceptions import GetTimeoutError, RayActorError

import nemo_rl.models.generation.megatron.dynamo_generation as generation_module
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.generation import resolve_generation_class
from nemo_rl.models.generation.dynamo.config import DynamoCfg, dynamo_enabled
from nemo_rl.models.generation.dynamo.managed_runtime import RUNTIME_DATA_KEY
from nemo_rl.models.generation.dynamo.megatron.chat_backend import megatron_chat_spec
from nemo_rl.models.generation.megatron.dynamo_config import (
    engine_width,
    role_overrides,
)
from nemo_rl.models.generation.megatron.dynamo_generation import (
    MegatronDynamoEngineHandle,
    MegatronDynamoGeneration,
    engine_node_slots,
)
from nemo_rl.models.generation.megatron.dynamo_worker_mixin import (
    MegatronDynamoGenerationMixin,
)
from nemo_rl.models.generation.megatron.megatron_generation import MegatronGeneration
from nemo_rl.weight_sync.membership import desired_membership
from tests.unit.models.generation.test_megatron_dynamo_config import (
    MEGATRON_POLICY,
    _megatron_config,
)

pytestmark = pytest.mark.mcore

# The default config: one prefill and two decode engines per replica, TP 2 each.
_ROLES = ["prefill", "decode", "decode"]
_NODES = ["10.0.0.1", "10.0.0.1", "10.0.0.2"]
_IDS = ["prefill-0", "decode-0", "decode-1"]
# Short names for the refit log: instance id -> entry prefix.
_SHORT = {"prefill-0": "p0", "decode-0": "d0", "decode-1": "d1"}
_NAMES = list(_SHORT.values())
_TIMEOUT_S = 600.0
# dynamo_cfg.startup_timeout_s with the default config.
_STARTUP_TIMEOUT_S = DynamoCfg().startup_timeout_s

# The fakes the module under test is patched with; set by the ``env`` fixture.
# Workers reach it by name so they stay picklable.
_STATE: "_Env"


class _Ref:
    """Stands in for a Ray object ref; the fake ``ray.get`` unwraps it."""

    def __init__(self, value=None, error=None, hang=False):
        self.value = value
        self.error = error
        self.hang = hang


class _Remote:
    """A remote method: ``.remote(...)`` runs the function and wraps the result.

    Like Ray, a failure surfaces at ``ray.get``, not at ``.remote()``.
    """

    def __init__(self, fn):
        self._fn = fn

    def remote(self, *args, **kwargs):
        try:
            return _Ref(self._fn(*args, **kwargs))
        except Exception as error:
            return _Ref(error=error)


class _FakeRay:
    exceptions = ray.exceptions

    def __init__(self):
        # Every timeout a ray.get was given; the refit tests check the bounds.
        self.get_timeouts: list = []

    def get(self, item, timeout=None):
        self.get_timeouts.append(timeout)
        # Ray raises at timeout 0 unless the value is already there, which a
        # call just issued never is.
        if timeout is not None and timeout <= 0:
            raise GetTimeoutError(f"no time left (timeout={timeout})")
        return self._resolve(item)

    def _resolve(self, item):
        if isinstance(item, list):
            return [self._resolve(entry) for entry in item]
        if not isinstance(item, _Ref):
            return item
        if item.hang:
            raise GetTimeoutError("still running")
        if item.error is not None:
            raise item.error
        return item.value

    @staticmethod
    def put(value):
        return value

    @staticmethod
    def get_runtime_context():
        return SimpleNamespace(gcs_address="10.0.0.1:6379")


class _FakePlacementGroup:
    def __init__(self, bundle_nodes):
        self.bundle_nodes = bundle_nodes
        self.bundle_count = len(bundle_nodes)


class _FakeCluster:
    """One engine's ``RayVirtualCluster``."""

    def __init__(self, env: "_Env", kwargs):
        self.kwargs = kwargs
        self.log = env.log
        self.name = kwargs["name"].rsplit("_", 1)[-1]
        index = len(env.clusters)
        per_node = kwargs["bundle_ct_per_node_list"]
        # One fake host per logical node; a one-node engine keeps env.nodes[index].
        default = (
            [env.nodes[index]] * per_node[0]
            if len(per_node) == 1
            else [
                f"{env.nodes[index]}-n{node}"
                for node, count in enumerate(per_node)
                for _ in range(count)
            ]
        )
        bundle_nodes = env.bundle_nodes.get(index, default)
        self.placement_group = _FakePlacementGroup(bundle_nodes)
        # Set to a permutation to model a unified placement group, whose ranks
        # take bundles in NVLink-sorted order rather than bundle order.
        self._sorted_bundle_indices = env.sorted_bundle_indices.get(index)
        self.placement_policy_config = None
        self.log.append(f"cluster {self.name} up")

    def get_placement_groups(self):
        return [self.placement_group]

    def get_node_ids(self):
        return list(dict.fromkeys(self.placement_group.bundle_nodes))

    def shutdown(self):
        self.log.append(f"cluster {self.name} down")
        return True


class _FakeWorker:
    """One Ray worker of an engine: ``worker.method.remote(**kwargs)``.

    Holds only its engine's short name and its rank, so a pickled generation
    object (the SingleController actor's copy) carries it.
    """

    def __init__(self, short: str, rank: int) -> None:
        self.short = short
        self.rank = rank

    def __getattr__(self, method: str):
        if method.startswith("__"):
            raise AttributeError(method)
        short, rank = self.short, self.rank
        return SimpleNamespace(
            remote=lambda *args, **kwargs: _STATE.engines_by_short[short].call(
                rank, method, kwargs
            )
        )


class _FakeEngine:
    """Stand-in for one inner ``MegatronGeneration``: a worker group, leader first."""

    def __init__(self, env: "_Env", kwargs):
        self.kwargs = kwargs
        self.log = env.log
        self.name = kwargs["name_prefix"].removeprefix("dynamo_")
        self.short = _SHORT.get(self.name, self.name)
        self.env = env
        self.cluster = kwargs["cluster"]
        self.alive = True
        # The probe raises RayActorError, as Ray does for a dead actor.
        self.actor_dead = False
        self.fail_shutdown = False
        self.unclean_shutdown = False
        # Runs at the start of shutdown(), on the thread that stops this engine.
        self.before_shutdown = None
        self.shutdown_calls = 0
        # (rank, parent_event_address) per attach_dynamo_events call.
        self.attached: list[tuple[int, str]] = []
        self.metadata = None
        self.endpoint_kwargs = None
        # What rank zero's dynamo_endpoint_error reports; None while serving.
        self.endpoint_error = None
        # Refit fakes: rank zero's calls land in the log. ``faults`` maps a
        # worker method to an exception, or "hang".
        self.faults: dict[str, object] = {}
        # Every method rank zero was called with, in call order.
        self.calls: list[str] = []
        # Rank zero's timeout_s per call, for the control calls that take one.
        self.worker_timeouts: list[tuple[str, float | None]] = []
        width = sum(kwargs["cluster"].kwargs["bundle_ct_per_node_list"])
        workers = [_FakeWorker(self.short, rank) for rank in range(width)]
        self.worker_group = SimpleNamespace(
            workers=workers,
            get_dp_leader_worker_idx=lambda shard: 0,
            py_executable="/venvs/mcore/bin/python",
        )
        self.log.append(f"engine {self.name} up")

    def call(self, rank: int, method: str, kwargs: dict) -> _Ref:
        if rank == 0:
            self.calls.append(method)
        if method == "is_alive":
            if self.actor_dead:
                return _Ref(error=ray.exceptions.RayActorError())
            return _Ref(self.alive)
        if method in (
            "start_dynamo_endpoint",
            "attach_dynamo_events",
            "dynamo_endpoint_error",
        ):
            # Bound to the real worker method, so a renamed argument fails here,
            # at call time as with Ray; the fake's own failures stay on the ref.
            inspect.signature(getattr(MegatronDynamoGenerationMixin, method)).bind(
                None, **kwargs
            )
            fault = self.faults.get(method)
            if fault == "hang":
                return _Ref(hang=True)
            if fault is not None:
                return _Ref(error=fault)
            try:
                return _Ref(getattr(self, f"_{method}")(rank, **kwargs))
            except Exception as error:
                return _Ref(error=error)
        if rank == 0:
            self.log.append(self._entry(method, kwargs))
            if "timeout_s" in kwargs:
                self.worker_timeouts.append((method, kwargs["timeout_s"]))
        fault = self.faults.get(method)
        if fault == "hang":
            return _Ref(hang=True)
        if fault is not None:
            return _Ref(error=fault)
        return _Ref(True)

    def _entry(self, method: str, kwargs: dict) -> str:
        short = {
            "suspend_for_refit": "suspend",
            "resume_after_refit": "resume",
            "prepare_refit_info": "prepare",
            "update_weights_from_collective": "update",
        }
        if method == "init_collective":
            return (
                f"{self.short}.init(ws={kwargs['world_size']},"
                f"train={kwargs['train_world_size']},off={kwargs['rank_offset']})"
            )
        if method == "init_collective_mcore_generation":
            return (
                f"{self.short}.mcore_init(ws={kwargs['world_size']},"
                f"off={kwargs['rank_offset']},backend={kwargs['refit_backend']},"
                f"batch={kwargs['refit_execution_batch_bytes']})"
            )
        if method == "swap_weights_via_reshard":
            return f"{self.short}.swap(source={kwargs['is_source']})"
        if method in ("prepare_for_generation", "set_rollout_weight_version"):
            value = kwargs["tags"] if "tags" in kwargs else kwargs["version"]
            return f"{self.short}.{method}({value})"
        if method == "setup_token_capture":
            return f"{self.short}.setup_token_capture({kwargs['staging_partition']})"
        return f"{self.short}.{short[method]}"

    @property
    def role(self) -> str:
        return self.kwargs["config"]["generation"]["_disaggregation_role"]

    def _start_dynamo_endpoint(self, rank, **kwargs):
        """Rank zero's endpoint start: node-local ports, an owner for decode."""
        assert rank == 0
        if self.metadata is not None:
            return self.metadata
        index = len(self.env.endpoints)
        if self.env.fail_endpoint_at == index:
            raise RuntimeError(f"endpoint {self.name} failed to start")
        self.endpoint_kwargs = kwargs
        node_ip = self.kwargs["cluster"].placement_group.bundle_nodes[0]
        self.event_port = 7000 + 2 * index
        self.system_port = self.event_port + 1
        self.owner = f"owner-{self.name}" if self.role == "decode" else None
        self.env.endpoints.append(self)
        self.log.append(f"endpoint {self.name} {self.role}")
        self.metadata = {
            "node_ip": node_ip,
            "event_port": self.event_port,
            "system_port": self.system_port,
            "parent_event_address": f"tcp://{node_ip}:{self.event_port}",
            "handoff_owner": self.owner,
        }
        return self.metadata

    def _attach_dynamo_events(self, rank, *, parent_event_address):
        self.attached.append((rank, parent_event_address))
        if rank == 0:
            self.log.append(f"attach {self.name}")
        return True

    def _dynamo_endpoint_error(self, rank):
        assert rank == 0
        return self.endpoint_error

    def shutdown(self):
        self.shutdown_calls += 1
        if self.before_shutdown is not None:
            self.before_shutdown()
        if self.fail_shutdown:
            raise RuntimeError(f"engine {self.name} shutdown failed")
        self.log.append(f"engine {self.name} down")
        return not self.unclean_shutdown


class _FakeRuntime:
    """Stand-in for ``ManagedDynamoRuntime``: etcd, NATS and the frontend."""

    def __init__(
        self,
        env: "_Env",
        *,
        dynamo_cfg,
        model_name,
        frontend_python,
        ray_address,
        chat_backend,
        serves_chat,
    ):
        self.dynamo_cfg = dynamo_cfg
        self.ray_address = ray_address
        self.chat_backend = chat_backend
        self.serves_chat = serves_chat
        # What publish_chat_settings / publish_chat_capture were handed.
        self.chat_settings: list[dict] = []
        self.chat_capture: list[dict] = []
        self.model_name = model_name
        self.frontend_python = frontend_python
        self.log = env.log
        self.waits: list[Any] = []
        self.namespace = "ns"
        self.engine_env = {"ETCD_ENDPOINTS": "http://etcd:2379"}
        self.frontend_urls = ["http://10.0.0.1:1313/v1", "http://10.0.0.2:1313/v1"]
        self.frontend_node_ids: list[str] | None = None
        env.runtimes.append(self)

    def start(self, *, frontend_node_ids):
        self.frontend_node_ids = list(frontend_node_ids)
        self.log.append("runtime up")

    def publish_chat_settings(self, settings):
        self.chat_settings.append(settings)

    def publish_chat_capture(self, **kwargs):
        self.chat_capture.append(kwargs)

    def wait_for_engines(self, expected_components, check_engines):
        check_engines()
        self.waits.append(dict(expected_components))

    def shutdown(self):
        self.log.append("runtime down")


class _NodeIpTask:
    def options(self, *, scheduling_strategy):
        placement_group = scheduling_strategy.placement_group
        index = scheduling_strategy.placement_group_bundle_index
        return _Remote(lambda: placement_group.bundle_nodes[index])


class _Env:
    """Everything the engine build touches, patched into the generation module."""

    def __init__(self, monkeypatch, nodes):
        global _STATE
        _STATE = self
        self.nodes = nodes
        self.bundle_nodes: dict[int, list[str]] = {}
        # Cluster index -> rank-ordered bundle indices of a unified placement group.
        self.sorted_bundle_indices: dict[int, list[int]] = {}
        self.log: list[str] = []
        self.clusters: list[_FakeCluster] = []
        # Every engine built, in completion order; ``engines`` is launch order.
        self._built: list[_FakeEngine] = []
        self.engines_by_short: dict[str, _FakeEngine] = {}
        # Engines whose rank zero started its Dynamo endpoint, in start order.
        self.endpoints: list[_FakeEngine] = []
        self.runtimes: list[_FakeRuntime] = []
        # Name of the engine whose build raises; the engines build on threads
        # of their own, so it is picked by name, not by build order.
        self.fail_engine: str | None = None
        self.fail_endpoint_at = None
        self.ray = _FakeRay()
        # Every generation built here; torn down by close().
        self.generations: list[MegatronDynamoGeneration] = []

        def make_cluster(**kwargs):
            cluster = _FakeCluster(self, kwargs)
            self.clusters.append(cluster)
            return cluster

        def make_engine(**kwargs):
            if kwargs["name_prefix"] == f"dynamo_{self.fail_engine}":
                raise RuntimeError("engine failed to start")
            engine = _FakeEngine(self, kwargs)
            self._built.append(engine)
            self.engines_by_short[engine.short] = engine
            return engine

        def init_cluster_placement_groups(cluster, config):
            cluster.placement_policy_config = config
            self.log.append(f"placement {cluster.name}")

        make_engine.init_cluster_placement_groups = init_cluster_placement_groups
        # The real rank-to-bundle mapping, so the node check reads ranks in order.
        make_engine._rank_placement = MegatronGeneration._rank_placement

        # The per-engine MegatronGeneration is looked up by name at build time.
        monkeypatch.setattr(generation_module, "MegatronGeneration", make_engine)
        monkeypatch.setattr(generation_module, "RayVirtualCluster", make_cluster)
        monkeypatch.setattr(generation_module, "cluster_node_ip", _NodeIpTask())
        monkeypatch.setattr(generation_module, "ray", self.ray)
        monkeypatch.setattr(
            generation_module,
            "ManagedDynamoRuntime",
            lambda **kwargs: _FakeRuntime(self, **kwargs),
        )

    def generation(
        self,
        generation_config: dict | None = None,
        *,
        world_size: int = 6,
        policy: dict | None = None,
        reserved_http_server_ports: dict[int, int] | None = None,
        **cluster_overrides,
    ) -> MegatronDynamoGeneration:
        policy = policy or {
            **MEGATRON_POLICY,
            "generation": generation_config or _megatron_config(),
        }
        cluster = dict(
            world_size=lambda: world_size,
            num_gpus_per_node=8,
            port_range_low=None,
            port_range_high=None,
            node_resource_constraints=None,
            segment_size=None,
        )
        cluster.update(cluster_overrides)
        generation = MegatronDynamoGeneration(
            config=policy,  # type: ignore[arg-type]
            tokenizer="tok",  # type: ignore[arg-type]
            cluster=SimpleNamespace(**cluster),  # type: ignore[arg-type]
            reserved_http_server_ports=reserved_http_server_ports,
        )
        self.generations.append(generation)
        return generation

    def started(self, **kwargs) -> MegatronDynamoGeneration:
        """A built generation object with the start-up log cleared."""
        generation = self.generation(**kwargs)
        self.log.clear()
        self.ray.get_timeouts.clear()
        return generation

    @property
    def engines(self) -> list[_FakeEngine]:
        """Every engine built, in launch order (the order of their clusters)."""
        return sorted(
            self._built, key=lambda engine: self.clusters.index(engine.cluster)
        )

    def engine(self, short: str) -> _FakeEngine:
        return self.engines_by_short[short]

    @property
    def runtime(self) -> _FakeRuntime:
        (runtime,) = self.runtimes
        return runtime

    def refit_timeouts(self) -> list:
        """Timeouts of every bounded get since they were last cleared.

        A get without a deadline (timeout None) is left out. Liveness probes
        are included: the first resume's readiness wait probes every engine.
        """
        return [t for t in self.ray.get_timeouts if t is not None]

    def close(self) -> None:
        """Tear every generation down while this env's fakes are the ones it reaches.

        One left to the GC would run ``__del__`` -> ``shutdown()`` during a
        later test, against that test's engines and log.
        """
        for generation in self.generations:
            generation.shutdown()


@pytest.fixture
def env(monkeypatch):
    env = _Env(monkeypatch, _NODES)
    yield env
    env.close()


def _with_role(policy_config: dict, role: str) -> dict:
    """``policy_config`` as an engine of ``role`` is built from it."""
    return {
        **policy_config,
        "generation": {
            **policy_config["generation"],
            "dynamo": False,
            "_disaggregation_role": role,
        },
    }


def _serving_config(**overrides) -> dict[str, Any]:
    """The generation config with the sampling keys a rollout through the frontend reads."""
    config = _megatron_config(
        max_new_tokens=16,
        temperature=1.0,
        top_p=1.0,
        top_k=None,
        stop_token_ids=[2],
        stop_strings=None,
        _pad_token_id=0,
    )
    config["mcore_generation_config"].update(max_model_len=5, refit_backend=None)
    config.update(overrides)
    return config


def _with_layout(prefill: dict | None = None, decode: dict | None = None) -> dict:
    return _megatron_config(prefill_engine=prefill or {}, decode_engine=decode or {})


# ---------------------------------------------------------------------------
# Building the engines
# ---------------------------------------------------------------------------


def test_builds_one_cluster_and_engine_per_role(env):
    generation = env.generation()

    handles = generation.engine_handles
    assert [r.instance_id for r in handles] == _IDS
    assert [r.role for r in handles] == _ROLES
    assert [r.node_ip for r in handles] == _NODES
    assert all(r.world_size == 2 for r in handles)
    assert generation.engine_handles is not generation.engine_handles
    assert generation.shard_widths == (2, 2, 2)
    assert generation.inference_world_size == 6
    assert generation.get_inference_world_size() == 6
    assert generation.num_engines == 3
    assert generation.expected_components() == {"prefill": 1, "backend": 2}
    # Clusters first, in launch order; then every engine is placed and built at
    # once; then the runtime. No endpoint until the first refit gives weights.
    clusters_up = [f"cluster {name} up" for name in _IDS]
    builds = env.log[len(_IDS) : -1]
    assert env.log[: len(_IDS)] == clusters_up and env.log[-1] == "runtime up"
    assert sorted(builds) == sorted(
        line for name in _IDS for line in (f"placement {name}", f"engine {name} up")
    )
    for name in _IDS:
        assert builds.index(f"placement {name}") < builds.index(f"engine {name} up")
    assert env.endpoints == []
    assert env.runtime.frontend_python == "/venvs/mcore/bin/python"
    assert env.runtime.model_name == "Qwen/Qwen3-0.6B"
    # Frontends go on the engines' nodes, never the parent cluster's.
    assert env.runtime.frontend_node_ids == list(dict.fromkeys(env.nodes[:3]))
    assert generation._dynamo_namespace == "ns"
    assert generation._dynamo_frontend_urls == (
        "http://10.0.0.1:1313/v1",
        "http://10.0.0.2:1313/v1",
    )
    # No NeMo-Gym: the frontend starts no render workers and gets no settings.
    assert env.runtime.chat_backend == "megatron"
    assert env.runtime.serves_chat is False
    assert env.runtime.chat_settings == []
    assert generation.dp_openai_server_base_urls == []
    assert "reserved_http_server_ports" not in env.engines[0].kwargs

    cluster = env.clusters[0]
    assert cluster.kwargs == {
        "name": f"dynamo_{generation._fleet_id}_prefill-0",
        "bundle_ct_per_node_list": [2],
        "use_gpus": True,
        "num_gpus_per_node": 8,
        "max_colocated_worker_groups": 1,
        "port_range_low": None,
        "port_range_high": None,
        "node_resource_constraints": None,
    }
    # No role overrides: each engine builds from a copy of the shared policy
    # that names its role.
    for engine, role in zip(env.engines, _ROLES):
        assert engine.kwargs["config"] == _with_role(generation._policy_config, role)
    assert cluster.placement_policy_config == env.engines[0].kwargs["config"]
    engine = env.engines[0]
    assert engine.kwargs["cluster"] is cluster
    assert engine.kwargs["skip_weight_load"] is True
    assert engine.kwargs["tokenizer"] == "tok"
    # This object owns no policy or worker group of its own.
    with pytest.raises(AttributeError, match="no single worker group"):
        generation.worker_group
    # The collective synchronizer probes with getattr and must see no group.
    assert getattr(generation, "worker_group", None) is None
    assert generation.invalidate_kv_cache() is False
    assert generation.blocks_training() is False
    assert generation.prepare_for_generation() is True
    assert generation.finish_generation() is True
    assert generation.shard_liveness_ref(1).value is True


def _layout(engine_config: dict) -> tuple[int, int]:
    """(TP, PP) the Megatron workers of a policy config are built with."""
    from nemo_rl.models.generation.megatron.config import (
        merged_inference_megatron_cfg,
    )

    merged = merged_inference_megatron_cfg(engine_config)
    return merged["tensor_model_parallel_size"], merged["pipeline_model_parallel_size"]


@pytest.mark.parametrize(
    ("prefill", "decode", "widths", "layouts"),
    [
        # 1 prefill at TP 4 next to 2 decode at the shared TP 2.
        (
            {"tensor_model_parallel_size": 4},
            {},
            {"prefill": 4, "decode": 2},
            [(4, 1), (2, 1), (2, 1)],
        ),
        # Decode moves to PP 2 instead; prefill keeps the shared layout.
        (
            {},
            {"pipeline_model_parallel_size": 2},
            {"prefill": 2, "decode": 4},
            [(2, 1), (2, 2), (2, 2)],
        ),
    ],
    ids=["prefill_tp4", "decode_pp2"],
)
def test_each_role_builds_with_its_own_layout(env, prefill, decode, widths, layouts):
    """Cluster width, handle width and engine config follow the role."""
    generation_config = _with_layout(prefill, decode)
    shared = {**MEGATRON_POLICY, "generation": generation_config}
    replica = widths["prefill"] + 2 * widths["decode"]

    generation = env.generation(generation_config, world_size=replica)

    handles = generation.engine_handles
    assert [r.world_size for r in handles] == [widths[role] for role in _ROLES]
    assert [c.kwargs["bundle_ct_per_node_list"] for c in env.clusters] == [
        [widths[role]] for role in _ROLES
    ]
    assert [_layout(e.kwargs["config"]) for e in env.engines] == layouts
    assert [_layout(c.placement_policy_config) for c in env.clusters] == layouts
    # The shared policy config is untouched; each engine got its own copy.
    assert generation._policy_config == shared
    for role in ("prefill", "decode"):
        assert generation_module.role_policy_config(shared, role, {}) == _with_role(
            shared, role
        )


def test_role_policy_config_merges_overrides_into_a_copy():
    """Overrides win over the shared block's layout keys."""
    generation = {
        **_megatron_config(),
        "mcore_generation_config": {"pipeline_model_parallel_size": 2},
    }
    shared = {**MEGATRON_POLICY, "generation": generation}
    before = copy.deepcopy(shared)

    merged = generation_module.role_policy_config(
        shared, "decode", {"tensor_model_parallel_size": 4}
    )

    assert _layout(merged) == (4, 2)
    assert merged["generation"]["_disaggregation_role"] == "decode"
    assert shared == before
    assert merged["generation"] is not shared["generation"]


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_prefill_max_requests_caps_only_prefill(role):
    generation = _megatron_config()
    generation["mcore_generation_config"].update(
        max_requests=64, prefill_engine={"max_requests": 256}
    )
    shared = {**MEGATRON_POLICY, "generation": generation}

    engine_config = generation_module.role_policy_config(
        shared, role, role_overrides(generation, role)
    )

    expected = 256 if role == "prefill" else 64
    mcore_generation_config = engine_config["generation"]["mcore_generation_config"]
    assert mcore_generation_config["max_requests"] == expected


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_engine_config_builds_a_plain_engine_of_its_own_width(role):
    """An engine's config has Dynamo off, so it is sized as one engine.

    With ``dynamo`` left on, the engine's NVLink span would be a whole
    prefill/decode replica instead of its own width.
    """
    generation = _megatron_config()
    generation["mcore_generation_config"]["prefill_engine"] = {
        "tensor_model_parallel_size": 4
    }
    shared = {**MEGATRON_POLICY, "generation": generation}

    engine_config = generation_module.role_policy_config(
        shared, role, role_overrides(generation, role)
    )

    assert not dynamo_enabled(engine_config["generation"])
    assert dynamo_enabled(shared["generation"])
    assert resolve_generation_class(engine_config["generation"]) is MegatronGeneration
    assert MegatronGeneration.nvlink_domain_span(engine_config) == engine_width(
        shared, role
    )


@pytest.mark.parametrize(
    ("widths", "gpus_per_node", "nodes_per_segment", "slots"),
    [
        # Sub-node engines share nodes in launch order.
        pytest.param([4, 4, 4], 8, None, [[0], [0], [1]], id="uniform_4"),
        pytest.param([4, 2, 2], 8, None, [[0], [0], [0]], id="mixed_fits_one_node"),
        pytest.param([8, 4, 4], 8, None, [[0], [1], [1]], id="mixed_spills"),
        # A later small engine fills a node an earlier one left part-empty.
        pytest.param([6, 4, 2], 8, None, [[0], [1], [0]], id="fills_earlier_gap"),
        # Sub-node engines go widest first: two TP 2 prefill and two TP 6
        # decode engines fit two 8-GPU nodes, not three.
        pytest.param([2, 2, 6, 6], 8, 1, [[0], [1], [0], [1]], id="small_widest_first"),
        # ...but launch order when that ends lower: four [2, 3, 3] replicas
        # fill two 16-GPU nodes exactly; widest first would need a third.
        pytest.param(
            [2, 3, 3] * 4, 16, 1, [[0]] * 6 + [[1]] * 6, id="small_launch_order"
        ),
        # A two-node TP 8 engine on 4-GPU nodes.
        pytest.param([8, 4, 4], 4, None, [[0, 1], [2], [3]], id="two_node_tp8"),
        # Wide engines take whole nodes; two replicas fit either order, so
        # launch order wins.
        pytest.param(
            [16, 8, 8, 16, 8, 8],
            4,
            8,
            [[0, 1, 2, 3], [4, 5], [6, 7], [8, 9, 10, 11], [12, 13], [14, 15]],
            id="two_replicas",
        ),
        # Widest first strands one node here; launch order fits seven.
        pytest.param(
            [16, 16, 24], 8, 4, [[0, 1], [2, 3], [4, 5, 6]], id="wide_launch_order"
        ),
        # Wide engines are placed before sub-node ones, so a small engine
        # launched first does not push a wide one off its node.
        pytest.param([2, 8], 4, None, [[2], [0, 1]], id="wide_after_small"),
        pytest.param([8, 2, 2], 4, None, [[0, 1], [2], [2]], id="small_after_wide"),
        # A wide engine that would straddle a segment moves to the next one.
        pytest.param([12, 8], 4, 4, [[0, 1, 2], [4, 5]], id="no_segment_straddle"),
        # Segments as wide as the widest engine (its NVLink span): two TP 8
        # prefill + TP 4 decode replicas fit six nodes, not seven.
        pytest.param(
            [8, 4, 8, 4], 4, 2, [[0, 1], [4], [2, 3], [5]], id="mixed_replicas"
        ),
    ],
)
def test_engine_node_slots(widths, gpus_per_node, nodes_per_segment, slots):
    assert engine_node_slots(widths, gpus_per_node, nodes_per_segment) == slots


@pytest.mark.parametrize(
    ("widths", "gpus_per_node", "nodes_per_segment", "match"),
    [
        # TP 2 x PP 3 on 4-GPU nodes: wider than a node but not whole nodes.
        pytest.param([6], 4, None, r"6 GPUs.*multiple of 4", id="partial_tail"),
        pytest.param([12], 8, None, r"12 GPUs.*multiple of 8", id="not_whole_nodes"),
        pytest.param([32], 4, 4, r"8 nodes.*segment of 4", id="wider_than_segment"),
    ],
)
def test_engine_node_slots_rejects(widths, gpus_per_node, nodes_per_segment, match):
    with pytest.raises(ValueError, match=match):
        engine_node_slots(widths, gpus_per_node, nodes_per_segment)


def _wide(env, **overrides):
    """A 16-GPU prefill (TP 4 x PP 4) and two 8-GPU decodes (TP 4 x PP 2) on 4-GPU nodes."""
    return env.generation(
        _with_layout(
            {"tensor_model_parallel_size": 4, "pipeline_model_parallel_size": 4},
            {"tensor_model_parallel_size": 4, "pipeline_model_parallel_size": 2},
        ),
        world_size=32,
        num_gpus_per_node=4,
        **overrides,
    )


def test_engines_wider_than_a_node_take_whole_pinned_nodes(env):
    pins = [{f"nvl-{i}": 0.001} for i in range(8)]
    generation = _wide(env, segment_size=8, node_resource_constraints=pins)

    assert [c.kwargs["bundle_ct_per_node_list"] for c in env.clusters] == [
        [4, 4, 4, 4],
        [4, 4],
        [4, 4],
    ]
    assert [c.kwargs["node_resource_constraints"] for c in env.clusters] == [
        pins[0:4],
        pins[4:6],
        pins[6:8],
    ]
    assert [r.world_size for r in generation.engine_handles] == [16, 8, 8]
    # The refit offsets follow the engine widths, multi-node or not.
    assert generation.engine_rank_offsets(8) == [8, 24, 32]


def test_mixed_width_replicas_fit_segments_as_wide_as_the_widest_engine(env):
    """Setup sizes node segments by the NVLink span, the widest engine (TP 8 =
    two 4-GPU nodes); both replicas' engines fit the six pinned nodes."""
    config = _megatron_config(
        prefill_engine={"tensor_model_parallel_size": 8},
        decode_engine={"tensor_model_parallel_size": 4},
        disaggregation={
            "enabled": True,
            "num_prefill_engines": 1,
            "num_decode_engines": 1,
        },
    )
    span = MegatronGeneration.nvlink_domain_span(
        {**MEGATRON_POLICY, "generation": config}  # type: ignore[arg-type]
    )
    assert span == 8
    pins = [{f"nvl-{i}": 0.001} for i in range(6)]
    env.nodes = [f"10.0.1.{i}" for i in range(4)]  # one host per engine
    generation = env.generation(
        config,
        world_size=24,
        num_gpus_per_node=4,
        segment_size=span // 4,
        node_resource_constraints=pins,
    )

    assert [c.kwargs["node_resource_constraints"] for c in env.clusters] == [
        pins[0:2],
        pins[4:5],
        pins[2:4],
        pins[5:6],
    ]
    assert [r.world_size for r in generation.engine_handles] == [8, 4, 8, 4]


def test_engines_needing_more_nodes_than_pinned_are_refused(env):
    """Refuse a fleet whose highest node index plus one exceeds its pins.

    Three TP 12 decodes use nodes 0-8; three TP 8 prefills use [9, 10],
    [12, 13] and [15, 16] (segments of three nodes), so 17 nodes versus 15
    pins, though the last launched engine ends on node 8.
    """
    config = _megatron_config(
        prefill_engine={"tensor_model_parallel_size": 8},
        decode_engine={"tensor_model_parallel_size": 12},
        disaggregation={
            "enabled": True,
            "num_prefill_engines": 1,
            "num_decode_engines": 1,
        },
    )
    pins = [{f"nvl-{i}": 0.001} for i in range(15)]
    with pytest.raises(ValueError, match=r"tile 17 nodes .* than the 15 pinned"):
        env.generation(
            config,
            world_size=60,
            num_gpus_per_node=4,
            segment_size=3,
            node_resource_constraints=pins,
        )
    assert env.log == []


def test_engine_width_not_a_whole_number_of_nodes_names_the_role(env):
    with pytest.raises(
        ValueError,
        match=r"12 GPUs.*multiple of 8.*mcore_generation_config\.decode_engine",
    ):
        env.generation(
            _with_layout({}, {"tensor_model_parallel_size": 12}),
            world_size=2 + 2 * 12,
        )
    assert env.log == []


def test_engine_wider_than_a_pinned_segment_names_the_role(env):
    pins = [{f"nvl-{i}": 0.001} for i in range(8)]
    with pytest.raises(
        ValueError,
        match=r"4 nodes.*segment of 2.*mcore_generation_config\.prefill_engine",
    ):
        _wide(env, segment_size=2, node_resource_constraints=pins)
    assert env.log == []


def test_multi_node_engine_records_rank_zero_node(env):
    generation = _wide(env)
    assert [r.node_ip for r in generation.engine_handles] == [
        f"{env.nodes[0]}-n0",
        f"{env.nodes[1]}-n0",
        f"{env.nodes[2]}-n0",
    ]


def test_multi_node_engine_with_a_node_split_across_hosts_is_rejected(env):
    # Prefill's second node-sized block of ranks lands on two hosts.
    env.bundle_nodes[0] = ["h0"] * 4 + ["h1", "h1", "h2", "h2"] + ["h3"] * 8
    with pytest.raises(RuntimeError, match=r"prefill-0 ranks 4-7 span"):
        _wide(env)
    assert "cluster prefill-0 down" in env.log


def test_multi_node_engine_reads_a_unified_placement_group_in_rank_order(env):
    # Bundles alternate between hosts; the sorted indices put each host's
    # bundles together, so rank order lands node by node and bundle order does not.
    env.bundle_nodes[0] = ["h1", "h0", "h3", "h2"] * 4
    # Rank r of node n sits on bundle 4 * r + host n's offset.
    env.sorted_bundle_indices[0] = [
        4 * rank + offset for offset in (1, 0, 3, 2) for rank in range(4)
    ]
    generation = _wide(env)
    assert generation.engine_handles[0].node_ip == "h0"


def test_multi_node_engine_on_too_few_hosts_is_rejected(env):
    # 16 ranks packed onto 2 hosts instead of 4.
    env.bundle_nodes[0] = ["h0"] * 8 + ["h1"] * 8
    with pytest.raises(RuntimeError, match=r"prefill-0 .* 2 nodes, planned 4"):
        _wide(env)


_PINS = [{"nvl-a": 0.001}, {"nvl-b": 0.001}]


@pytest.mark.parametrize(
    ("prefill_tp", "decode_tp", "pin_indices"),
    [
        # Two 4-GPU engines per 8-GPU node: the first two take node 0's pin.
        pytest.param(4, 4, [0, 0, 1], id="uniform_4"),
        # 4 + 2 + 2 fills node 0.
        pytest.param(4, 2, [0, 0, 0], id="mixed_fits_one_node"),
        # 8 + 4 + 4 needs node 1 for both decode engines.
        pytest.param(8, 4, [0, 1, 1], id="mixed_spills"),
    ],
)
def test_engine_clusters_tile_pinned_nodes_in_launch_order(
    env, prefill_tp, decode_tp, pin_indices
):
    """Each engine sits on one pinned node; a full node moves to the next pin.

    Engine clusters also inherit the inference cluster's port range.
    """
    generation_config = _with_layout(
        {"tensor_model_parallel_size": prefill_tp},
        {"tensor_model_parallel_size": decode_tp},
    )
    env.generation(
        generation_config,
        world_size=prefill_tp + 2 * decode_tp,
        port_range_low=2100,
        port_range_high=2200,
        node_resource_constraints=_PINS,
    )

    assert [c.kwargs["node_resource_constraints"] for c in env.clusters] == [
        [_PINS[index]] for index in pin_indices
    ]
    assert {
        (c.kwargs["port_range_low"], c.kwargs["port_range_high"]) for c in env.clusters
    } == {(2100, 2200)}


@pytest.mark.parametrize(
    ("prefill_tp", "decode_tp", "match"),
    [
        pytest.param(4, 4, "more than the 1 pinned inference nodes", id="count"),
        pytest.param(
            8, 4, r"widths \{'prefill': 8, 'decode': 4\}.*tile 2 nodes", id="tiling"
        ),
    ],
)
def test_too_few_pinned_nodes_for_the_engines_is_rejected(
    env, prefill_tp, decode_tp, match
):
    generation_config = _with_layout(
        {"tensor_model_parallel_size": prefill_tp},
        {"tensor_model_parallel_size": decode_tp},
    )
    with pytest.raises(ValueError, match=match):
        env.generation(
            generation_config,
            world_size=prefill_tp + 2 * decode_tp,
            node_resource_constraints=_PINS[:1],
        )
    assert env.log == []


# More engines than any fixed-size build pool smaller than the fleet holds.
_WIDE_FLEET = 9


def test_every_engine_is_built_at_once_in_the_refit_rank_order(monkeypatch):
    """Placement, node discovery and the build all run at once, one thread per engine."""
    nodes = [f"10.0.2.{index}" for index in range(_WIDE_FLEET)]
    wide_env = _Env(monkeypatch, nodes)
    generation_config = _with_layout(
        {"tensor_model_parallel_size": 1}, {"tensor_model_parallel_size": 1}
    )
    generation_config["disaggregation"]["num_decode_engines"] = _WIDE_FLEET - 1
    ids = ["prefill-0"] + [f"decode-{index}" for index in range(_WIDE_FLEET - 1)]
    # Each step waits until it has started for every engine, so running a step
    # in the serial loop, or in a pool smaller than the fleet, breaks its barrier.
    all_placing = threading.Barrier(_WIDE_FLEET, timeout=5)
    all_locating = threading.Barrier(_WIDE_FLEET, timeout=5)
    all_building = threading.Barrier(_WIDE_FLEET, timeout=5)
    others_built = threading.Semaphore(0)
    make_engine = generation_module.MegatronGeneration
    place = make_engine.init_cluster_placement_groups
    locate = generation_module.cluster_node_ip

    def placing(cluster, config):
        all_placing.wait()
        place(cluster, config)

    class _Locating:
        def options(self, **kwargs):
            remote = locate.options(**kwargs)
            return SimpleNamespace(
                remote=lambda: (all_locating.wait(), remote.remote())[1]
            )

    def build(**kwargs):
        all_building.wait()
        if kwargs["name_prefix"] == "dynamo_prefill-0":
            # The first engine finishes last, so completion order is not
            # launch order.
            for _ in range(_WIDE_FLEET - 1):
                assert others_built.acquire(timeout=5)
            return make_engine(**kwargs)
        engine = make_engine(**kwargs)
        others_built.release()
        return engine

    build.init_cluster_placement_groups = placing
    build._rank_placement = make_engine._rank_placement
    monkeypatch.setattr(generation_module, "MegatronGeneration", build)
    monkeypatch.setattr(generation_module, "cluster_node_ip", _Locating())
    try:
        generation = wide_env.generation(generation_config, world_size=_WIDE_FLEET)
        assert [h.instance_id for h in generation.engine_handles] == ids
        assert [h.node_ip for h in generation.engine_handles] == nodes
    finally:
        wide_env.close()


@pytest.mark.parametrize("failed", ["prefill-0", "decode-1"])
def test_a_failed_build_stops_every_engine_that_did_build(env, failed):
    env.fail_engine = failed
    with pytest.raises(RuntimeError, match="failed to start"):
        env.generation()
    # Every engine that built while the other failed is registered, so the
    # teardown stops it, once; every cluster is removed and no service starts.
    built = env.engines
    assert built and failed not in [engine.name for engine in built]
    assert [engine.shutdown_calls for engine in built] == [1] * len(built)
    assert [line for line in env.log if line.startswith("cluster ")][-3:] == [
        f"cluster {name} down" for name in _IDS
    ]
    assert env.runtimes == []


def test_an_engine_whose_handle_fails_is_stopped(env, monkeypatch):
    """An engine built but never registered is stopped before the error propagates."""
    make_handle = MegatronDynamoEngineHandle.from_generation

    def from_generation(engine, **kwargs):
        if kwargs["instance_id"] == "decode-0":
            raise RuntimeError("no handle")
        return make_handle(engine, **kwargs)

    monkeypatch.setattr(MegatronDynamoEngineHandle, "from_generation", from_generation)
    with pytest.raises(RuntimeError, match="no handle"):
        env.generation()
    assert [engine.name for engine in env.engines] == _IDS
    assert [engine.shutdown_calls for engine in env.engines] == [1, 1, 1]


def test_engine_split_across_nodes_is_rejected(env):
    env.bundle_nodes[1] = ["10.0.0.1", "10.0.0.2"]
    with pytest.raises(RuntimeError, match=r"decode-0 ranks 0-\d+ span multiple nodes"):
        env.generation()
    # Rejected while placing its cluster, before its workers exist; the
    # engines built next to it are stopped.
    assert "decode-0" not in [engine.name for engine in env.engines]
    assert [engine.shutdown_calls for engine in env.engines] == [1, 1]
    assert "cluster decode-0 down" in env.log


def test_rejects_colocation_and_a_cluster_that_does_not_fit_the_replica(env):
    with pytest.raises(ValueError, match="colocated.enabled=false"):
        MegatronDynamoGeneration(
            config={**MEGATRON_POLICY, "generation": _megatron_config()},  # type: ignore[arg-type]
            tokenizer=object(),  # type: ignore[arg-type]
            policy=object(),  # type: ignore[arg-type]
        )
    with pytest.raises(NotImplementedError, match="text prompts only"):
        MegatronDynamoGeneration(
            config={**MEGATRON_POLICY, "generation": _megatron_config()},  # type: ignore[arg-type]
            tokenizer=object(),  # type: ignore[arg-type]
            cluster=object(),  # type: ignore[arg-type]
            processor=object(),  # type: ignore[arg-type]
        )
    generation_config = _megatron_config()
    generation_config["disaggregation"]["num_prefill_engines"] = 2
    with pytest.raises(ValueError, match="does not divide the 4 inference GPUs"):
        env.generation(generation_config, world_size=4)
    assert env.log == [] and env.runtimes == []


_CLUSTERS_DOWN = [
    "cluster prefill-0 down",
    "cluster decode-0 down",
    "cluster decode-1 down",
]


def test_shutdown_stops_every_engine_at_once_then_the_clusters_and_the_runtime(env):
    generation = env.started()
    _start_endpoints(generation)
    env.log.clear()
    # Each engine's stop waits until every engine's stop has started, so
    # stopping them one at a time breaks the barrier and fails the stop.
    all_stopping = threading.Barrier(len(_IDS), timeout=5)
    for engine in env.engines:
        engine.before_shutdown = all_stopping.wait
        engine.calls.clear()

    assert generation.shutdown() is True

    assert sorted(env.log[: len(_IDS)]) == sorted(
        f"engine {name} down" for name in _IDS
    )
    assert env.log[len(_IDS) :] == _CLUSTERS_DOWN + ["runtime down"]
    # Killing the workers ends the endpoints too: no worker call at shutdown.
    assert [engine.calls for engine in env.engines] == [[], [], []]
    assert generation.engine_handles == [] and generation.num_engines == 0
    assert generation.expected_components() == {}
    env.log.clear()
    assert generation.shutdown() is True
    assert env.log == []
    assert [engine.shutdown_calls for engine in env.engines] == [1, 1, 1]


def test_shutdown_continues_past_engines_that_fail_to_stop(env, caplog):
    generation = env.started()
    env.engine("d0").fail_shutdown = True
    env.engine("p0").unclean_shutdown = True

    with caplog.at_level("WARNING"):
        assert generation.shutdown() is True

    assert sorted(env.log[:2]) == ["engine decode-1 down", "engine prefill-0 down"]
    assert env.log[2:] == _CLUSTERS_DOWN + ["runtime down"]
    assert "Could not stop a Megatron engine" in caplog.text
    assert "did not shut down cleanly" in caplog.text


# ---------------------------------------------------------------------------
# Serving through the frontend: endpoints and the readiness wait
# ---------------------------------------------------------------------------


def _start_endpoints(generation) -> None:
    generation.start_endpoints(
        namespace="ns",
        engine_env={"ETCD_ENDPOINTS": "http://etcd:2379"},
        model_name="Qwen/Qwen3-0.6B",
        timeout_s=_STARTUP_TIMEOUT_S,
    )


def test_start_endpoints_starts_rank_zero_then_attaches_every_rank(env):
    generation = env.started()

    _start_endpoints(generation)

    # Engine by engine: rank zero's endpoint, then every rank's events.
    assert env.log == [
        line
        for name, role in zip(_IDS, _ROLES)
        for line in (f"endpoint {name} {role}", f"attach {name}")
    ]
    for engine in env.engines:
        address = engine.metadata["parent_event_address"]
        assert engine.attached == [(0, address), (1, address)]
    assert [e.owner for e in env.endpoints] == [
        None,
        "owner-decode-0",
        "owner-decode-1",
    ]
    # The second engine on 10.0.0.1 avoids the first one's ports; the engine on
    # 10.0.0.2 starts fresh.
    first = env.endpoints[0]
    assert [e.endpoint_kwargs["excluded_ports"] for e in env.endpoints] == [
        [],
        [first.event_port, first.system_port],
        [],
    ]
    assert first.endpoint_kwargs == {
        "namespace": "ns",
        "manager_env": {"ETCD_ENDPOINTS": "http://etcd:2379"},
        "model_name": "Qwen/Qwen3-0.6B",
        "served_model_name": "Qwen/Qwen3-0.6B",
        "endpoint_types": ["completions"],
        "engine_start_timeout_s": 600,
        "excluded_ports": [],
    }
    # Later refits do not start them again.
    env.log.clear()
    _start_endpoints(generation)
    assert env.log == []


def test_start_endpoints_names_the_engine_that_failed(env):
    env.fail_endpoint_at = 1
    generation = env.started()
    with pytest.raises(RuntimeError, match="failed to start") as raised:
        _start_endpoints(generation)
    assert "decode-0" in str(raised.value.__notes__)
    # The next attempt resumes where the workers left off.
    env.fail_endpoint_at = None
    _start_endpoints(generation)
    assert [e.name for e in env.endpoints] == _IDS


def test_check_alive_names_the_dead_engines(env):
    generation = env.started()
    generation.check_alive()
    env.engine("d0").alive = False
    with pytest.raises(RuntimeError, match="died: decode-0"):
        generation.check_alive()


def test_check_alive_names_the_engine_whose_endpoint_stopped(env):
    """Once the endpoints started, a failed or exited endpoint task fails the check."""
    generation = env.started()
    env.engine("d1").endpoint_error = "RuntimeError('adapter failed')"
    # Before the endpoints start there is nothing to report.
    generation.check_alive()
    _start_endpoints(generation)
    env.ray.get_timeouts.clear()
    with pytest.raises(
        RuntimeError,
        match=r"stopped serving: decode-1: RuntimeError\('adapter failed'\)",
    ):
        generation.check_alive(timeout_s=_TIMEOUT_S)
    timeouts = env.ray.get_timeouts
    assert len(timeouts) == 4
    # One deadline spans the three probes and the endpoint check, so every
    # later call gets strictly less of it.
    assert all(0 < t < _TIMEOUT_S for t in timeouts)
    assert timeouts == sorted(timeouts, reverse=True)
    # Without a timeout the probes wait without a deadline.
    env.ray.get_timeouts.clear()
    with pytest.raises(RuntimeError, match="stopped serving"):
        generation.check_alive()
    assert env.ray.get_timeouts == [None] * 4


def test_check_alive_counts_a_dead_actor_as_dead(env):
    """A dead actor raises on the probe rather than answering False."""
    generation = env.started()
    env.engine("d0").actor_dead = True
    env.engine("d1").actor_dead = True
    with pytest.raises(RuntimeError, match="died: decode-0, decode-1") as raised:
        generation.check_alive()
    assert isinstance(raised.value.__cause__, ray.exceptions.RayActorError)


def test_first_resume_starts_the_endpoints_and_awaits_the_frontend(env):
    generation = env.started()

    generation.suspend_for_refit()
    generation.prepare_for_generation(tags=["weights"])
    generation.prepare_for_generation(tags=["kv_cache"])
    assert env.runtime.waits == [] and env.endpoints == []
    env.log.clear()
    env.ray.get_timeouts.clear()
    generation.resume_after_refit()
    # The resumes have no deadline (none given); the endpoint starts and the
    # readiness wait's probes are bounded by the startup timeout.
    timeouts = env.ray.get_timeouts
    assert timeouts[: len(_NAMES)] == [None] * len(_NAMES)
    assert all(0 < t <= _TIMEOUT_S for t in timeouts[len(_NAMES) :])
    # The first resume is the engines' startup: the refit built them, so their
    # endpoints start now, and the frontend must list both components. Every
    # engine resumes in one wave, in record order.
    assert env.log == _RESUMED + [
        line
        for name, role in zip(_IDS, _ROLES)
        for line in (f"endpoint {name} {role}", f"attach {name}")
    ]
    assert env.runtime.waits == [{"prefill": 1, "backend": 2}]
    env.log.clear()
    generation.resume_after_refit()
    assert env.log == _RESUMED
    assert env.runtime.waits == [{"prefill": 1, "backend": 2}], "awaited once"


def test_pickled_copy_awaits_the_frontend_over_http(env, monkeypatch):
    generation = env.started()
    clone = pickle.loads(pickle.dumps(generation))
    assert clone._dynamo_runtime is None
    assert clone._dynamo_frontend_urls == (
        "http://10.0.0.1:1313/v1",
        "http://10.0.0.2:1313/v1",
    )
    with pytest.raises(RuntimeError, match="copy .* owns no engines"):
        clone.engine_python()
    # The copy owns nothing: shutdown stops no engine and no service.
    assert clone.shutdown() is True
    assert env.log == []

    waits: list[dict[str, Any]] = []

    def fake_wait(**kwargs):
        kwargs.pop("check_alive")()  # the wait probes the engines each poll
        waits.append(kwargs)

    monkeypatch.setattr(generation_module, "wait_for_engine_registrations", fake_wait)
    clone = pickle.loads(pickle.dumps(generation))
    clone.resume_after_refit()
    # The copy starts the endpoints itself, through the workers' handles.
    assert [e.name for e in env.endpoints] == _IDS
    assert waits == [
        {
            "frontend_urls": ("http://10.0.0.1:1313/v1", "http://10.0.0.2:1313/v1"),
            "namespace": "ns",
            "expected_components": {"prefill": 1, "backend": 2},
            "model_name": "Qwen/Qwen3-0.6B",
            "timeout_s": 600.0,
        }
    ]
    # A dead engine fails the readiness wait instead of running out the timeout.
    clone._dynamo_fleet_ready = False
    env.engine("d0").alive = False
    with pytest.raises(RuntimeError, match="Megatron engines died: decode-0"):
        clone.resume_after_refit()
    # So does an engine whose endpoint stopped serving.
    env.engine("d0").alive = True
    env.engine("p0").endpoint_error = "exited"
    with pytest.raises(RuntimeError, match="stopped serving: prefill-0: exited"):
        clone.resume_after_refit()


# ---------------------------------------------------------------------------
# NeMo-Gym: through the frontend's chat engine
# ---------------------------------------------------------------------------


# The TQ prefix-write bounds setup always passes; these engines take no cuts.
_PREFIX_LIMITS = {
    "prefix_write_max_rows": 1,
    "prefix_write_max_tokens": 1,
    "prefix_writers": 1,
    "prefix_read_max_rows": 1,
}


def _gym_config() -> dict[str, Any]:
    config = _megatron_config()
    config["mcore_generation_config"].update(
        expose_http_server=True, parsers=["deepseek-r1-reasoning"], max_model_len=4096
    )
    config.update(temperature=1.0, top_p=1.0, top_k=None)
    return config


def test_gym_calls_the_frontend_which_gets_the_chat_settings_up_front(env):
    generation = env.generation(_gym_config())

    # Every frontend routes to the whole fleet; Gym spreads its sessions over them.
    assert generation.client_base_urls == [
        "http://10.0.0.1:1313/v1",
        "http://10.0.0.2:1313/v1",
    ]
    assert env.runtime.serves_chat is True
    # The settings come from the config, before any engine has weights, and
    # are what every engine registers (megatron_chat_spec).
    (settings,) = env.runtime.chat_settings
    assert settings == {RUNTIME_DATA_KEY: megatron_chat_spec(_gym_config())}
    assert settings[RUNTIME_DATA_KEY]["generation"]["mcore_generation_config"] == {
        "expose_http_server": True,
        "parsers": ["deepseek-r1-reasoning"],
        "max_model_len": 4096,
    }
    # No engine serves HTTP of its own.
    assert generation.dp_openai_server_base_urls == []


def test_engines_take_no_reserved_http_ports(env):
    with pytest.raises(ValueError, match="no HTTP server of their own"):
        env.generation(_gym_config(), reserved_http_server_ports={0: 5000})


def test_plain_megatron_reservation_refuses_engines_behind_dynamo():
    policy = {**MEGATRON_POLICY, "generation": _gym_config()}
    with pytest.raises(ValueError, match="through the Dynamo frontend"):
        MegatronGeneration.reserve_http_server_addresses("cluster", policy)  # type: ignore[arg-type]


def test_token_capture_installs_on_every_engine_and_tells_the_frontend(env):
    generation = env.started(generation_config=_gym_config())

    assert (
        generation.setup_token_capture(
            {"backend": "simple"}, "staging", **_PREFIX_LIMITS
        )
        is None
    )  # type: ignore[arg-type]

    assert env.log == [f"{short}.setup_token_capture(staging)" for short in _NAMES]
    assert env.runtime.chat_capture == [
        {
            "dp_cfg": {"backend": "simple"},
            "staging_partition": "staging",
            "capture_media": False,
            "generation_cut_control_token": None,
            "generation_cut_control_timeout_s": None,
        }
    ]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        pytest.param({"top_logprobs": 2}, "sampler top-k", id="top_logprobs"),
        pytest.param(
            {"generation_prefix_cuts_enabled": True},
            "generation-prefix recovery",
            id="cuts",
        ),
        pytest.param({"capture_media": True}, "text prompts only", id="media"),
    ],
)
def test_token_capture_refuses_what_the_engines_cannot_stage(env, kwargs, match):
    generation = env.started(generation_config=_gym_config())
    with pytest.raises(NotImplementedError, match=match):
        generation.setup_token_capture({}, "staging", **kwargs, **_PREFIX_LIMITS)  # type: ignore[arg-type]
    assert env.log == [] and env.runtime.chat_capture == []


# ---------------------------------------------------------------------------
# The refit side: fan-out, rank placement, one-wave suspend and resume
# ---------------------------------------------------------------------------


# Every engine resumes in one wave, in record order: the kv_cache refit phase
# already woke them all at once, and persist-mode engines need no role order.
_RESUMED = [f"{name}.resume" for name in _NAMES]


def test_handles_hold_only_worker_handles_never_the_generation(env):
    # A copy holding the MegatronGeneration would shut the engine down when it
    # is garbage collected; the refit path keeps only the workers' handles.
    generation = env.started()
    for handle, engine in zip(generation.engine_handles, env.engines, strict=True):
        assert isinstance(handle, MegatronDynamoEngineHandle)
        workers = engine.worker_group.workers
        assert handle.workers == tuple(workers)
        assert handle.leader is workers[0]
    assert set(MegatronDynamoEngineHandle.__dataclass_fields__) == {
        "role",
        "world_size",
        "instance_id",
        "node_ip",
        "workers",
        "leader",
    }


def test_pickled_copy_drives_the_engines_but_owns_none(env):
    generation = env.started()

    clone = pickle.loads(pickle.dumps(generation))

    assert clone._is_pickled_copy and not generation._is_pickled_copy
    # The handles travel: plain fields as they were, the workers as handles.
    assert [(r.role, r.instance_id, r.node_ip) for r in clone.engine_handles] == [
        (r.role, r.instance_id, r.node_ip) for r in generation.engine_handles
    ]
    assert [[(w.short, w.rank) for w in r.workers] for r in clone.engine_handles] == [
        [(w.short, w.rank) for w in r.workers] for r in generation.engine_handles
    ]
    assert clone.shard_widths == (2, 2, 2)
    assert clone._engines == [] and clone._clusters == [] and clone._tokenizer is None
    # The copy owns nothing: shutdown stops no engine.
    assert clone.shutdown() is True
    assert all(engine.shutdown_calls == 0 for engine in env.engines)
    assert env.log == []
    # The copy still drives the engines through the handles it kept.
    clone = pickle.loads(pickle.dumps(generation))
    clone._dynamo_fleet_ready = True  # the readiness wait is covered below
    clone.suspend_for_refit()
    clone.resume_after_refit()
    assert (
        env.log
        == [
            "p0.suspend",
            "d0.suspend",
            "d1.suspend",
        ]
        + _RESUMED
    )
    # The leader's liveness is read through the same handles.
    assert clone.shard_liveness_ref(1).value is True


@pytest.mark.parametrize(
    ("prefill_tp", "world_size", "prefixes"),
    [
        pytest.param(2, 14, (0, 2, 4), id="uniform"),
        # A prefill engine at TP 4 next to two decode engines at TP 2: each
        # engine is offset by the widths of the engines before it.
        pytest.param(4, 16, (0, 4, 6), id="mixed"),
    ],
)
def test_collective_fans_out_in_record_order_with_rank_prefixes(
    env, prefill_tp, world_size, prefixes
):
    generation = env.started(
        generation_config=_with_layout({"tensor_model_parallel_size": prefill_tp}),
        world_size=prefill_tp + 4,
    )
    shard_widths = (prefill_tp, 2, 2)
    assert generation.shard_widths == shard_widths
    assert generation.inference_world_size == sum(shard_widths)
    assert generation.engine_rank_offsets(8) == [8 + prefix for prefix in prefixes]

    assert generation.prepare_refit_info({"w": ((1,), "float32")}) is None
    futures = generation.init_collective(
        "10.0.0.9", 1234, world_size, train_world_size=8
    )
    futures += generation.update_weights_from_collective(5.0)
    generation.set_rollout_weight_version(3)
    # One future per rank of every engine, for the init and for the update.
    assert len(futures) == 2 * sum(shard_widths)
    # Each engine is offset to the trainers plus the widths of the engines before it.
    assert env.log == (
        [f"{name}.prepare" for name in _NAMES]
        + [
            f"{name}.init(ws={world_size},train=8,off={8 + prefix})"
            for name, prefix in zip(_NAMES, prefixes, strict=True)
        ]
        + [f"{name}.update" for name in _NAMES]
        + [f"{name}.set_rollout_weight_version(3)" for name in _NAMES]
    )
    # prepare_refit_info and set_rollout_weight_version take no deadline of
    # their own, as on the other generation backends.
    assert env.refit_timeouts() == []
    with pytest.raises(ValueError, match=f"does not match expected {world_size}"):
        generation.init_collective("10.0.0.9", 1234, world_size - 1, train_world_size=8)
    with pytest.raises(ValueError, match="must not be None"):
        generation.prepare_refit_info(None)


# Two fleet shapes on 8 inference GPUs: one TP 2 prefill engine with three TP 2
# decode engines, and one TP 2 prefill engine with six TP 1 decode engines.
_ARMS = {
    "tp2_tp2": dict(decode_tp=2, num_decode=3, widths=(2, 2, 2, 2)),
    "tp2_tp1": dict(decode_tp=1, num_decode=6, widths=(2, 1, 1, 1, 1, 1, 1)),
}
_TRAIN_WORLD_SIZE = 16


def _native_refit_config(*, decode_tp: int, num_decode: int) -> dict[str, Any]:
    """A P/D generation config on the native MCore refit."""
    generation = _with_layout(
        {"tensor_model_parallel_size": 2}, {"tensor_model_parallel_size": decode_tp}
    )
    generation["refit_transport"] = "mcore"
    generation["disaggregation"]["num_decode_engines"] = num_decode
    generation["mcore_generation_config"].update(
        refit_backend="nccl", refit_execution_batch_bytes=None
    )
    return generation


@pytest.fixture
def arm_fleet(monkeypatch, arm) -> Iterator[tuple[_Env, MegatronDynamoGeneration]]:
    """A started fleet of one shape, one engine per fake node."""
    shape = _ARMS[arm]
    nodes = [f"10.0.1.{index}" for index in range(len(shape["widths"]))]
    arm_env = _Env(monkeypatch, nodes)
    generation = arm_env.started(
        generation_config=_native_refit_config(
            decode_tp=shape["decode_tp"], num_decode=shape["num_decode"]
        ),
        world_size=sum(shape["widths"]),
    )
    yield arm_env, generation
    arm_env.close()


def _offsets(widths: tuple[int, ...]) -> list[int]:
    """Each engine starts after the trainers and the engines before it."""
    return [_TRAIN_WORLD_SIZE + sum(widths[:index]) for index in range(len(widths))]


@pytest.mark.parametrize("arm", list(_ARMS))
def test_engine_rank_offsets_follow_each_engines_own_width(arm, arm_fleet):
    _, generation = arm_fleet
    widths = _ARMS[arm]["widths"]
    assert generation.shard_widths == widths
    assert generation.engine_rank_offsets(_TRAIN_WORLD_SIZE) == _offsets(widths)
    # The ranks the engines cover are exactly the refit group after the trainers.
    covered = [
        offset + rank
        for offset, width in zip(_offsets(widths), widths, strict=True)
        for rank in range(width)
    ]
    assert covered == list(range(_TRAIN_WORLD_SIZE, _TRAIN_WORLD_SIZE + sum(widths)))


@pytest.mark.parametrize("arm", list(_ARMS))
def test_native_refit_joins_and_receives_on_every_engine_at_its_offset(arm, arm_fleet):
    arm_env, generation = arm_fleet
    widths = _ARMS[arm]["widths"]
    world_size = _TRAIN_WORLD_SIZE + sum(widths)
    shorts = [engine.short for engine in arm_env.engines]
    assert generation.uses_native_refit
    # A pickled copy (the SingleController actor's) picks the same transport.
    assert pickle.loads(pickle.dumps(generation)).uses_native_refit

    # Nothing to prepare: the native refit moves Megatron shards, not HF tensors.
    assert generation.prepare_refit_info(None) is None
    assert arm_env.log == []

    futures = generation.init_collective(
        "10.0.0.9", 1234, world_size, train_world_size=_TRAIN_WORLD_SIZE
    )
    assert len(futures) == sum(widths)
    assert arm_env.log == [
        f"{short}.mcore_init(ws={world_size},off={offset},backend=nccl,batch=None)"
        for short, offset in zip(shorts, _offsets(widths), strict=True)
    ]
    arm_env.log.clear()

    futures = generation.update_weights_from_collective(None)
    assert len(futures) == sum(widths)
    assert arm_env.log == [f"{short}.swap(source=False)" for short in shorts]
    arm_env.log.clear()

    # The native transfer cannot be aborted; refuse a deadline before any
    # engine enters it.
    with pytest.raises(NotImplementedError, match="cannot enforce a refit deadline"):
        generation.update_weights_from_collective(5.0)
    assert arm_env.log == []


def test_packed_refit_stays_the_default_transport(env):
    generation = env.started()
    assert not generation.uses_native_refit


@pytest.mark.parametrize("arm", list(_ARMS))
def test_megatron_synchronizer_drives_the_native_refit_over_the_fleet(
    monkeypatch, arm, arm_fleet
):
    """The Megatron weight synchronizer's native path, end to end over the fakes."""
    from nemo_rl.weight_sync import megatron_weight_synchronizer

    arm_env, generation = arm_fleet
    monkeypatch.setattr(megatron_weight_synchronizer, "ray", arm_env.ray)
    widths = _ARMS[arm]["widths"]
    shorts = [engine.short for engine in arm_env.engines]

    policy = SimpleNamespace(
        init_calls=[],
        init_collective_mcore_generation=lambda *args, **kwargs: (
            policy.init_calls.append((args, kwargs)) or []
        ),
        swap_weights_via_reshard=lambda *, is_source: (
            arm_env.log.append(f"train.swap(source={is_source})") or []
        ),
    )
    train_cluster = SimpleNamespace(
        get_master_address_and_port=lambda: ("10.0.0.9", 1234),
        world_size=lambda: _TRAIN_WORLD_SIZE,
    )
    inference_cluster = SimpleNamespace(world_size=lambda: sum(widths))
    synchronizer = megatron_weight_synchronizer.MegatronWeightSynchronizer(
        policy,
        generation,
        colocated=False,
        train_cluster=train_cluster,
        inference_cluster=inference_cluster,
        refit_timeout_s=None,
    )
    world_size = _TRAIN_WORLD_SIZE + sum(widths)

    synchronizer.init_communicator()
    # The trainers take ranks 0 .. T-1 and build the same plan at the same time.
    assert policy.init_calls == [
        (
            ("10.0.0.9", 1234, world_size),
            dict(
                rank_offset=0,
                refit_execution_batch_bytes=None,
                refit_backend="nccl",
            ),
        )
    ]
    assert arm_env.log == [
        f"{short}.mcore_init(ws={world_size},off={offset},backend=nccl,batch=None)"
        for short, offset in zip(shorts, _offsets(widths), strict=True)
    ]
    arm_env.log.clear()

    synchronizer.sync_weights()
    expected = (
        # Every engine suspends in one wave, with no wait for prefill's
        # handoff pins.
        [f"{short}.suspend" for short in shorts]
        + [f"{short}.prepare_for_generation(['weights'])" for short in shorts]
        # Every engine is waiting to receive before the trainers send.
        + [f"{short}.swap(source=False)" for short in shorts]
        + ["train.swap(source=True)"]
        + [f"{short}.prepare_for_generation(['kv_cache'])" for short in shorts]
        # Every engine resumes in one wave, in record order.
        + [f"{short}.resume" for short in shorts]
    )
    # What follows is the first resume starting the engines' endpoints.
    assert arm_env.log[: len(expected)] == expected
    assert not any(".update" in entry or ".init(" in entry for entry in arm_env.log)
    assert not synchronizer.is_stale


def _log_waits(env: _Env, monkeypatch) -> None:
    """Put every ray.get in the refit log, next to the calls it waits on."""
    get = env.ray.get

    def logged_get(item, timeout=None):
        env.log.append("wait")
        return get(item, timeout=timeout)

    monkeypatch.setattr(env.ray, "get", logged_get)


def test_refit_sequence_suspends_every_engine_in_one_wave(env, monkeypatch):
    """The Megatron weight synchronizer's sequence, phase by phase."""
    generation = env.started()
    _log_waits(env, monkeypatch)
    generation._dynamo_fleet_ready = True  # the first resume's startup is covered above
    log = env.log
    generation.suspend_for_refit()
    # Every suspend is sent before the first wait: no engine waits on another.
    # The refit never waits for decode to pull the KV blocks prefill pins for
    # handoffs, so no engine's liveness is read.
    assert log == ["p0.suspend", "d0.suspend", "d1.suspend"] + ["wait"] * 3
    assert not any("is_alive" in engine.calls for engine in env.engines)
    log.clear()
    generation.prepare_for_generation(tags=["weights"])
    generation.prepare_for_generation(tags=["kv_cache"])
    assert log == [
        entry
        for tags in (["weights"], ["kv_cache"])
        for entry in [f"{name}.prepare_for_generation({tags!r})" for name in _NAMES]
        + ["wait"] * len(_NAMES)
    ]
    # No timeout_s: as GenerationInterface says, the waits have no deadline.
    assert env.ray.get_timeouts == [None] * (3 * len(_NAMES))
    log.clear()
    generation.resume_after_refit()
    # Every resume is sent before the first wait, too.
    assert log[: 2 * len(_NAMES)] == _RESUMED + ["wait"] * len(_NAMES)
    # No timeout_s: no deadline, as on MegatronGeneration.
    assert env.ray.get_timeouts and env.refit_timeouts() == []


def test_a_caller_timeout_bounds_every_wait_of_that_call(env):
    generation = env.started()
    generation._dynamo_fleet_ready = True  # the first resume's startup is covered above
    generation.suspend_for_refit(timeout_s=30.0)
    generation.prepare_for_generation(tags=["kv_cache"], timeout_s=20.0)
    generation.resume_after_refit(timeout_s=10.0)
    timeouts = env.ray.get_timeouts
    assert len(timeouts) == 3 * len(_NAMES)
    suspend, prepare, resume = (
        timeouts[i : i + len(_NAMES)] for i in range(0, len(timeouts), len(_NAMES))
    )
    # One deadline per call: each later engine gets what the earlier ones left.
    assert all(0 < t <= 30.0 for t in suspend) and suspend == sorted(suspend)[::-1]
    assert all(0 < t <= 20.0 for t in prepare)
    assert all(0 < t <= 10.0 for t in resume)


@pytest.mark.parametrize("engine", ["p0", "d1"], ids=["prefill", "decode"])
def test_any_suspend_failure_resumes_every_engine(env, engine):
    generation = env.started()
    env.engine(engine).faults["suspend_for_refit"] = ConnectionError("engine gone")
    with pytest.raises(ConnectionError, match="engine gone") as caught:
        generation.suspend_for_refit()
    instance_id = env.engine(engine).name
    assert f"failed on engine {instance_id}" in "".join(caught.value.__notes__)
    # Every engine was sent the suspend, so every engine is resumed, in record
    # order, as after a refit; with no timeout_s, without a deadline.
    assert [entry for entry in env.log if entry.endswith(".resume")] == _RESUMED
    assert env.refit_timeouts() == []


def test_a_hung_engine_call_times_out_and_the_engines_are_resumed(env, monkeypatch):
    generation = env.started()
    # A clock that moves only when a hung wait runs out, so the suspend has
    # used up its whole deadline by the time the restore starts.
    clock = [1000.0]
    monkeypatch.setattr(
        generation_module, "time", SimpleNamespace(monotonic=lambda: clock[0])
    )
    get = env.ray.get

    def get_that_waits_out(item, timeout=None):
        refs = item if isinstance(item, list) else [item]
        if any(isinstance(ref, _Ref) and ref.hang for ref in refs):
            clock[0] += timeout
        return get(item, timeout=timeout)

    monkeypatch.setattr(env.ray, "get", get_that_waits_out)
    env.engine("d0").faults["suspend_for_refit"] = "hang"
    with pytest.raises(
        RuntimeError, match="suspend_for_refit on Megatron engine decode-0"
    ) as caught:
        generation.suspend_for_refit(timeout_s=0.5)
    # Not a TimeoutError: the SingleController would take that for its own
    # refit budget and drop the engine's name.
    assert not isinstance(caught.value, TimeoutError)
    assert isinstance(caught.value.__cause__, GetTimeoutError)
    assert "suspend_for_refit failed on engine decode-0" in "".join(
        caught.value.__notes__
    )
    assert [entry for entry in env.log if entry.endswith(".resume")] == [
        f"{name}.resume" for name in _NAMES
    ]
    # The suspend and the restore after it share one deadline of timeout_s:
    # the restore gets only what the suspend left, never a fresh budget.
    timeouts = env.refit_timeouts()
    # p0's and d0's suspend waits (d0 times out), then one resume wait per engine.
    assert len(timeouts) == 2 + len(_NAMES)
    assert all(t <= 0.5 for t in timeouts)
    assert timeouts == sorted(timeouts)[::-1]


def test_workers_get_the_callers_remaining_time(env):
    """A stuck transition must give up on the worker too, or the resume queues behind it."""
    generation = env.started()
    generation.suspend_for_refit(timeout_s=30.0)
    generation.prepare_for_generation(tags=["kv_cache"], timeout_s=20.0)
    generation.resume_after_refit(timeout_s=10.0)
    generation.suspend_for_refit()
    for engine in env.engines:
        (suspend, prepare, resume, unbounded) = engine.worker_timeouts
        assert suspend[0] == "suspend_for_refit" and 0 < suspend[1] <= 30.0
        assert prepare[0] == "prepare_for_generation" and 0 < prepare[1] <= 20.0
        assert resume[0] == "resume_after_refit" and 0 < resume[1] <= 10.0
        # No caller timeout: the workers wait as long as the transition takes.
        assert unbounded == ("suspend_for_refit", None)


def test_the_restore_after_a_failed_suspend_runs_unbounded_on_the_workers(env):
    """This call stops waiting at the suspend's deadline; the workers finish the resume."""
    generation = env.started()
    env.engine("d0").faults["suspend_for_refit"] = "hang"
    with pytest.raises(RuntimeError, match="suspend_for_refit"):
        generation.suspend_for_refit(timeout_s=0.5)
    for engine in env.engines:
        assert engine.worker_timeouts[-1] == ("resume_after_refit", None)


def test_a_restore_after_a_timed_out_suspend_is_reported_when_unconfirmed(env):
    generation = env.started()
    env.engine("d0").faults["suspend_for_refit"] = "hang"
    env.engine("d0").faults["resume_after_refit"] = "hang"
    with pytest.raises(RuntimeError, match="suspend_for_refit") as caught:
        generation.suspend_for_refit(timeout_s=0.5)
    notes = "".join(caught.value.__notes__)
    assert "resuming engines after the failed suspend also failed" in notes
    assert "resume_after_refit on Megatron engine decode-0 did not finish" in notes


def test_a_dead_engine_still_raises_ray_actor_error(env):
    """The controller recovers from RayActorError, so its type is kept."""
    generation = env.started()
    env.engine("d1").faults["suspend_for_refit"] = RayActorError()
    with pytest.raises(RayActorError) as caught:
        generation.suspend_for_refit(timeout_s=5.0)
    assert "suspend_for_refit failed on engine decode-1" in "".join(
        caught.value.__notes__
    )


def test_failed_restore_is_reported_on_the_original_error(env):
    generation = env.started()
    env.engine("d0").faults["suspend_for_refit"] = ConnectionError("engine gone")
    env.engine("d0").faults["resume_after_refit"] = RuntimeError("still gone")
    with pytest.raises(ConnectionError) as caught:
        generation.suspend_for_refit()
    notes = "".join(caught.value.__notes__)
    assert "resuming engines after the failed suspend also failed" in notes
    assert "decode-0: resume_after_refit" in notes


def test_resume_attempts_every_engine_and_reports_all_failures(env):
    generation = env.started()
    env.engine("d0").faults["resume_after_refit"] = RuntimeError("stuck")
    with pytest.raises(RuntimeError, match="decode-0: resume_after_refit") as caught:
        generation.resume_after_refit()
    assert "decode-1" not in str(caught.value) and "prefill-0" not in str(caught.value)
    # The failure does not stop the other engines from resuming.
    assert [entry for entry in env.log if entry.endswith(".resume")] == _RESUMED


def _native(refit_backend: str, prefill_tp: int = 2) -> dict:
    """A config whose engines refit through Megatron-Core's native path."""
    generation = _with_layout({"tensor_model_parallel_size": prefill_tp})
    generation["refit_transport"] = "mcore"
    generation["mcore_generation_config"]["refit_backend"] = refit_backend
    generation["mcore_generation_config"]["refit_execution_batch_bytes"] = None
    return generation


@pytest.mark.parametrize("refit_backend", ["gloo", "nccl"])
@pytest.mark.parametrize("prefill_tp", [2, 4], ids=["uniform", "mixed"])
def test_native_refit_fans_out_with_rank_offsets(env, prefill_tp, refit_backend):
    generation = env.started(
        generation_config=_native(refit_backend, prefill_tp), world_size=prefill_tp + 4
    )
    assert generation.uses_native_refit
    world_size = 8 + prefill_tp + 4
    prefixes = (0, prefill_tp, prefill_tp + 2)

    # No HF conversion tasks on the native path: nothing reaches an engine.
    assert generation.prepare_refit_info(None) is None
    assert env.log == []

    futures = generation.init_collective(
        "10.0.0.9", 1234, world_size, train_world_size=8
    )
    futures += generation.update_weights_from_collective()
    # One future per rank of every engine, for the init and for the swap.
    assert len(futures) == 2 * (prefill_tp + 4)
    assert env.log == [
        f"{name}.mcore_init(ws={world_size},off={8 + prefix},"
        f"backend={refit_backend},batch=None)"
        for name, prefix in zip(_NAMES, prefixes, strict=True)
    ] + [f"{name}.swap(source=False)" for name in _NAMES]

    # The native transfer cannot be aborted: a deadline is refused before any
    # engine is entered.
    env.log.clear()
    with pytest.raises(NotImplementedError, match="cannot enforce a refit deadline"):
        generation.update_weights_from_collective(refit_timeout_s=5.0)
    assert env.log == []


def test_rank_offsets_continue_across_replicas(env):
    """A second replica's engines start after the first replica's, not at the trainers."""
    env.nodes = ["10.0.0.1"] * 3 + ["10.0.0.2"] * 3
    generation = env.started(
        generation_config=_with_layout({"tensor_model_parallel_size": 4}),
        world_size=16,
    )
    assert generation.shard_widths == (4, 2, 2, 4, 2, 2)
    assert generation.engine_rank_offsets(8) == [8, 12, 14, 16, 20, 22]
    # The offsets tile the generation block with no gap or overlap.
    offsets = generation.engine_rank_offsets(8)
    ends = [o + w for o, w in zip(offsets, generation.shard_widths, strict=True)]
    assert offsets[1:] == ends[:-1] and ends[-1] == 8 + 16


def test_frontend_failure_is_generation_unavailable(env, monkeypatch):
    from nemo_rl.experience.failures import GenerationUnavailable
    from nemo_rl.models.generation.dynamo import rollout_client

    generation = env.started(generation_config=_serving_config())

    async def fake_post(url, payload, timeout_s):
        return {"status": "error", "http_status": 503}

    async def no_sleep(_):
        return None

    monkeypatch.setattr(rollout_client, "_post_json", fake_post)
    monkeypatch.setattr(rollout_client.asyncio, "sleep", no_sleep)
    data = BatchedDataDict(
        {"input_ids": torch.tensor([[1, 2, 3]]), "input_lengths": torch.tensor([3])}
    )

    async def collect():
        return [item async for item in generation.generate_async(data)]

    # Retried transport failures are infrastructure, not a bad prompt.
    with pytest.raises(GenerationUnavailable, match="HTTP 503"):
        asyncio.run(collect())


def test_refit_membership_must_be_every_engine(env):
    generation = env.started()
    generation.set_refit_membership(
        desired_membership(
            absent_shards=[], dp_size=3, total_gen_workers=6, train_world_size=8
        )
    )
    with pytest.raises(NotImplementedError, match=r"fixed fleet.*got \[0, 2\]"):
        generation.set_refit_membership(
            desired_membership(
                absent_shards=[1], dp_size=3, total_gen_workers=6, train_world_size=8
            )
        )


# ---------------------------------------------------------------------------
# Rollouts
# ---------------------------------------------------------------------------


def test_rollouts_go_through_the_frontend(env, monkeypatch):
    generation = env.started(generation_config=_serving_config())
    requests: list[tuple[str, dict[str, Any], Any]] = []

    async def fake_post(url, payload, timeout_s):
        requests.append((url, payload, timeout_s))
        return {
            "choices": [
                {"finish_reason": "stop", "logprobs": {"token_logprobs": [-0.5]}}
            ],
            "nvext": {"completion_token_ids": [8]},
        }

    from nemo_rl.models.generation.dynamo import rollout_client

    monkeypatch.setattr(rollout_client, "_post_json", fake_post)
    data = BatchedDataDict(
        {"input_ids": torch.tensor([[1, 2, 3, 0]]), "input_lengths": torch.tensor([3])}
    )
    with pytest.raises(NotImplementedError, match="generate_async"):
        generation.generate(data)

    async def collect():
        return [item async for item in generation.generate_async(data)]

    # Each batch goes to one of the frontends, picked at random.
    picks = iter(["http://10.0.0.2:1313/v1"])
    monkeypatch.setattr(
        generation_module.random,
        "choice",
        lambda urls: (
            urls == ("http://10.0.0.1:1313/v1", "http://10.0.0.2:1313/v1")
            and next(picks)
        ),
    )
    ((index, output),) = asyncio.run(collect())
    assert index == 0
    assert output["output_ids"].tolist() == [[1, 2, 3, 8]]
    assert output["gen_leader_worker_idx"] == [0]
    assert requests[0][0] == "http://10.0.0.2:1313/v1/completions"
    assert requests[0][2] is None, "request_timeout_s defaults to no deadline"
    assert generation.get_inference_world_size() == 6


def _master_config(
    *,
    megatron_trainer: bool = True,
    recompute_kv_cache: bool = False,
    data_plane: dict[str, Any] | None = None,
    gym: bool = False,
    is_vlm: bool = False,
    token_capture: bool = False,
    generation_overrides: dict[str, Any] | None = None,
) -> SimpleNamespace:
    generation = _serving_config(**(generation_overrides or {}))
    return SimpleNamespace(
        async_rl=SimpleNamespace(
            generation_fleet_health=SimpleNamespace(
                enabled=False, refit_timeout_s=None
            ),
            recompute_kv_cache_after_weight_updates=recompute_kv_cache,
        ),
        data_plane=data_plane or {"backend": "simple"},
        env={"should_use_nemo_gym": gym},
        token_capture=SimpleNamespace(enabled=token_capture),
        policy={
            "megatron_cfg": {"enabled": megatron_trainer},
            "is_vlm": is_vlm,
            "generation": generation,
        },
    )


_MOONCAKE_UNITS = {"storage_unit_segment_size": 1 << 30}
_STORAGE_ON_INFERENCE = "must not include the 'inference'"


@pytest.mark.parametrize(
    ("settings", "match"),
    [
        pytest.param({}, None, id="accepted"),
        pytest.param(
            {"megatron_trainer": False}, "requires the Megatron trainer", id="trainer"
        ),
        # The engines keep their caches (persist), so the recompute flag must be off.
        pytest.param(
            {"recompute_kv_cache": True}, "kv_cache_management_mode='persist'", id="kv"
        ),
        pytest.param({"gym": True}, "expose_http_server=true", id="gym"),
        pytest.param({"is_vlm": True}, "text prompts only", id="vlm"),
        pytest.param(
            {"generation_overrides": {"colocated": {"enabled": True}}},
            "colocated.enabled must be false",
            id="colocated",
        ),
        # Storage units placed on ``inference`` would reserve the engines' GPUs.
        pytest.param(
            {"data_plane": {"backend": "simple", "simple": {"num_storage_units": 2}}},
            None,
            id="simple_placement_null",
        ),
        pytest.param(
            {
                "data_plane": {
                    "backend": "simple",
                    "simple": {"num_storage_units": 2, "storage_unit_placement": "all"},
                }
            },
            _STORAGE_ON_INFERENCE,
            id="simple_all",
        ),
        pytest.param(
            {"data_plane": {"backend": "mooncake_cpu", "mooncake_cpu": {}}},
            None,
            id="mooncake_units_off",
        ),
        pytest.param(
            {
                "data_plane": {
                    "backend": "mooncake_cpu",
                    "mooncake_cpu": _MOONCAKE_UNITS,
                }
            },
            _STORAGE_ON_INFERENCE,
            id="mooncake_all",
        ),
        pytest.param(
            {
                "data_plane": {
                    "backend": "mooncake_cpu",
                    "mooncake_cpu": {
                        **_MOONCAKE_UNITS,
                        "storage_unit_placement": ["inference"],
                    },
                }
            },
            _STORAGE_ON_INFERENCE,
            id="mooncake_inference",
        ),
        pytest.param(
            {
                "data_plane": {
                    "backend": "mooncake_cpu",
                    "mooncake_cpu": {
                        **_MOONCAKE_UNITS,
                        "storage_unit_placement": ["train"],
                    },
                }
            },
            None,
            id="mooncake_train",
        ),
    ],
)
def test_validate_settings(settings, match) -> None:
    master_config = _master_config(**settings)
    if match is None:
        MegatronDynamoGeneration.validate_settings(master_config)  # type: ignore[arg-type]
    else:
        with pytest.raises((ValueError, NotImplementedError), match=match):
            MegatronDynamoGeneration.validate_settings(master_config)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("set_key", "match"),
    [
        pytest.param(
            lambda policy: policy["generation"].update(ignore_eos=True),
            "ignore_eos must be false",
            id="ignore_eos",
        ),
        pytest.param(
            lambda policy: policy.update(router_replay={"enabled": True}),
            "needs env.should_use_nemo_gym=true",
            id="router_replay_without_gym",
        ),
        pytest.param(
            lambda policy: policy.update(quant_cfg={}),
            "quant_cfg must be unset",
            id="quant_cfg",
        ),
    ],
)
def test_validate_settings_refuses_policy_features(set_key, match) -> None:
    master_config = _master_config()
    set_key(master_config.policy)
    with pytest.raises(ValueError, match=match):
        MegatronDynamoGeneration.validate_settings(master_config)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("layout", "match"),
    [
        pytest.param({}, None, id="accepted"),
        pytest.param(
            {"decode_engine": {"pipeline_model_parallel_size": 2}},
            "pipeline_model_parallel_size=1 for the decode engines; got 2",
            id="decode_pp2",
        ),
        pytest.param(
            {"pipeline_model_parallel_size": 2},
            "pipeline_model_parallel_size=1 for the prefill engines; got 2",
            id="shared_pp2",
        ),
    ],
)
def test_validate_settings_router_replay_with_gym(layout, match) -> None:
    """Gym calls carry routes through the handoff, on single-stage engines only."""
    master_config = _master_config(gym=True, token_capture=True)
    master_config.policy["router_replay"] = {"enabled": True}
    master_config.policy["megatron_cfg"]["pipeline_model_parallel_size"] = 1
    mcore = master_config.policy["generation"]["mcore_generation_config"]
    mcore.update(expose_http_server=True, **layout)
    if match is None:
        MegatronDynamoGeneration.validate_settings(master_config)  # type: ignore[arg-type]
    else:
        with pytest.raises(ValueError, match=match):
            MegatronDynamoGeneration.validate_settings(master_config)  # type: ignore[arg-type]


@pytest.mark.parametrize("token_capture", [False, True])
def test_validate_settings_accepts_gym_through_the_frontend(token_capture) -> None:
    # A Gym config exposes chat; the frontend's chat engine serves it, and
    # the decode engines stage captured calls.
    master_config = _master_config(gym=True, token_capture=token_capture)
    master_config.policy["generation"]["mcore_generation_config"][
        "expose_http_server"
    ] = True
    MegatronDynamoGeneration.validate_settings(master_config)  # type: ignore[arg-type]
