# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

import logging
import os
import sys
import types

import pytest
import ray

from nemo_rl.distributed.batched_data_dict import SlicedDataDict
from nemo_rl.distributed.named_sharding import NamedSharding
from nemo_rl.distributed.ray_actor_environment_registry import (
    ACTOR_ENVIRONMENT_REGISTRY,
    PY_EXECUTABLES,
)
from nemo_rl.distributed.virtual_cluster import RayVirtualCluster
from nemo_rl.distributed.worker_groups import (
    RayWorkerBuilder,
    RayWorkerGroup,
    _check_dp_leader_worker_indices,
    _get_initializer_env_vars,
    _merge_process_environment,
)


def test_dp_leaders_may_be_an_ascending_subset_of_the_group_leaders():
    # A disaggregated replica routes through its first engine only.
    _check_dp_leader_worker_indices([0, 6], tied_group_leaders=[0, 2, 4, 6, 8])


@pytest.mark.parametrize(
    "requested",
    [[0, 3], [6, 0]],
    ids=["not-a-group-leader", "out-of-order"],
)
def test_dp_leaders_outside_the_group_leaders_are_rejected(requested):
    with pytest.raises(ValueError, match="ascending subset"):
        _check_dp_leader_worker_indices(requested, tied_group_leaders=[0, 2, 4, 6])


def test_merge_process_environment_does_not_mutate_caller_mapping(monkeypatch):
    # Regression for #3384: the caller's dict is a live reference into the
    # master config, which CheckpointManager later writes to config.yaml.
    monkeypatch.setenv("NRL_TEST_SECRET", "sk-must-not-leak")
    env_vars = {"FOO": "bar"}

    merged = _merge_process_environment(env_vars)

    assert env_vars == {"FOO": "bar"}
    assert merged is not env_vars
    assert merged["FOO"] == "bar"
    assert merged["NRL_TEST_SECRET"] == "sk-must-not-leak"


def test_merge_process_environment_prefers_explicit_entries(monkeypatch):
    monkeypatch.setenv("NRL_TEST_SHARED", "from-process")

    merged = _merge_process_environment({"NRL_TEST_SHARED": "from-config"})

    assert merged["NRL_TEST_SHARED"] == "from-config"


def test_initializer_env_adds_hf_modules_cache_to_pythonpath(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/driver/pythonpath")

    result = _get_initializer_env_vars({"HF_MODULES_CACHE": "/hf/modules"})

    assert result["HF_MODULES_CACHE"] == "/hf/modules"
    assert result["PYTHONPATH"].split(os.pathsep) == [
        "/hf/modules",
        "/driver/pythonpath",
    ]


def test_initializer_env_does_not_duplicate_hf_modules_cache(monkeypatch):
    monkeypatch.setenv("HF_MODULES_CACHE", "/hf/modules")
    monkeypatch.setenv("PYTHONPATH", f"/project{os.pathsep}/hf/modules")

    result = _get_initializer_env_vars({})

    assert result["PYTHONPATH"] == f"/project{os.pathsep}/hf/modules"


@ray.remote
class MyTestActor:
    def __init__(self, *args, **kwargs):
        self.init_args = args
        self.init_kwargs = kwargs
        self.configured_gpus_in_init = kwargs.get("configured_gpus", "not_set")
        self.bundle_indices_seen_in_init = kwargs.get(
            "bundle_indices_seen_in_init", "not_set"
        )
        self.env_vars = dict(os.environ)
        self.pid = os.getpid()
        self.stored_data = None
        self.stored_args = None
        self.stored_kwargs = None
        self.call_count = 0

    def get_pid(self):
        return self.pid

    def get_init_args_kwargs(self):
        return self.init_args, self.init_kwargs

    def get_env_var(self, var_name):
        return self.env_vars.get(var_name)

    def echo(self, x):
        return f"Actor {self.pid} echoes: {x}"

    def get_rank_world_size_node_rank_local_rank(self):
        return (
            self.env_vars.get("RANK"),
            self.env_vars.get("WORLD_SIZE"),
            self.env_vars.get("NODE_RANK"),
            self.env_vars.get("LOCAL_RANK"),
        )

    def get_master_addr_port(self):
        return self.env_vars.get("MASTER_ADDR"), self.env_vars.get("MASTER_PORT")

    def check_configured_worker_effect(self):
        return (
            self.configured_gpus_in_init,
            self.bundle_indices_seen_in_init,
            self.env_vars.get("CONFIGURED_WORKER_CALLED"),
        )

    def get_actual_python_executable_path(self):
        return sys.executable

    def record_call(self, data=None, *args, **kwargs):
        self.stored_data = data
        self.stored_args = args
        self.stored_kwargs = kwargs
        self.call_count += 1
        return f"Actor {self.pid} called with data: {data}, args: {args}, kwargs: {kwargs}, call_count: {self.call_count}, my_rank: {self.env_vars.get('RANK')}"

    def get_recorded_data(self):
        return self.stored_data, self.stored_args, self.stored_kwargs, self.call_count

    def reset_call_records(self):
        self.stored_data = None
        self.stored_args = None
        self.stored_kwargs = None
        self.call_count = 0

    @staticmethod
    def configure_worker(num_gpus, bundle_indices, num_gpus_per_node=None):
        init_kwargs_update = {
            "configured_gpus": num_gpus,
            "bundle_indices_seen_in_init": bundle_indices is not None,
        }
        resources = {"num_gpus": num_gpus}
        env_vars_update = {"CONFIGURED_WORKER_CALLED": "1"}
        return resources, env_vars_update, init_kwargs_update, {}


@ray.remote(
    runtime_env={
        "env_vars": {
            "TEST_VAR_1": "ray_remote_runtime_value",
            "TEST_VAR_3": "ray_remote_runtime_value",
            "RAY_REMOTE_VAR": "ray_remote_only",
        }
    }
)
class PrecedenceActor:
    """Actor with configure_worker method that sets environment variables."""

    _default_options = {}

    def __init__(self, *args, **kwargs):
        self.init_args = args
        self.init_kwargs = kwargs
        self.env_vars = dict(os.environ)

    def get_env_var(self, var_name):
        return self.env_vars.get(var_name)

    def get_all_env_vars(self):
        return dict(self.env_vars)

    @classmethod
    def configure_worker(cls, num_gpus, bundle_indices=None, num_gpus_per_node=None):
        return (
            {"num_gpus": num_gpus},  # resources
            {
                "TEST_VAR_1": "configure_worker_value",
                "WORKER_VAR": "worker_only",
            },  # env_vars
            {},  # init_kwargs
            {},  # runtime_env_overrides
        )


MY_TEST_ACTOR_FQN = f"{MyTestActor.__module__}.MyTestActor"


@ray.remote(
    num_gpus=1,
    runtime_env={"nsight": {"t": "cuda,cudnn,cublas", "cuda-memory-usage": "true"}},
)
class NsightDummyActor:
    def __init__(self):
        self.initialized = True
        # Store environment info that we can check later
        self.env_vars = dict(os.environ)

    def get_status(self):
        return "ready"

    def get_env_var(self, var_name):
        return self.env_vars.get(var_name)

    def check_nsight_config(self):
        """Check if nsight profiling environment is properly configured."""
        # Check if we're running under nsys (which would be the case if nsight was applied)
        # The nsight configuration should result in the process being run with nsys profiler
        return {
            "has_nsight_env": "NSYS_RECIPE_ENABLED" in self.env_vars,
            "nsys_recipe": self.env_vars.get("NSYS_RECIPE_ENABLED", ""),
            "all_env_keys": list(self.env_vars.keys()),
        }


@pytest.fixture
def register_test_actor(request):
    # Default to PY_EXECUTABLES.SYSTEM if no param is given
    py_exec_to_register = getattr(request, "param", PY_EXECUTABLES.SYSTEM)
    original_registry_value = ACTOR_ENVIRONMENT_REGISTRY.get(MY_TEST_ACTOR_FQN)
    ACTOR_ENVIRONMENT_REGISTRY[MY_TEST_ACTOR_FQN] = py_exec_to_register

    yield MY_TEST_ACTOR_FQN  # Provide the FQN to the test

    # Clean up: revert ACTOR_ENVIRONMENT_REGISTRY to its original state for this FQN
    if MY_TEST_ACTOR_FQN in ACTOR_ENVIRONMENT_REGISTRY:  # Check if key still exists
        if original_registry_value is None:
            del ACTOR_ENVIRONMENT_REGISTRY[MY_TEST_ACTOR_FQN]
        else:
            ACTOR_ENVIRONMENT_REGISTRY[MY_TEST_ACTOR_FQN] = original_registry_value


# Create fixtures for each actor class
@pytest.fixture
def register_precedence_actor(request):
    """Fixture for ConfigureWorkerActor."""
    # Default to PY_EXECUTABLES.SYSTEM if no param is given
    py_exec_to_register = getattr(request, "param", PY_EXECUTABLES.SYSTEM)
    actor_fqn = f"{PrecedenceActor.__module__}.PrecedenceActor"

    original_registry_value = ACTOR_ENVIRONMENT_REGISTRY.get(actor_fqn)
    ACTOR_ENVIRONMENT_REGISTRY[actor_fqn] = py_exec_to_register

    yield actor_fqn  # Provide the FQN to the test

    # Clean up: revert ACTOR_ENVIRONMENT_REGISTRY to its original state for this FQN
    if actor_fqn in ACTOR_ENVIRONMENT_REGISTRY:  # Check if key still exists
        if original_registry_value is None:
            del ACTOR_ENVIRONMENT_REGISTRY[actor_fqn]
        else:
            ACTOR_ENVIRONMENT_REGISTRY[actor_fqn] = original_registry_value


@pytest.fixture
def virtual_cluster():
    # 1 node, 2 CPU bundles. use_gpus=False means num_gpus passed to workers will be 0.
    # bundle_ct_per_node_list=[2] means 1 node with 2 bundles.
    # Since use_gpus=False, these are CPU bundles.
    # master_port_retries is not an explicit arg, it's handled by env var NRL_VIRTUAL_CLUSTER_MAX_RETRIES internally for pg retries.
    # The test's master_port_retries=3 was an assumption, RayVirtualCluster doesn't take it.
    cluster = RayVirtualCluster(bundle_ct_per_node_list=[2], use_gpus=False)
    yield cluster
    cluster.shutdown()


@pytest.fixture
def virtual_cluster_4_bundles():
    # 2 nodes, 2 CPU bundles each. use_gpus=False.
    cluster = RayVirtualCluster(bundle_ct_per_node_list=[2, 2], use_gpus=False)
    yield cluster
    cluster.shutdown()


@pytest.fixture
def worker_group_1d_sharding(register_test_actor, virtual_cluster):
    actor_fqn = register_test_actor
    builder = RayWorkerBuilder(actor_fqn)
    # virtual_cluster has 1 node, 2 bundles. Sharding will be across these 2 bundles.
    sharding = NamedSharding(layout=[0, 1], names=["data"])
    worker_group = RayWorkerGroup(
        cluster=virtual_cluster,
        remote_worker_builder=builder,
        workers_per_node=None,  # Should create 2 workers, one per bundle
        sharding_annotations=sharding,
    )
    yield worker_group
    worker_group.shutdown(force=True)


@pytest.fixture
def worker_group_2d_sharding(register_test_actor, virtual_cluster_4_bundles):
    actor_fqn = register_test_actor
    builder = RayWorkerBuilder(actor_fqn)
    # virtual_cluster_4_bundles has 2 nodes, 2 bundles each (4 total bundles).
    # Layout: dp=2, tp=2. Ranks 0,1 on node 0; Ranks 2,3 on node 1.
    sharding = NamedSharding(layout=[[0, 1], [2, 3]], names=["dp", "tp"])
    worker_group = RayWorkerGroup(
        cluster=virtual_cluster_4_bundles,
        remote_worker_builder=builder,
        workers_per_node=None,  # Should create 4 workers, one per bundle
        sharding_annotations=sharding,
    )
    yield worker_group
    worker_group.shutdown(force=True)


def test_basic_worker_creation_and_method_calls(register_test_actor, virtual_cluster):
    actor_fqn = register_test_actor
    builder = RayWorkerBuilder(actor_fqn)

    # workers_per_node=None should default to one worker per bundle in the cluster (2 bundles = 2 workers)
    worker_group = RayWorkerGroup(
        cluster=virtual_cluster, remote_worker_builder=builder, workers_per_node=None
    )

    assert len(worker_group.workers) == 2, "Should create a worker for each bundle"

    messages = [f"hello from test {i}" for i in range(2)]
    futures = [
        worker.echo.remote(messages[i]) for i, worker in enumerate(worker_group.workers)
    ]
    results = ray.get(futures)

    pids = ray.get([w.get_pid.remote() for w in worker_group.workers])
    assert pids[0] != pids[1], "Actors should be in different processes"

    for i, result in enumerate(results):
        assert f"Actor {pids[i]} echoes: {messages[i]}" == result

    worker_group.shutdown(force=True)


def test_initializer_pool_is_per_node_single_node(worker_group_1d_sharding):
    """One IsolatedWorkerInitializer is pooled per node (pg_idx), not per worker.

    The 1d fixture places 2 workers on a single node, so the pool holds a
    single initializer even though there are 2 workers.
    """
    worker_group = worker_group_1d_sharding
    assert len(worker_group.workers) == 2
    assert len(worker_group._initializer_pool) == 1
    assert set(worker_group._initializer_pool.keys()) == {0}


def test_initializer_pool_is_per_node_multi_node(worker_group_2d_sharding):
    """The pool holds one initializer per unique pg_idx across multiple nodes.

    The 2d fixture spans 2 nodes with 4 workers total, so the pool holds 2
    initializers — a per-node count, not the per-worker count of 4.
    """
    worker_group = worker_group_2d_sharding
    assert len(worker_group.workers) == 4
    assert len(worker_group._initializer_pool) == 2
    assert set(worker_group._initializer_pool.keys()) == {0, 1}


def test_shutdown_clears_initializer_pool(
    register_test_actor, virtual_cluster_4_bundles
):
    """shutdown() kills the pooled initializers and clears the pool."""
    builder = RayWorkerBuilder(register_test_actor)
    sharding = NamedSharding(layout=[[0, 1], [2, 3]], names=["dp", "tp"])
    worker_group = RayWorkerGroup(
        cluster=virtual_cluster_4_bundles,
        remote_worker_builder=builder,
        workers_per_node=None,
        sharding_annotations=sharding,
    )
    assert len(worker_group._initializer_pool) == 2

    assert worker_group.shutdown(force=True) is True
    assert worker_group._initializer_pool == {}


class _RecordingMethod:
    """Stands in for an actor method; any call is recorded, then rejected."""

    def __init__(self, calls: list[str], name: str):
        self._calls = calls
        self._name = name

    def remote(self, *args, **kwargs):
        self._calls.append(self._name)
        raise AssertionError(f"{self._name}.remote() was called while Ray was down")


@pytest.mark.parametrize("force", [False, True], ids=["graceful", "force"])
def test_shutdown_makes_no_ray_call_once_ray_is_down(monkeypatch, force):
    """Once Ray is down, shutdown() makes no Ray call: each would auto-reinitialize Ray (#4138)."""
    calls: list[str] = []
    group = object.__new__(RayWorkerGroup)
    group._workers = [
        types.SimpleNamespace(shutdown=_RecordingMethod(calls, f"worker{i}.shutdown"))
        for i in range(2)
    ]
    group._worker_metadata = [{}, {}]
    group._initializer_pool = {0: "initializer"}
    group.sharding_annotations = types.SimpleNamespace(
        names=[], get_worker_coords=lambda worker_idx: {}
    )
    group.name_prefix = "lm_policy"

    def _no_ray(name):
        def _reject(*args, **kwargs):
            calls.append(f"ray.{name}")
            raise AssertionError(f"ray.{name}() was called while Ray was down")

        return _reject

    monkeypatch.setattr(ray, "is_initialized", lambda: False)
    for name in ("init", "get", "kill", "put", "wait"):
        monkeypatch.setattr(ray, name, _no_ray(name))
    forgotten: list[str] = []
    monkeypatch.setattr(
        "nemo_rl.distributed.worker_groups.forget_worker_group_nodes",
        forgotten.append,
    )

    assert group.shutdown(cleanup_method="shutdown", force=force) is True

    assert calls == []
    assert group._workers == []
    assert group._worker_metadata == []
    assert group._initializer_pool == {}
    assert forgotten == ["lm_policy"]
    # Idempotent: a second call (e.g. an explicit shutdown, then __del__) is a no-op.
    assert group.shutdown(cleanup_method="shutdown", force=force) is True
    assert calls == []


def test_actor_initialization_with_args_kwargs(register_test_actor, virtual_cluster):
    actor_fqn = register_test_actor
    init_args = ("arg1", 123)
    original_init_kwargs = {"kwarg1": "value1", "kwarg2": 456}

    builder = RayWorkerBuilder(actor_fqn, *init_args, **original_init_kwargs)
    # For this test (1 worker, use_gpus=False):
    # num_gpus passed to configure_worker will be 0.
    # bundle_indices will be non-None (e.g., (0, [0])).
    # So, configure_worker adds: {"configured_gpus": 0, "bundle_indices_seen_in_init": True}
    expected_kwargs_from_configure = {
        "configured_gpus": 0,
        "bundle_indices_seen_in_init": True,
    }

    worker_group = RayWorkerGroup(
        cluster=virtual_cluster, remote_worker_builder=builder, workers_per_node=1
    )

    assert len(worker_group.workers) == 1
    worker = worker_group.workers[0]

    ret_args, ret_kwargs = ray.get(worker.get_init_args_kwargs.remote())

    assert ret_args == init_args  # *args are received as a tuple

    # Construct the full expected kwargs dictionary
    expected_final_kwargs = original_init_kwargs.copy()
    expected_final_kwargs.update(expected_kwargs_from_configure)

    assert ret_kwargs == expected_final_kwargs

    worker_group.shutdown(force=True)


def test_environment_variables_setup(register_test_actor, virtual_cluster):
    actor_fqn = register_test_actor
    builder = RayWorkerBuilder(actor_fqn)
    # This will create 2 workers on node 0, with local ranks 0 and 1
    worker_group = RayWorkerGroup(
        cluster=virtual_cluster, remote_worker_builder=builder, workers_per_node=2
    )

    assert len(worker_group.workers) == 2
    world_size = str(len(worker_group.workers))  # "2"

    futures = [
        w.get_rank_world_size_node_rank_local_rank.remote()
        for w in worker_group.workers
    ]
    results = ray.get(futures)

    # Get the master address and port that the worker group used for configuration
    expected_master_addr = worker_group.master_address
    expected_master_port = str(worker_group.master_port)

    for i, worker_results in enumerate(results):
        rank, ws, node_rank, local_rank = worker_results
        assert rank == str(i)
        assert ws == world_size
        assert node_rank == "0"  # Only one node in this cluster
        assert local_rank == str(i)  # Corresponds to bundle_idx

        m_addr, m_port = ray.get(worker_group.workers[i].get_master_addr_port.remote())
        assert m_addr == expected_master_addr
        assert m_port == expected_master_port

    worker_group.shutdown(force=True)


def test_custom_environment_variables(register_test_actor, virtual_cluster):
    """Test that custom environment variables passed through env_vars are correctly set in workers."""
    actor_fqn = register_test_actor
    builder = RayWorkerBuilder(actor_fqn)

    # Define custom environment variables to pass to workers
    custom_env_vars = {
        "CUSTOM_VAR_1": "test_value_1",
        "CUSTOM_VAR_2": "test_value_2",
        "NEMO_TEST_ENV": "nemo_test_value",
        "DUMMY_TEST_VAR": "/custom/test/path",
    }

    # Create worker group with custom environment variables
    worker_group = RayWorkerGroup(
        cluster=virtual_cluster,
        remote_worker_builder=builder,
        workers_per_node=2,
        env_vars=custom_env_vars,
    )

    assert len(worker_group.workers) == 2
    # The caller's dict must not absorb the launcher's os.environ (#3384).
    assert custom_env_vars == {
        "CUSTOM_VAR_1": "test_value_1",
        "CUSTOM_VAR_2": "test_value_2",
        "NEMO_TEST_ENV": "nemo_test_value",
        "DUMMY_TEST_VAR": "/custom/test/path",
    }

    # Check that all workers have the custom environment variables set
    for i, worker in enumerate(worker_group.workers):
        # Check each custom environment variable
        for var_name, expected_value in custom_env_vars.items():
            actual_value = ray.get(worker.get_env_var.remote(var_name))
            assert actual_value == expected_value, (
                f"Worker {i}: Expected {var_name}={expected_value}, got {actual_value}"
            )

        # Also verify that the standard distributed environment variables are still set
        rank, ws, node_rank, local_rank = ray.get(
            worker.get_rank_world_size_node_rank_local_rank.remote()
        )
        assert rank == str(i)
        assert ws == "2"
        assert node_rank == "0"
        assert local_rank == str(i)

    worker_group.shutdown(force=True)


def test_custom_environment_variables_override_existing(
    register_test_actor, virtual_cluster
):
    """Test that custom environment variables can override existing environment variables."""
    actor_fqn = register_test_actor
    builder = RayWorkerBuilder(actor_fqn)

    # Set an environment variable in the current process
    os.environ["DUMMY_PYTHONPATH"] = "/original/python/path"

    # Define custom environment variables that override existing ones
    custom_env_vars = {
        "DUMMY_PYTHONPATH": "/overridden/python/path",
        "CUSTOM_OVERRIDE": "overridden_value",
    }

    # Create worker group with custom environment variables
    worker_group = RayWorkerGroup(
        cluster=virtual_cluster,
        remote_worker_builder=builder,
        workers_per_node=1,
        env_vars=custom_env_vars,
    )

    assert len(worker_group.workers) == 1
    worker = worker_group.workers[0]

    # Check that the custom environment variable overrides the original
    pythonpath_value = ray.get(worker.get_env_var.remote("DUMMY_PYTHONPATH"))
    assert pythonpath_value == "/overridden/python/path", (
        f"Expected DUMMY_PYTHONPATH to be overridden, got {pythonpath_value}"
    )

    # Check that the new custom variable is set
    custom_value = ray.get(worker.get_env_var.remote("CUSTOM_OVERRIDE"))
    assert custom_value == "overridden_value", (
        f"Expected CUSTOM_OVERRIDE=overridden_value, got {custom_value}"
    )

    worker_group.shutdown(force=True)


def test_excluded_driver_environment_variables_are_not_forwarded(
    register_test_actor, virtual_cluster, monkeypatch
):
    """Test that NRL_WORKER_ENV_EXCLUDE drops both driver values and explicit env_vars."""
    monkeypatch.setenv("DUMMY_DRIVER_ONLY", "driver_value")
    monkeypatch.setenv("DUMMY_EXPLICIT", "driver_value")
    monkeypatch.setenv("NRL_WORKER_ENV_EXCLUDE", "DUMMY_DRIVER_ONLY,DUMMY_EXPLICIT")

    worker_group = RayWorkerGroup(
        cluster=virtual_cluster,
        remote_worker_builder=RayWorkerBuilder(register_test_actor),
        workers_per_node=1,
        env_vars={"DUMMY_EXPLICIT": "explicit_value"},
    )
    worker = worker_group.workers[0]

    assert ray.get(worker.get_env_var.remote("DUMMY_DRIVER_ONLY")) is None
    assert ray.get(worker.get_env_var.remote("DUMMY_EXPLICIT")) is None

    worker_group.shutdown(force=True)


def test_configure_worker_interaction(register_test_actor, virtual_cluster):
    actor_fqn = register_test_actor
    builder = RayWorkerBuilder(actor_fqn)
    # Creates 1 worker. virtual_cluster has use_gpus=False, so num_gpus=0 to builder call.
    worker_group = RayWorkerGroup(
        cluster=virtual_cluster, remote_worker_builder=builder, workers_per_node=1
    )

    assert len(worker_group.workers) == 1
    worker = worker_group.workers[0]

    # MyTestActor.configure_worker receives num_gpus=0 from RayWorkerBuilder
    # (since cluster.use_gpus=False, RayWorkerGroup passes num_gpus=0)
    # bundle_indices for a single worker not in a TP group (local_rank=0) will be (node_idx, [local_bundle_idx])
    # So bundle_indices_seen_in_init should be True.

    configured_gpus, bundle_indices_seen, env_var_set = ray.get(
        worker.check_configured_worker_effect.remote()
    )

    assert configured_gpus == 0  # num_gpus passed to configure_worker
    assert bundle_indices_seen is True  # bundle_indices should be passed
    assert env_var_set == "1"  # Env var from configure_worker

    worker_group.shutdown(force=True)


def test_run_single_worker_single_data(worker_group_1d_sharding):
    worker_group = worker_group_1d_sharding
    assert len(worker_group.workers) == 2
    ray.get([w.reset_call_records.remote() for w in worker_group.workers])

    data_for_worker0 = SlicedDataDict({"id": 0, "val": "w0_val"})
    data_for_worker1 = SlicedDataDict({"id": 1, "val": "w1_val"})

    # pass through args
    # due to https://github.com/NVIDIA-NeMo/RL/issues/582, args are not supported.
    with pytest.raises(AssertionError):
        future_0 = worker_group.run_single_worker_single_data(
            "record_call", 0, data_for_worker0
        )
        future_1 = worker_group.run_single_worker_single_data(
            "record_call", 1, data_for_worker1
        )
        ray.get([future_0, future_1])

    # pass through kwargs
    future_0 = worker_group.run_single_worker_single_data(
        "record_call", 0, data=data_for_worker0
    )
    future_1 = worker_group.run_single_worker_single_data(
        "record_call", 1, data=data_for_worker1
    )
    results = ray.get([future_0, future_1])
    assert len(results) == 2

    # Check worker 0
    d, args, _, count = ray.get(worker_group.workers[0].get_recorded_data.remote())
    assert count == 1
    assert d == data_for_worker0
    assert args == ()

    # Check worker 1
    d, args, _, count = ray.get(worker_group.workers[1].get_recorded_data.remote())
    assert count == 1
    assert d == data_for_worker1
    assert args == ()


def test_run_all_workers_single_data_1d_sharding(worker_group_1d_sharding):
    worker_group = worker_group_1d_sharding
    assert len(worker_group.workers) == 2

    # Reset records before call
    ray.get([w.reset_call_records.remote() for w in worker_group.workers])

    test_data = SlicedDataDict({"key": "value_single"})
    test_arg1 = "arg_single"
    test_kwarg1 = "kwarg_single_val"

    # pass through args
    # due to https://github.com/NVIDIA-NeMo/RL/issues/582, args are not supported.
    with pytest.raises(AssertionError):
        futures = worker_group.run_all_workers_single_data(
            "record_call", test_data, test_arg1
        )
        ray.get(futures)

    # pass through kwargs
    futures = worker_group.run_all_workers_single_data(
        "record_call", data=test_data, kwarg1=test_kwarg1
    )
    results = ray.get(futures)
    assert len(results) == 2  # Should run on all 2 workers

    for worker in worker_group.workers:
        data, args, kwargs, count = ray.get(worker.get_recorded_data.remote())
        assert count == 1
        assert data == test_data
        assert args == ()
        assert kwargs == {"kwarg1": test_kwarg1}


def test_run_all_workers_single_data_2d_sharding_no_filter(worker_group_2d_sharding):
    worker_group = worker_group_2d_sharding
    assert len(worker_group.workers) == 4
    ray.get([w.reset_call_records.remote() for w in worker_group.workers])

    test_data = SlicedDataDict({"key": "value_2d_no_filter"})
    futures = worker_group.run_all_workers_single_data("record_call", data=test_data)
    results = ray.get(futures)
    assert len(results) == 4  # Runs on all 4 workers

    for worker in worker_group.workers:
        data, _, _, count = ray.get(worker.get_recorded_data.remote())
        assert count == 1
        assert data == test_data


def test_run_all_workers_single_data_2d_sharding_filter_tp(worker_group_2d_sharding):
    worker_group = worker_group_2d_sharding  # dp=2, tp=2
    assert len(worker_group.workers) == 4
    ray.get([w.reset_call_records.remote() for w in worker_group.workers])

    test_data = SlicedDataDict({"key": "value_2d_filter_tp"})
    # Only run on tp rank 0 for each dp rank
    futures = worker_group.run_all_workers_single_data(
        "record_call", data=test_data, run_rank_0_only_axes=["tp"]
    )
    results = ray.get(futures)
    assert len(results) == 2  # Runs on 2 workers (dp0-tp0, dp1-tp0)

    # Ranks 0 (dp0,tp0) and 2 (dp1,tp0) should have been called
    # Ranks 1 (dp0,tp1) and 3 (dp1,tp1) should NOT have been called
    expected_called_ranks = [0, 2]
    for i, worker in enumerate(worker_group.workers):
        data, _, _, count = ray.get(worker.get_recorded_data.remote())
        if i in expected_called_ranks:
            assert count == 1
            assert data == test_data
        else:
            assert count == 0
            assert data is None


def test_run_all_workers_single_data_2d_sharding_filter_dp_tp(worker_group_2d_sharding):
    worker_group = worker_group_2d_sharding  # dp=2, tp=2
    assert len(worker_group.workers) == 4
    ray.get([w.reset_call_records.remote() for w in worker_group.workers])

    test_data = SlicedDataDict({"key": "value_2d_filter_dp_tp"})
    # Only run on dp rank 0 AND tp rank 0
    futures = worker_group.run_all_workers_single_data(
        "record_call", data=test_data, run_rank_0_only_axes=["dp", "tp"]
    )
    results = ray.get(futures)
    assert len(results) == 1  # Runs on 1 worker (dp0-tp0)

    # Only rank 0 (dp0,tp0) should have been called
    expected_called_ranks = [0]
    for i, worker in enumerate(worker_group.workers):
        data, _, _, count = ray.get(worker.get_recorded_data.remote())
        if i in expected_called_ranks:
            assert count == 1
            assert data == test_data
        else:
            assert count == 0
            assert data is None


def test_run_all_workers_multiple_data_1d_sharding(worker_group_1d_sharding):
    worker_group = worker_group_1d_sharding
    assert len(worker_group.workers) == 2
    ray.get([w.reset_call_records.remote() for w in worker_group.workers])

    data_for_worker0 = SlicedDataDict({"id": 0, "val": "w0_val"})
    data_for_worker1 = SlicedDataDict({"id": 1, "val": "w1_val"})
    multi_data = [data_for_worker0, data_for_worker1]
    common_arg = "common_arg_multi"

    # pass through args
    # due to https://github.com/NVIDIA-NeMo/RL/issues/582, args are not supported.
    with pytest.raises(AssertionError):
        futures = worker_group.run_all_workers_multiple_data(
            "record_call", multi_data, common_kwargs={"common": common_arg}
        )
        ray.get(futures)

    # pass through kwargs
    futures = worker_group.run_all_workers_multiple_data(
        "record_call", data=multi_data, common_kwargs={"common": common_arg}
    )
    results = ray.get(futures)
    assert len(results) == 2

    # Check worker 0
    d, args, kwargs, count = ray.get(worker_group.workers[0].get_recorded_data.remote())
    assert count == 1
    assert d == data_for_worker0
    assert args == ()
    assert kwargs == {"common": common_arg}

    # Check worker 1
    d, args, kwargs, count = ray.get(worker_group.workers[1].get_recorded_data.remote())
    assert count == 1
    assert d == data_for_worker1
    assert args == ()
    assert kwargs == {"common": common_arg}


def test_run_all_workers_multiple_data_fewer_data_than_workers(
    worker_group_2d_sharding,
):
    worker_group = worker_group_2d_sharding  # 4 workers
    assert len(worker_group.workers) == 4
    ray.get([w.reset_call_records.remote() for w in worker_group.workers])

    data_for_worker0 = SlicedDataDict({"id": 0})
    data_for_worker1 = SlicedDataDict({"id": 1})
    multi_data = [data_for_worker0, data_for_worker1]  # Only 2 data items

    with pytest.raises(AssertionError):
        futures = worker_group.run_all_workers_multiple_data(
            "record_call", data=multi_data
        )
        ray.get(futures)


def test_run_all_workers_sharded_data_1d(worker_group_1d_sharding):
    worker_group = worker_group_1d_sharding  # 2 workers, sharded on "data"
    assert len(worker_group.workers) == 2
    ray.get([w.reset_call_records.remote() for w in worker_group.workers])

    # Data is a list, sharded along the "data" axis
    sharded_data_input = [
        SlicedDataDict({"shard": 0, "val": "val0"}),
        SlicedDataDict({"shard": 1, "val": "val1"}),
    ]

    # pass through args
    # due to https://github.com/NVIDIA-NeMo/RL/issues/582, args are not supported.
    with pytest.raises(AssertionError):
        future_bundle = worker_group.run_all_workers_sharded_data(
            "record_call", sharded_data_input, in_sharded_axes=["data"]
        )
        worker_group.get_all_worker_results(future_bundle)

    # pass through kwargs
    future_bundle = worker_group.run_all_workers_sharded_data(
        "record_call", data=sharded_data_input, in_sharded_axes=["data"]
    )
    results = worker_group.get_all_worker_results(future_bundle)
    assert len(results) == 2  # Each worker gets one piece of data

    # Worker 0 gets data[0]
    d0, _, _, c0 = ray.get(worker_group.workers[0].get_recorded_data.remote())
    assert c0 == 1
    assert d0 == sharded_data_input[0]

    # Worker 1 gets data[1]
    d1, _, _, c1 = ray.get(worker_group.workers[1].get_recorded_data.remote())
    assert c1 == 1
    assert d1 == sharded_data_input[1]


def test_run_all_workers_sharded_data_2d_shard_dp_replicate_tp(
    worker_group_2d_sharding,
):
    worker_group = (
        worker_group_2d_sharding  # 4 workers, dp=2, tp=2. layout=[[0,1],[2,3]]
    )
    assert len(worker_group.workers) == 4
    ray.get([w.reset_call_records.remote() for w in worker_group.workers])

    # Data sharded along dp (2 elements), replicated along tp
    # data_for_dp0 is for workers (0,1) (dp=0, tp=0,1)
    # data_for_dp1 is for workers (2,3) (dp=1, tp=0,1)
    data_for_dp0 = SlicedDataDict({"dp_shard": 0, "content": "dp0_data"})
    data_for_dp1 = SlicedDataDict({"dp_shard": 1, "content": "dp1_data"})
    sharded_data_input = [data_for_dp0, data_for_dp1]

    future_bundle = worker_group.run_all_workers_sharded_data(
        "record_call",
        data=sharded_data_input,
        in_sharded_axes=["dp"],
        replicate_on_axes=["tp"],
    )
    results = worker_group.get_all_worker_results(future_bundle)
    # All 4 workers called, all 4 should return results by default (output_is_replicated not used here)
    assert len(results) == 4

    # Worker 0 (dp0, tp0) gets data_for_dp0
    d0, _, _, c0 = ray.get(worker_group.workers[0].get_recorded_data.remote())
    assert c0 == 1
    assert d0 == data_for_dp0

    # Worker 1 (dp0, tp1) gets data_for_dp0
    d1, _, _, c1 = ray.get(worker_group.workers[1].get_recorded_data.remote())
    assert c1 == 1
    assert d1 == data_for_dp0

    # Worker 2 (dp1, tp0) gets data_for_dp1
    d2, _, _, c2 = ray.get(worker_group.workers[2].get_recorded_data.remote())
    assert c2 == 1
    assert d2 == data_for_dp1

    # Worker 3 (dp1, tp1) gets data_for_dp1
    d3, _, _, c3 = ray.get(worker_group.workers[3].get_recorded_data.remote())
    assert c3 == 1
    assert d3 == data_for_dp1


def test_run_all_workers_sharded_data_2d_free_axis_dp_shard_tp(
    worker_group_2d_sharding,
):
    worker_group = worker_group_2d_sharding  # dp=2, tp=2. layout=[[0,1],[2,3]]
    assert len(worker_group.workers) == 4
    ray.get([w.reset_call_records.remote() for w in worker_group.workers])

    # Data sharded along tp (2 elements). dp is a free axis (only dp=0 gets data)
    # data_for_tp0 is for worker 0 (dp=0, tp=0)
    # data_for_tp1 is for worker 1 (dp=0, tp=1)
    data_for_tp0 = SlicedDataDict({"tp_shard": 0, "content": "tp0_data"})
    data_for_tp1 = SlicedDataDict({"tp_shard": 1, "content": "tp1_data"})
    sharded_data_input = [data_for_tp0, data_for_tp1]

    future_bundle = worker_group.run_all_workers_sharded_data(
        "record_call", data=sharded_data_input, in_sharded_axes=["tp"]
    )
    results = worker_group.get_all_worker_results(future_bundle)
    # Only workers on dp=0 are called (ranks 0, 1) and return results by default.
    assert len(results) == 2
    assert future_bundle.called_workers == [0, 1]
    assert future_bundle.return_from_workers == [0, 1]

    # Worker 0 (dp0, tp0) gets data_for_tp0
    d0, _, _, c0 = ray.get(worker_group.workers[0].get_recorded_data.remote())
    assert c0 == 1
    assert d0 == data_for_tp0

    # Worker 1 (dp0, tp1) gets data_for_tp1
    d1, _, _, c1 = ray.get(worker_group.workers[1].get_recorded_data.remote())
    assert c1 == 1
    assert d1 == data_for_tp1

    # Worker 2 (dp1, tp0) - not called
    _, _, _, c2 = ray.get(worker_group.workers[2].get_recorded_data.remote())
    assert c2 == 0

    # Worker 3 (dp1, tp1) - not called
    _, _, _, c3 = ray.get(worker_group.workers[3].get_recorded_data.remote())
    assert c3 == 0


def test_run_all_workers_sharded_data_2d_free_axis_dummy_calls(
    worker_group_2d_sharding,
):
    worker_group = worker_group_2d_sharding  # dp=2, tp=2
    assert len(worker_group.workers) == 4
    ray.get([w.reset_call_records.remote() for w in worker_group.workers])

    data_for_tp0 = SlicedDataDict({"tp_shard": 0})
    data_for_tp1 = SlicedDataDict({"tp_shard": 1})
    sharded_data_input = [data_for_tp0, data_for_tp1]

    future_bundle = worker_group.run_all_workers_sharded_data(
        "record_call",
        data=sharded_data_input,
        in_sharded_axes=["tp"],  # dp is free axis
        make_dummy_calls_to_free_axes=True,
    )
    results = worker_group.get_all_worker_results(future_bundle)
    # dp=0 workers (0,1) get data. dp=1 workers (2,3) get None.
    # All 4 called, by default all 4 results returned unless output_is_replicated is set.
    # However, return_from_workers will only include those that are not rank > 0 on free axes if output_is_replicated is not set.
    assert len(results) == 2  # Only from dp=0 workers
    assert sorted(future_bundle.called_workers) == [0, 1, 2, 3]
    assert sorted(future_bundle.return_from_workers) == [
        0,
        1,
    ]  # Only dp=0 workers results returned

    d0, _, _, c0 = ray.get(
        worker_group.workers[0].get_recorded_data.remote()
    )  # dp0, tp0
    assert c0 == 1
    assert d0 == data_for_tp0

    d1, _, _, c1 = ray.get(
        worker_group.workers[1].get_recorded_data.remote()
    )  # dp0, tp1
    assert c1 == 1
    assert d1 == data_for_tp1

    d2, _, _, c2 = ray.get(
        worker_group.workers[2].get_recorded_data.remote()
    )  # dp1, tp0 (dummy)
    assert c2 == 1
    assert d2 is None  # Dummy call

    d3, _, _, c3 = ray.get(
        worker_group.workers[3].get_recorded_data.remote()
    )  # dp1, tp1 (dummy)
    assert c3 == 1
    assert d3 is None  # Dummy call


def test_run_all_workers_sharded_data_2d_output_replicated(worker_group_2d_sharding):
    worker_group = worker_group_2d_sharding  # dp=2, tp=2. layout=[[0,1],[2,3]]
    assert len(worker_group.workers) == 4
    ray.get([w.reset_call_records.remote() for w in worker_group.workers])

    # Data sharded on dp, replicated on tp. Output is also replicated on tp.
    data_dp0 = SlicedDataDict({"dp": 0})
    data_dp1 = SlicedDataDict({"dp": 1})
    sharded_input = [data_dp0, data_dp1]

    future_bundle = worker_group.run_all_workers_sharded_data(
        "record_call",
        data=sharded_input,
        in_sharded_axes=["dp"],
        replicate_on_axes=["tp"],
        output_is_replicated=["tp"],  # Only return from tp=0 for each dp group
    )
    results = worker_group.get_all_worker_results(future_bundle)
    # All 4 workers called, but only 2 results returned (dp0-tp0, dp1-tp0)
    assert len(results) == 2
    assert sorted(future_bundle.called_workers) == [0, 1, 2, 3]
    assert sorted(future_bundle.return_from_workers) == [0, 2]

    # Check calls
    d0, _, _, c0 = ray.get(
        worker_group.workers[0].get_recorded_data.remote()
    )  # dp0,tp0
    assert c0 == 1
    assert d0 == data_dp0
    d1, _, _, c1 = ray.get(
        worker_group.workers[1].get_recorded_data.remote()
    )  # dp0,tp1
    assert c1 == 1
    assert d1 == data_dp0
    d2, _, _, c2 = ray.get(
        worker_group.workers[2].get_recorded_data.remote()
    )  # dp1,tp0
    assert c2 == 1
    assert d2 == data_dp1
    d3, _, _, c3 = ray.get(
        worker_group.workers[3].get_recorded_data.remote()
    )  # dp1,tp1
    assert c3 == 1
    assert d3 == data_dp1

    # Check results (should be from worker 0 and worker 2)
    # Assuming MultiWorkerFuture.get_results returns in order of return_from_workers
    assert "my_rank: 0" in results[0]  # from worker 0
    assert "my_rank: 2" in results[1]  # from worker 2


def test_nsight_configuration_forwarding(register_test_actor, virtual_cluster):
    """Test that nsight configuration in @ray.remote decorator is properly forwarded through RayWorkerGroup."""

    # Check if nsys is installed, skip test if not available
    import shutil

    if shutil.which("nsys") is None:
        pytest.skip("nsys (NVIDIA Nsight Systems) is not installed")

    # Register the NsightDummyActor for use in the test
    nsight_actor_fqn = f"{NsightDummyActor.__module__}.NsightDummyActor"
    original_registry_value = ACTOR_ENVIRONMENT_REGISTRY.get(nsight_actor_fqn)
    ACTOR_ENVIRONMENT_REGISTRY[nsight_actor_fqn] = PY_EXECUTABLES.SYSTEM

    try:
        # Create a RayWorkerBuilder with the nsight-configured actor
        builder = RayWorkerBuilder(nsight_actor_fqn)

        # Verify the worker has the expected default options from the @ray.remote decorator
        # We can check this directly by ensuring the actor class has the nsight config
        assert hasattr(NsightDummyActor, "_default_options")
        options = getattr(NsightDummyActor, "_default_options", {})

        # Verify the nsight configuration is in the runtime_env
        assert "runtime_env" in options
        assert (
            "_nsight" in options["runtime_env"]
        )  # Ray stores it with underscore prefix
        assert options["runtime_env"]["_nsight"]["t"] == "cuda,cudnn,cublas"
        assert options["runtime_env"]["_nsight"]["cuda-memory-usage"] == "true"
        assert options.get("num_gpus") == 1

        # Create worker group - nsight should be applied successfully
        worker_group = RayWorkerGroup(
            cluster=virtual_cluster, remote_worker_builder=builder, workers_per_node=1
        )

        assert len(worker_group.workers) == 1
        worker = worker_group.workers[0]

        # Verify the actor can be created and responds
        status = ray.get(worker.get_status.remote())
        assert status == "ready"

        # Check if nsight configuration was applied
        nsight_info = ray.get(worker.check_nsight_config.remote())

        # The exact environment variables set by nsight profiling may vary,
        # but we can verify that the worker was created successfully
        # and the runtime_env with nsight was processed
        assert isinstance(nsight_info, dict)
        assert "all_env_keys" in nsight_info

        worker_group.shutdown(force=True)

    finally:
        # Clean up registry
        if nsight_actor_fqn in ACTOR_ENVIRONMENT_REGISTRY:
            if original_registry_value is None:
                del ACTOR_ENVIRONMENT_REGISTRY[nsight_actor_fqn]
            else:
                ACTOR_ENVIRONMENT_REGISTRY[nsight_actor_fqn] = original_registry_value


def test_get_nsight_config_if_pattern_matches():
    """Test the get_nsight_config_if_pattern_matches utility function."""
    from unittest.mock import patch

    from nemo_rl.distributed.worker_group_utils import (
        get_nsight_config_if_pattern_matches,
    )

    # Test 1: No environment variable set
    with (
        patch("nemo_rl.distributed.worker_group_utils.NRL_NSYS_WORKER_PATTERNS", ""),
        patch("nemo_rl.distributed.worker_group_utils.NRL_NSYS_PROFILE_STEP_RANGE", ""),
    ):
        result = get_nsight_config_if_pattern_matches("test_worker")
        assert result == {}

    # Test 2: Environment variable set but no pattern matches
    with (
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_WORKER_PATTERNS",
            "*critic*,*inference*",
        ),
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_PROFILE_STEP_RANGE", "1:5"
        ),
    ):
        result = get_nsight_config_if_pattern_matches("automodel_policy_worker")
        assert result == {}

    # Test 3: Pattern matches with wildcard
    with (
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_WORKER_PATTERNS",
            "*policy*,*critic*",
        ),
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_PROFILE_STEP_RANGE", "1:5"
        ),
    ):
        result = get_nsight_config_if_pattern_matches("automodel_policy_worker")
        assert "nsight" in result
        assert result["nsight"]["t"] == "cuda,nvtx"
        assert result["nsight"]["s"] == "none"
        assert result["nsight"]["o"] == "'automodel_policy_worker_1:5_%p'"
        assert result["nsight"]["stop-on-exit"] == "true"

    # Test 4: Exact name match
    with (
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_WORKER_PATTERNS",
            "exact-worker,another-worker",
        ),
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_PROFILE_STEP_RANGE", "3:8"
        ),
    ):
        result = get_nsight_config_if_pattern_matches("exact-worker")
        assert "nsight" in result
        assert result["nsight"]["o"] == "'exact-worker_3:8_%p'"

    # Test 5: Multiple patterns, first one matches
    with (
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_WORKER_PATTERNS",
            "*vllm*,*policy*,*critic*",
        ),
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_PROFILE_STEP_RANGE", "2:10"
        ),
    ):
        result = get_nsight_config_if_pattern_matches("vllm_inference_worker")
        assert "nsight" in result
        assert result["nsight"]["o"] == "'vllm_inference_worker_2:10_%p'"

    # Test 6: CSV parsing with whitespace
    with (
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_WORKER_PATTERNS",
            "  *train*  ,  exact-name  ,  *test*  ",
        ),
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_PROFILE_STEP_RANGE", "5:15"
        ),
    ):
        result = get_nsight_config_if_pattern_matches("training_worker")
        assert "nsight" in result

        result = get_nsight_config_if_pattern_matches("exact-name")
        assert "nsight" in result

        result = get_nsight_config_if_pattern_matches("some_test_worker")
        assert "nsight" in result

        result = get_nsight_config_if_pattern_matches("no_match")
        assert result == {}

    # Test 7: Empty patterns in CSV
    with (
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_WORKER_PATTERNS",
            "*policy*,,*critic*,",
        ),
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_PROFILE_STEP_RANGE", "1:3"
        ),
    ):
        result = get_nsight_config_if_pattern_matches("policy_worker")
        assert "nsight" in result

        result = get_nsight_config_if_pattern_matches("critic_worker")
        assert "nsight" in result

        result = get_nsight_config_if_pattern_matches("other_worker")
        assert result == {}


def test_get_nsight_config_extra_options():
    """NRL_NSYS_EXTRA_OPTIONS should merge into the nsight config (user wins on conflict)."""
    from unittest.mock import patch

    from nemo_rl.distributed.worker_group_utils import (
        get_nsight_config_if_pattern_matches,
    )

    # Test 1: extras add new flags without disturbing defaults.
    with (
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_WORKER_PATTERNS",
            "*policy*",
        ),
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_PROFILE_STEP_RANGE", "2:3"
        ),
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_EXTRA_OPTIONS",
            {"gpu-metrics-device": "all", "cuda-memory-usage": "true"},
        ),
    ):
        result = get_nsight_config_if_pattern_matches("megatron_policy_worker")
        assert "nsight" in result
        nsight = result["nsight"]
        # Defaults still present
        assert nsight["t"] == "cuda,nvtx"
        assert nsight["o"] == "'megatron_policy_worker_2:3_%p'"
        assert nsight["capture-range"] == "cudaProfilerApi"
        # User extras applied
        assert nsight["gpu-metrics-device"] == "all"
        assert nsight["cuda-memory-usage"] == "true"

    # Test 2: extras override built-in defaults on key conflict.
    with (
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_WORKER_PATTERNS",
            "*policy*",
        ),
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_PROFILE_STEP_RANGE", "1:2"
        ),
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_EXTRA_OPTIONS",
            {"capture-range": "none", "cuda-graph-trace": "graph"},
        ),
    ):
        result = get_nsight_config_if_pattern_matches("automodel_policy_worker")
        assert "nsight" in result
        nsight = result["nsight"]
        assert nsight["capture-range"] == "none"
        assert nsight["cuda-graph-trace"] == "graph"

    # Test 3: empty NRL_NSYS_EXTRA_OPTIONS leaves the config untouched.
    with (
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_WORKER_PATTERNS",
            "*policy*",
        ),
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_PROFILE_STEP_RANGE", "1:2"
        ),
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_EXTRA_OPTIONS",
            {},
        ),
    ):
        result = get_nsight_config_if_pattern_matches("policy_worker")
        assert "nsight" in result
        # The default keys are exactly the documented set.
        assert set(result["nsight"].keys()) == {
            "t",
            "o",
            "s",
            "stop-on-exit",
            "capture-range",
            "capture-range-end",
            "cuda-graph-trace",
        }


def test_get_nsight_config_extra_options_null_removes_default():
    """A null value in NRL_NSYS_EXTRA_OPTIONS removes that built-in default."""
    from unittest.mock import patch

    from nemo_rl.distributed.worker_group_utils import (
        get_nsight_config_if_pattern_matches,
    )

    with (
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_WORKER_PATTERNS",
            "*policy*",
        ),
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_PROFILE_STEP_RANGE", "1:2"
        ),
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_EXTRA_OPTIONS",
            {"cuda-graph-trace": None},
        ),
    ):
        nsight = get_nsight_config_if_pattern_matches("policy_worker")["nsight"]
    assert "cuda-graph-trace" not in nsight
    assert nsight["capture-range"] == "cudaProfilerApi"


def test_nrl_nsys_extra_options_parsing():
    """_parse_extra_options accepts an empty string, rejects non-JSON and non-dict payloads."""
    import pytest

    from nemo_rl.utils.nsys import _parse_extra_options

    assert _parse_extra_options("") == {}
    assert _parse_extra_options('{"gpu-metrics-device": "all"}') == {
        "gpu-metrics-device": "all"
    }
    with pytest.raises(ValueError, match="Failed to parse NRL_NSYS_EXTRA_OPTIONS"):
        _parse_extra_options("not-json")
    with pytest.raises(ValueError, match="must be a JSON object"):
        _parse_extra_options('["a", "b"]')


def test_get_nsight_config_output_format():
    """Test that the nsight config output can be directly unpacked into runtime_env."""
    from unittest.mock import patch

    from nemo_rl.distributed.worker_group_utils import (
        get_nsight_config_if_pattern_matches,
    )

    with (
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_WORKER_PATTERNS", "*test*"
        ),
        patch(
            "nemo_rl.distributed.worker_group_utils.NRL_NSYS_PROFILE_STEP_RANGE", "1:5"
        ),
    ):
        # Test the unpacking behavior
        base_runtime_env = {
            "env_vars": {"SOME_VAR": "value"},
            "py_executable": "python",
        }

        nsight_config = get_nsight_config_if_pattern_matches("test_worker")

        # This should work without errors
        combined_runtime_env = {**base_runtime_env, **nsight_config}

        assert "env_vars" in combined_runtime_env
        assert "py_executable" in combined_runtime_env
        assert "nsight" in combined_runtime_env
        assert combined_runtime_env["nsight"]["t"] == "cuda,nvtx"

        # Test with no match
        no_match_config = get_nsight_config_if_pattern_matches("no_match_worker")
        combined_runtime_env_no_match = {**base_runtime_env, **no_match_config}

        assert "env_vars" in combined_runtime_env_no_match
        assert "py_executable" in combined_runtime_env_no_match
        assert "nsight" not in combined_runtime_env_no_match


# Environment Variable Precedence Test
def test_environment_variable_precedence_full(
    register_precedence_actor, virtual_cluster
):
    """Test that the order of precedence is as follows (from highest to lowest):
    - configure_worker
    - RayWorkerGroup
    - system
    - @ray.remote runtime_env
    """
    # Set up system environment variables
    original_env = dict(os.environ)
    os.environ["TEST_VAR_1"] = "system_value"
    os.environ["TEST_VAR_2"] = "system_value"
    os.environ["TEST_VAR_3"] = "system_value"
    os.environ["TEST_VAR_4"] = "system_value"

    try:
        # Create a worker builder with configure_worker method
        builder = RayWorkerBuilder(register_precedence_actor)

        # Create RayWorkerGroup environment variables
        env_vars = {
            "TEST_VAR_1": "yaml_worker_group_value",
            "TEST_VAR_2": "yaml_worker_group_value",
        }

        # Create worker group
        worker_group = RayWorkerGroup(
            cluster=virtual_cluster,
            remote_worker_builder=builder,
            workers_per_node=1,
            ## passing env_vars here mimics passing env vars from yaml config
            ## because lm_policy automicatically passes env vars to RayWorkerGroup
            env_vars=env_vars,
        )

        assert len(worker_group.workers) == 1
        worker = worker_group.workers[0]

        # Verify configure_worker has highest precedence
        assert (
            ray.get(worker.get_env_var.remote("TEST_VAR_1")) == "configure_worker_value"
        )  # configure_worker overrides all
        assert (
            ray.get(worker.get_env_var.remote("TEST_VAR_2"))
            == "yaml_worker_group_value"
        )  # RayWorkerGroup value preserved
        assert (
            ray.get(worker.get_env_var.remote("TEST_VAR_3")) == "system_value"
        )  # system value takes precedence over worker env vars
        assert (
            ray.get(worker.get_env_var.remote("TEST_VAR_4")) == "system_value"
        )  # system value preserved
        assert (
            ray.get(worker.get_env_var.remote("WORKER_VAR")) == "worker_only"
        )  # configure_worker value set
        assert (
            ray.get(worker.get_env_var.remote("RAY_REMOTE_VAR")) == "ray_remote_only"
        )  # ray.remote runtime_env value preserved

        worker_group.shutdown(force=True)

    finally:
        # Restore original environment
        for key in ["TEST_VAR_1", "TEST_VAR_2", "TEST_VAR_3", "TEST_VAR_4"]:
            if key in original_env:
                os.environ[key] = original_env[key]
            else:
                os.environ.pop(key, None)


class _RecordingWorker:
    """Stands in for a Ray actor class: returns the options create_worker passes to it."""

    @classmethod
    def options(cls, **options):
        return types.SimpleNamespace(remote=lambda *args, **kwargs: options)


@pytest.mark.parametrize(
    "num_gpus,sample_gpu_metrics,expected",
    [
        (1, True, "5"),
        (0.5, True, "5"),  # the group that holds the cluster's claim, on a shared GPU
        (0.5, False, None),  # another group on that GPU
        (0, True, None),  # no GPU
    ],
)
def test_create_worker_resolves_worker_gpu_metrics(
    num_gpus, sample_gpu_metrics, expected, monkeypatch
):
    """RayWorkerBuilder points "worker" GPU metrics at the worker's bundle GPU."""
    from unittest.mock import patch

    initializer_cls = (
        RayWorkerBuilder.IsolatedWorkerInitializer.__ray_metadata__.modified_class
    )
    worker_cls = _RecordingWorker
    initializer = initializer_cls(f"{worker_cls.__module__}.{worker_cls.__name__}")
    monkeypatch.setattr(
        "nemo_rl.utils.nsys.NRL_NSYS_EXTRA_OPTIONS", {"gpu-metrics-devices": "worker"}
    )
    pg = object()
    with patch(
        "nemo_rl.distributed.virtual_cluster.get_bundle_gpu_id", return_value=5
    ) as probe:
        options = initializer.create_worker(
            placement_group=pg,
            placement_group_bundle_index=3,
            num_gpus=num_gpus,
            sample_gpu_metrics=sample_gpu_metrics,
            runtime_env={"nsight": {"t": "cuda,nvtx"}},
        )
    nsight = options["runtime_env"]["nsight"]
    assert nsight.get("gpu-metrics-devices") == expected
    if expected is None:
        probe.assert_not_called()
    else:
        probe.assert_called_once_with(pg, 3)
    assert options["num_gpus"] == num_gpus


def test_create_worker_samples_no_gpu_metrics_unless_its_group_was_chosen(monkeypatch):
    """create_worker alone never samples: only RayWorkerGroup, via the cluster claim, opts in."""
    from unittest.mock import patch

    initializer_cls = (
        RayWorkerBuilder.IsolatedWorkerInitializer.__ray_metadata__.modified_class
    )
    worker_cls = _RecordingWorker
    initializer = initializer_cls(f"{worker_cls.__module__}.{worker_cls.__name__}")
    monkeypatch.setattr(
        "nemo_rl.utils.nsys.NRL_NSYS_EXTRA_OPTIONS", {"gpu-metrics-devices": "worker"}
    )
    with patch("nemo_rl.distributed.virtual_cluster.get_bundle_gpu_id") as probe:
        options = initializer.create_worker(
            placement_group=object(),
            placement_group_bundle_index=3,
            num_gpus=1,
            runtime_env={"nsight": {"t": "cuda,nvtx"}},
        )
    assert "gpu-metrics-devices" not in options["runtime_env"]["nsight"]
    probe.assert_not_called()


class _OuterVllmWorkerAtTpAbove1(_RecordingWorker):
    """Like the outer vLLM actor at TP>1: configure_worker gives up the GPU."""

    @staticmethod
    def configure_worker(num_gpus, bundle_indices=None, num_gpus_per_node=None):
        return {"num_gpus": 0}, None, None, None


def test_create_worker_gpu_metrics_follow_configure_worker_num_gpus(monkeypatch):
    """The outer vLLM actor at TP>1 asks for a GPU, but configure_worker drops it;
    it must not sample the GPU its inner TP worker runs on."""
    from unittest.mock import patch

    initializer_cls = (
        RayWorkerBuilder.IsolatedWorkerInitializer.__ray_metadata__.modified_class
    )
    worker_cls = _OuterVllmWorkerAtTpAbove1
    initializer = initializer_cls(f"{worker_cls.__module__}.{worker_cls.__name__}")
    monkeypatch.setattr(
        "nemo_rl.utils.nsys.NRL_NSYS_EXTRA_OPTIONS", {"gpu-metrics-devices": "worker"}
    )
    with patch("nemo_rl.distributed.virtual_cluster.get_bundle_gpu_id") as probe:
        options = initializer.create_worker(
            placement_group=object(),
            placement_group_bundle_index=3,
            num_gpus=1,
            sample_gpu_metrics=True,
            runtime_env={"nsight": {"t": "cuda,nvtx"}},
        )
    assert "gpu-metrics-devices" not in options["runtime_env"]["nsight"]
    probe.assert_not_called()
    assert options["num_gpus"] == 0


class _ProfiledWorkerOnSharedGpu(_RecordingWorker):
    """A profiled worker on a GPU it shares with another worker group."""

    @staticmethod
    def configure_worker(num_gpus, bundle_indices=None, num_gpus_per_node=None):
        return {"num_gpus": 0.5}, None, None, {"nsight": {"t": "cuda,nvtx"}}


def test_only_the_first_group_on_a_cluster_samples_gpu_metrics(monkeypatch, caplog):
    """Two training groups on one cluster (distillation's teacher and student):
    only the first group's workers get the GPU-metrics flag."""
    from unittest.mock import patch

    fqn = f"{__name__}._ProfiledWorkerOnSharedGpu"
    monkeypatch.setitem(ACTOR_ENVIRONMENT_REGISTRY, fqn, PY_EXECUTABLES.SYSTEM)
    monkeypatch.setattr(
        "nemo_rl.utils.nsys.NRL_NSYS_EXTRA_OPTIONS", {"gpu-metrics-devices": "worker"}
    )
    initializer_cls = (
        RayWorkerBuilder.IsolatedWorkerInitializer.__ray_metadata__.modified_class
    )

    def start_initializer(actor_fqn, *args, **kwargs):
        # The pooled initializer, run here: create_worker returns the actor options.
        impl = initializer_cls(actor_fqn, *args, **kwargs)
        return types.SimpleNamespace(
            create_worker=types.SimpleNamespace(
                remote=lambda *a, **kw: ray.put(impl.create_worker(*a, **kw))
            )
        )

    monkeypatch.setattr(
        RayWorkerBuilder,
        "IsolatedWorkerInitializer",
        types.SimpleNamespace(
            options=lambda **_: types.SimpleNamespace(remote=start_initializer)
        ),
    )
    cluster = RayVirtualCluster(
        bundle_ct_per_node_list=[2],
        use_gpus=False,
        max_colocated_worker_groups=2,
        name="shared",
    )
    groups = []
    try:
        with (
            patch(
                "nemo_rl.distributed.virtual_cluster.get_bundle_gpu_id", return_value=5
            ),
            caplog.at_level(logging.INFO, logger="nemo_rl.distributed.virtual_cluster"),
        ):
            for name in ("teacher", "student"):
                groups.append(
                    RayWorkerGroup(cluster, RayWorkerBuilder(fqn), name_prefix=name)
                )
        teacher, student = (
            [options["runtime_env"]["nsight"] for options in group.workers]
            for group in groups
        )
        assert [n.get("gpu-metrics-devices") for n in teacher] == ["5", "5"]
        assert all("gpu-metrics-devices" not in n for n in student)
        assert "in teacher's reports; student's reports have none" in caplog.text
    finally:
        for group in groups:
            group.shutdown(force=True)  # ray.kill on the fake handles is caught
        cluster.shutdown()


def test_large_init_args_reach_every_worker_through_the_object_store(
    register_test_actor, virtual_cluster_4_bundles
):
    """Constructor arguments are shared through the object store and still arrive as values."""
    big_arg = b"a" * (2 << 20)
    big_kwarg = "k" * (2 << 20)
    builder = RayWorkerBuilder(register_test_actor, big_arg, small=1, big=big_kwarg)
    sharding = NamedSharding(layout=[[0, 1], [2, 3]], names=["dp", "tp"])
    worker_group = RayWorkerGroup(
        cluster=virtual_cluster_4_bundles,
        remote_worker_builder=builder,
        workers_per_node=None,
        sharding_annotations=sharding,
    )
    try:
        assert len(worker_group._initializer_pool) == 2
        for worker in worker_group.workers:
            args, kwargs = ray.get(worker.get_init_args_kwargs.remote())
            assert args == (big_arg,)
            assert kwargs["big"] == big_kwarg
            assert kwargs["small"] == 1
    finally:
        worker_group.shutdown(force=True)
