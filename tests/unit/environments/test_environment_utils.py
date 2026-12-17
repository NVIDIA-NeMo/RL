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
from unittest.mock import MagicMock, patch

import pytest

from nemo_rl.environments.utils import (
    ENV_REGISTRY,
    create_env,
    register_env,
    shutdown_environments,
)


def test_register_new_env_success():
    """Test successfully registering a new environment."""
    # Save original registry state
    original_registry = ENV_REGISTRY.copy()
    try:
        # Register a new environment
        env_name = "test_custom_env"
        actor_class_fqn = "my_custom_module.CustomEnvironmentActor"
        register_env(env_name, actor_class_fqn)
        # Verify the environment is registered
        assert env_name in ENV_REGISTRY
        assert ENV_REGISTRY[env_name]["actor_class_fqn"] == actor_class_fqn
    finally:
        # Restore original registry state
        ENV_REGISTRY.clear()
        ENV_REGISTRY.update(original_registry)


def test_register_env_duplicate_raises_error():
    """Test that registering a duplicate environment name raises ValueError."""
    # Save original registry state
    original_registry = ENV_REGISTRY.copy()
    try:
        # First registration should succeed
        env_name = "test_duplicate_env"
        actor_class_fqn = "my_custom_module.CustomEnvironmentActor"
        register_env(env_name, actor_class_fqn)
        # Second registration with same name should fail
        with pytest.raises(ValueError, match=f"Env name {env_name} already registered"):
            register_env(env_name, "another_module.AnotherActor")
    finally:
        # Restore original registry state
        ENV_REGISTRY.clear()
        ENV_REGISTRY.update(original_registry)


class _FakeActorHandle:
    pass


def _fake_env(name):
    env = _FakeActorHandle()
    env.shutdown = MagicMock(name=f"{name}-shutdown")
    env.shutdown.remote.return_value = f"{name}-ref"
    return env


def _configure_mock_ray(mock_ray):
    mock_ray.actor.ActorHandle = _FakeActorHandle


def test_shutdown_environments_dedupes_shared_handles():
    """Runners can bind one actor to train and val; it must be stopped once."""
    env = _fake_env("gym")
    task_to_env = {"nemo_gym": env}
    val_task_to_env = task_to_env  # the aliasing real runners use

    with patch("nemo_rl.environments.utils.ray") as mock_ray:
        _configure_mock_ray(mock_ray)
        shutdown_environments(task_to_env, val_task_to_env)

    env.shutdown.remote.assert_called_once_with()
    mock_ray.get.assert_called_once_with("gym-ref", timeout=10.0)
    mock_ray.kill.assert_not_called()


def test_shutdown_environments_stops_each_distinct_actor():
    train_env, val_env = _fake_env("train"), _fake_env("val")

    with patch("nemo_rl.environments.utils.ray") as mock_ray:
        _configure_mock_ray(mock_ray)
        shutdown_environments({"a": train_env}, {"a": val_env}, None)

    train_env.shutdown.remote.assert_called_once_with()
    val_env.shutdown.remote.assert_called_once_with()
    assert mock_ray.get.call_count == 2
    mock_ray.kill.assert_not_called()


def test_shutdown_environments_continues_after_a_failure():
    wedged, healthy = _fake_env("wedged"), _fake_env("healthy")

    with patch("nemo_rl.environments.utils.ray") as mock_ray:
        _configure_mock_ray(mock_ray)
        mock_ray.get.side_effect = lambda ref, timeout: (
            None
            if ref == "healthy-ref"
            else (_ for _ in ()).throw(TimeoutError("no response"))
        )
        shutdown_environments({"wedged": wedged, "healthy": healthy})

    mock_ray.kill.assert_called_once_with(wedged)
    healthy.shutdown.remote.assert_called_once_with()


def test_shutdown_environments_continues_after_a_failed_kill():
    wedged, healthy = _fake_env("wedged"), _fake_env("healthy")

    with patch("nemo_rl.environments.utils.ray") as mock_ray:
        _configure_mock_ray(mock_ray)
        mock_ray.get.side_effect = lambda ref, timeout: (
            None
            if ref == "healthy-ref"
            else (_ for _ in ()).throw(TimeoutError("no response"))
        )
        mock_ray.kill.side_effect = RuntimeError("already gone")
        shutdown_environments({"wedged": wedged, "healthy": healthy})

    mock_ray.kill.assert_called_once_with(wedged)
    healthy.shutdown.remote.assert_called_once_with()


def test_actor_without_shutdown_is_killed_and_does_not_block_healthy_actor():
    missing_shutdown = _FakeActorHandle()
    healthy = _fake_env("healthy")

    with patch("nemo_rl.environments.utils.ray") as mock_ray:
        _configure_mock_ray(mock_ray)
        shutdown_environments({"missing": missing_shutdown, "healthy": healthy})

    mock_ray.kill.assert_called_once_with(missing_shutdown)
    healthy.shutdown.remote.assert_called_once_with()


class _FakeOwner:
    """An environment that owns actors rather than being one.

    Written out rather than mocked because the distinction under test is
    precisely that ``shutdown`` is a plain method with no ``.remote``, and a
    MagicMock grows a ``.remote`` on demand.
    """

    def __init__(self, error=None):
        self.error = error
        self.shutdown_calls = 0
        self.shutdown_timeout = None

    def shutdown(self, *, timeout=None):
        self.shutdown_calls += 1
        self.shutdown_timeout = timeout
        if self.error is not None:
            raise self.error


def test_an_owner_object_shuts_itself_down_instead_of_being_killed():
    """A shard set holds its own actors, so only it can tear them down."""
    shard_set = _FakeOwner()

    with patch("nemo_rl.environments.utils.ray") as mock_ray:
        _configure_mock_ray(mock_ray)
        shutdown_environments({"nemo_gym": shard_set}, timeout=3.0)

    assert shard_set.shutdown_calls == 1
    assert shard_set.shutdown_timeout == 3.0
    mock_ray.get.assert_not_called()
    mock_ray.kill.assert_not_called()


def test_a_failed_owner_teardown_is_not_escalated_to_a_kill():
    """There is no single handle to kill, and the owner already reported why."""
    shard_set = _FakeOwner(error=RuntimeError("a shard would not stop"))

    with patch("nemo_rl.environments.utils.ray") as mock_ray:
        _configure_mock_ray(mock_ray)
        shutdown_environments({"nemo_gym": shard_set})

    mock_ray.kill.assert_not_called()


def test_shutdown_environments_tolerates_empty_input():
    with patch("nemo_rl.environments.utils.ray") as mock_ray:
        _configure_mock_ray(mock_ray)
        shutdown_environments(None, {})

    mock_ray.get.assert_not_called()
    mock_ray.kill.assert_not_called()


def test_create_env_awaits_reward_model_readiness_before_returning():
    """create_env('reward_model', ...) blocks on wait_until_ready() and propagates errors."""
    ready_ref = object()
    fake_actor = MagicMock()
    fake_actor.wait_until_ready.remote.return_value = ready_ref
    fake_cls = MagicMock()
    fake_cls.options.return_value.remote.return_value = fake_actor

    with (
        patch("nemo_rl.environments.utils.ray.get") as mock_ray_get,
        patch(
            "nemo_rl.environments.utils.import_class_from_path",
            return_value=fake_cls,
        ),
        patch(
            "nemo_rl.environments.utils.get_actor_python_env",
            return_value="python3",
        ),
    ):
        env = create_env("reward_model", {"enabled": True})

    assert env is fake_actor
    fake_actor.wait_until_ready.remote.assert_called_once_with()
    mock_ray_get.assert_called_once_with(ready_ref)

    # Errors during wait_until_ready must propagate.
    with (
        patch(
            "nemo_rl.environments.utils.ray.get",
            side_effect=RuntimeError("pg creation failed"),
        ),
        patch(
            "nemo_rl.environments.utils.import_class_from_path",
            return_value=fake_cls,
        ),
        patch(
            "nemo_rl.environments.utils.get_actor_python_env",
            return_value="python3",
        ),
        pytest.raises(RuntimeError, match="pg creation failed"),
    ):
        create_env("reward_model", {"enabled": True})


def test_create_env_keeps_non_reward_model_construction_async():
    """Ordinary environments (e.g. math) are returned without waiting on wait_until_ready."""
    fake_actor = MagicMock()
    fake_cls = MagicMock()
    fake_cls.options.return_value.remote.return_value = fake_actor

    with (
        patch("nemo_rl.environments.utils.ray.get") as mock_ray_get,
        patch(
            "nemo_rl.environments.utils.import_class_from_path",
            return_value=fake_cls,
        ),
        patch(
            "nemo_rl.environments.utils.get_actor_python_env",
            return_value="python3",
        ),
    ):
        env = create_env("math", {"num_workers": 1})

    assert env is fake_actor
    fake_actor.wait_until_ready.remote.assert_not_called()
    mock_ray_get.assert_not_called()
