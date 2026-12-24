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
"""Drive a collective weight update through role-API clients only.

The generator here is reachable solely through a client whose transport cannot
carry live objects, as a remote deployment's would be: no Ray handles or
futures cross it.
"""

import threading
from concurrent.futures import Future
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from nemo_rl.components.api import GeneratorAPI, GeneratorInfo
from nemo_rl.components.client import ComponentClient
from nemo_rl.weight_sync.collective_weight_synchronizer import (
    CollectiveWeightSynchronizer,
)

_RAY = "nemo_rl.weight_sync.collective_weight_synchronizer.ray"


class _RemoteGenerator:
    """A generator transport that, like HTTP, runs each call elsewhere."""

    in_process = False

    def __init__(self, *, received: bool = True) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.received = received
        self.release = threading.Event()
        self.release.set()

    def call(self, operation: str, inputs: dict[str, Any]) -> Any:
        self.calls.append((operation, inputs))
        if operation == "describe":
            return GeneratorInfo(
                backend="remote",
                model_name="m",
                world_size=2,
                capabilities=("collective_weights",),
                collective_sender={"nccl_peer": "vllm", "buffer_size_bytes": 1024},
            )
        if operation == "receive_weights":
            assert self.release.wait(5)
            return self.received
        return {"prepare_refit_info": None, "join_weight_group": True}[operation]

    def submit(self, operation: str, inputs: dict[str, Any]) -> Future[Any]:
        future: Future[Any] = Future()

        def run() -> None:
            try:
                future.set_result(self.call(operation, inputs))
            except BaseException as error:  # noqa: BLE001 - delivered to the waiter
                future.set_exception(error)

        threading.Thread(target=run, daemon=True).start()
        return future

    def close(self) -> None:
        pass


def _policy() -> MagicMock:
    policy = MagicMock()
    policy.cfg = {"megatron_cfg": {"enabled": True}}
    policy.prepare_refit_info.return_value = {"w": "layout"}
    policy.init_collective.return_value = [MagicMock()]
    policy.broadcast_weights_for_collective.return_value = [MagicMock()]
    return policy


def _cluster(world_size: int = 4) -> MagicMock:
    cluster = MagicMock()
    cluster.world_size.return_value = world_size
    cluster.get_master_address_and_port.return_value = ("10.0.0.1", 29500)
    return cluster


def _sync(remote: _RemoteGenerator, policy: MagicMock) -> CollectiveWeightSynchronizer:
    generator = ComponentClient(GeneratorAPI, remote)
    return CollectiveWeightSynchronizer(policy, generator, _cluster(), None)


@patch(_RAY)
def test_init_and_sync_use_only_the_generator_api(mock_ray: MagicMock) -> None:
    mock_ray.get.return_value = [True]
    remote, policy = _RemoteGenerator(), _policy()
    sync = _sync(remote, policy)

    sync.init_communicator()
    sync.sync_weights(kv_scales={"k": 1.0})

    operations = [name for name, _ in remote.calls]
    assert operations[:2] == ["describe", "prepare_refit_info"]
    joins = [inputs for name, inputs in remote.calls if name == "join_weight_group"]
    # World size from describe(), not from an inference cluster in this process.
    assert joins == [
        {"ip": "10.0.0.1", "port": 29500, "world_size": 6, "train_world_size": 4}
    ]
    policy.init_collective.assert_called_once_with(
        "10.0.0.1", 29500, 6, train_world_size=4, nccl_peer="vllm"
    )
    policy.broadcast_weights_for_collective.assert_called_once_with(
        kv_scales={"k": 1.0},
        refit_timeout_s=None,
        buffer_size_bytes=1024,
        num_buffers=None,
        use_legacy_packing=False,
    )
    assert ("receive_weights", {"refit_timeout_s": None}) in remote.calls
    assert not sync.is_stale


@patch(_RAY)
def test_a_failed_receive_fails_the_update(mock_ray: MagicMock) -> None:
    mock_ray.get.return_value = [True]
    sync = _sync(_RemoteGenerator(received=False), _policy())
    with pytest.raises(RuntimeError, match="Weight transfer failed"):
        sync.sync_weights()
    assert sync.is_stale


@patch(_RAY)
def test_a_failed_send_waits_for_the_receive_then_raises(mock_ray: MagicMock) -> None:
    remote, policy = _RemoteGenerator(), _policy()
    remote.release.clear()  # the receive is still in flight when the send fails
    mock_ray.get.side_effect = RuntimeError("broadcast aborted")
    sync = _sync(remote, policy)
    threading.Timer(0.2, remote.release.set).start()

    with pytest.raises(RuntimeError, match="broadcast aborted"):
        sync.sync_weights()
    # The receive half finished before the failure reached the caller.
    assert remote.release.is_set()


@patch(_RAY)
def test_a_failed_receive_waits_for_every_generation_rank(mock_ray: MagicMock) -> None:
    """A rank that fails first must not let the error out while the others still run.

    ray.get raises on the first failed ref; the survivors are still inside the old
    broadcast, and a communicator rebuild started now would miss them.
    """
    from nemo_rl.weight_sync.collective_weight_synchronizer import (
        receive_collective_weights,
    )

    failed, slow = object(), object()
    events: list[str] = []
    error = RuntimeError("generation rank 0 died")

    def get(refs, **_kwargs):
        events.append("get")
        raise error

    def wait(refs, *, num_returns, timeout):
        # The slow rank leaves the old broadcast only here.
        events.append(f"wait({num_returns})")
        assert list(refs) == [failed, slow]
        return list(refs), []

    mock_ray.get.side_effect = get
    mock_ray.wait.side_effect = wait
    generation = MagicMock()
    generation.update_weights_from_collective.return_value = [failed, slow]

    with pytest.raises(RuntimeError) as raised:
        receive_collective_weights(generation, refit_timeout_s=30.0)
    # The original failure, raised only after every rank was waited for.
    assert raised.value is error
    assert events == ["get", "wait(2)"]


@patch(_RAY)
def test_a_remote_generator_has_no_membership_to_reconcile(mock_ray: MagicMock) -> None:
    sync = _sync(_RemoteGenerator(), _policy())
    assert sync.reconcile_communicator([0]) is False


class _OneGenerator:
    def init_collective(self, ip, port, world_size, *, train_world_size):
        return ("joined", ip, port, world_size, train_world_size)


class _SharedGenerator:
    def init_collective(
        self, ip, port, world_size, *, train_world_size, rank_offset=None
    ):
        return ("joined", world_size, train_world_size, rank_offset)


@patch(_RAY)
def test_a_generator_joins_alone_as_before(mock_ray: MagicMock) -> None:
    from nemo_rl.weight_sync.collective_weight_synchronizer import (
        join_generation_group,
    )

    mock_ray.get.side_effect = lambda ref: ref
    assert join_generation_group(_OneGenerator(), "h", 1, 3, train_world_size=1)
    mock_ray.get.assert_called_once_with(("joined", "h", 1, 3, 1))


@patch(_RAY)
def test_a_generator_joins_a_shared_group_at_its_offset(mock_ray: MagicMock) -> None:
    from nemo_rl.weight_sync.collective_weight_synchronizer import (
        join_generation_group,
    )

    mock_ray.get.side_effect = lambda ref: ref
    assert join_generation_group(
        _SharedGenerator(), "h", 1, 5, train_world_size=1, rank_offset=2
    )
    mock_ray.get.assert_called_once_with(("joined", 5, 1, 2))
    with pytest.raises(NotImplementedError, match="other generators"):
        join_generation_group(
            _OneGenerator(), "h", 1, 5, train_world_size=1, rank_offset=2
        )
