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

"""Port allocation for SGLang engines being started.

No sglang extra, no Ray runtime and no GPU: the engines' port probes are
fakes, so these run in the base (unmarked) unit-test shard.
"""

import pytest

from nemo_rl.models.generation.sglang.utils import ip_port_utils
from nemo_rl.models.generation.sglang.utils.ip_port_utils import (
    _allocate_rollout_engine_addr_and_ports_normal,
)

LOW = 3000
HIGH = 5000


class _Remote:
    def __init__(self, fn):
        self._fn = fn

    def remote(self, *args, **kwargs):
        return lambda: self._fn(*args, **kwargs)


class _FakeRay:
    @staticmethod
    def get(ref):
        return ref()


class _Engine:
    """An engine actor's probes on its node: ports in ``bound`` are in use."""

    def __init__(self, host: str, bound: set[int]):
        self.probes = 0

        def probe(**kwargs) -> int:
            self.probes += 1
            return _first_free(bound, **kwargs)

        self._get_current_node_ip = _Remote(lambda: host)
        self._get_current_free_port = _Remote(probe)


def _first_free(
    bound, *, port_range_low, port_range_high, consecutive, start_port
) -> int:
    base = max(start_port, port_range_low)
    while base + consecutive - 1 < port_range_high:
        if bound.isdisjoint(range(base, base + consecutive)):
            return base
        base += 1
    raise RuntimeError("Could not find consecutive free ports")


@pytest.fixture(autouse=True)
def fake_ray(monkeypatch):
    monkeypatch.setattr(ip_port_utils, "ray", _FakeRay())


def _cfg(num_gpus_per_engine: int = 1) -> dict:
    return {
        "sglang_cfg": {
            "dp_size": 1,
            "sglang_server_config": {"num_gpus_per_engine": num_gpus_per_engine},
        }
    }


def _allocate(engines, floor, *, gpus_per_node=4, num_gpus_per_engine=1, high=HIGH):
    return _allocate_rollout_engine_addr_and_ports_normal(
        gpus_per_node=gpus_per_node,
        sglang_cfg=_cfg(num_gpus_per_engine),
        local_all_engines=engines,
        serving_port_floor=floor,
        port_range_low=LOW,
        port_range_high=high,
    )


def _ports(allocation: dict) -> list[int]:
    """Every port one engine holds, the dp-attention block included."""
    dist_init_port = int(allocation["dist_init_addr"].rsplit(":", 1)[1])
    return [
        allocation["port"],
        allocation["nccl_port"],
        *range(dist_init_port, dist_init_port + 31),
    ]


def test_only_the_engines_being_started_get_ports():
    node = set()
    addresses = _allocate([(2, _Engine("10.0.0.1", node))], {})

    # Before, a restart of engine 2 also re-allocated its sibling 3.
    assert list(addresses) == [2]


def test_ports_issued_in_one_call_are_distinct():
    node = set()
    engines = [(rank, _Engine("10.0.0.1", node)) for rank in range(4)]

    addresses = _allocate(engines, {})

    ports = [port for allocation in addresses.values() for port in _ports(allocation)]
    assert len(ports) == len(set(ports))


def test_a_replacement_never_gets_an_earlier_serving_url():
    node: set[int] = set()
    floor: dict[int, int] = {}
    boot = _allocate(
        [(0, _Engine("10.0.0.1", node)), (1, _Engine("10.0.0.1", node))], floor
    )
    node |= {port for allocation in boot.values() for port in _ports(allocation)}
    serving = [boot[0]["port"], boot[1]["port"]]

    for _ in range(3):
        # The dead server released every port it held, its serving port included.
        node -= set(_ports(boot[1]))
        boot[1] = _allocate([(1, _Engine("10.0.0.1", node))], floor)[1]
        node |= set(_ports(boot[1]))
        assert boot[1]["port"] > max(serving)
        serving.append(boot[1]["port"])

    assert len(serving) == len(set(serving))


def test_nodes_of_a_multi_node_engine_share_its_dist_init_address():
    engines = [(0, _Engine("10.0.0.1", set())), (1, _Engine("10.0.0.2", set()))]

    addresses = _allocate(engines, {}, gpus_per_node=1, num_gpus_per_engine=2)

    assert addresses[0]["dist_init_addr"] == addresses[1]["dist_init_addr"]
    assert addresses[0]["dist_init_addr"].startswith("10.0.0.1:")
    assert addresses[1]["host"] == "10.0.0.2"


def test_exhausted_serving_band_raises():
    with pytest.raises(
        RuntimeError, match="No free serving port left at or above 3010"
    ):
        _allocate([(0, _Engine("10.0.0.1", set()))], {0: 3010}, high=3010)


def test_ports_issued_in_the_call_are_not_probed_again():
    engine = _Engine("10.0.0.1", set())

    _allocate([(0, engine)], {})

    # One probe each for the serving port, the dist-init block and NCCL.
    assert engine.probes == 3
