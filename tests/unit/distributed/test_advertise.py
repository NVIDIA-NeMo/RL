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
"""Check the hosts services publish for other jobs to reach them."""

import pytest

from nemo_rl.distributed.advertise import (
    ADVERTISE_HOSTS_ENV,
    advertise_hosts,
    advertised_host,
)


def test_unset_publishes_the_node_ip(monkeypatch) -> None:
    monkeypatch.delenv(ADVERTISE_HOSTS_ENV, raising=False)
    assert advertised_host("10.0.0.5") == "10.0.0.5"


def test_a_mapped_node_publishes_its_reachable_name(monkeypatch) -> None:
    monkeypatch.setenv(
        ADVERTISE_HOSTS_ENV, "10.0.0.5=gen-a.example.org, 10.0.0.6=gen-b.example.org"
    )
    assert advertised_host("10.0.0.5") == "gen-a.example.org"
    assert advertised_host("10.0.0.6") == "gen-b.example.org"
    # Nodes not listed keep their own IP.
    assert advertised_host("10.0.0.7") == "10.0.0.7"


@pytest.mark.parametrize("value", ["10.0.0.5", "10.0.0.5=", "=gen-a", "a=b,c"])
def test_a_malformed_entry_is_refused(value: str) -> None:
    with pytest.raises(ValueError, match="internal=external"):
        advertise_hosts(value)
