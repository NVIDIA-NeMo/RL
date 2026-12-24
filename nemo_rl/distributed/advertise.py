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
"""The host other jobs use to reach a service on this node.

Services publish the node's own IP in the URLs and addresses they hand out (vLLM's
OpenAI servers, refit receivers and relays, TQ endpoints). Another site often cannot
route to that IP. Set ``NEMO_RL_ADVERTISE_HOSTS`` to publish a reachable name
instead, per node IP::

    NEMO_RL_ADVERTISE_HOSTS="10.0.0.5=gen-a.example.org,10.0.0.6=gen-b.example.org"

Only the host changes; ports stay the same. Unset, every address is published
as before.

vLLM's servers, refit receivers and relays bind every interface, so any name that
reaches the node works for them. TransferQueue binds the node IP only, so a name
advertised for a TQ node must reach that exact IP (directly or through NAT); a name
for another address of the same node is refused, and the generator's TQ handshake
times out.
"""

from __future__ import annotations

import os

ADVERTISE_HOSTS_ENV = "NEMO_RL_ADVERTISE_HOSTS"


def advertise_hosts(value: str | None = None) -> dict[str, str]:
    """Parse ``internal=external`` pairs (comma-separated) into a mapping."""
    raw = os.environ.get(ADVERTISE_HOSTS_ENV, "") if value is None else value
    hosts: dict[str, str] = {}
    for pair in filter(None, (item.strip() for item in raw.split(","))):
        internal, sep, external = (part.strip() for part in pair.partition("="))
        if not (sep and internal and external):
            raise ValueError(
                f"{ADVERTISE_HOSTS_ENV} entries must look like internal=external; "
                f"got {pair!r}"
            )
        hosts[internal] = external
    return hosts


def advertised_host(node_ip: str) -> str:
    """The host to publish for a service on ``node_ip`` (itself unless mapped)."""
    return advertise_hosts().get(node_ip, node_ip)
