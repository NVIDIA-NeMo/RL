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

import ipaddress
import logging
import re
import urllib.parse

import ray

from nemo_rl.distributed.virtual_cluster import (
    DEFAULT_GENERATION_PORT_RANGE_HIGH,
    DEFAULT_GENERATION_PORT_RANGE_LOW,
)
from nemo_rl.models.generation.sglang.utils.ray_utils import get_host_info

logger = logging.getLogger(__name__)


def _wrap_ipv6(host):
    """Wrap IPv6 address in [] if needed."""
    try:
        ipaddress.IPv6Address(host.strip("[]"))
        return f"[{host.strip('[]')}]"
    except ipaddress.AddressValueError:
        return host


def _format_v6_uri(addr):
    if not addr or addr.startswith("["):
        return addr
    try:
        if ipaddress.ip_address(addr).version == 6:
            return f"[{addr}]"
    except ValueError:
        pass
    return addr


# Host of a serving endpoint that may be any node: see ``serving_endpoints``.
ANY_HOST = "*"


def _canonical_host(host: str) -> str:
    """Return one spelling of *host*, or ``ANY_HOST`` if it may name any node.

    An IP is spelled as ``ipaddress`` prints it, an IPv4-mapped IPv6 address as
    IPv4. A host name, loopback or unspecified address could be any node, as
    seen from the router.
    """
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return ANY_HOST
    if getattr(ip, "ipv4_mapped", None) is not None:
        ip = ip.ipv4_mapped
    if ip.is_loopback or ip.is_unspecified:
        return ANY_HOST
    return ip.compressed


def server_url(url: str) -> str:
    """Return the server a router-listed URL sends requests to.

    A data-parallel-aware router lists ``<url>@<rank>`` for each rank, all
    served by ``<url>``.
    """
    return re.sub(r"@\d+$", "", url)


def serving_endpoints(urls: list[str]) -> set[tuple[str, int]]:
    """Return the ``(host, port)`` each URL serves on, host as ``_canonical_host``."""
    endpoints = set()
    for url in urls:
        try:
            parts = urllib.parse.urlsplit(server_url(url))
            port = parts.port
        except ValueError:
            logger.warning("Ignoring a router URL that does not parse: %s", url)
            continue
        if parts.hostname and port:
            endpoints.add((_canonical_host(parts.hostname), port))
    return endpoints


def _is_listed(host: str, port: int, occupied) -> bool:
    """Whether a listed endpoint in *occupied* may be ``host:port``."""
    host = _canonical_host(host)
    if host == ANY_HOST:
        return any(listed_port == port for _, listed_port in occupied)
    return (host, port) in occupied or (ANY_HOST, port) in occupied


def _allocate_rollout_engine_addr_and_ports_normal(
    *,
    gpus_per_node: int,
    sglang_cfg,
    local_all_engines,
    serving_port_floor: dict[int, int],
    occupied: set[tuple[str, int]] | frozenset[tuple[str, int]] = frozenset(),
    rank_offset=0,
    port_range_low: int = DEFAULT_GENERATION_PORT_RANGE_LOW,
    port_range_high: int = DEFAULT_GENERATION_PORT_RANGE_HIGH,
):
    """Pick the host and ports of each engine being started, and only those.

    Each engine gets a serving port, an NCCL port and a dist-init address whose
    port starts a block of ``30 + dp_size`` dp-attention ports. A multi-node
    engine's nodes share its first node's dist-init address.

    A serving port comes from at or above its node's floor, which then moves
    past it, so a replacement never reuses an earlier engine's URL. A serving
    port the router already lists (*occupied*) is skipped. NCCL and dist-init
    ports only have to be free, so they are probed from the bottom of the band.
    Every probe skips the ports this call issued but has not bound yet.

    Args:
        gpus_per_node: GPUs per node.
        sglang_cfg: SGLang generation config.
        local_all_engines: ``(rank, engine)`` pairs to allocate for, in rank order.
        serving_port_floor: Per node, where the next serving-port search
            starts; updated in place.
        occupied: Serving endpoints not to use, from ``serving_endpoints``.
        rank_offset: Rank of this generation's first engine.
        port_range_low: Bottom of the generation port band.
        port_range_high: End (exclusive) of the generation port band.

    Returns:
        Rank to ``{"host", "port", "nccl_port", "dist_init_addr"}``.

    Raises:
        RuntimeError: The band has no free serving port left above a node's floor.
    """
    sglang_dp_size = sglang_cfg["sglang_cfg"]["dp_size"]
    num_gpus_per_engine = sglang_cfg["sglang_cfg"]["sglang_server_config"][
        "num_gpus_per_engine"
    ]
    num_engines_per_node = max(1, gpus_per_node // num_gpus_per_engine)
    num_nodes_per_engine = max(1, num_gpus_per_engine // gpus_per_node)
    issued: dict[int, set[int]] = {}

    def take(engine, node_index: int, start_port: int, consecutive: int = 1) -> int:
        taken = issued.setdefault(node_index, set())
        while True:
            # Each probe is a Ray call; start it past the ports already issued.
            while not taken.isdisjoint(range(start_port, start_port + consecutive)):
                start_port += 1
            port = ray.get(
                engine._get_current_free_port.remote(
                    port_range_low=port_range_low,
                    port_range_high=port_range_high,
                    consecutive=consecutive,
                    start_port=start_port,
                )
            )
            block = set(range(port, port + consecutive))
            if taken.isdisjoint(block):
                taken.update(block)
                return port
            start_port = port + 1

    addr_and_ports: dict[int, dict] = {}
    for rank, engine in local_all_engines:
        local_rank = rank - rank_offset
        node_index = local_rank // num_engines_per_node
        host = ray.get(engine._get_current_node_ip.remote())
        if host is None:
            host = get_host_info()[1]

        floor = serving_port_floor.get(node_index, port_range_low)
        while True:
            try:
                port = take(engine, node_index, floor)
            except RuntimeError as exc:
                raise RuntimeError(
                    f"No free serving port left at or above {floor} on node "
                    f"{node_index} (band ends at {port_range_high}). Serving ports "
                    "are never reused within a run; widen the generation port range."
                ) from exc
            if not _is_listed(host, port, occupied):
                break
            logger.warning(
                "Not serving on %s:%d: the router already lists a server that may "
                "be this endpoint, likely left by an earlier run that did not "
                "remove it.",
                host,
                port,
            )
            # Free again for NCCL and dist-init ports.
            issued[node_index].discard(port)
            floor = port + 1
        serving_port_floor[node_index] = port + 1

        if local_rank % num_nodes_per_engine == 0:
            dist_init_port = take(
                engine, node_index, port_range_low, 30 + sglang_dp_size
            )
            dist_init_addr = f"{host}:{dist_init_port}"
        else:
            first_node_rank = rank - local_rank % num_nodes_per_engine
            dist_init_addr = addr_and_ports[first_node_rank]["dist_init_addr"]

        addr_and_ports[rank] = {
            "host": host,
            "port": port,
            "nccl_port": take(engine, node_index, port_range_low),
            "dist_init_addr": dist_init_addr,
        }
        logger.info(f"Ports for engine {rank}: {addr_and_ports[rank]}")

    return addr_and_ports
