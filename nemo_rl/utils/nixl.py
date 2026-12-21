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
"""Shared stdlib-only RDMA device discovery and UCX environment helpers for NIXL."""

from __future__ import annotations

import glob
import logging
import os
from collections.abc import Mapping
from pathlib import Path

log = logging.getLogger(__name__)

# UCX transport names that carry bytes off the host over RDMA verbs.
_RDMA_TLS_PREFIXES = ("rc", "dc", "ud", "ib")

# The UCX transports every NIXL user here needs: rc for RDMA, cuda_copy/cuda_ipc for GPU memory.
NIXL_UCX_TLS = "rc,cuda_copy,cuda_ipc,self,sm"


class TransportPolicyError(RuntimeError):
    """UCX is configured so that NIXL could move bytes over TCP sockets.

    NIXL only runs over RDMA (plus same-host shared memory). NIXL's UCX backend
    honours ``UCX_*`` environment variables over anything passed in
    ``backend_init_params``, so the environment is where this is decided.
    """


def check_rdma_only(
    env: Mapping[str, str] | None = None, *, reason: str = "NIXL data plane"
) -> str:
    """Raise :class:`TransportPolicyError` unless UCX is restricted to RDMA transports and devices."""
    env = os.environ if env is None else env
    tls = (env.get("UCX_TLS") or "").strip()
    if not tls:
        raise TransportPolicyError(
            "UCX_TLS is unset, so UCX may fall back to tcp. Set it to an RDMA list, "
            "e.g. UCX_TLS=rc,cuda_copy,cuda_ipc,self,sm (configure_nixl_ucx_env "
            "sets this when unset)."
        )
    items = [t.strip() for t in tls.split(",") if t.strip()]
    if items[0].startswith("^"):
        excluded = {items[0][1:], *items[1:]}
        if "tcp" not in excluded:
            raise TransportPolicyError(
                f"UCX_TLS={tls} excludes some transports but not tcp"
            )
    else:
        bad = [t for t in items if t == "all" or t.startswith("tcp")]
        if bad:
            raise TransportPolicyError(
                f"UCX_TLS={tls} allows {bad}; {reason} never runs over tcp"
            )
        if not any(t.split("_")[0] in _RDMA_TLS_PREFIXES for t in items):
            raise TransportPolicyError(
                f"UCX_TLS={tls} has no RDMA transport (rc/dc/ud/ib)"
            )
    devs = (env.get("UCX_NET_DEVICES") or "all").strip()
    if devs != "all":
        netdevs = [d for d in devs.split(",") if d and ":" not in d]
        if netdevs:
            raise TransportPolicyError(
                f"UCX_NET_DEVICES={devs} names network interfaces {netdevs}; use RDMA "
                "devices with a port, e.g. rdma_vf_rail0:1"
            )
    return f"UCX_TLS={tls} UCX_NET_DEVICES={devs}"


def rail_link_layers() -> dict[str, str]:
    """Map each usable RDMA device to its port-1 link layer, read from sysfs.

    Any device name, not just ``mlx5_*``: vendors name rails differently. Port 1
    must be ACTIVE: it is the port mooncake's RDMA transport uses by default
    (``MC_IB_PORT`` overrides it). Mooncake's own discovery also accepts a
    device active only on a higher port, which this skips.
    """
    layers: dict[str, str] = {}
    for state_path in sorted(glob.glob("/sys/class/infiniband/*/ports/1/state")):
        state = Path(state_path)
        port_dir = state.parent
        try:
            if "ACTIVE" not in state.read_text():
                continue
            layers[port_dir.parents[1].name] = (
                (port_dir / "link_layer").read_text().strip()
            )
        except OSError:
            continue
    return layers


def _netdevs_of(device: str) -> set[str]:
    """Network interfaces that share an RDMA device (sysfs ``device/net``)."""
    try:
        return set(os.listdir(f"/sys/class/infiniband/{device}/device/net"))
    except OSError:
        return set()


def _default_route_netdev() -> str:
    """The interface that carries the IPv4 default route, or ``""``."""
    try:
        for line in Path("/proc/net/route").read_text().splitlines()[1:]:
            fields = line.split()
            if len(fields) > 1 and fields[1] == "00000000":
                return fields[0]
    except OSError:
        pass
    return ""


def rdma_rails() -> list[str]:
    """Return this host's RDMA fabric rails in sysfs order, preferring InfiniBand and excluding the default-route interface when possible."""
    layers = rail_link_layers()
    ib = [n for n, layer in layers.items() if layer == "InfiniBand"]
    roce = [n for n, layer in layers.items() if layer == "Ethernet"]
    rails = ib or roce
    mgmt = _default_route_netdev()
    fabric = [n for n in rails if mgmt not in _netdevs_of(n)]
    return fabric or rails


def fabric_is_roce_only() -> bool:
    """True when the host has RoCE rails and no InfiniBand.

    Deliberately requires *seeing* InfiniBand to answer False, so an empty or
    unreadable sysfs cannot silently opt a RoCE host out of the pairing hint.
    """
    layers = set(rail_link_layers().values())
    return "Ethernet" in layers and "InfiniBand" not in layers


def configure_nixl_ucx_env(*, reason: str = "NIXL data plane") -> None:
    """Ensure ``UCX_MODULES``, ``UCX_TLS``, and ``UCX_NET_DEVICES`` are RDMA-safe for NIXL.

    Shared by the NIXL data plane and TRT-LLM's NIXL KV cache transceiver so
    both handle clusters that inject ``UCX_TLS=tcp`` or netdevs like ``eth0``
    identically before ``init_ray()`` snapshots the driver environment.
    """
    # Before any UCX loads: HPC-X's libucs_fuse is dlopen'ed RTLD_GLOBAL
    # and would capture NIXL's bundled UCX (design doc, "Images with HPC-X").
    os.environ.setdefault("UCX_MODULES", "^fuse")
    tls = os.environ.get("UCX_TLS", "")
    try:
        check_rdma_only({"UCX_TLS": tls}, reason=reason)
    except TransportPolicyError:
        if tls:
            log.warning("Replacing UCX_TLS=%s: %s requires RDMA/CUDA", tls, reason)
        os.environ["UCX_TLS"] = NIXL_UCX_TLS
    devs = os.environ.get("UCX_NET_DEVICES", "all").split(",")
    if devs != ["all"] and any(d and ":" not in d for d in devs):
        log.warning(
            "Dropping network interfaces from UCX_NET_DEVICES=%s", ",".join(devs)
        )
        # Not ``all``: UCX could then pick the management port rdma_rails() skips.
        rdma_devs = [d for d in devs if ":" in d] or [
            f"{dev}:1" for dev in rdma_rails()
        ]
        if not rdma_devs:
            raise TransportPolicyError(
                f"UCX_NET_DEVICES={','.join(devs)} names no RDMA device and "
                f"this host has no active RDMA rail; {reason} is RDMA-only."
            )
        # Set, never delete: init_ray() ships os.environ, so a deleted key
        # never reaches the workers.
        os.environ["UCX_NET_DEVICES"] = ",".join(rdma_devs)
    check_rdma_only(reason=reason)  # asserts the swap above left UCX RDMA-only
