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
import os
from pathlib import Path
from typing import Optional

# The UCX transports every NIXL user here needs: rc for RDMA, cuda_copy/cuda_ipc for GPU memory.
NIXL_UCX_TLS = "rc,cuda_copy,cuda_ipc,self,sm"

_SYSFS_IB = Path("/sys/class/infiniband")


def ucx_tls_enables_cuda(tls: str) -> bool:
    """Mirror of NIXL's ``tlsEnablesCudaSupport``; re-check it on a NIXL bump.

    https://github.com/ai-dynamo/nixl/blob/e72c52c78478d2e1ca9e9c57b872114e113ad767/src/plugins/ucx/config.cpp#L30-L42
    """
    deny_list = tls.startswith("^")
    tokens = set((tls[1:] if deny_list else tls).split(","))
    has_cuda = bool(tokens & {"all", "cuda", "cuda_copy", "\\cuda_copy"})
    return not has_cuda if deny_list else has_cuda


def routable_roce_v2_gid_index(device: str) -> Optional[int]:
    """Lowest port-1 GID index that is RoCE v2 and neither empty nor link-local."""
    port = _SYSFS_IB / device / "ports" / "1"
    indices = sorted(
        int(p.name)
        for p in (port / "gid_attrs" / "types").glob("*")
        if p.name.isdigit()
    )
    for i in indices:
        try:
            gid_type = (port / "gid_attrs" / "types" / str(i)).read_text().strip()
            gid = (port / "gids" / str(i)).read_text().strip()
        except OSError:
            continue
        if gid_type != "RoCE v2" or gid.startswith("fe80:") or not gid.strip("0:"):
            continue
        return i
    return None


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
