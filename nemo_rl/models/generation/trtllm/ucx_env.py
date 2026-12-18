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

"""UCX environment for the NIXL KV cache transceiver of disaggregated TRT-LLM engines."""

import logging
import os
from pathlib import Path
from typing import Any, Optional

from nemo_rl.data_plane.adapters.transfer_queue_env import (
    NIXL_UCX_TLS,
    rail_link_layers,
    rdma_rails,
)

log = logging.getLogger(__name__)

_SYSFS_IB = Path("/sys/class/infiniband")


def ucx_tls_enables_cuda(tls: str) -> bool:
    """Mirror of NIXL's ``tlsEnablesCudaSupport``; re-check it on a NIXL bump.

    https://github.com/ai-dynamo/nixl/blob/e72c52c78478d2e1ca9e9c57b872114e113ad767/src/plugins/ucx/config.cpp#L30-L42
    """
    deny_list = tls.startswith("^")
    tokens = set((tls[1:] if deny_list else tls).split(","))
    has_cuda = bool(tokens & {"all", "cuda", "cuda_copy", "\\cuda_copy"})
    return not has_cuda if deny_list else has_cuda


def _keep_tcp_devices(tls: str) -> bool:
    """Preserve TCP interfaces for explicit TCP selections and exclusions allowing TCP."""
    tokens = tls.removeprefix("^").split(",")
    names_tcp = any(token.strip().removeprefix("\\") == "tcp" for token in tokens)
    return not names_tcp if tls.startswith("^") else names_tcp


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


def _configure_roce_rails(keep_net_devices: bool) -> None:
    """Point UCX at the RoCE fabric rails, through their routable GID.

    UCX otherwise uses GID index 1 on these rails, a link-local address that
    cannot reach another node, and ``UCX_NET_DEVICES=all`` lets it use the
    management NIC. Only runs on RoCE hosts where every rail agrees on the index.

    Args:
        keep_net_devices: Set only the GID index and leave ``UCX_NET_DEVICES``
            alone, for a ``UCX_TLS`` that also allows TCP.
    """
    if os.environ.get("UCX_IB_GID_INDEX"):
        return
    rails = rdma_rails()
    layers = rail_link_layers()
    if not rails or any(layers.get(r) != "Ethernet" for r in rails):
        return
    indices = {routable_roce_v2_gid_index(r) for r in rails}
    if len(indices) != 1 or None in indices:
        log.warning(
            "RoCE rails %s have missing or differing first routable RoCE v2 GID "
            "indices (%s); leaving "
            "UCX_IB_GID_INDEX unset, so cross-node KV transfer may fail",
            rails,
            sorted(map(str, indices)),
        )
        return
    (gid_index,) = indices
    if keep_net_devices:
        log.warning(
            "Setting UCX_IB_GID_INDEX=%s for NIXL KV transfer over RoCE; keeping "
            "UCX_NET_DEVICES=%s because UCX_TLS allows TCP",
            gid_index,
            os.environ.get("UCX_NET_DEVICES"),
        )
        os.environ["UCX_IB_GID_INDEX"] = str(gid_index)
        return
    devices = ",".join(f"{r}:1" for r in rails)
    log.warning(
        "Setting UCX_IB_GID_INDEX=%s and UCX_NET_DEVICES=%s (was %s) for NIXL "
        "KV transfer over RoCE",
        gid_index,
        devices,
        os.environ.get("UCX_NET_DEVICES"),
    )
    os.environ["UCX_IB_GID_INDEX"] = str(gid_index)
    os.environ["UCX_NET_DEVICES"] = devices


def configure_kv_transfer_ucx_env(transceiver_cfg: Any) -> None:
    """Set the UCX environment when the effective KV transfer backend is NIXL.

    Some clusters inject ``UCX_TLS=tcp`` into every container, which NIXL >= 1.5
    rejects on GPU nodes; on RoCE fabrics UCX also needs the rails' routable GID
    to cross nodes. Call before ``AsyncLLM``: TRT-LLM's Ray executor copies this
    process's ``os.environ`` to every GPU worker.

    Args:
        transceiver_cfg: The ``cache_transceiver_config`` passed to ``AsyncLLM`` (a
            dict from ``trtllm_kwargs``, a ``CacheTransceiverConfig``, or None).
    """
    if isinstance(transceiver_cfg, dict):
        backend = transceiver_cfg.get("backend")
    else:
        backend = getattr(transceiver_cfg, "backend", None)
    if backend is None:
        return
    backend = str(backend).upper()
    if backend == "DEFAULT":
        # Defer the optional TRT-LLM import and use its legacy selector priority.
        from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig

        if not isinstance(transceiver_cfg, CacheTransceiverConfig):
            transceiver_cfg = CacheTransceiverConfig(backend="DEFAULT")
        backend, _ = transceiver_cfg._resolve_default_backend()
    if backend != "NIXL":
        return
    tls = os.environ.get("UCX_TLS")
    # Unset is fine: NIXL validates only an explicit UCX_TLS.
    if tls is not None and not ucx_tls_enables_cuda(tls):
        log.warning(
            "Replacing UCX_TLS=%s with %s: NIXL's UCX backend for the KV cache "
            "transceiver needs a CUDA transport on GPU nodes",
            tls,
            NIXL_UCX_TLS,
        )
        os.environ["UCX_TLS"] = NIXL_UCX_TLS
        tls = NIXL_UCX_TLS
    # RDMA port names cannot serve as UCX TCP network interfaces, but an RDMA
    # transport listed beside TCP still needs the routable GID.
    _configure_roce_rails(keep_net_devices=tls is not None and _keep_tcp_devices(tls))
