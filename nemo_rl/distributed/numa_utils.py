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

"""NUMA-aware CPU affinity and memory binding for GPU workers.

Uses a GPU→cpulist mapping file written by topology_probe.sh (in ray.sub)
at node startup. The file path is communicated via the NRL_GPU_CPU_AFFINITY_FILE
environment variable. See ray.sub for the writer side.

When the mapping file is absent (e.g. single-node ``uv run``, Docker, or generic
Kubernetes launches outside ``ray.sub``), ``bind_to_gpu_numa()`` falls back to
discovering the GPU's NUMA node in-process via NVML (``pynvml``) + Linux sysfs
(``/sys/bus/pci/devices/<bus>/numa_node`` and
``/sys/devices/system/node/node<N>/cpulist``). The mapping file always takes
priority when present.

Disable all binding with NRL_DISABLE_NUMA_BINDING=1.
Disable only memory policy with NRL_DISABLE_NUMA_PREFERRED=1
(NRL_DISABLE_NUMA_MEMBIND=1 is a deprecated alias).

Socket helpers (``cpu_nodes`` ... ``first_touch``) serve CPU-only processes
such as the NIXL data plane's storage units, which have no GPU to key on. A
*socket* is a NUMA node that has CPUs, read from sysfs; the CPU-less nodes
Grace systems expose for GPU memory are ignored, so a GB200/GB300 tray or a
2-socket x86 node has 2 sockets and a GH200 node has 1.
"""

import ctypes
import ctypes.util
import logging
import os
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

# IMPORTANT: This default path must stay in sync with topology_probe.sh in ray.sub.
# The canonical path is set via the NRL_GPU_CPU_AFFINITY_FILE env var exported by ray.sub.
GPU_CPU_AFFINITY_PATH = os.environ.get(
    "NRL_GPU_CPU_AFFINITY_FILE", "/tmp/nrl_gpu_cpu_affinity"
)


def bind_to_gpu_numa(gpu_id: int) -> bool:
    """Pin the current process to the NUMA-local CPUs and memory of the given GPU.

    Reads the GPU→cpulist mapping written by topology_probe.sh at node
    startup. If the mapping file is missing, falls back to resolving the GPU's
    NUMA-local CPUs in-process via NVML and Linux sysfs. Then calls
    os.sched_setaffinity() for CPU pinning and numa_set_preferred() for memory
    policy. Best-effort: failures are logged, never raised.

    Args:
        gpu_id: Node-global physical GPU index (``nvidia-smi`` numbering), which
            is how the affinity file and NVML are keyed. Passed explicitly
            because ``CUDA_VISIBLE_DEVICES`` lists all devices on the node under
            ``RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1`` and so does not
            identify a single worker's GPU. In a Ray actor this is
            ``int(ray.get_gpu_ids()[0])``.

            Resolution order:
              1. When the affinity file exists, look up ``gpu_id`` directly.
              2. Otherwise (missing file), if CUDA is already initialized and
                 the current CUDA device's UUID resolves via NVML, use that
                 UUID (requires the intended CUDA device to be current, which
                 protects against CUDA-vs-NVML enumeration order mismatches).
              3. Otherwise, fall back to NVML lookup by explicit ``gpu_id``.

    Returns True if CPU binding succeeded, False if skipped or failed.
    The memory policy is set independently and logged separately.
    """
    if os.environ.get("NRL_DISABLE_NUMA_BINDING") == "1":
        return False

    gpu = str(gpu_id)
    cpulist: str | None = None
    source = GPU_CPU_AFFINITY_PATH
    used_sysfs_fallback = False
    try:
        with open(GPU_CPU_AFFINITY_PATH) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                idx, line_cpulist = line.split(":", 1)
                if idx == gpu:
                    cpulist = line_cpulist
                    break
        if cpulist is None:
            logger.debug(
                "NUMA binding: GPU %s not found in %s", gpu, GPU_CPU_AFFINITY_PATH
            )
            return False
    except FileNotFoundError:
        cpulist = _resolve_gpu_cpulist_from_sysfs(gpu_id)
        if cpulist is None:
            logger.info(
                "NUMA binding skipped for GPU %s: %s not found and sysfs fallback unavailable",
                gpu,
                GPU_CPU_AFFINITY_PATH,
            )
            return False
        source = "NVML+sysfs"
        used_sysfs_fallback = True
    except Exception as exc:
        logger.debug("NUMA binding skipped: %s", exc)
        return False

    try:
        cpus = _parse_cpulist(cpulist)
        if not cpus:
            logger.info(
                "NUMA binding skipped for GPU %s: empty cpulist from %s", gpu, source
            )
            return False
        if used_sysfs_fallback:
            inherited = os.sched_getaffinity(0)
            cpus = cpus & inherited
            if not cpus:
                logger.info(
                    "NUMA binding skipped for GPU %s: inherited CPU affinity is disjoint from %s (%s)",
                    gpu,
                    source,
                    cpulist,
                )
                return False
        os.sched_setaffinity(0, cpus)
        logger.info(
            "NUMA CPU binding (%s): GPU %s → CPUs %s", source, gpu, sorted(cpus)
        )
        _set_numa_preferred(cpus)
        return True
    except Exception as exc:
        logger.debug("NUMA binding skipped: %s", exc)
        return False


def _normalize_pci_bus_id(bus_id: str | bytes) -> str:
    """Normalize an NVML PCI bus id to the lowercase sysfs directory name.

    NVML commonly returns an 8-hex-digit PCI domain (``00000000:03:00.0``),
    whereas Linux sysfs under ``/sys/bus/pci/devices/`` uses a 4-hex-digit
    domain (``0000:03:00.0``).
    """
    raw = bus_id.decode() if isinstance(bus_id, bytes) else bus_id
    normalized = raw.strip().lower()
    parts = normalized.split(":")
    if len(parts) == 3 and len(parts[0]) == 8 and parts[0].startswith("0000"):
        return f"{parts[0][4:]}:{parts[1]}:{parts[2]}"
    return normalized


def _get_initialized_cuda_device_uuid() -> str | None:
    """Return the current CUDA device UUID if CUDA is already initialized.

    Avoids importing or initializing CUDA on pre-CUDA callers. When CUDA is
    already initialized, resolving the device by UUID avoids CUDA-vs-NVML
    enumeration order mismatches (e.g. ``FASTEST_FIRST`` vs PCI bus order).
    """
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return None
    try:
        if not torch_mod.cuda.is_initialized():
            return None
        props = torch_mod.cuda.get_device_properties(torch_mod.cuda.current_device())
        uuid = getattr(props, "uuid", None)
        if uuid is None:
            return None
        uuid_str = str(uuid)
        return uuid_str if uuid_str.startswith("GPU-") else f"GPU-{uuid_str}"
    except Exception:
        return None


def _get_gpu_pci_bus_id(gpu_id: int) -> str | None:
    """Return the normalized PCI bus id via NVML.

    When CUDA is already initialized and the current CUDA device's UUID resolves
    via NVML, that current-device UUID takes precedence over ``gpu_id`` (the
    intended CUDA device must be current; this protects against CUDA-vs-NVML
    enumeration order mismatches). Otherwise, looks up the device by explicit
    physical ``gpu_id``.
    """
    try:
        import pynvml

        from nemo_rl.utils.nvml import nvml_context
    except ImportError:
        return None

    try:
        with nvml_context():
            cuda_uuid = _get_initialized_cuda_device_uuid()
            handle = None
            if cuda_uuid is not None:
                try:
                    handle = pynvml.nvmlDeviceGetHandleByUUID(cuda_uuid)
                except Exception:
                    handle = None
            if handle is None:
                handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
            pci_info = pynvml.nvmlDeviceGetPciInfo(handle)
            return _normalize_pci_bus_id(pci_info.busId)
    except Exception as exc:
        logger.debug("NVML PCI bus lookup failed for GPU %d: %s", gpu_id, exc)
        return None


def _resolve_gpu_cpulist_from_sysfs(
    gpu_id: int,
    *,
    pci_root: str | None = None,
    node_root: str | None = None,
) -> str | None:
    """Resolve the NUMA-local cpulist using NVML + Linux sysfs.

    Used only when the affinity map file is missing. Prefers the current CUDA
    device's UUID when CUDA is already initialized and resolvable via NVML
    (requiring the intended CUDA device to be current to avoid CUDA-vs-NVML
    enumeration order mismatches), otherwise falls back to explicit ``gpu_id``.

    Returns the raw Linux cpulist string (e.g. ``"0-95,192-287"``), or None if
    NVML is unavailable, the PCI device reports ``numa_node < 0``, or the
    node's cpulist is missing/empty.
    """
    bus_id = _get_gpu_pci_bus_id(gpu_id)
    if not bus_id:
        return None

    pci_dir = Path(pci_root or PCI_DEVICES_ROOT) / bus_id
    numa_node_file = pci_dir / "numa_node"
    try:
        numa_node = int(numa_node_file.read_text().strip())
    except (OSError, ValueError):
        return None
    if numa_node < 0:
        return None

    cpulist_file = Path(node_root or NODE_ROOT) / f"node{numa_node}" / "cpulist"
    try:
        cpulist = cpulist_file.read_text().strip()
    except OSError:
        return None
    return cpulist or None


def resolve_visible_gpu_id(local_index: int) -> int | None:
    """Map a process-local CUDA device index to its node-global physical GPU id.

    ``CUDA_VISIBLE_DEVICES`` lists the physical GPU ids visible to this process
    in device-index order, and ``local_index`` (e.g.
    ``torch.cuda.current_device()``) indexes into that list. The affinity file is
    keyed by the physical id, so return ``CUDA_VISIBLE_DEVICES[local_index]``.

    ``CUDA_VISIBLE_DEVICES`` contents depend on the worker:
      - vLLM TP>1 (``RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1``): the
        per-instance device subset, e.g. ``"4,5"``.
      - vLLM TP=1: a single isolated device, so ``local_index`` is 0.

    Returns the physical GPU id, or None if it cannot be resolved (unset CVD,
    index out of range, or non-integer entries such as MIG UUIDs).
    """
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not cvd:
        return None
    devices = cvd.split(",")
    if local_index < 0 or local_index >= len(devices):
        return None
    try:
        return int(devices[local_index])
    except ValueError:
        return None


def _load_libnuma() -> ctypes.CDLL | None:
    """Load libnuma, returning None if unavailable."""
    try:
        return ctypes.CDLL("libnuma.so.1")
    except OSError:
        return None


def _get_numa_node(libnuma: ctypes.CDLL, cpus: set[int]) -> int:
    """Return the NUMA node for the given CPU set, or -1 on failure."""
    libnuma.numa_node_of_cpu.restype = ctypes.c_int
    return libnuma.numa_node_of_cpu(min(cpus))


def _set_numa_preferred(cpus: set[int]) -> bool:
    """Prefer memory allocations on the NUMA node of the given CPUs.

    Uses ``numa_set_preferred`` (MPOL_PREFERRED), not a hard bind: pages come
    from the local node while it has room and spill to other nodes once it is
    full. A hard bind (MPOL_BIND) caps each worker at one node's memory, which
    on GB200 is half of the host RAM per Grace socket, so a host-memory peak
    such as a large Megatron checkpoint save gets the worker OOM-killed while
    the rest of the node is free.
    """
    if os.environ.get("NRL_DISABLE_NUMA_PREFERRED") == "1":
        return False
    if os.environ.get("NRL_DISABLE_NUMA_MEMBIND") == "1":
        logger.warning(
            "NRL_DISABLE_NUMA_MEMBIND is deprecated; set NRL_DISABLE_NUMA_PREFERRED=1 instead"
        )
        return False

    libnuma = _load_libnuma()
    if libnuma is None:
        logger.debug("NUMA memory policy skipped: libnuma.so.1 not available")
        return False

    try:
        numa_node = _get_numa_node(libnuma, cpus)
        if numa_node < 0:
            logger.debug(
                "NUMA memory policy skipped: numa_node_of_cpu(%d) returned %d",
                min(cpus),
                numa_node,
            )
            return False

        libnuma.numa_set_preferred.argtypes = [ctypes.c_int]
        libnuma.numa_set_preferred.restype = None
        libnuma.numa_set_preferred(numa_node)

        logger.info(
            "NUMA memory policy: preferring node %d (from CPU %d)",
            numa_node,
            min(cpus),
        )
        return True
    except Exception as exc:
        logger.debug("NUMA memory policy skipped: %s", exc)
        return False


def _parse_cpulist(cpulist: str) -> set[int]:
    """Parse a Linux cpulist string like '0-71' into a set of ints."""
    cpus: set[int] = set()
    for part in cpulist.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return cpus


# ----------------------------------------------------------------------------- sockets
NODE_ROOT = "/sys/devices/system/node"
PCI_DEVICES_ROOT = "/sys/bus/pci/devices"


def cpu_nodes(root: str = NODE_ROOT) -> dict[int, set[int]]:
    """NUMA node id -> CPUs, for nodes that have CPUs (i.e. sockets)."""
    out: dict[int, set[int]] = {}
    for d in Path(root).glob("node[0-9]*"):
        f = d / "cpulist"
        text = f.read_text().strip() if f.exists() else ""
        if text:
            out[int(d.name[4:])] = _parse_cpulist(text)
    return out


def bind_process(cpus: set[int]) -> None:
    """Pin every thread of this process (and threads it creates later) to ``cpus``."""
    for tid in os.listdir("/proc/self/task"):
        try:
            os.sched_setaffinity(int(tid), cpus)
        except OSError:
            pass


def first_touch(arr) -> None:
    """Fault every page of ``arr`` from the current (pinned) thread.

    The kernel's default first-touch policy then places the pages on this socket.
    """
    step = os.sysconf("SC_PAGE_SIZE")
    flat = arr.reshape(-1).view("uint8")
    flat[::step] = 0
    flat[-1:] = 0
