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
"""Tests for NUMA-aware CPU affinity and memory binding.

Unit tests run anywhere (no GPU needed). The benchmark test
(TestNUMABindingBenchmark) requires a GPU and libnuma and is
skipped otherwise — run it inside the RL container on a DGX/GB200
to validate that binding actually improves D2H performance.
"""

import os
import subprocess
import sys
import tempfile

import pytest

from nemo_rl.distributed import numa_utils
from nemo_rl.distributed.numa_utils import (
    _get_numa_node,
    _load_libnuma,
    _normalize_pci_bus_id,
    _parse_cpulist,
    _resolve_gpu_cpulist_from_sysfs,
    _set_numa_preferred,
    bind_to_gpu_numa,
    resolve_visible_gpu_id,
)

# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------


def _write_affinity_file_from_topo() -> str | None:
    """Parse nvidia-smi topo and write a GPU→cpulist affinity file.

    Mirrors the production probe in ray.sub: the "CPU Affinity" column is
    unreliable on GB200 (empty for GPUs not directly attached to a socket), so
    ray.sub reads the "NUMA Affinity" column and looks up the node-local CPU
    list from sysfs. We do the same here so the benchmark can't drift from
    production:

      nvidia-smi topo -m | awk '/^GPU[0-9]/ { numa=$(NF-1); ... }'
        → cat /sys/devices/system/node/node<numa>/cpulist

    nvidia-smi topo -m output format (GB200 NVL72 example):

            GPU0  ... NIC5  CPU Affinity  NUMA Affinity  GPU NUMA ID
        GPU0  X   ... SYS   0-71          0              N/A
        GPU2 ...      NODE   72-143        1              N/A
        NIC0 ...       X
        ...

    The header row is indented (starts with whitespace) and NIC rows start with
    "NIC", so startswith("GPU") skips both. On a GPU row the trailing
    whitespace-split columns are:
        parts[-3] = CPU Affinity  (unreliable on GB200 — NOT used)
        parts[-2] = NUMA Affinity (e.g. "0"/"1") ← used; matches ray.sub's $(NF-1)
        parts[-1] = GPU NUMA ID   (e.g. "N/A")

    The resulting affinity file has one line per GPU, e.g. "2:72-143".

    Returns the path to the temp file, or None if parsing fails.
    """
    try:
        output = subprocess.run(
            ["nvidia-smi", "topo", "-m"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None

    entries: list[str] = []
    for line in output.splitlines():
        if not line.startswith("GPU"):
            continue
        parts = line.split()
        gpu_idx = parts[0].replace("GPU", "")
        # NUMA Affinity column (ray.sub parses $(NF-1)). On GB200 this is a list
        # like "0,2-17" (the GPU-local CPU NUMA node plus the GPU's HBM NUMA
        # nodes); take the first entry, which is the local CPU NUMA node.
        numa = parts[-2].split(",")[0].split("-")[0]
        if not numa.isdigit():
            continue
        try:
            with open(f"/sys/devices/system/node/node{numa}/cpulist") as nf:
                cpulist = nf.read().strip()
        except OSError:
            continue
        if cpulist:
            entries.append(f"{gpu_idx}:{cpulist}")

    if not entries:
        return None

    f = tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False)
    f.write("\n".join(entries) + "\n")
    f.flush()
    f.close()
    return f.name


def _reset_membind_to_all() -> None:
    """Reset NUMA memory policy to allow allocations from all nodes.

    Used to establish the "unbound" baseline in benchmarks. In production
    code we only bind (never unbind), so this helper is test-only.
    """
    libnuma = _load_libnuma()
    if libnuma is None:
        return

    import ctypes

    libnuma.numa_set_membind.argtypes = [ctypes.c_void_p]
    libnuma.numa_allocate_nodemask.restype = ctypes.c_void_p
    libnuma.numa_bitmask_setbit.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    libnuma.numa_bitmask_setbit.restype = ctypes.c_void_p
    libnuma.numa_bitmask_free.argtypes = [ctypes.c_void_p]
    libnuma.numa_max_node.restype = ctypes.c_int

    max_node = libnuma.numa_max_node()
    nodemask = libnuma.numa_allocate_nodemask()
    for n in range(max_node + 1):
        libnuma.numa_bitmask_setbit(nodemask, n)
    libnuma.numa_set_membind(nodemask)
    libnuma.numa_bitmask_free(nodemask)


def _reset_all_bindings() -> None:
    """Reset both CPU affinity and memory policy to unbound defaults."""
    os.sched_setaffinity(0, set(range(os.cpu_count() or 256)))
    _reset_membind_to_all()


def _patch_affinity_path(path: str):
    """Temporarily override GPU_CPU_AFFINITY_PATH in the numa_utils module."""
    import nemo_rl.distributed.numa_utils as mod

    old = mod.GPU_CPU_AFFINITY_PATH
    mod.GPU_CPU_AFFINITY_PATH = path
    return old


def _split_available_cpus() -> tuple[list[int], list[int]] | tuple[None, None]:
    """Split the CPUs available to this process into two non-empty groups.

    Lets the CPU-binding tests exercise a real ``os.sched_setaffinity`` on any
    host instead of hard-coding a 144-CPU (GB200) layout that fails on smaller
    machines. Returns ``(group0, group1)`` as sorted lists, or ``(None, None)``
    when there are fewer than 2 available CPUs to split.
    """
    avail = sorted(os.sched_getaffinity(0))
    if len(avail) < 2:
        return None, None
    mid = len(avail) // 2
    return avail[:mid], avail[mid:]


# ---------------------------------------------------------------------------
# Pure unit tests (no GPU or libnuma required)
# ---------------------------------------------------------------------------


class TestParseCpulist:
    def test_single_range(self):
        assert _parse_cpulist("0-71") == set(range(72))

    def test_multiple_ranges(self):
        assert _parse_cpulist("0-3,8-11") == {0, 1, 2, 3, 8, 9, 10, 11}

    def test_single_values(self):
        assert _parse_cpulist("0,4,8") == {0, 4, 8}

    def test_mixed(self):
        assert _parse_cpulist("0-2,5,10-12") == {0, 1, 2, 5, 10, 11, 12}

    def test_whitespace(self):
        assert _parse_cpulist(" 0-3 , 8 ") == {0, 1, 2, 3, 8}

    def test_single_cpu(self):
        assert _parse_cpulist("42") == {42}


class TestResolveVisibleGpuId:
    """Resolve a process-local CUDA device index to its physical GPU id.

    This is the logic the vLLM TP-worker bind path relies on. It is
    hardware-independent (pure CUDA_VISIBLE_DEVICES string parsing), so it
    exercises the multi-GPU / non-zero-based-instance cases that local 2-GPU
    hosts cannot reproduce.
    """

    def test_noset_subset_maps_local_to_physical(self, monkeypatch):
        # vLLM TP=2 EngineCore for an instance on GPUs [4,5]: CVD is the
        # per-instance subset, so local index i maps to that subset's i-th GPU.
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
        assert resolve_visible_gpu_id(0) == 4
        assert resolve_visible_gpu_id(1) == 5

    def test_full_node_list(self, monkeypatch):
        # NOSET full-node list (e.g. Megatron): local index == physical index.
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
        assert resolve_visible_gpu_id(3) == 3

    def test_isolated_single_device(self, monkeypatch):
        # vLLM TP=1 / Automodel: CVD isolated to one GPU, local index is 0.
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")
        assert resolve_visible_gpu_id(0) == 5

    def test_no_cvd_returns_none(self, monkeypatch):
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        assert resolve_visible_gpu_id(0) is None

    def test_empty_cvd_returns_none(self, monkeypatch):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
        assert resolve_visible_gpu_id(0) is None

    def test_out_of_range_returns_none(self, monkeypatch):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
        assert resolve_visible_gpu_id(2) is None

    def test_non_integer_entries_return_none(self, monkeypatch):
        # e.g. MIG UUIDs — cannot map to a physical index, so skip binding.
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abc,GPU-def")
        assert resolve_visible_gpu_id(0) is None


class TestBindToGpuNuma:
    """Test bind_to_gpu_numa logic with mock affinity files."""

    def test_disabled_via_env(self, monkeypatch):
        monkeypatch.setenv("NRL_DISABLE_NUMA_BINDING", "1")
        assert bind_to_gpu_numa(0) is False

    def test_missing_affinity_file_without_sysfs_fallback_logs_info(
        self, monkeypatch, caplog
    ):
        monkeypatch.delenv("NRL_DISABLE_NUMA_BINDING", raising=False)
        monkeypatch.setattr(
            numa_utils, "_resolve_gpu_cpulist_from_sysfs", lambda gpu_id: None
        )

        old_path = _patch_affinity_path("/nonexistent/path")
        try:
            with caplog.at_level("INFO", logger="nemo_rl.distributed.numa_utils"):
                assert bind_to_gpu_numa(0) is False
            assert "NUMA binding skipped for GPU 0" in caplog.text
        finally:
            _patch_affinity_path(old_path)

    def test_missing_affinity_file_falls_back_to_sysfs(self, monkeypatch):
        monkeypatch.delenv("NRL_DISABLE_NUMA_BINDING", raising=False)
        monkeypatch.setenv("NRL_DISABLE_NUMA_PREFERRED", "1")

        group0, group1 = _split_available_cpus()
        if group1 is None:
            pytest.skip("need >= 2 available CPUs to exercise NUMA CPU binding")
        cpus1 = ",".join(map(str, group1))
        monkeypatch.setattr(
            numa_utils,
            "_resolve_gpu_cpulist_from_sysfs",
            lambda gpu_id: cpus1 if gpu_id == 4 else None,
        )

        old_path = _patch_affinity_path("/nonexistent/path")
        try:
            assert bind_to_gpu_numa(4) is True
            assert os.sched_getaffinity(0) == set(group1)
        finally:
            _patch_affinity_path(old_path)
            _reset_all_bindings()

    def test_sysfs_fallback_preserves_inherited_cpu_mask(self, monkeypatch):
        monkeypatch.delenv("NRL_DISABLE_NUMA_BINDING", raising=False)
        monkeypatch.setenv("NRL_DISABLE_NUMA_PREFERRED", "1")

        group0, group1 = _split_available_cpus()
        if group1 is None:
            pytest.skip("need >= 2 available CPUs to exercise NUMA CPU binding")
        # Restrict inherited mask to a single CPU from group1, while sysfs
        # advertises all CPUs in group0 + group1.
        restricted = {group1[0]}
        wide_cpulist = ",".join(map(str, group0 + group1))
        monkeypatch.setattr(
            numa_utils,
            "_resolve_gpu_cpulist_from_sysfs",
            lambda gpu_id: wide_cpulist,
        )

        old_path = _patch_affinity_path("/nonexistent/path")
        try:
            os.sched_setaffinity(0, restricted)
            assert bind_to_gpu_numa(0) is True
            assert os.sched_getaffinity(0) == restricted
        finally:
            _patch_affinity_path(old_path)
            _reset_all_bindings()

    def test_sysfs_fallback_skips_disjoint_inherited_cpu_mask(
        self, monkeypatch, caplog
    ):
        monkeypatch.delenv("NRL_DISABLE_NUMA_BINDING", raising=False)
        monkeypatch.setenv("NRL_DISABLE_NUMA_PREFERRED", "1")

        group0, group1 = _split_available_cpus()
        if group1 is None:
            pytest.skip("need >= 2 available CPUs to exercise NUMA CPU binding")
        cpus1 = ",".join(map(str, group1))
        monkeypatch.setattr(
            numa_utils,
            "_resolve_gpu_cpulist_from_sysfs",
            lambda gpu_id: cpus1,
        )

        old_path = _patch_affinity_path("/nonexistent/path")
        try:
            os.sched_setaffinity(0, set(group0))
            with caplog.at_level("INFO", logger="nemo_rl.distributed.numa_utils"):
                assert bind_to_gpu_numa(0) is False
            assert os.sched_getaffinity(0) == set(group0)
            assert "disjoint" in caplog.text
        finally:
            _patch_affinity_path(old_path)
            _reset_all_bindings()

    def test_affinity_file_takes_priority_over_sysfs_fallback(self, monkeypatch):
        monkeypatch.delenv("NRL_DISABLE_NUMA_BINDING", raising=False)
        monkeypatch.setenv("NRL_DISABLE_NUMA_PREFERRED", "1")

        group0, group1 = _split_available_cpus()
        if group1 is None:
            pytest.skip("need >= 2 available CPUs to exercise NUMA CPU binding")
        cpus0 = ",".join(map(str, group0))
        cpus1 = ",".join(map(str, group1))

        def _unexpected_fallback(gpu_id):
            raise AssertionError(
                "sysfs fallback must not run when affinity file exists"
            )

        monkeypatch.setattr(
            numa_utils, "_resolve_gpu_cpulist_from_sysfs", _unexpected_fallback
        )

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(f"0:{cpus0}\n1:{cpus1}\n")
            f.flush()
            old_path = _patch_affinity_path(f.name)
            try:
                assert bind_to_gpu_numa(0) is True
                assert os.sched_getaffinity(0) == set(group0)
            finally:
                _patch_affinity_path(old_path)
                os.unlink(f.name)
                _reset_all_bindings()

    def test_gpu_not_in_file(self, monkeypatch):
        monkeypatch.delenv("NRL_DISABLE_NUMA_BINDING", raising=False)
        monkeypatch.setenv("NRL_DISABLE_NUMA_PREFERRED", "1")

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("0:0-71\n1:0-71\n2:72-143\n3:72-143\n")
            f.flush()

            old_path = _patch_affinity_path(f.name)
            try:
                assert bind_to_gpu_numa(7) is False
            finally:
                _patch_affinity_path(old_path)
                os.unlink(f.name)

    def test_successful_cpu_binding(self, monkeypatch):
        """Verify sched_setaffinity is called with the correct CPU set."""
        monkeypatch.delenv("NRL_DISABLE_NUMA_BINDING", raising=False)
        monkeypatch.setenv("NRL_DISABLE_NUMA_PREFERRED", "1")

        # Derive the cpulist from the CPUs actually available to this process so
        # the test is host-portable. GPUs 0/1 map to the first CPU group, GPUs
        # 2/3 to the second; binding GPU 2 should land us on the second group.
        group0, group1 = _split_available_cpus()
        if group1 is None:
            pytest.skip("need >= 2 available CPUs to exercise NUMA CPU binding")
        cpus0 = ",".join(map(str, group0))
        cpus1 = ",".join(map(str, group1))

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(f"0:{cpus0}\n1:{cpus0}\n2:{cpus1}\n3:{cpus1}\n")
            f.flush()

            old_path = _patch_affinity_path(f.name)
            try:
                result = bind_to_gpu_numa(2)
                assert result is True
                bound_cpus = os.sched_getaffinity(0)
                assert bound_cpus == set(group1)
            finally:
                _patch_affinity_path(old_path)
                os.unlink(f.name)
                _reset_all_bindings()

    def test_explicit_gpu_id_ignores_cuda_visible_devices(self, monkeypatch):
        """Binding follows the explicit gpu_id, not CUDA_VISIBLE_DEVICES.

        Under ``RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1`` a worker sees the
        full node device list in ``CUDA_VISIBLE_DEVICES``, which cannot identify
        its own GPU. ``gpu_id=2`` must bind to GPU 2's CPUs even though CVD lists
        all 8 devices.
        """
        # Full-node CVD as seen under NOSET mode.
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
        monkeypatch.delenv("NRL_DISABLE_NUMA_BINDING", raising=False)
        monkeypatch.setenv("NRL_DISABLE_NUMA_PREFERRED", "1")

        group0, group1 = _split_available_cpus()
        if group1 is None:
            pytest.skip("need >= 2 available CPUs to exercise NUMA CPU binding")
        cpus0 = ",".join(map(str, group0))
        cpus1 = ",".join(map(str, group1))

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(f"0:{cpus0}\n1:{cpus0}\n2:{cpus1}\n3:{cpus1}\n")
            f.flush()

            old_path = _patch_affinity_path(f.name)
            try:
                result = bind_to_gpu_numa(2)
                assert result is True
                # gpu_id=2 maps to the second CPU group in the affinity file.
                assert os.sched_getaffinity(0) == set(group1)
            finally:
                _patch_affinity_path(old_path)
                os.unlink(f.name)
                _reset_all_bindings()


class TestSysfsNumaFallback:
    """Test in-process NVML + sysfs NUMA discovery helpers."""

    @pytest.mark.parametrize(
        "raw,expected",
        [
            (b"00000000:03:00.0", "0000:03:00.0"),
            ("00000000:84:00.0\n", "0000:84:00.0"),
            ("0000:B6:00.0", "0000:b6:00.0"),
            ("00010002:03:00.0", "00010002:03:00.0"),
        ],
    )
    def test_normalize_pci_bus_id(self, raw, expected):
        assert _normalize_pci_bus_id(raw) == expected

    def test_resolves_cpulist_from_sysfs(self, monkeypatch, tmp_path):
        pci_root = tmp_path / "pci"
        node_root = tmp_path / "node"
        (pci_root / "0000:84:00.0").mkdir(parents=True)
        (pci_root / "0000:84:00.0" / "numa_node").write_text("1\n")
        (node_root / "node1").mkdir(parents=True)
        (node_root / "node1" / "cpulist").write_text("96-191,288-383\n")

        monkeypatch.setattr(
            numa_utils,
            "_get_gpu_pci_bus_id",
            lambda gpu_id: "0000:84:00.0" if gpu_id == 4 else None,
        )
        assert (
            _resolve_gpu_cpulist_from_sysfs(
                4, pci_root=str(pci_root), node_root=str(node_root)
            )
            == "96-191,288-383"
        )
        assert (
            _resolve_gpu_cpulist_from_sysfs(
                0, pci_root=str(pci_root), node_root=str(node_root)
            )
            is None
        )

    @pytest.mark.parametrize(
        "numa_text,cpulist_text", [("-1\n", "0-3\n"), ("0\n", "\n")]
    )
    def test_skips_invalid_numa_node_or_empty_cpulist(
        self, monkeypatch, tmp_path, numa_text, cpulist_text
    ):
        pci_root = tmp_path / "pci"
        node_root = tmp_path / "node"
        (pci_root / "0000:03:00.0").mkdir(parents=True)
        (pci_root / "0000:03:00.0" / "numa_node").write_text(numa_text)
        (node_root / "node0").mkdir(parents=True)
        (node_root / "node0" / "cpulist").write_text(cpulist_text)

        monkeypatch.setattr(
            numa_utils, "_get_gpu_pci_bus_id", lambda gpu_id: "0000:03:00.0"
        )
        assert (
            _resolve_gpu_cpulist_from_sysfs(
                0, pci_root=str(pci_root), node_root=str(node_root)
            )
            is None
        )

    def test_get_gpu_pci_bus_id_prefers_cuda_uuid_when_initialized(self, monkeypatch):
        from contextlib import nullcontext
        from types import SimpleNamespace

        import pynvml

        from nemo_rl.utils import nvml as nvml_mod

        called: list[tuple[str, object]] = []

        def _by_uuid(uuid_str):
            called.append(("uuid", uuid_str))
            return "handle_uuid"

        def _by_index(idx):
            called.append(("index", idx))
            return "handle_index"

        monkeypatch.setattr(nvml_mod, "nvml_context", lambda: nullcontext())
        monkeypatch.setattr(
            numa_utils,
            "_get_initialized_cuda_device_uuid",
            lambda: "GPU-11111111-2222-3333-4444-555555555555",
        )
        monkeypatch.setattr(pynvml, "nvmlDeviceGetHandleByUUID", _by_uuid)
        monkeypatch.setattr(pynvml, "nvmlDeviceGetHandleByIndex", _by_index)
        monkeypatch.setattr(
            pynvml,
            "nvmlDeviceGetPciInfo",
            lambda h: SimpleNamespace(
                busId=b"00000000:84:00.0" if h == "handle_uuid" else b"00000000:03:00.0"
            ),
        )

        assert numa_utils._get_gpu_pci_bus_id(0) == "0000:84:00.0"
        assert called == [("uuid", "GPU-11111111-2222-3333-4444-555555555555")]

        # When CUDA is not initialized, fall back to NVML index lookup.
        called.clear()
        monkeypatch.setattr(
            numa_utils, "_get_initialized_cuda_device_uuid", lambda: None
        )
        assert numa_utils._get_gpu_pci_bus_id(0) == "0000:03:00.0"
        assert called == [("index", 0)]

    def test_get_gpu_pci_bus_id_real_uuid_helper_uses_current_cuda_device(
        self, monkeypatch
    ):
        """Real UUID helper normalizes current device UUID and avoids index lookup."""
        from contextlib import nullcontext
        from types import SimpleNamespace

        import pynvml

        from nemo_rl.utils import nvml as nvml_mod

        fake_cuda = SimpleNamespace(
            is_initialized=lambda: True,
            current_device=lambda: 3,
            get_device_properties=lambda idx: SimpleNamespace(
                uuid="11111111-2222-3333-4444-555555555555" if idx == 3 else "wrong"
            ),
        )
        fake_torch = SimpleNamespace(cuda=fake_cuda)
        called: list[tuple[str, object]] = []

        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setattr(nvml_mod, "nvml_context", lambda: nullcontext())
        monkeypatch.setattr(
            pynvml,
            "nvmlDeviceGetHandleByUUID",
            lambda u: (called.append(("uuid", u)), "handle_uuid")[1],
        )
        monkeypatch.setattr(
            pynvml,
            "nvmlDeviceGetHandleByIndex",
            lambda i: (called.append(("index", i)), "handle_index")[1],
        )
        monkeypatch.setattr(
            pynvml,
            "nvmlDeviceGetPciInfo",
            lambda h: SimpleNamespace(busId=b"00000000:84:00.0"),
        )

        assert numa_utils._get_gpu_pci_bus_id(0) == "0000:84:00.0"
        assert called == [("uuid", "GPU-11111111-2222-3333-4444-555555555555")]

    def test_get_initialized_cuda_device_uuid_skips_when_torch_absent_or_uninitialized(
        self, monkeypatch
    ):
        """No CUDA device/property queries when torch is absent or CUDA is uninitialized."""
        from types import SimpleNamespace

        monkeypatch.delitem(sys.modules, "torch", raising=False)
        assert numa_utils._get_initialized_cuda_device_uuid() is None

        def _should_not_query(*_args, **_kwargs):
            raise AssertionError("CUDA device query called before initialization")

        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(
                is_initialized=lambda: False,
                current_device=_should_not_query,
                get_device_properties=_should_not_query,
            )
        )
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        assert numa_utils._get_initialized_cuda_device_uuid() is None

    def test_affinity_file_named_nvml_sysfs_does_not_trigger_fallback_masking(
        self, monkeypatch, tmp_path
    ):
        """An existing file literally named 'NVML+sysfs' is not treated as fallback."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "NVML+sysfs").write_text("4:0-3\n")
        monkeypatch.setattr(numa_utils, "GPU_CPU_AFFINITY_PATH", "NVML+sysfs")
        monkeypatch.setattr(numa_utils, "_set_numa_preferred", lambda _cpus: True)

        applied: list[set[int]] = []
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {6, 7}, raising=False)
        monkeypatch.setattr(
            os,
            "sched_setaffinity",
            lambda _pid, cpus: applied.append(set(cpus)),
            raising=False,
        )

        assert numa_utils.bind_to_gpu_numa(4) is True
        assert applied == [{0, 1, 2, 3}]

    def test_sysfs_fallback_logs_intersected_cpu_set(
        self, monkeypatch, tmp_path, caplog
    ):
        """Success log reports the intersected CPU set actually passed to sched_setaffinity."""
        import logging

        monkeypatch.setattr(
            numa_utils, "GPU_CPU_AFFINITY_PATH", str(tmp_path / "missing")
        )
        monkeypatch.setattr(
            numa_utils, "_resolve_gpu_cpulist_from_sysfs", lambda _gpu: "0-7"
        )
        monkeypatch.setattr(numa_utils, "_set_numa_preferred", lambda _cpus: True)
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {6, 7}, raising=False)
        applied: list[set[int]] = []
        monkeypatch.setattr(
            os,
            "sched_setaffinity",
            lambda _pid, cpus: applied.append(set(cpus)),
            raising=False,
        )

        with caplog.at_level(logging.INFO, logger=numa_utils.logger.name):
            assert numa_utils.bind_to_gpu_numa(0) is True
        assert applied == [{6, 7}]
        assert "[6, 7]" in caplog.text
        assert "0-7" not in caplog.text


class TestSetNumaPreferred:
    """Test the preferred-node memory policy with libnuma (skipped if libnuma unavailable)."""

    @pytest.fixture(autouse=True)
    def _check_libnuma(self):
        if _load_libnuma() is None:
            pytest.skip("libnuma.so.1 not available")

    def test_preferred_disabled(self, monkeypatch):
        monkeypatch.setenv("NRL_DISABLE_NUMA_PREFERRED", "1")
        assert _set_numa_preferred({0, 1, 2}) is False

    def test_deprecated_membind_env_still_disables(self, monkeypatch, caplog):
        monkeypatch.delenv("NRL_DISABLE_NUMA_PREFERRED", raising=False)
        monkeypatch.setenv("NRL_DISABLE_NUMA_MEMBIND", "1")
        with caplog.at_level("WARNING", logger="nemo_rl.distributed.numa_utils"):
            assert _set_numa_preferred({0, 1, 2}) is False
        assert "NRL_DISABLE_NUMA_MEMBIND is deprecated" in caplog.text

    def test_preferred_succeeds(self, monkeypatch):
        monkeypatch.delenv("NRL_DISABLE_NUMA_PREFERRED", raising=False)
        monkeypatch.delenv("NRL_DISABLE_NUMA_MEMBIND", raising=False)
        cpus = os.sched_getaffinity(0)
        assert _set_numa_preferred(cpus) is True

    def test_prefers_local_node_instead_of_binding(self, monkeypatch):
        # A hard bind (MPOL_BIND) OOM-kills a worker once its node is full even
        # when other nodes have free memory; MPOL_PREFERRED spills over instead.
        import ctypes

        monkeypatch.delenv("NRL_DISABLE_NUMA_PREFERRED", raising=False)
        monkeypatch.delenv("NRL_DISABLE_NUMA_MEMBIND", raising=False)
        libnuma = _load_libnuma()
        libnuma.get_mempolicy.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_void_p,
            ctypes.c_ulong,
        ]
        libnuma.get_mempolicy.restype = ctypes.c_int
        libnuma.numa_preferred.restype = ctypes.c_int
        cpus = os.sched_getaffinity(0)
        try:
            assert _set_numa_preferred(cpus) is True
            mode = ctypes.c_int(-1)
            assert libnuma.get_mempolicy(ctypes.byref(mode), None, 0, None, 0) == 0
            assert mode.value == 1  # MPOL_PREFERRED; MPOL_BIND would be 2
            assert libnuma.numa_preferred() == _get_numa_node(libnuma, cpus)
        finally:
            libnuma.numa_set_localalloc()

    def test_get_numa_node_valid(self):
        libnuma = _load_libnuma()
        node = _get_numa_node(libnuma, {0})
        assert node >= 0


# ---------------------------------------------------------------------------
# GPU benchmark test — validates binding has measurable impact on D2H
# ---------------------------------------------------------------------------

HAS_CUDA = False
try:
    import torch

    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    pass

HAS_LIBNUMA = _load_libnuma() is not None


@pytest.mark.skipif(not HAS_CUDA, reason="No CUDA GPU available")
@pytest.mark.skipif(not HAS_LIBNUMA, reason="libnuma.so.1 not available")
class TestNUMABindingBenchmark:
    """D2H bandwidth benchmark to validate NUMA binding impact.

    Run inside the RL container on a multi-socket node (DGX or GB200):

        CUDA_VISIBLE_DEVICES=0 pytest tests/unit/distributed/test_numa_utils.py::TestNUMABindingBenchmark -v -s

    The test measures D2H copy time with and without NUMA binding and
    reports the speedup. It also verifies the process is correctly bound
    to the expected NUMA node for the assigned GPU.
    """

    TENSOR_ELEMENTS = 64 * 1024 * 1024  # 256 MB at float32
    WARMUP_ITERS = 10
    BENCH_ITERS = 50

    def _d2h_bandwidth_ms(self) -> float:
        """Measure average D2H copy time in milliseconds."""
        t_gpu = torch.randn(self.TENSOR_ELEMENTS, device="cuda", dtype=torch.float32)

        for _ in range(self.WARMUP_ITERS):
            _ = t_gpu.to("cpu", non_blocking=True)
            torch.cuda.synchronize()

        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()
        for _ in range(self.BENCH_ITERS):
            _ = t_gpu.to("cpu", non_blocking=True)
        end.record()
        torch.cuda.synchronize()

        return start.elapsed_time(end) / self.BENCH_ITERS

    def test_d2h_with_numa_binding(self):
        """Measure D2H bandwidth before and after NUMA binding.

        This test does NOT assert a specific speedup (it varies by
        platform) — it reports the numbers so you can compare.
        The key assertion is that binding succeeds and the process
        ends up on the expected NUMA node.
        """
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not cvd:
            pytest.skip(
                "CUDA_VISIBLE_DEVICES not set — run with CUDA_VISIBLE_DEVICES=N"
            )

        # Baseline: reset to fully unbound (all CPUs, all NUMA nodes)
        _reset_all_bindings()
        unbound_ms = self._d2h_bandwidth_ms()

        # Generate the affinity file from live nvidia-smi topo
        affinity_file = _write_affinity_file_from_topo()
        if affinity_file is None:
            pytest.skip("Could not parse nvidia-smi topo output")

        # Apply NUMA binding (CPU affinity + preferred memory node)
        old_path = _patch_affinity_path(affinity_file)
        gpu_str = cvd.split(",")[0]
        try:
            result = bind_to_gpu_numa(int(gpu_str))
            assert result is True, f"bind_to_gpu_numa() failed for GPU {gpu_str}"
        finally:
            _patch_affinity_path(old_path)

        bound_cpus = os.sched_getaffinity(0)
        libnuma = _load_libnuma()
        numa_node = _get_numa_node(libnuma, bound_cpus)
        assert numa_node >= 0, (
            f"Could not determine NUMA node for CPU {min(bound_cpus)}"
        )

        bound_ms = self._d2h_bandwidth_ms()
        speedup = unbound_ms / bound_ms if bound_ms > 0 else float("inf")

        print(f"\n{'=' * 60}")
        print(f"NUMA Binding D2H Benchmark (GPU {gpu_str})")
        print(f"{'=' * 60}")
        print(
            f"  Tensor size:    {self.TENSOR_ELEMENTS * 4 / 1024 / 1024:.0f} MB (float32)"
        )
        print(f"  Iterations:     {self.BENCH_ITERS}")
        print(f"  Unbound D2H:    {unbound_ms:.3f} ms/iter")
        print(f"  Bound D2H:      {bound_ms:.3f} ms/iter")
        print(f"  Speedup:        {speedup:.3f}x")
        print(f"  Bound CPUs:     {min(bound_cpus)}-{max(bound_cpus)}")
        print(f"  NUMA node:      {numa_node}")
        print(f"{'=' * 60}")

        os.unlink(affinity_file)
        _reset_all_bindings()

    def test_actor_mapping_correctness(self):
        """Verify that bind_to_gpu_numa places the process on the correct NUMA node.

        For each GPU on the node, sets CUDA_VISIBLE_DEVICES, calls
        bind_to_gpu_numa, and checks that the resulting CPU affinity
        and NUMA node match nvidia-smi topo.
        """
        affinity_file = _write_affinity_file_from_topo()
        if affinity_file is None:
            pytest.skip("Could not parse nvidia-smi topo output")

        # Read back the affinity file to get the expected mapping
        gpu_map: dict[str, str] = {}
        with open(affinity_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    idx, cpulist = line.split(":", 1)
                    gpu_map[idx] = cpulist

        libnuma = _load_libnuma()
        old_path = _patch_affinity_path(affinity_file)

        results = []
        try:
            for gpu_idx, expected_cpulist in gpu_map.items():
                _reset_all_bindings()

                result = bind_to_gpu_numa(int(gpu_idx))
                assert result is True, f"bind_to_gpu_numa() failed for GPU {gpu_idx}"

                bound_cpus = os.sched_getaffinity(0)
                expected_cpus = _parse_cpulist(expected_cpulist)
                assert bound_cpus == expected_cpus, (
                    f"GPU {gpu_idx}: expected CPUs {expected_cpulist}, "
                    f"got {min(bound_cpus)}-{max(bound_cpus)}"
                )

                numa_node = _get_numa_node(libnuma, bound_cpus)
                results.append((gpu_idx, expected_cpulist, numa_node))
        finally:
            _patch_affinity_path(old_path)
            _reset_all_bindings()
            os.unlink(affinity_file)

        print(f"\n{'=' * 60}")
        print("Actor → GPU → NUMA Mapping Verification")
        print(f"{'=' * 60}")
        for gpu_idx, cpulist, numa_node in results:
            print(f"  GPU {gpu_idx} → CPUs {cpulist} → NUMA node {numa_node}")
        print(f"{'=' * 60}")


# ----------------------------------------------------------------------------- sockets
def _fake_nodes(root, layout: dict[int, str]) -> str:
    for node, cpulist in layout.items():
        d = root / f"node{node}"
        d.mkdir(parents=True)
        (d / "cpulist").write_text(cpulist + "\n")
    return str(root)


def test_cpu_nodes_gb300_tray_ignores_gpu_memory_nodes(tmp_path):
    from nemo_rl.distributed.numa_utils import cpu_nodes

    layout = {0: "0-71", 1: "72-143", **{n: "" for n in range(2, 34)}}
    nodes = cpu_nodes(_fake_nodes(tmp_path / "node", layout))
    assert sorted(nodes) == [0, 1]
    assert len(nodes[0]) == 72 and max(nodes[1]) == 143


def test_cpu_nodes_single_socket(tmp_path):
    from nemo_rl.distributed.numa_utils import cpu_nodes

    assert list(cpu_nodes(_fake_nodes(tmp_path / "node", {0: "0-71", 1: ""}))) == [0]
