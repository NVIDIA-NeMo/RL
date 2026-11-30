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

import gc
import mmap
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch

# Module-level megatron imports would break COLLECTION on non-mcore CI shards
# (marks only deselect at run time); skip collection gracefully instead.
pytest.importorskip("megatron.core.optimizer")

from megatron.core.optimizer import ChainedOptimizer

from nemo_rl.models.megatron import optimizer_offload as offload_mod
from nemo_rl.models.megatron.optimizer_offload import (
    OptimizerStateOffloader,
    _HostChunk,
    _owns_its_storage,
    _storage_use_count,
)

pytestmark = pytest.mark.mcore

_REQUIRES_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)


class _StubOptimizer:
    """Minimal MegatronOptimizer double exposing both state and _get_state()."""

    config = None
    is_stub_optimizer = False

    def __init__(self, state: dict[Any, dict[str, Any]]) -> None:
        self.state = state
        self.param_groups: list[dict[str, Any]] = []
        self.model_chunks: list[Any] = []

    def _get_state(self) -> dict[Any, dict[str, Any]]:
        return self.state


class _TensorSubclass(torch.Tensor):
    pass


def test_negative_pinned_buffer_gb_raises() -> None:
    with pytest.raises(
        ValueError, match="megatron_cfg.optimizer_offload_pinned_buffer_gb"
    ):
        OptimizerStateOffloader(pinned_buffer_gb=-0.1)

    OptimizerStateOffloader(pinned_buffer_gb=0.0)
    OptimizerStateOffloader(pinned_buffer_gb=None)


def test_owns_its_storage_checks_exclusivity_contiguity_and_type() -> None:
    sole_count = _storage_use_count(torch.empty(1))

    plain = torch.arange(8, dtype=torch.float32)
    assert _owns_its_storage(plain, sole_owner_count=sole_count)

    # Another live TensorImpl on the same storage must disqualify in-place resize.
    alias = plain.view_as(plain)
    assert not _owns_its_storage(plain, sole_owner_count=sole_count)
    del alias
    assert _owns_its_storage(plain, sole_owner_count=sole_count)

    # A slice whose base tensor died still does not span its whole storage.
    prefix_slice = torch.empty(8)[0:4]
    assert not _owns_its_storage(prefix_slice, sole_owner_count=sole_count)

    offset_slice = torch.empty(8)[4:8]
    assert not _owns_its_storage(offset_slice, sole_owner_count=sole_count)

    transposed = torch.empty(2, 3).t()
    assert not _owns_its_storage(transposed, sole_owner_count=sole_count)

    sub = torch.empty(4).as_subclass(_TensorSubclass)
    assert not _owns_its_storage(sub, sole_owner_count=sole_count)


def test_host_chunk_mmap_isolation_and_error_clearing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registered: list[tuple[int, int, int]] = []
    unregistered: list[int] = []
    cleared: list[bool] = []

    fake_cudart = SimpleNamespace(
        cudaHostRegister=lambda ptr, size, flags: (
            registered.append((ptr, size, flags)) or 0
        ),
        cudaHostUnregister=lambda ptr: unregistered.append(ptr) or 0,
    )
    monkeypatch.setattr(offload_mod, "_cudart", lambda: fake_cudart)
    monkeypatch.setattr(
        offload_mod, "_clear_cuda_last_error", lambda: cleared.append(True)
    )
    monkeypatch.setattr(torch.cuda, "check_error", lambda code: None)

    # Two tiny persistent chunks must get distinct, page-aligned OS page ranges.
    chunk_a = _HostChunk(4, persistent=True)
    chunk_b = _HostChunk(4, persistent=True)
    assert len(registered) == 2
    (ptr_a, size_a, _), (ptr_b, size_b, _) = registered
    assert ptr_a % mmap.PAGESIZE == 0
    assert ptr_b % mmap.PAGESIZE == 0
    assert size_a == mmap.PAGESIZE
    assert size_b == mmap.PAGESIZE
    assert abs(ptr_a - ptr_b) >= mmap.PAGESIZE
    assert chunk_a.acquire().numel() == 4

    chunk_a.close()
    chunk_a.close()  # idempotent
    assert unregistered == [ptr_a]
    assert chunk_a.buffer is None
    assert cleared == []

    # Non-zero unregister return clears the sticky error.
    fake_cudart.cudaHostUnregister = lambda ptr: unregistered.append(ptr) or 4
    chunk_b.close()
    assert unregistered == [ptr_a, ptr_b]
    assert cleared == [True]

    # Failed cudaHostRegister warns, clears sticky CUDA error, and stays pageable.
    class _FakeCudaError(RuntimeError):
        pass

    monkeypatch.setattr(torch.cuda, "CudaError", _FakeCudaError)
    monkeypatch.setattr(
        torch.cuda,
        "check_error",
        lambda code: (_ for _ in ()).throw(_FakeCudaError("memlock limit")),
    )
    cleared.clear()
    with pytest.warns(UserWarning, match="stays pageable"):
        fallback_chunk = _HostChunk(16, persistent=True)
    assert cleared == [True]
    assert fallback_chunk._registered_ptr is None
    assert fallback_chunk.acquire().numel() == 16
    fallback_chunk.close()


def test_worker_move_optimizer_delegation_and_invalid_device() -> None:
    pytest.importorskip("megatron.bridge")
    # Deferred so standalone optimizer_offload tests do not require megatron.bridge.
    from nemo_rl.models.policy.workers.megatron_policy_worker import (
        MegatronPolicyWorkerImpl,
    )
    from nemo_rl.models.value.workers.megatron_value_worker import (
        MegatronValueWorkerImpl,
    )

    for worker_cls in (MegatronPolicyWorkerImpl, MegatronValueWorkerImpl):
        worker = object.__new__(worker_cls)
        worker.optimizer = MagicMock(name="optimizer")
        worker._optimizer_offloader = MagicMock(name="offloader")

        worker.move_optimizer("cpu")
        worker._optimizer_offloader.offload.assert_called_once_with(worker.optimizer)

        worker.move_optimizer("cuda")
        worker._optimizer_offloader.reload.assert_called_once_with(worker.optimizer)

        with pytest.raises(ValueError, match="Invalid device"):
            worker.move_optimizer("meta")


@_REQUIRES_CUDA
@pytest.mark.parametrize("use_chained", [False, True])
@pytest.mark.parametrize("cap_mode", ["all", "zero", "partial"])
def test_round_trip_preserves_identity_and_values_across_caps(
    monkeypatch: pytest.MonkeyPatch,
    use_chained: bool,
    cap_mode: str,
) -> None:
    chunk_limit = 2 * mmap.PAGESIZE
    monkeypatch.setattr(offload_mod, "_CHUNK_BYTES", chunk_limit)

    # Small 4-byte CUDA step tensors bracket >chunk_limit buffers to exercise
    # multi-chunk splitting and page isolation of small persistent chunks.
    s1 = {
        "p0": {
            "step": torch.tensor(3.0, device="cuda"),
            "exp_avg": torch.linspace(-1.0, 1.0, chunk_limit // 4 + 17, device="cuda"),
        },
        "p1": {
            "exp_avg_sq": torch.arange(
                300, device="cuda", dtype=torch.bfloat16
            ).reshape(15, 20),
            "non_tensor": 7,
        },
    }
    s2 = {
        "p2": {
            "step": torch.tensor(9.0, device="cuda"),
            "exp_avg": torch.linspace(2.0, 5.0, chunk_limit // 4 + 9, device="cuda"),
        }
    }

    if use_chained:
        optimizer: Any = ChainedOptimizer([_StubOptimizer(s1), _StubOptimizer(s2)])
        states = [s1["p0"], s1["p1"], s2["p2"]]
    else:
        merged = {**s1, **s2}
        optimizer = _StubOptimizer(merged)
        states = [merged["p0"], merged["p1"], merged["p2"]]

    tensors = [
        v for state in states for v in state.values() if isinstance(v, torch.Tensor)
    ]
    expected = [t.detach().cpu().clone() for t in tensors]
    orig_ids = [id(t) for t in tensors]

    first_two_bytes = sum(t.untyped_storage().nbytes() for t in tensors[:2]) + 512
    if cap_mode == "all":
        cap_gb = None
    elif cap_mode == "zero":
        cap_gb = 0.0
    else:
        cap_gb = first_two_bytes / 2**30

    offloader = OptimizerStateOffloader(pinned_buffer_gb=cap_gb)
    offloader.offload(optimizer)

    for t in tensors:
        assert t.is_cuda
        assert t.untyped_storage().nbytes() == 0

    persistent_flags = [slot.chunk.persistent for slot in offloader._slots]
    if cap_mode == "all":
        assert all(persistent_flags)
        assert all(
            slot.chunk.buffer is not None and slot.chunk.buffer.is_pinned()
            for slot in offloader._slots
        )
    elif cap_mode == "zero":
        assert not any(persistent_flags)
    else:
        assert any(persistent_flags) and not all(persistent_flags)

    # Back-to-back offload (as in offload_before_refit -> offload_after_refit) is a no-op.
    chunks_first = [slot.chunk for slot in offloader._slots]
    offloader.offload(optimizer)
    assert [slot.chunk for slot in offloader._slots] == chunks_first

    offloader.reload(optimizer)
    offloader.reload(optimizer)  # idempotent when already resident

    after = [
        v for state in states for v in state.values() if isinstance(v, torch.Tensor)
    ]
    assert [id(t) for t in after] == orig_ids
    for actual, exp in zip(after, expected):
        assert actual.is_cuda
        assert actual.untyped_storage().nbytes() == exp.untyped_storage().nbytes()
        assert torch.equal(actual.cpu(), exp)
    assert s1["p1"]["non_tensor"] == 7

    for slot in offloader._slots:
        if slot.chunk.persistent:
            assert slot.chunk.buffer is not None
        else:
            assert slot.chunk.buffer is None

    # A second cycle reuses the same plan and chunks.
    offloader.offload(optimizer)
    assert [slot.chunk for slot in offloader._slots] == chunks_first
    offloader.reload(optimizer)
    for actual, exp in zip(after, expected):
        assert torch.equal(actual.cpu(), exp)


@_REQUIRES_CUDA
def test_fallback_for_views_shared_storage_duplicates_and_subclasses() -> None:
    sole = torch.arange(16, dtype=torch.float32, device="cuda")
    shared_base = torch.arange(32, dtype=torch.float32, device="cuda")
    view_slice = shared_base[4:12]

    aliased_full = torch.linspace(0.0, 3.0, 8, device="cuda")
    external_alias = aliased_full.view_as(aliased_full)

    duplicated = torch.arange(6, dtype=torch.float32, device="cuda")
    sub = torch.arange(4, dtype=torch.float32, device="cuda").as_subclass(
        _TensorSubclass
    )

    state: dict[Any, dict[str, Any]] = {
        "g0": {
            "sole": sole,
            "view": view_slice,
            "aliased": aliased_full,
            "dup_a": duplicated,
            "dup_b": duplicated,
            "sub": sub,
        }
    }
    expected_shared_base = shared_base.cpu().clone()
    expected_alias = external_alias.cpu().clone()
    expected = {k: v.cpu().clone() for k, v in state["g0"].items()}

    offloader = OptimizerStateOffloader(pinned_buffer_gb=None)
    optimizer: Any = _StubOptimizer(state)
    offloader.offload(optimizer)

    # Only `sole` may have its storage resized in place; external aliases stay intact.
    assert state["g0"]["sole"] is sole
    assert sole.untyped_storage().nbytes() == 0
    assert shared_base.untyped_storage().nbytes() > 0
    assert torch.equal(shared_base.cpu(), expected_shared_base)
    assert external_alias.untyped_storage().nbytes() > 0
    assert torch.equal(external_alias.cpu(), expected_alias)
    for key in ("view", "aliased", "dup_a", "dup_b", "sub"):
        assert not state["g0"][key].is_cuda

    offloader.reload(optimizer)
    assert state["g0"]["sole"] is sole
    for key, exp in expected.items():
        actual = state["g0"][key]
        assert actual.is_cuda
        assert torch.equal(actual.cpu(), exp)


@_REQUIRES_CUDA
def test_plan_rebuilds_when_state_tensors_change_or_expire() -> None:
    t_keep = torch.arange(32, dtype=torch.float32, device="cuda")
    t_drop = torch.arange(16, dtype=torch.float32, device="cuda")
    state: dict[Any, dict[str, Any]] = {
        "keep": {"m": t_keep},
        "drop": {"m": t_drop},
    }
    optimizer: Any = _StubOptimizer(state)
    offloader = OptimizerStateOffloader(pinned_buffer_gb=None)

    offloader.offload(optimizer)
    old_chunks = {slot.chunk for slot in offloader._slots}
    offloader.reload(optimizer)

    # Drop one tensor (letting its weakref die) and add a differently sized one.
    del state["drop"]
    del t_drop
    gc.collect()
    t_new = torch.linspace(10.0, 20.0, 48, device="cuda")
    state["new"] = {"m": t_new}

    expected_keep = t_keep.cpu().clone()
    expected_new = t_new.cpu().clone()

    offloader.offload(optimizer)
    assert all(c._registered_ptr is None and c.buffer is None for c in old_chunks)
    offloader.reload(optimizer)

    assert state["keep"]["m"] is t_keep
    assert state["new"]["m"] is t_new
    assert torch.equal(t_keep.cpu(), expected_keep)
    assert torch.equal(t_new.cpu(), expected_new)


@_REQUIRES_CUDA
def test_pin_failure_on_gpu_clears_sticky_cuda_error_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_cudart = offload_mod._cudart()

    # Invalid flags (0xFFFFFFFF) make real libcudart fail with cudaErrorInvalidValue
    # AND set the calling thread's sticky CUDA error.
    wrapped_cudart = SimpleNamespace(
        cudaHostRegister=lambda ptr, size, flags: real_cudart.cudaHostRegister(
            ptr, size, 0xFFFFFFFF
        ),
        cudaHostUnregister=real_cudart.cudaHostUnregister,
    )
    monkeypatch.setattr(offload_mod, "_cudart", lambda: wrapped_cudart)

    tensor = torch.linspace(-3.0, 3.0, 128, device="cuda")
    expected = tensor.cpu().clone()
    optimizer: Any = _StubOptimizer({"p": {"exp_avg": tensor}})
    offloader = OptimizerStateOffloader(pinned_buffer_gb=None)

    with pytest.warns(UserWarning, match="stays pageable"):
        offloader.offload(optimizer)

    # A kernel + CUDA allocation here would raise if sticky cudaGetLastError() leaked.
    probe = (torch.ones(8, device="cuda") + 1.0).sum().item()
    assert probe == 16.0

    offloader.reload(optimizer)
    assert torch.equal(tensor.cpu(), expected)
