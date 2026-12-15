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

"""Unit tests for SGLang per-engine GPU placement and subprocess CVD isolation."""

import os
import sys
from collections import UserDict
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from nemo_rl.models.generation.sglang import sglang_generation as sglang_gen_mod
from nemo_rl.models.generation.sglang import sglang_worker as sglang_worker_mod
from nemo_rl.models.generation.sglang.sglang_generation import (
    SGLangGeneration,
    _validate_engine_bundles_single_node,
)
from nemo_rl.models.generation.sglang.sglang_worker import (
    SGLangGenerationWorker,
    _validate_colocated_engine_gpu_ids,
)


class TestValidateColocatedEngineGpuIds:
    """Verify contiguity checks for colocated SGLang engines."""

    def test_accepts_contiguous_gpus_without_global_cvd(self):
        _validate_colocated_engine_gpu_ids([0, 1], global_cvd=None)
        _validate_colocated_engine_gpu_ids([4, 5, 6, 7], global_cvd=None)

    def test_accepts_contiguous_local_indices_within_global_cvd(self):
        _validate_colocated_engine_gpu_ids([5, 7], global_cvd="2,3,5,7")

    def test_rejects_non_contiguous_gpus(self):
        with pytest.raises(ValueError, match="contiguous visible GPU indices"):
            _validate_colocated_engine_gpu_ids([0, 2], global_cvd=None)

    def test_rejects_gpu_missing_from_global_cvd(self):
        with pytest.raises(ValueError, match="not all present"):
            _validate_colocated_engine_gpu_ids([0, 2], global_cvd="4,5,6,7")

    def test_rejects_empty_engine_gpu_ids(self):
        with pytest.raises(ValueError, match="non-empty"):
            _validate_colocated_engine_gpu_ids([], global_cvd=None)


class TestValidateEngineBundlesSingleNode:
    """Verify each local engine's bundle slice stays on a single Ray node."""

    def test_accepts_same_node_bundles(self):
        _validate_engine_bundles_single_node([0, 1], {0: "nodeA", 1: "nodeA"})

    def test_rejects_cross_node_bundle_slice(self):
        with pytest.raises(ValueError, match="spans multiple Ray nodes"):
            _validate_engine_bundles_single_node([2, 3], {2: "nodeA", 3: "nodeB"})


def _run_start_engines_with_fake_actors(
    monkeypatch,
    *,
    reordered_gpu_ids: list[int],
    tp_size: int,
    colocated_cfg: Any,
    needs_offload: bool,
    global_cvd: str | None = None,
    bundles_to_node_id: dict[int, str] | None = None,
) -> list[dict[str, Any]]:
    """Invoke SGLangGeneration._start_engines with mocked SGLangGenerationWorker."""
    if global_cvd is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", global_cvd)

    captured: list[dict[str, Any]] = []

    class _FakeActorHandle:
        def __init__(self, record):
            self._record = record
            self.get_node_ip = SimpleNamespace(remote=lambda: "ip_ref")
            self.find_available_port = SimpleNamespace(remote=lambda start: start)
            self.init = SimpleNamespace(remote=lambda **kw: "init_ref")
            self.shutdown = SimpleNamespace(remote=lambda: None)

    class _FakeWorkerClass:
        @staticmethod
        def options(**actor_options):
            record: dict[str, Any] = {"actor_options": actor_options}

            class _Bound:
                def remote(self, *args, **kwargs):
                    record["init_args"] = args
                    record["init_kwargs"] = kwargs
                    captured.append(record)
                    return _FakeActorHandle(record)

            return _Bound()

    if bundles_to_node_id is None:
        bundles_to_node_id = {idx: "node0" for idx in range(len(reordered_gpu_ids))}

    monkeypatch.setattr(sglang_gen_mod, "SGLangGenerationWorker", _FakeWorkerClass)
    monkeypatch.setattr(
        sglang_gen_mod,
        "placement_group_table",
        lambda pg: {"bundles_to_node_id": bundles_to_node_id},
    )
    monkeypatch.setattr(
        sglang_gen_mod.ray,
        "get",
        lambda refs: ["127.0.0.1"] * len(refs) if isinstance(refs, list) else refs,
    )
    monkeypatch.setattr(
        sglang_gen_mod,
        "PlacementGroupSchedulingStrategy",
        lambda **kw: kw,
    )
    monkeypatch.setattr(
        sglang_gen_mod,
        "make_actor_runtime_env",
        lambda _: {"env_vars": {}},
    )
    monkeypatch.setattr(
        sglang_gen_mod,
        "get_nsight_config_if_pattern_matches",
        lambda _: {},
    )
    monkeypatch.setattr(
        sglang_gen_mod,
        "_allocate_rollout_engine_addr_and_ports_normal",
        lambda **kw: (
            {
                idx: {
                    "host": "127.0.0.1",
                    "port": 30001 + idx,
                    "nccl_port": 31001 + idx,
                    "dist_init_addr": f"127.0.0.1:{32001 + idx}",
                }
                for idx, _ in kw["local_all_engines"]
            },
            {},
        ),
    )

    gen: Any = SGLangGeneration.__new__(SGLangGeneration)
    gen._health_monitor = None
    gen._router_actor = None
    gen._async_loop = None
    gen._http_client = None
    gen.weight_synchronizer = None
    gen.cluster = SimpleNamespace(max_colocated_worker_groups=1)
    gen.pg = MagicMock()
    gen.pg_reordered_bundle_indices = list(range(len(reordered_gpu_ids)))
    gen.pg_reordered_gpu_ids = list(reordered_gpu_ids)
    gen.num_gpus_per_engine = tp_size
    gen.num_gpus_per_node = len(reordered_gpu_ids)
    gen.all_engines = [None] * (len(reordered_gpu_ids) // tp_size)
    gen._engine_urls = [None] * (len(reordered_gpu_ids) // tp_size)
    gen.rank_offset = 0
    gen.gpu_offset = 0
    gen.needs_offload = needs_offload
    gen.router_ip = "127.0.0.1"
    gen.router_port = 30000
    gen.cfg = {} if colocated_cfg is None else {"colocated": colocated_cfg}
    gen.sglang_cfg = {
        "sglang_cfg": {
            "dp_size": 1,
            "sglang_server_config": {"num_gpus_per_engine": tp_size},
        }
    }

    gen._start_engines({})
    return captured


def _make_worker_cfg(tp_size: int, needs_offload: bool) -> dict[str, Any]:
    return {
        "sglang_cfg": {
            "model_path": "dummy-model",
            "random_seed": 42,
            "tp_size": tp_size,
            "dp_size": 1,
            "pp_size": 1,
            "ep_size": 1,
            "skip_server_warmup": True,
            "sglang_server_config": {
                "num_gpus_per_engine": tp_size,
                "needs_offload": needs_offload,
                "cpu_weight_backup": needs_offload,
            },
        }
    }


@pytest.mark.parametrize("needs_offload", [False, True])
@pytest.mark.parametrize(
    "colocated_cfg", [{"enabled": False}, UserDict({"enabled": False})]
)
def test_non_colocated_tp2_non_contiguous_gpus_isolated_even_with_offload(
    monkeypatch, needs_offload, colocated_cfg
):
    """Non-colocated tp_size=2 on fragmented GPUs [0, 2, 4, 5] isolates each engine regardless of needs_offload."""
    trainer_gpus = {1, 3, 6, 7}
    records = _run_start_engines_with_fake_actors(
        monkeypatch,
        reordered_gpu_ids=[0, 2, 4, 5],
        tp_size=2,
        colocated_cfg=colocated_cfg,
        needs_offload=needs_offload,
    )
    assert len(records) == 2

    worker_cls = SGLangGenerationWorker.__ray_metadata__.modified_class
    claimed_physical: list[int] = []

    for rank, (rec, expected_gpus) in enumerate(
        zip(records, [[0, 2], [4, 5]], strict=True)
    ):
        assert (
            "CUDA_VISIBLE_DEVICES"
            not in rec["actor_options"]["runtime_env"]["env_vars"]
        )
        assert rec["init_kwargs"]["engine_gpu_ids"] == expected_gpus
        assert rec["init_kwargs"]["base_gpu_id"] == expected_gpus[0]

        worker = worker_cls.__new__(worker_cls)
        worker.gpus_per_node = 4
        worker.sglang_cfg = _make_worker_cfg(tp_size=2, needs_offload=needs_offload)
        worker.rank = rank
        worker.base_gpu_id = expected_gpus[0]
        worker.num_gpus_per_engine = 2
        worker.engine_gpu_ids = expected_gpus

        server_cvd = worker._resolve_server_cuda_visible_devices()
        server_args = worker._compute_server_args(
            dist_init_addr="127.0.0.1:29500",
            nccl_port=29501,
            host="127.0.0.1",
            port=30001 + rank,
        )
        assert server_args["base_gpu_id"] == 0
        assert server_args["gpu_id_step"] == 1
        assert server_cvd == ",".join(str(g) for g in expected_gpus)

        visible = [int(x) for x in server_cvd.split(",")]
        claimed_physical.extend(
            visible[server_args["base_gpu_id"] + s * server_args["gpu_id_step"]]
            for s in range(2)
        )

    assert claimed_physical == [0, 2, 4, 5]
    assert set(claimed_physical).isdisjoint(trainer_gpus)


def test_start_engines_rejects_cross_node_engine_slice(monkeypatch):
    """PACK bundles spanning nodes [A:0, A:1, A:2, B:0] fail fast for tp_size=2."""
    with pytest.raises(ValueError, match="spans multiple Ray nodes"):
        _run_start_engines_with_fake_actors(
            monkeypatch,
            reordered_gpu_ids=[0, 1, 2, 0],
            tp_size=2,
            colocated_cfg={"enabled": False},
            needs_offload=False,
            bundles_to_node_id={0: "nodeA", 1: "nodeA", 2: "nodeA", 3: "nodeB"},
        )


def test_colocated_tp2_preserves_node_wide_cvd_and_no_subprocess_override(monkeypatch):
    """Colocated engines keep node-wide CUDA_VISIBLE_DEVICES for CUDA IPC refit."""
    records = _run_start_engines_with_fake_actors(
        monkeypatch,
        reordered_gpu_ids=[0, 1, 2, 3],
        tp_size=2,
        colocated_cfg={"enabled": True},
        needs_offload=True,
        global_cvd="0,1,2,3",
    )
    assert len(records) == 2
    worker_cls = SGLangGenerationWorker.__ray_metadata__.modified_class

    for rank, (rec, expected_base) in enumerate(zip(records, [0, 2], strict=True)):
        env_vars = rec["actor_options"]["runtime_env"]["env_vars"]
        assert env_vars["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"
        assert rec["init_kwargs"]["engine_gpu_ids"] is None
        assert rec["init_kwargs"]["base_gpu_id"] == expected_base

        worker = worker_cls.__new__(worker_cls)
        worker.gpus_per_node = 4
        worker.sglang_cfg = _make_worker_cfg(tp_size=2, needs_offload=True)
        worker.rank = rank
        worker.base_gpu_id = expected_base
        worker.num_gpus_per_engine = 2
        worker.engine_gpu_ids = None

        server_args = worker._compute_server_args(
            dist_init_addr="127.0.0.1:29500",
            nccl_port=29501,
            host="127.0.0.1",
            port=30001 + rank,
        )
        assert worker._resolve_server_cuda_visible_devices() is None
        assert server_args["base_gpu_id"] == expected_base


@pytest.mark.parametrize("initial_cvd", [None, "0,1,2,3"])
@pytest.mark.parametrize("raise_on_start", [False, True])
def test_launch_server_process_sets_and_restores_cvd_at_start_boundary(
    monkeypatch, initial_cvd, raise_on_start
):
    """_launch_server_process exposes server_cuda_visible_devices at p.start() and always restores env."""
    if initial_cvd is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", initial_cvd)

    # Provide a minimal fake sglang.srt.server_args.ServerArgs so this test runs without sglang installed.
    class _FakeServerArgs:
        def __init__(self, **kw):
            self.host = kw["host"]
            self.port = kw["port"]
            self.node_rank = kw["node_rank"]
            self.api_key = None

        def url(self):
            return f"http://{self.host}:{self.port}"

    fake_server_args_mod = ModuleType("sglang.srt.server_args")
    fake_server_args_mod.ServerArgs = _FakeServerArgs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sglang", ModuleType("sglang"))
    monkeypatch.setitem(sys.modules, "sglang.srt", ModuleType("sglang.srt"))
    monkeypatch.setitem(sys.modules, "sglang.srt.server_args", fake_server_args_mod)

    observed_cvd_at_start: list[str | None] = []

    class _FakeProcess:
        def __init__(self, target, args):
            self.target = target
            self.args = args

        def start(self):
            observed_cvd_at_start.append(os.environ.get("CUDA_VISIBLE_DEVICES"))
            if raise_on_start:
                raise RuntimeError("boom on start")

        def is_alive(self):
            return True

    monkeypatch.setattr(sglang_worker_mod.multiprocessing, "Process", _FakeProcess)
    monkeypatch.setattr(
        sglang_worker_mod.multiprocessing,
        "set_start_method",
        lambda method, force=False: None,
    )

    worker_cls = SGLangGenerationWorker.__ray_metadata__.modified_class
    worker = worker_cls.__new__(worker_cls)
    worker.server_host = "127.0.0.1"
    worker.server_port = 30001
    worker.node_rank = 1  # skip health/router HTTP calls
    worker.router_ip = None
    worker.router_port = None

    server_args_dict = {
        "host": "127.0.0.1",
        "port": 30001,
        "node_rank": 1,
    }
    if raise_on_start:
        with pytest.raises(RuntimeError, match="boom on start"):
            worker._launch_server_process(
                server_args_dict, server_cuda_visible_devices="0,2"
            )
    else:
        worker._launch_server_process(
            server_args_dict, server_cuda_visible_devices="0,2"
        )

    assert observed_cvd_at_start == ["0,2"]
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == initial_cvd


def test_worker_constructor_and_init_forward_server_cvd_to_launch(monkeypatch):
    """Real constructor -> init forwards engine_gpu_ids mask and base_gpu_id=0 to _launch_server_process."""
    monkeypatch.setattr(sglang_worker_mod, "_apply_sglang_compat_patches", lambda: None)
    worker_cls = SGLangGenerationWorker.__ray_metadata__.modified_class

    worker = worker_cls(
        gpus_per_node=4,
        sglang_cfg=_make_worker_cfg(tp_size=2, needs_offload=False),
        rank=0,
        base_gpu_id=0,
        num_gpus_per_engine=2,
        engine_gpu_ids=[0, 2],
    )
    launch = MagicMock()
    monkeypatch.setattr(worker, "_launch_server_process", launch)

    worker.init(
        dist_init_addr="127.0.0.1:29500",
        nccl_port=29501,
        host="127.0.0.1",
        port=30001,
        router_ip=None,
        router_port=None,
    )

    launch.assert_called_once()
    assert launch.call_args.kwargs["server_cuda_visible_devices"] == "0,2"
    assert launch.call_args.args[0]["base_gpu_id"] == 0


def test_colocated_validation_uses_actor_cvd_not_driver_cvd(monkeypatch):
    """Unmasked driver accepts physical [1, 3] when the actor's own CVD is '1,3'; rejects [0, 2] under '0,1,2,3'."""
    records = _run_start_engines_with_fake_actors(
        monkeypatch,
        reordered_gpu_ids=[1, 3],
        tp_size=2,
        colocated_cfg={"enabled": True},
        needs_offload=True,
        global_cvd=None,
    )
    assert len(records) == 1
    assert records[0]["init_kwargs"]["engine_gpu_ids"] is None
    assert records[0]["init_kwargs"]["colocated_engine_gpu_ids"] == [1, 3]

    monkeypatch.setattr(sglang_worker_mod, "_apply_sglang_compat_patches", lambda: None)
    worker_cls = SGLangGenerationWorker.__ray_metadata__.modified_class

    # Actor with CUDA_VISIBLE_DEVICES=1,3 maps physical [1, 3] -> local [0, 1].
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,3")
    worker = worker_cls(
        gpus_per_node=2,
        sglang_cfg=_make_worker_cfg(tp_size=2, needs_offload=True),
        rank=0,
        base_gpu_id=1,
        num_gpus_per_engine=2,
        engine_gpu_ids=None,
        colocated_engine_gpu_ids=[1, 3],
    )
    launch = MagicMock()
    monkeypatch.setattr(worker, "_launch_server_process", launch)
    worker.init(
        dist_init_addr="127.0.0.1:29500",
        nccl_port=29501,
        host="127.0.0.1",
        port=30001,
        router_ip=None,
        router_port=None,
    )
    launch.assert_called_once()
    assert launch.call_args.kwargs["server_cuda_visible_devices"] is None
    assert launch.call_args.args[0]["base_gpu_id"] == 0

    # Actor with CUDA_VISIBLE_DEVICES=0,1,2,3 rejects non-contiguous physical [0, 2].
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    bad_worker = worker_cls(
        gpus_per_node=4,
        sglang_cfg=_make_worker_cfg(tp_size=2, needs_offload=True),
        rank=0,
        base_gpu_id=0,
        num_gpus_per_engine=2,
        engine_gpu_ids=None,
        colocated_engine_gpu_ids=[0, 2],
    )
    with pytest.raises(ValueError, match="contiguous visible GPU indices"):
        bad_worker._compute_server_args(
            dist_init_addr="127.0.0.1:29500",
            nccl_port=29501,
            host="127.0.0.1",
            port=30001,
        )
