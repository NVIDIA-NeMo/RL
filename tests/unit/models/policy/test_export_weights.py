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

"""Unit tests for inference-agnostic Policy.export_weights helpers."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from nemo_rl.models.policy.utils import resolve_weight_exporter, run_weight_exporter


def _sample_exporter(
    param_iter,
    *,
    param_info: dict[str, tuple[tuple[int, ...], torch.dtype]],
    rank: int,
    world_size: int,
    local_rank: int,
    tag: str = "default",
) -> dict[str, Any]:
    received = {
        name: (tuple(tensor.shape), tensor.dtype, float(tensor.sum().item()))
        for name, tensor in param_iter
    }
    return {
        "rank": rank,
        "world_size": world_size,
        "local_rank": local_rank,
        "tag": tag,
        "param_info_keys": sorted(param_info.keys()),
        "received": received,
    }


def _failing_exporter(
    param_iter,
    *,
    param_info,
    rank: int,
    world_size: int,
    local_rank: int,
) -> dict[str, Any]:
    next(iter(param_iter))
    raise RuntimeError("simulated exporter failure")


def test_resolve_weight_exporter_validation() -> None:
    assert resolve_weight_exporter(f"{__name__}:_sample_exporter") is _sample_exporter
    with pytest.raises(ValueError, match="package.module:callable_name"):
        resolve_weight_exporter("no_colon_here")
    with pytest.raises(ValueError, match="non-empty"):
        resolve_weight_exporter(":missing_module")


def test_run_weight_exporter_streams_all_params() -> None:
    raw_tensors = [
        ("layers.0.q_proj.weight", torch.ones((2, 3), dtype=torch.bfloat16)),
        ("layers.0.k_proj.weight", torch.full((2, 3), 2.0, dtype=torch.bfloat16)),
    ]
    raw_info = {n: (t.shape, t.dtype) for n, t in raw_tensors}

    res = run_weight_exporter(
        exporter_fqn=f"{__name__}:_sample_exporter",
        raw_param_info=raw_info,
        raw_param_iter=iter(raw_tensors),
        exporter_kwargs={"tag": "test-run"},
        rank=0,
        world_size=4,
        local_rank=0,
    )
    assert res["tag"] == "test-run"
    assert res["rank"] == 0 and res["world_size"] == 4 and res["local_rank"] == 0
    assert res["param_info_keys"] == [
        "layers.0.k_proj.weight",
        "layers.0.q_proj.weight",
    ]
    assert res["received"]["layers.0.q_proj.weight"][2] == pytest.approx(6.0)
    assert res["received"]["layers.0.k_proj.weight"][2] == pytest.approx(12.0)


def test_run_weight_exporter_drains_on_exception() -> None:
    yielded = 0

    def _gen():
        nonlocal yielded
        for i in range(4):
            yielded += 1
            yield f"layers.{i}.weight", torch.zeros((2, 2), dtype=torch.bfloat16)

    raw_info = {
        f"layers.{i}.weight": (torch.Size([2, 2]), torch.bfloat16) for i in range(4)
    }

    with pytest.raises(RuntimeError, match="simulated exporter failure"):
        run_weight_exporter(
            exporter_fqn=f"{__name__}:_failing_exporter",
            raw_param_info=raw_info,
            raw_param_iter=_gen(),
        )
    # Remaining items must be drained so peer ranks never deadlock on collectives.
    assert yielded == 4
