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

"""Unit tests for apply_sampling_filter and LoRA base_adapter reference mode."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
import torch.nn as nn

POLICY_DIR = Path(__file__).resolve().parents[4] / "nemo_rl" / "models" / "policy"


def _method_arg_names(rel_path: str, method_name: str) -> set[str]:
    tree = ast.parse((POLICY_DIR / rel_path).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == method_name:
            return {a.arg for a in (*node.args.args, *node.args.kwonlyargs)}
    raise AssertionError(f"{method_name} not found in {rel_path}")


@pytest.mark.parametrize(
    "rel_path",
    [
        "interfaces.py",
        "lm_policy.py",
        "workers/automodel_policy_worker.py",
        "workers/megatron_policy_worker.py",
    ],
)
def test_get_logprobs_accepts_apply_sampling_filter(rel_path: str) -> None:
    """Policy and every backend worker must accept apply_sampling_filter."""
    assert "apply_sampling_filter" in _method_arg_names(rel_path, "get_logprobs")


def test_lora_config_declares_reference_policy_mode() -> None:
    """LoRAConfig TypedDict declares reference_policy_mode."""
    tree = ast.parse((POLICY_DIR / "__init__.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "LoRAConfig":
            fields = {
                stmt.target.id
                for stmt in node.body
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
            }
            assert "reference_policy_mode" in fields
            return
    raise AssertionError("LoRAConfig not found")


try:
    from nemo_rl.models.policy.workers.automodel_policy_worker import (
        AutomodelPolicyWorkerImpl,
        TrainingSamplingParams,
    )

    _AUTOMODEL_AVAILABLE = True
except ImportError:  # pragma: no cover - optional runtime deps outside container
    _AUTOMODEL_AVAILABLE = False


@pytest.mark.skipif(
    not _AUTOMODEL_AVAILABLE, reason="Automodel policy worker unavailable"
)
def test_use_reference_model_base_adapter_zeros_and_restores_scales() -> None:
    """base_adapter mode zeroes LoRA scales inside context and restores them on exit/error."""

    class _DummyLoRA(nn.Module):
        def __init__(self, scale: float) -> None:
            super().__init__()
            self.lora_gate_and_up_A = nn.Linear(2, 2, bias=False)
            self.scale = scale

    lora_mod = _DummyLoRA(scale=2.0)
    worker = AutomodelPolicyWorkerImpl.__new__(AutomodelPolicyWorkerImpl)
    worker.model = nn.Sequential(lora_mod)
    worker.lora_enabled = True
    worker.reference_policy_mode = "base_adapter"
    worker.sampling_params = TrainingSamplingParams(
        top_k=20, top_p=0.95, temperature=0.8
    )

    with worker.use_reference_model():
        assert lora_mod.scale == 0.0
        assert worker.sampling_params is not None
        assert worker.sampling_params.top_k is None
        assert worker.sampling_params.top_p == 1.0
        assert worker.sampling_params.temperature == 0.8

    assert lora_mod.scale == 2.0
    assert worker.sampling_params.top_k == 20
    assert worker.sampling_params.top_p == 0.95

    with pytest.raises(RuntimeError, match="boom"):
        with worker.use_reference_model():
            assert lora_mod.scale == 0.0
            raise RuntimeError("boom")

    assert lora_mod.scale == 2.0
    assert worker.sampling_params.top_k == 20


@pytest.mark.skipif(not _AUTOMODEL_AVAILABLE, reason="Policy runtime unavailable")
def test_policy_get_logprobs_forwards_apply_sampling_filter() -> None:
    """Policy.get_logprobs forwards common_kwargs only when apply_sampling_filter is set."""
    from nemo_rl.distributed.batched_data_dict import BatchedDataDict
    from nemo_rl.models.policy.lm_policy import Policy

    calls: list[dict[str, Any]] = []

    class _FakeWG:
        def run_all_workers_sharded_data(self, method: str, **kwargs: Any) -> str:
            calls.append({"method": method, **kwargs})
            return "fut"

        def get_all_worker_results(self, _fut: Any) -> list[BatchedDataDict[Any]]:
            return [BatchedDataDict({"logprobs": nn.Parameter()})]

    policy = Policy.__new__(Policy)
    policy.worker_group = _FakeWG()
    policy.sharding_annotations = None
    policy._shard_for_logprobs = lambda data: [data]  # type: ignore[method-assign]

    data = BatchedDataDict({"input_ids": [[1, 2]]})
    policy.get_logprobs(data)
    policy.get_logprobs(data, apply_sampling_filter=False)

    assert calls[0]["common_kwargs"] is None
    assert calls[1]["common_kwargs"] == {"apply_sampling_filter": False}
