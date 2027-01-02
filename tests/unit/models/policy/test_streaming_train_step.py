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

"""Unit tests for Policy streaming train_step delegation and metric aggregation."""

from __future__ import annotations

from typing import Any

import pytest

from nemo_rl.models.policy.interfaces import PolicyInterface
from nemo_rl.models.policy.lm_policy import Policy


class _FakeWorkerGroup:
    def __init__(self, finish_results: list[dict[str, Any]] | None = None) -> None:
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self._finish_results = finish_results or []

    def run_all_workers_single_data(self, method: str, **kwargs: Any) -> list[Any]:
        self.calls.append(("single", method, kwargs))
        return [f"future:{method}"]

    def run_all_workers_sharded_data(self, method: str, **kwargs: Any) -> list[Any]:
        self.calls.append(("sharded", method, kwargs))
        return [f"future:{method}"]

    def get_all_worker_results(self, futures: list[Any]) -> list[dict[str, Any]]:
        if futures == ["future:finish_train_step"]:
            return self._finish_results
        return [{"mb_loss": 0.5}]


def _make_stub_policy(worker_group: _FakeWorkerGroup) -> Policy:
    policy = Policy.__new__(Policy)
    policy.cfg = {"train_global_batch_size": 16, "train_micro_batch_size": 2}
    policy.worker_group = worker_group
    policy._shard_for_train = lambda data, _n: data  # type: ignore[method-assign]
    return policy


def test_policy_streaming_train_step_lifecycle(monkeypatch) -> None:
    import nemo_rl.models.policy.lm_policy as lm_policy_mod

    ray_gets: list[Any] = []
    monkeypatch.setattr(lm_policy_mod.ray, "get", lambda f: ray_gets.append(f))

    wg = _FakeWorkerGroup(
        finish_results=[
            {
                "global_loss": 1.25,
                "grad_norm": 0.75,
                "moe_metrics": {"aux_loss": 0.01},
                "all_mb_metrics": {"loss": [1.0, 1.5], "entropy": [0.4]},
            },
            {
                "global_loss": 1.25,
                "grad_norm": 0.75,
                "all_mb_metrics": {"loss": [1.2], "entropy": [0.6]},
            },
        ]
    )
    policy = _make_stub_policy(wg)
    loss_fn = object()

    policy.begin_train_step(loss_fn)  # type: ignore[arg-type]
    mb_res = policy.train_microbatch({"input_ids": [1, 2]})  # type: ignore[arg-type]
    metrics = policy.finish_train_step()
    policy.abort_train_step()

    assert wg.calls[0] == (
        "single",
        "begin_train_step",
        {"loss_fn": loss_fn, "gbs": 16, "mbs": 2},
    )
    assert wg.calls[1][0] == "sharded"
    assert wg.calls[1][1] == "train_microbatch"
    assert wg.calls[1][2]["in_sharded_axes"] == ["data_parallel"]
    assert mb_res == [{"mb_loss": 0.5}]

    assert metrics == {
        "loss": 1.25,
        "grad_norm": 0.75,
        "moe_metrics": {"aux_loss": 0.01},
        "all_mb_metrics": {"loss": [1.0, 1.5, 1.2], "entropy": [0.4, 0.6]},
    }
    assert wg.calls[2][0] == "sharded"
    assert wg.calls[2][1] == "finish_train_step"
    assert wg.calls[2][2]["output_is_replicated"] == [
        "context_parallel",
        "tensor_parallel",
        "pipeline_parallel",
    ]
    assert wg.calls[3] == ("single", "abort_train_step", {})
    assert ray_gets == [["future:begin_train_step"], ["future:abort_train_step"]]


def test_policy_interface_streaming_defaults_raise() -> None:
    class _MinimalPolicy(PolicyInterface):
        def init_collective(self, *args: Any, **kwargs: Any) -> None: ...
        def get_logprobs(self, *args: Any, **kwargs: Any) -> Any: ...
        def get_reference_policy_logprobs(self, *args: Any, **kwargs: Any) -> Any: ...
        def train(self, *args: Any, **kwargs: Any) -> Any: ...
        def prepare_for_training(self, *args: Any, **kwargs: Any) -> None: ...
        def finish_training(self, *args: Any, **kwargs: Any) -> None: ...
        def save_checkpoint(self, *args: Any, **kwargs: Any) -> None: ...
        def shutdown(self) -> bool:
            return True

    p = _MinimalPolicy()
    with pytest.raises(NotImplementedError):
        p.begin_train_step(object())  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError):
        p.train_microbatch({})  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError):
        p.finish_train_step()
    with pytest.raises(NotImplementedError):
        p.abort_train_step()
