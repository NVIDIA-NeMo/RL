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

"""automodel_cfg.offload_optimizer_in_train through the worker's real train()."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("nemo_automodel")

from nemo_rl.models.policy.workers import automodel_policy_worker as implementation
from nemo_rl.utils.timer import Timer

pytestmark = pytest.mark.automodel


def _state_tensors(optimizer: torch.optim.Optimizer) -> list[torch.Tensor]:
    return [
        value
        for state in optimizer.state.values()
        for value in state.values()
        if isinstance(value, torch.Tensor)
    ]


def _moment_devices(optimizer: torch.optim.Optimizer) -> set[str]:
    return {t.device.type for t in _state_tensors(optimizer) if t.dim() > 0}


def _snapshot(worker: Any) -> list[bytes]:
    """Parameter and optimizer-state bytes in a fixed order."""
    tensors = list(worker.model.parameters())
    for group in worker.optimizer.param_groups:
        for parameter in group["params"]:
            state = worker.optimizer.state[parameter]
            tensors += [state[key] for key in sorted(state)]
    return [
        t.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes()
        for t in tensors
    ]


def _make_worker(monkeypatch, *, device: str, offload: bool | None, events: list):
    """Worker whose real train() runs two global batches of a real model and AdamW."""
    worker = object.__new__(implementation.AutomodelPolicyWorkerImpl)
    torch.manual_seed(0)
    worker.model = torch.nn.Linear(8, 4).to(device)
    optimizer = torch.optim.AdamW(worker.model.parameters(), lr=0.1)
    step = optimizer.step

    def recorded_step(*args, **kwargs):
        events.append(("step", _moment_devices(optimizer)))
        return step(*args, **kwargs)

    optimizer.step = recorded_step
    automodel_cfg: dict[str, Any] = {}
    if offload is not None:
        automodel_cfg["offload_optimizer_in_train"] = offload
    worker.cfg = {
        "train_global_batch_size": 2,
        "train_micro_batch_size": 1,
        "automodel_cfg": automodel_cfg,
    }
    worker.optimizer = optimizer
    worker.scheduler = Mock()
    worker.timer = Timer()
    worker.dp_size = worker.cp_size = 1
    worker.dp_mesh = Mock()
    worker.device_mesh = worker.moe_mesh = worker.cp_mesh = worker.tp_mesh = None
    worker.pipeline = worker.draft_runtime = worker.draft_model = None
    worker.max_grad_norm = 1.0
    worker.tokenizer = SimpleNamespace(pad_token_id=0)
    worker.sampling_params = worker._router_replay_gates = None
    worker.enable_seq_packing = worker.allow_flash_attn_args = False
    worker.dtype = torch.float32

    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda _name: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **kw: None)
    if device == "cpu":
        tensor_factory = torch.tensor

        def cpu_tensor(*args, **kwargs):
            kwargs.pop("device", None)
            return tensor_factory(*args, **kwargs)

        monkeypatch.setattr(torch, "tensor", cpu_tensor)
    monkeypatch.setattr(implementation, "check_sequence_dim", lambda *a, **kw: (1, 4))
    monkeypatch.setattr(implementation, "LossPostProcessor", Mock())
    monkeypatch.setattr(
        implementation,
        "process_global_batch",
        lambda data, *a, batch_idx, **kw: {
            "batch": batch_idx,
            "global_valid_seqs": torch.tensor(2),
            "global_valid_toks": torch.tensor(8),
        },
    )
    monkeypatch.setattr(
        implementation, "get_microbatch_iterator", lambda batch, *a, **kw: (batch, 1)
    )

    def forward_backward(*, data_iterator, forward_only, **kwargs):
        events.append(("forward_backward", _moment_devices(worker.optimizer)))
        generator = torch.Generator(device=device).manual_seed(int(data_iterator))
        inputs = torch.randn(16, 8, device=device, generator=generator)
        loss = worker.model(inputs).square().mean()
        if not forward_only:
            loss.backward()
        return [(loss.detach(), {"num_valid_samples": 1, "loss": loss.item()})]

    monkeypatch.setattr(implementation, "automodel_forward_backward", forward_backward)

    def clip(max_norm, models, **kwargs):
        events.append("clip")
        return torch.nn.utils.clip_grad_norm_(models[0].parameters(), max_norm)

    monkeypatch.setattr(implementation, "scale_grads_and_clip_grad_norm", clip)
    monkeypatch.setattr(
        implementation,
        "aggregate_training_statistics",
        lambda **kw: {"global_loss": torch.tensor(kw["losses"])},
    )
    return worker


def _train(worker: Any, *, eval_mode: bool = False) -> None:
    data = Mock(size=4)
    data.to.return_value = data
    implementation.AutomodelPolicyWorkerImpl.train(
        worker, data, Mock(), eval_mode=eval_mode
    )


def _record_moves(worker: Any, events: list) -> None:
    """Stand in for the host/device copy on CPU: record it and copy each state tensor."""

    def move_optimizer_to_device(device: str) -> None:
        events.append(f"optimizer to {device}")
        for state in worker.optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.clone()

    worker.move_optimizer_to_device = move_optimizer_to_device


@pytest.mark.parametrize("offload", [True, False, None])
def test_optimizer_state_leaves_for_forward_backward_and_returns_for_step(
    monkeypatch, offload
):
    events: list = []
    worker = _make_worker(monkeypatch, device="cpu", offload=offload, events=events)
    _record_moves(worker, events)

    _train(worker)

    if offload:
        per_batch = [
            "optimizer to cpu",
            "forward_backward",
            "clip",
            "optimizer to cuda",
            "step",
        ]
    else:
        per_batch = ["forward_backward", "clip", "step"]
    names = [event if isinstance(event, str) else event[0] for event in events]
    assert names == per_batch * 2


def test_eval_mode_leaves_optimizer_state_in_place(monkeypatch):
    events: list = []
    worker = _make_worker(monkeypatch, device="cpu", offload=True, events=events)
    _record_moves(worker, events)

    _train(worker, eval_mode=True)

    assert [event[0] for event in events] == ["forward_backward"] * 2


def test_offload_round_trip_is_bitwise_neutral_on_cpu(monkeypatch):
    """Three updates with every state tensor copied out and back equal the key off."""
    snapshots = {}
    for offload in (False, True):
        events: list = []
        worker = _make_worker(monkeypatch, device="cpu", offload=offload, events=events)
        _record_moves(worker, events)
        for _ in range(3):
            _train(worker)
        snapshots[offload] = _snapshot(worker)
        assert len(_state_tensors(worker.optimizer)) == 6
        assert ("optimizer to cpu" in events) == offload

    assert snapshots[True] == snapshots[False]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_offload_moves_state_to_host_and_back_bitwise_on_cuda(monkeypatch):
    """With the real copy: moments on CPU in forward/backward, on CUDA at the step."""
    snapshots = {}
    for offload in (False, True):
        events: list = []
        worker = _make_worker(
            monkeypatch, device="cuda", offload=offload, events=events
        )
        for _ in range(3):
            _train(worker)
        snapshots[offload] = _snapshot(worker)
        forward = [e[1] for e in events if e[0] == "forward_backward"]
        steps = [e[1] for e in events if e[0] == "step"]
        # The first step creates the state; two global batches per update.
        assert forward[0] == steps[0] == set() and len(forward) == len(steps) == 6
        assert forward[1:] == [{"cpu"} if offload else {"cuda"}] * 5
        assert steps[1:] == [{"cuda"}] * 5
        assert _moment_devices(worker.optimizer) == {"cuda"}

    assert snapshots[True] == snapshots[False]
