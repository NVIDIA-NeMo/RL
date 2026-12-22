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

"""Numerical and checkpoint contracts for the upstream LoGRA integration."""

import copy

import pytest
import torch
from nemo_automodel.components.checkpoint.stateful_wrappers import OptimizerState
from torch import nn

from logra.config import LoGRAConfig
from logra.optimizer import LoGRAOptimizer
from logra.setup import build_scheduler
from logra.upstream import build_upstream_optimizer


@pytest.mark.parametrize("rule", ["sgd", "row_adam"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_upstream_updates_match_research(rule: str, dtype: torch.dtype) -> None:
    torch.manual_seed(42)
    original = nn.Sequential(
        nn.Linear(7, 5, dtype=dtype), nn.Tanh(), nn.Linear(5, 3, dtype=dtype)
    )
    upstream = copy.deepcopy(original)
    config = LoGRAConfig(rank=3, target_modules=["0"], optimizer=rule)
    local_opt = LoGRAOptimizer(
        original, torch.optim.AdamW(original.parameters(), lr=0.003), config
    )
    upstream_opt = build_upstream_optimizer(
        upstream, torch.optim.AdamW(upstream.parameters(), lr=0.003), config
    )
    for _ in range(3):
        data = torch.randn(4, 7, dtype=dtype, requires_grad=True)
        norms = []
        for model, optimizer in [(original, local_opt), (upstream, upstream_opt)]:
            optimizer.zero_grad()
            model(data).float().square().sum().backward()
            norms.append(float(optimizer.synchronize_and_clip(None, 0.1)))
            optimizer.step()
        assert norms[0] == pytest.approx(norms[1], rel=1e-5)
        for expected, actual in zip(
            original.parameters(), upstream.parameters(), strict=True
        ):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
        assert upstream[0].weight.grad is None


@pytest.mark.parametrize("freeze_non_target", [False, True])
def test_native_checkpoint_resume(freeze_non_target: bool) -> None:
    torch.manual_seed(5)
    config = LoGRAConfig(
        rank=3, target_modules=["0"], freeze_non_target=freeze_non_target
    )

    def create():
        model = nn.Sequential(
            nn.Linear(7, 5, dtype=torch.bfloat16),
            nn.Tanh(),
            nn.Linear(5, 3, dtype=torch.bfloat16),
        )
        optimizer = build_upstream_optimizer(
            model, torch.optim.AdamW(model.parameters(), lr=0.003), config
        )
        scheduler = build_scheduler(optimizer, None)
        return model, optimizer, scheduler

    model, optimizer, scheduler = create()
    data = torch.randn(4, 7, dtype=torch.bfloat16, requires_grad=True)

    def step(net, opt, schedule):
        opt.zero_grad()
        net(data).float().square().sum().backward()
        opt.synchronize_and_clip(None, 0.1)
        opt.step()
        schedule.step()

    step(model, optimizer, scheduler)
    state = copy.deepcopy(
        OptimizerState(model, optimizer, scheduler=scheduler).state_dict()
    )
    assert "sketch" in state
    restored, restored_opt, restored_scheduler = create()
    restored.load_state_dict(model.state_dict())
    OptimizerState(
        restored, restored_opt, scheduler=restored_scheduler
    ).load_state_dict(state)
    restored_opt.to("cpu")
    step(model, optimizer, scheduler)
    step(restored, restored_opt, restored_scheduler)
    for expected, actual in zip(model.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert restored_opt.update_count == optimizer.update_count == 2
    torch.testing.assert_close(
        restored_opt.row_second_moment, optimizer.row_second_moment, rtol=0, atol=0
    )
