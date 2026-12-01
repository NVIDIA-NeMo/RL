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

import copy
from unittest.mock import Mock

import pytest
import torch

from nemo_rl.models.megatron.restart_lr_warmup import RestartLRWarmup


def test_adam_resume_and_second_restart_during_warmup():
    # Use two distinct parameter-group LRs and a decaying base schedule.
    params = [torch.nn.Parameter(torch.tensor([2.0])) for _ in range(2)]

    def make_optimizer():
        optimizer = torch.optim.AdamW(
            [{"params": [p], "lr": lr} for p, lr in zip(params, [0.1, 0.02])],
            weight_decay=0.0,
        )
        return optimizer, torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)

    optimizer, scheduler = make_optimizer()
    for p in params:
        p.grad = torch.ones_like(p)

    def update(warmup, expected_scale):
        rates = scheduler.get_last_lr()
        before = [p.item() for p in params]
        with warmup.apply(optimizer) as scale:
            assert scale == pytest.approx(expected_scale)
            optimizer.step()
        warmup.advance(True)
        for group, param, old, lr in zip(optimizer.param_groups, params, before, rates):
            # With a constant unit gradient, bias-corrected Adam moves by the LR.
            assert old - param.item() == pytest.approx(scale * lr, abs=2e-7)
            assert group["lr"] == lr
        scheduler.step()

    update(RestartLRWarmup.from_checkpoint(5, restored_optimizer=False), 1.0)
    for scales in ([0.2, 0.4], [0.2, 0.4, 0.6, 0.8, 1.0, 1.0]):
        optim_state = copy.deepcopy(optimizer.state_dict())
        sched_state = scheduler.state_dict()
        optimizer, scheduler = make_optimizer()
        optimizer.load_state_dict(optim_state)
        scheduler.load_state_dict(sched_state)
        warmup = RestartLRWarmup.from_checkpoint(5, restored_optimizer=True)
        for scale in scales:
            update(warmup, scale)


@pytest.mark.parametrize("steps", [None, 0, 1])
def test_disabled_and_single_update(steps):
    warmup = RestartLRWarmup.from_checkpoint(steps, restored_optimizer=True)
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=0.1)
    with warmup.apply(optimizer) as scale:
        assert scale == 1.0
        assert optimizer.param_groups[0]["lr"] == 0.1


def test_failed_update_restores_rates_and_retries_same_scale():
    warmup = RestartLRWarmup.from_checkpoint(4, restored_optimizer=True)
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=0.1)
    with pytest.raises(RuntimeError, match="interrupted"):
        with warmup.apply(optimizer):
            raise RuntimeError("interrupted")
    assert optimizer.param_groups[0]["lr"] == 0.1
    for successful, expected in [(False, 0.25), (True, 0.25), (True, 0.5)]:
        with warmup.apply(optimizer) as scale:
            assert scale == expected
        warmup.advance(successful)


@pytest.mark.parametrize(
    "steps,start_lr,scheduled,expected",
    [
        (5, 1e-7, [1e-6] * 6, [1e-7, 3.25e-7, 5.5e-7, 7.75e-7, 1e-6, 1e-6]),
        (3, 0.0, [1e-6] * 3, [0.0, 5e-7, 1e-6]),
        (3, 4e-7, [1e-6, 8e-7, 6e-7], [4e-7, 6e-7, 6e-7]),
        (3, 4e-7, [0.0, 2e-7, 3e-7], [0.0, 2e-7, 3e-7]),
        (1, 1e-7, [1e-6] * 2, [1e-7, 1e-6]),
        (0, 1e-7, [1e-6], [1e-6]),
    ],
)
def test_absolute_start_lr(steps, start_lr, scheduled, expected):
    # Observe both the applied rates and real SGD updates, including a frozen group.
    params = [
        torch.nn.Parameter(torch.zeros((), dtype=torch.float64)) for _ in range(3)
    ]
    multipliers = [0.25, 1.0, 0.0]
    opt = torch.optim.SGD([{"params": [p]} for p in params], lr=0.0)
    scheduler = Mock()
    for p in params:
        p.grad = torch.ones_like(p)
    warmup = RestartLRWarmup.from_checkpoint(
        steps, restored_optimizer=True, start_lr=start_lr
    )
    for base, target in zip(scheduled, expected, strict=True):
        scheduler.get_lr.return_value = base
        for group, mult in zip(opt.param_groups, multipliers):
            group["lr"] = base * mult
        before = [p.item() for p in params]
        with warmup.apply(opt, scheduler):
            opt.step()
        warmup.advance(True)
        for old, p, group, mult in zip(before, params, opt.param_groups, multipliers):
            assert old - p.item() == pytest.approx(target * mult, abs=1e-14)
            assert group["lr"] == base * mult


def test_explicit_start_is_resume_only_and_restarts_after_partial_warmup():
    opt = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=torch.tensor(1e-4))
    lr = opt.param_groups[0]["lr"]
    scheduler = Mock()
    scheduler.get_lr.return_value = 1e-4

    def rate(*, restored):
        return RestartLRWarmup.from_checkpoint(
            5, restored_optimizer=restored, start_lr=5e-6
        )

    with rate(restored=False).apply(opt, scheduler):
        assert lr.item() == pytest.approx(1e-4)
    scheduler.get_lr.assert_not_called()
    for _ in range(2):
        warmup = rate(restored=True)
        for successful, expected in [(False, 5e-6), (True, 5e-6), (True, 2.875e-5)]:
            with warmup.apply(opt, scheduler):
                assert opt.param_groups[0]["lr"] is lr
                assert lr.item() == pytest.approx(expected)
            assert lr.item() == pytest.approx(1e-4)
            warmup.advance(successful)
