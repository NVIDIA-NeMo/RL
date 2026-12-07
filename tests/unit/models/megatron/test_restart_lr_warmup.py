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

from unittest.mock import Mock

import pytest
import torch

from nemo_rl.models.megatron.restart_lr_warmup import RestartLRWarmup


def _check_update(optimizer, warmup, expected_rates, scheduler=None):
    """Unit gradients make both SGD and bias-corrected Adam move by the applied LR."""
    groups = optimizer.param_groups
    params = [group["params"][0] for group in groups]
    before = [p.item() for p in params]
    scheduled = [float(group["lr"]) for group in groups]
    with warmup.apply(optimizer, scheduler) as scale:
        optimizer.step()
    warmup.advance(True)
    assert [old - p.item() for old, p in zip(before, params)] == pytest.approx(
        expected_rates, rel=2e-8, abs=1e-14
    )
    assert [float(group["lr"]) for group in groups] == scheduled
    return scale


def test_adam_resume_and_second_restart_during_warmup():
    params = [
        torch.nn.Parameter(torch.tensor([2.0], dtype=torch.float64)) for _ in range(2)
    ]
    for p in params:
        p.grad = torch.ones_like(p)
    checkpoint = None
    for scales in ([1.0], [0.2, 0.4], [0.2, 0.4, 0.6, 0.8, 1.0, 1.0]):
        optimizer = torch.optim.AdamW(
            [{"params": [p], "lr": lr} for p, lr in zip(params, [0.1, 0.02])],
            weight_decay=0.0,
        )
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)
        warmup = RestartLRWarmup.from_checkpoint(
            5, restored_optimizer=checkpoint is not None
        )
        if checkpoint:
            optimizer.load_state_dict(checkpoint[0])
            scheduler.load_state_dict(checkpoint[1])
        for scale in scales:
            expected = [rate * scale for rate in scheduler.get_last_lr()]
            assert _check_update(optimizer, warmup, expected) == pytest.approx(scale)
            scheduler.step()
        checkpoint = optimizer.state_dict(), scheduler.state_dict()


@pytest.mark.parametrize(
    "steps,start_lr,scheduled,expected",
    [
        (None, None, [1e-4] * 2, [1e-4] * 2),
        (0, None, [1e-4] * 2, [1e-4] * 2),
        (1, None, [1e-4] * 2, [1e-4] * 2),
        (4, None, [1e-4] * 2, [2.5e-5, 5e-5]),
        (5, 5e-6, [1e-4] * 2, [5e-6, 2.875e-5]),
        (5, 1e-7, [1e-6] * 6, [1e-7, 3.25e-7, 5.5e-7, 7.75e-7, 1e-6, 1e-6]),
        (3, 0.0, [1e-6] * 3, [0.0, 5e-7, 1e-6]),
        (3, 4e-7, [1e-6, 8e-7, 6e-7], [4e-7, 6e-7, 6e-7]),
        (3, 4e-7, [0.0, 2e-7, 3e-7], [0.0, 2e-7, 3e-7]),
        (1, 1e-7, [1e-6] * 2, [1e-7, 1e-6]),
        (0, 1e-7, [1e-6], [1e-6]),
    ],
)
def test_restart_rates_on_updates_and_retries(steps, start_lr, scheduled, expected):
    multipliers = [0.25, 1.0, 0.0, 1.0]
    params = [
        torch.nn.Parameter(torch.zeros((), dtype=torch.float64)) for _ in multipliers
    ]
    optimizer = torch.optim.SGD([{"params": [p]} for p in params], lr=0.0)
    for p in params:
        p.grad = torch.ones_like(p)
    scheduler = Mock()
    first = RestartLRWarmup.from_checkpoint(
        steps, restored_optimizer=False, start_lr=start_lr
    )
    with first.apply(optimizer, scheduler) as scale:
        assert scale == 1
        assert all(g["lr"] == 0.0 for g in optimizer.param_groups)
    scheduler.get_lr.assert_not_called()

    # Start over while the first ramp is incomplete. Keep the nominal group LR
    # in a tensor to also check Megatron's in-place override and restoration.
    nominal_group = optimizer.param_groups[1]
    nominal_lr = nominal_group["lr"] = torch.tensor(0.0, dtype=torch.float64)
    optimizer.param_groups[-1]["lr"] = nominal_lr
    for rates in (
        zip(scheduled[:2], expected[:2]),
        zip(scheduled, expected, strict=True),
    ):
        warmup = RestartLRWarmup.from_checkpoint(
            steps, restored_optimizer=True, start_lr=start_lr
        )
        for base, target in rates:
            scheduler.get_lr.return_value = base
            optimizer.param_groups[0]["lr"] = base * multipliers[0]
            nominal_lr.fill_(base)
            with (
                pytest.raises(RuntimeError, match="interrupted"),
                warmup.apply(optimizer, scheduler),
            ):
                raise RuntimeError("interrupted")
            assert nominal_lr.item() == base
            with warmup.apply(optimizer, scheduler):
                assert nominal_lr.item() == pytest.approx(target)
            warmup.advance(False)
            scale = _check_update(
                optimizer, warmup, [target * mult for mult in multipliers], scheduler
            )
            assert nominal_group["lr"] is nominal_lr
            assert scale == pytest.approx(target / base if base else 1.0)
