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
"""Drafter duty cycle: the update schedule and the optimizer step that holds the draft group."""

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

try:
    import nemo_automodel  # noqa: F401
except ImportError:
    pytest.skip("nemo_automodel not available", allow_module_level=True)

from nemo_rl.models.automodel.draft.duty_cycle import (
    draft_trains_at_update,
    step_without_draft_group,
)
from nemo_rl.models.automodel.draft.setup import build_policy_and_draft_optimizer
from nemo_rl.models.policy.draft_config import (
    DFlashDraftConfig,
    DSparkDraftConfig,
    Eagle3DraftConfig,
)

pytestmark = pytest.mark.automodel


def _dflash(**duty_cycle) -> DFlashDraftConfig:
    return DFlashDraftConfig(enabled=True, model_name="draft", **duty_cycle)


def _named_adamw(policy_params, draft_params, **kwargs) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        [
            {"name": "policy", "params": list(policy_params)},
            {"name": "draft", "params": list(draft_params)},
        ],
        **kwargs,
    )


class _GroupStepOptimizer(torch.optim.Optimizer):
    """TE FusedAdam's step bookkeeping: one step per non-empty group, advanced with or without grads."""

    def __init__(self, groups, tensor_step: bool):
        super().__init__(groups, {"lr": 0.5})
        self.tensor_step = tensor_step

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            if not group["params"]:
                continue
            if "step" in group:
                group["step"] += 1  # in place for a tensor, as in capturable mode
            elif self.tensor_step:
                group["step"] = torch.ones((), dtype=torch.int32)
            else:
                group["step"] = 1
            for param in group["params"]:
                if param.grad is not None:
                    param.add_(param.grad, alpha=-group["lr"])


def _group_step_optimizer(tensor_step: bool):
    policy, draft = nn.Parameter(torch.zeros(2)), nn.Parameter(torch.zeros(2))
    optimizer = _GroupStepOptimizer(
        [{"name": "policy", "params": [policy]}, {"name": "draft", "params": [draft]}],
        tensor_step,
    )
    return policy, draft, optimizer


def test_draft_trains_on_the_last_train_burst_updates_of_every_interval():
    for interval in range(1, 13):
        for burst in range(1, interval + 1):
            draft = _dflash(train_interval=interval, train_burst=burst)
            for window in range(20):
                trained = [
                    draft_trains_at_update(draft, window * interval + offset)
                    for offset in range(1, interval + 1)
                ]
                assert trained == [False] * (interval - burst) + [True] * burst

    every_fourth = _dflash(train_interval=4, train_burst=1)
    assert [draft_trains_at_update(every_fourth, u) for u in range(1, 9)] == [
        False,
        False,
        False,
        True,
    ] * 2


@pytest.mark.parametrize(
    "draft",
    [
        None,
        _dflash(),
        _dflash(train_interval=4, train_burst=4),
        DSparkDraftConfig(enabled=False, train_interval=4, train_burst=1),
        Eagle3DraftConfig(enabled=True),
    ],
    ids=["none", "default", "burst_equals_interval", "disabled", "eagle3"],
)
def test_draft_without_a_duty_cycle_trains_every_update(draft):
    assert draft_trains_at_update(draft, None)
    assert all(draft_trains_at_update(draft, u) for u in range(1, 50))


def test_draft_duty_cycle_without_an_update_index_is_refused():
    with pytest.raises(ValueError, match="draft_update"):
        draft_trains_at_update(_dflash(train_interval=4, train_burst=1), None)


@pytest.mark.parametrize("tensor_step", [False, True])
def test_step_without_draft_group_holds_the_draft_group_step(tensor_step):
    policy, draft, optimizer = _group_step_optimizer(tensor_step)
    policy.grad, draft.grad = torch.ones(2), torch.ones(2)
    optimizer.step()  # a training update
    draft_after_training = draft.detach().clone()
    policy.grad, draft.grad = torch.ones(2), torch.ones(2)

    step_without_draft_group(optimizer)

    policy_group, draft_group = optimizer.param_groups
    assert int(policy_group["step"]) == 2
    assert int(draft_group["step"]) == 1
    assert draft.grad is None
    assert torch.equal(draft.detach(), draft_after_training)
    assert torch.equal(policy.detach(), torch.full((2,), -1.0))


@pytest.mark.parametrize("tensor_step", [False, True])
def test_step_without_draft_group_starts_a_never_stepped_draft_group_at_zero(
    tensor_step,
):
    # A checkpoint saved before the first training update must still carry the draft group's step.
    policy, draft, optimizer = _group_step_optimizer(tensor_step)
    policy_group, draft_group = optimizer.param_groups
    for update in (1, 2):
        policy.grad = torch.ones(2)
        step_without_draft_group(optimizer)
        assert int(policy_group["step"]) == update
        assert int(draft_group["step"]) == 0
    if tensor_step:
        assert draft_group["step"].dtype == policy_group["step"].dtype
        assert draft_group["step"] is not policy_group["step"]
    else:
        assert type(draft_group["step"]) is int

    policy.grad, draft.grad = torch.ones(2), torch.ones(2)
    optimizer.step()

    assert int(draft_group["step"]) == 1
    assert torch.equal(draft.detach(), torch.full((2,), -0.5))


def test_step_without_draft_group_adds_no_step_to_per_parameter_optimizers():
    policy, draft = nn.Parameter(torch.zeros(2)), nn.Parameter(torch.zeros(2))
    optimizer = _named_adamw([policy], [draft], lr=0.1)
    draft_group = {k: v for k, v in optimizer.param_groups[1].items() if k != "params"}
    policy.grad = torch.ones(2)

    step_without_draft_group(optimizer)

    assert {
        k: v for k, v in optimizer.param_groups[1].items() if k != "params"
    } == draft_group
    assert draft not in optimizer.state


def test_step_without_draft_group_drops_stale_zero_grads():
    # AdamW's decoupled weight decay moves a param whose grad is a zero tensor.
    torch.manual_seed(0)
    policy_init, draft_init = torch.randn(4), torch.randn(4)
    draft_after = {}
    for hold_draft in (True, False):
        policy = nn.Parameter(policy_init.clone())
        draft = nn.Parameter(draft_init.clone())
        optimizer = _named_adamw([policy], [draft], lr=0.1, weight_decay=0.1)
        policy.grad, draft.grad = torch.ones(4), torch.zeros(4)
        if hold_draft:
            step_without_draft_group(optimizer)
        else:
            optimizer.step()
        draft_after[hold_draft] = draft.detach().clone()

    assert torch.equal(draft_after[True], draft_init)
    assert not torch.equal(draft_after[False], draft_init)


def test_step_without_draft_group_leaves_adamw_draft_state_unchanged():
    torch.manual_seed(0)
    policy, draft = nn.Parameter(torch.randn(4)), nn.Parameter(torch.randn(4))
    optimizer = _named_adamw([policy], [draft], lr=0.1, weight_decay=0.1)
    policy.grad, draft.grad = torch.randn(4), torch.randn(4)
    optimizer.step()
    draft_state = {k: v.clone() for k, v in optimizer.state[draft].items()}
    draft_before = draft.detach().clone()
    policy_step = optimizer.state[policy]["step"].clone()
    policy.grad, draft.grad = torch.randn(4), torch.randn(4)

    step_without_draft_group(optimizer)

    assert set(optimizer.state[draft]) == set(draft_state)
    assert all(
        torch.equal(optimizer.state[draft][k], v) for k, v in draft_state.items()
    )
    assert torch.equal(draft.detach(), draft_before)
    assert optimizer.state[policy]["step"] == policy_step + 1


def test_step_without_draft_group_requires_one_draft_group():
    optimizer = torch.optim.AdamW(
        [
            {"name": "policy", "params": [nn.Parameter(torch.zeros(1))]},
            {"name": "value", "params": [nn.Parameter(torch.zeros(1))]},
        ]
    )

    with pytest.raises(ValueError, match="one optimizer param group named 'draft'"):
        step_without_draft_group(optimizer)


# Transformer Engine FusedAdam with master weights, as draft co-training requires.
_POLICY_LR = 1.0e-2
_DRAFT_LR = 3.0e-2


class _ToyDraft(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(64, 64, bias=False)
        self.norm = nn.Parameter(torch.ones(64))


def _fused_adam_kwargs() -> dict:
    return {
        "lr": _POLICY_LR,
        "betas": (0.9, 0.999),
        "eps": 1.0e-8,
        "weight_decay": 0.1,
        "master_weights": True,
        "store_param_remainders": True,
    }


def _toy_models(seed: int = 0) -> tuple[nn.Module, nn.Module]:
    torch.manual_seed(seed)
    policy = nn.Linear(64, 64).to(device="cuda", dtype=torch.bfloat16)
    draft = _ToyDraft().to(device="cuda", dtype=torch.bfloat16)
    return policy, draft


def _fused_adam(policy: nn.Module, draft: nn.Module) -> torch.optim.Optimizer:
    fused_adam = pytest.importorskip("transformer_engine.pytorch.optimizers").FusedAdam
    return build_policy_and_draft_optimizer(
        fused_adam,
        _fused_adam_kwargs(),
        model=policy,
        draft_model=draft,
        draft_config=SimpleNamespace(learning_rate=_DRAFT_LR),
    )


def _set_grads(module: nn.Module, seed: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    for param in module.parameters():
        param.grad = torch.randn(param.shape, generator=generator, device="cuda").to(
            param.dtype
        )


def _snapshot(optimizer: torch.optim.Optimizer, module: nn.Module) -> list:
    """Each param's bits and optimizer state, for bitwise comparison."""
    return [
        (
            param.detach().clone(),
            {
                k: v.detach().clone() if isinstance(v, torch.Tensor) else v
                for k, v in optimizer.state.get(param, {}).items()
            },
        )
        for param in module.parameters()
    ]


def _bitwise_equal(left: list, right: list) -> bool:
    def same(a, b) -> bool:
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
            return (
                a.dtype == b.dtype
                and a.shape == b.shape
                and torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            )
        return a == b

    return len(left) == len(right) and all(
        same(param_a, param_b)
        and set(state_a) == set(state_b)
        and all(same(state_a[k], state_b[k]) for k in state_a)
        for (param_a, state_a), (param_b, state_b) in zip(left, right)
    )


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA for transformer_engine FusedAdam"
)


@pytest.mark.gpu
@requires_cuda
def test_gpu_fusedadam_plain_step_advances_the_step_of_a_group_without_grads():
    """Why step_without_draft_group restores the step: a plain step counts the update for an idle draft group."""
    policy, draft = _toy_models()
    optimizer = _fused_adam(policy, draft)
    _set_grads(policy, 1)
    _set_grads(draft, 2)
    optimizer.step()
    draft_before = _snapshot(optimizer, draft)
    _set_grads(policy, 3)
    for param in draft.parameters():
        param.grad = None

    optimizer.step()

    assert _bitwise_equal(draft_before, _snapshot(optimizer, draft))
    assert int(optimizer.param_groups[1]["step"]) == 2


@pytest.mark.gpu
@requires_cuda
def test_gpu_fusedadam_held_update_leaves_the_draft_bitwise_unchanged():
    policy, draft = _toy_models()
    optimizer = _fused_adam(policy, draft)
    _set_grads(policy, 1)
    _set_grads(draft, 2)
    optimizer.step()
    draft_before = _snapshot(optimizer, draft)
    policy_before = _snapshot(optimizer, policy)
    draft_group = {
        k: v for k, v in optimizer.param_groups[1].items() if k not in ("params", "lr")
    }
    _set_grads(policy, 3)
    for param in draft.parameters():
        param.grad = torch.zeros_like(param)

    step_without_draft_group(optimizer)

    assert _bitwise_equal(draft_before, _snapshot(optimizer, draft))
    assert {
        k: v for k, v in optimizer.param_groups[1].items() if k not in ("params", "lr")
    } == draft_group
    assert int(optimizer.param_groups[0]["step"]) == 2
    assert not _bitwise_equal(policy_before, _snapshot(optimizer, policy))


@pytest.mark.gpu
@requires_cuda
def test_gpu_fusedadam_train_hold_hold_train_matches_two_draft_steps():
    policy, draft = _toy_models()
    reference = copy.deepcopy(draft)
    optimizer = _fused_adam(policy, draft)
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=3
    )
    trained_at = []
    for update, trains in enumerate((True, False, False, True), start=1):
        _set_grads(policy, 100 + update)
        if trains:
            _set_grads(draft, 200 + update)
            trained_at.append((update, optimizer.param_groups[1]["lr"]))
            optimizer.step()
        else:
            step_without_draft_group(optimizer)
        scheduler.step()

    # A draft-only FusedAdam taking just the two training steps, at the same scheduled lrs.
    fused_adam = pytest.importorskip("transformer_engine.pytorch.optimizers").FusedAdam
    reference_optimizer = fused_adam(
        [{"params": list(reference.parameters()), "lr": _DRAFT_LR}],
        **_fused_adam_kwargs(),
    )
    for update, lr in trained_at:
        _set_grads(reference, 200 + update)
        reference_optimizer.param_groups[0]["lr"] = lr
        reference_optimizer.step()

    assert [update for update, _ in trained_at] == [1, 4]
    assert _bitwise_equal(
        _snapshot(reference_optimizer, reference), _snapshot(optimizer, draft)
    )
    assert int(optimizer.param_groups[1]["step"]) == 2


@pytest.mark.gpu
@requires_cuda
def test_gpu_fusedadam_hold_then_train_matches_training_first():
    policy_held, draft_held = _toy_models()
    policy_fresh, draft_fresh = copy.deepcopy(policy_held), copy.deepcopy(draft_held)
    optimizer_held = _fused_adam(policy_held, draft_held)
    optimizer_fresh = _fused_adam(policy_fresh, draft_fresh)

    _set_grads(policy_held, 1)
    step_without_draft_group(optimizer_held)
    assert int(optimizer_held.param_groups[1]["step"]) == 0
    for policy, draft, optimizer in (
        (policy_held, draft_held, optimizer_held),
        (policy_fresh, draft_fresh, optimizer_fresh),
    ):
        _set_grads(policy, 2)
        _set_grads(draft, 3)
        optimizer.step()

    assert _bitwise_equal(
        _snapshot(optimizer_fresh, draft_fresh), _snapshot(optimizer_held, draft_held)
    )
    assert int(optimizer_held.param_groups[1]["step"]) == 1


@pytest.mark.gpu
@requires_cuda
def test_gpu_fusedadam_policy_update_is_the_same_whether_the_draft_trains_or_not():
    policy_held, draft_held = _toy_models()
    policy_trained, draft_trained = (
        copy.deepcopy(policy_held),
        copy.deepcopy(draft_held),
    )
    optimizer_held = _fused_adam(policy_held, draft_held)
    optimizer_trained = _fused_adam(policy_trained, draft_trained)
    for policy, draft, optimizer in (
        (policy_held, draft_held, optimizer_held),
        (policy_trained, draft_trained, optimizer_trained),
    ):
        _set_grads(policy, 1)
        _set_grads(draft, 2)
        optimizer.step()

    _set_grads(policy_held, 3)
    step_without_draft_group(optimizer_held)
    _set_grads(policy_trained, 3)
    _set_grads(draft_trained, 4)
    optimizer_trained.step()

    assert _bitwise_equal(
        _snapshot(optimizer_trained, policy_trained),
        _snapshot(optimizer_held, policy_held),
    )
    assert int(optimizer_held.param_groups[0]["step"]) == 2
