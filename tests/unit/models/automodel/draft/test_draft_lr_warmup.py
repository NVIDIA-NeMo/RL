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
"""The draft param group's own lr warm-up (policy.draft.lr_warmup_steps)."""

from typing import Any, Optional
from unittest.mock import Mock

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.optim.lr_scheduler import ConstantLR, LinearLR, SequentialLR

# Skip entire module if nemo_automodel is not available
try:
    import nemo_automodel  # noqa: F401
except ImportError:
    pytest.skip("nemo_automodel not available", allow_module_level=True)

from nemo_automodel.components.checkpoint.stateful_wrappers import OptimizerState

from nemo_rl.models.automodel.draft.lr_warmup import apply_draft_lr_warmup
from nemo_rl.models.automodel.draft.setup import build_policy_and_draft_optimizer
from nemo_rl.models.policy import (
    DFlashDraftConfig,
    DSparkDraftConfig,
    Eagle3DraftConfig,
)
from nemo_rl.models.policy.workers import automodel_policy_worker as worker_module
from nemo_rl.utils.timer import Timer

pytestmark = pytest.mark.automodel

_POLICY_LR = 1.0e-6
_DRAFT_LR = 1.0e-4


class _GroupStepSGD(torch.optim.SGD):
    """Counts steps per param group, as TE FusedAdam does."""

    def step(self, closure: Any = None) -> Any:
        for group in self.param_groups:
            group["step"] = group.get("step", 0) + 1
        return super().step(closure)


def _draft_config(lr_warmup_steps: Optional[int]) -> DFlashDraftConfig:
    return DFlashDraftConfig(
        enabled=True,
        model_name="draft",
        learning_rate=_DRAFT_LR,
        lr_warmup_steps=lr_warmup_steps,
    )


def _build(optimizer_cls: type[torch.optim.Optimizer] = torch.optim.AdamW, **kwargs):
    torch.manual_seed(0)
    model = nn.ModuleDict({"policy": nn.Linear(4, 4), "draft": nn.Linear(4, 4)})
    optimizer = build_policy_and_draft_optimizer(
        optimizer_cls,
        {"lr": _POLICY_LR, **kwargs},
        model=model["policy"],
        draft_model=model["draft"],
        draft_config=_draft_config(None),
    )
    # The policy.scheduler of the shipped Qwen3-8B dspark/dflash recipes.
    scheduler = SequentialLR(
        optimizer,
        [
            LinearLR(optimizer, start_factor=1.0e-8, end_factor=1.0, total_iters=5),
            ConstantLR(optimizer, factor=1.0, total_iters=10**10),
        ],
        milestones=[5],
    )
    return model, optimizer, scheduler


def _train(
    model: nn.ModuleDict,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    draft_config: DFlashDraftConfig,
    *,
    updates: int,
    global_batches: int = 1,
) -> list[tuple[float, float]]:
    """Step like the Automodel worker's train(); return each step's (policy, draft) lr."""
    lrs = []
    for _ in range(updates):
        for _ in range(global_batches):
            optimizer.zero_grad()
            apply_draft_lr_warmup(optimizer, draft_config)
            lrs.append(
                (optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"])
            )
            sum(module(torch.ones(1, 4)).sum() for module in model.values()).backward()
            optimizer.step()
        scheduler.step()
    return lrs


@pytest.mark.parametrize(
    ("lr_warmup_steps", "draft_factors"),
    [(0, [1.0] * 6), (3, [0.25, 0.5, 0.75, 1.0, 1.0, 1.0])],
)
def test_draft_warmup_counts_draft_steps_and_keeps_policy_schedule(
    lr_warmup_steps, draft_factors
):
    # Two optimizer steps per update: the ramp follows draft steps, not updates.
    lrs = _train(*_build(), _draft_config(lr_warmup_steps), updates=3, global_batches=2)
    policy_lrs = _train(*_build(), _draft_config(None), updates=3, global_batches=2)

    assert [draft for _, draft in lrs] == pytest.approx(
        [_DRAFT_LR * factor for factor in draft_factors], rel=1e-12
    )
    assert [policy for policy, _ in lrs] == [policy for policy, _ in policy_lrs]


def test_draft_follows_policy_scheduler_when_warmup_unset():
    lrs = _train(*_build(), _draft_config(None), updates=4)

    assert [draft for _, draft in lrs] == pytest.approx(
        [1.0e-12, 2.0e-5, 4.0e-5, 6.0e-5], rel=1e-6
    )


@pytest.mark.parametrize(
    ("optimizer_cls", "kwargs"),
    [(torch.optim.AdamW, {}), (_GroupStepSGD, {"momentum": 0.9})],
    ids=["per-param-step", "per-group-step"],
)
def test_draft_lr_after_resume_matches_uninterrupted_run(
    tmp_path, optimizer_cls, kwargs
):
    draft_config = _draft_config(4)
    uninterrupted = _train(*_build(optimizer_cls, **kwargs), draft_config, updates=6)

    # Save at update 3, mid-ramp, through Automodel's optimizer checkpoint state.
    model, optimizer, scheduler = _build(optimizer_cls, **kwargs)
    before = _train(model, optimizer, scheduler, draft_config, updates=3)
    dcp.save(
        {"optim": OptimizerState(model, optimizer, scheduler)}, checkpoint_id=tmp_path
    )
    model, optimizer, scheduler = _build(optimizer_cls, **kwargs)
    dcp.load(
        {"optim": OptimizerState(model, optimizer, scheduler)}, checkpoint_id=tmp_path
    )
    after = _train(model, optimizer, scheduler, draft_config, updates=3)

    assert before + after == uninterrupted
    assert [draft for _, draft in uninterrupted] == pytest.approx(
        [_DRAFT_LR * factor for factor in (0.2, 0.4, 0.6, 0.8, 1.0, 1.0)], rel=1e-12
    )


def test_draft_warmup_rejects_optimizer_without_step_count():
    model, optimizer, scheduler = _build(torch.optim.SGD, momentum=0.9)
    _train(model, optimizer, scheduler, _draft_config(None), updates=1)

    with pytest.raises(RuntimeError, match="lr_warmup_steps"):
        apply_draft_lr_warmup(optimizer, _draft_config(2))


def test_worker_train_steps_and_logs_the_warmed_up_draft_lr(monkeypatch):
    model, optimizer, scheduler = _build()
    worker = object.__new__(worker_module.AutomodelPolicyWorkerImpl)
    worker.cfg = {
        "train_global_batch_size": 1,
        "train_micro_batch_size": 1,
        "draft": _draft_config(3),
    }
    worker.model, worker.draft_model = model["policy"], model["draft"]
    worker.optimizer, worker.scheduler = optimizer, scheduler
    worker.draft_runtime = Mock()
    worker.dp_size = worker.cp_size = 1
    worker.pipeline = worker.device_mesh = worker.moe_mesh = None
    worker.dp_mesh, worker.max_grad_norm, worker.timer = Mock(), 1.0, Timer()
    worker.dtype, worker.tokenizer = torch.float32, None
    worker._make_loss_post_processor = Mock()
    applied_draft_lrs = []

    def forward_backward(*args, **kwargs):
        sum(module(torch.ones(1, 4)).sum() for module in model.values()).backward()
        return [(torch.tensor(0.0), {"num_valid_samples": 1, "loss": 0.0})]

    def optimizer_step(step=optimizer.step):
        applied_draft_lrs.append(optimizer.param_groups[1]["lr"])
        step()

    worker._forward_backward = forward_backward
    monkeypatch.setattr(optimizer, "step", optimizer_step)
    # CPU stand-ins for the CUDA, collective and data plumbing around the step.
    tensor = torch.tensor
    monkeypatch.setattr(
        torch, "tensor", lambda *a, **kw: tensor(*a, **{**kw, "device": "cpu"})
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda name: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: None)
    monkeypatch.setattr(worker_module, "check_sequence_dim", lambda *a, **kw: (1, 0))
    monkeypatch.setattr(
        worker_module,
        "process_global_batch",
        lambda data, *a, **kw: {
            "batch": data,
            "global_valid_seqs": tensor(1),
            "global_valid_toks": tensor(1),
        },
    )
    monkeypatch.setattr(
        worker_module, "get_microbatch_iterator", lambda *a, **kw: (None, 1)
    )
    monkeypatch.setattr(
        worker_module, "synchronize_tp_replica_gradients", lambda *a: None
    )
    monkeypatch.setattr(
        worker_module, "scale_grads_and_clip_grad_norm", lambda *a, **kw: 0.0
    )
    logged = []
    monkeypatch.setattr(
        worker_module,
        "aggregate_training_statistics",
        lambda **kw: logged.extend(kw["all_mb_metrics"]) or {},
    )
    data = Mock(size=2)
    data.to.return_value = data

    for _ in range(2):  # two updates of two global batches each
        worker.train(data, Mock())

    expected = pytest.approx([_DRAFT_LR * f for f in (0.25, 0.5, 0.75, 1.0)], rel=1e-12)
    assert applied_draft_lrs == expected
    assert [metrics["draft_lr"] for metrics in logged] == expected


@pytest.mark.parametrize(
    ("draft_config", "draft_lr"),
    [
        (
            DSparkDraftConfig(
                enabled=True,
                model_name="draft",
                learning_rate=_DRAFT_LR,
                lr_warmup_steps=1,
            ),
            _DRAFT_LR / 2,
        ),
        (_draft_config(1), _DRAFT_LR / 2),
        # eagle3 has no lr_warmup_steps; the draft keeps policy.scheduler's lr.
        (Eagle3DraftConfig(enabled=True, model_name="draft"), _DRAFT_LR * 1.0e-8),
    ],
    ids=["dspark", "dflash", "eagle3"],
)
def test_draft_warmup_applies_to_block_drafters_only(draft_config, draft_lr):
    _, optimizer, _ = _build()

    apply_draft_lr_warmup(optimizer, draft_config)

    assert optimizer.param_groups[1]["lr"] == pytest.approx(draft_lr, rel=1e-6)
