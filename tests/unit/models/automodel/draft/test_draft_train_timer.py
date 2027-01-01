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
"""The drafter's own training work is timed for ``policy_training/draft_train``."""

import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

# Skip entire module if nemo_automodel is not available
try:
    import nemo_automodel  # noqa: F401
except ImportError:
    pytest.skip("nemo_automodel not available", allow_module_level=True)

pytestmark = pytest.mark.automodel

HIDDEN, VOCAB, SEQ_LEN = 32, 128, 16


@pytest.fixture
def host_clock(monkeypatch):
    """A host clock that moves only when a test advances it; CUDA left uninitialized."""
    clock = SimpleNamespace(now=100.0)

    def advance(seconds: float) -> None:
        clock.now += seconds

    clock.advance = advance
    monkeypatch.setattr(time, "perf_counter", lambda: clock.now)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    return clock


class _StubCapture:
    """Stand-in for DSparkHiddenCapture: active, with a fixed collect() result."""

    def __init__(self, hidden: torch.Tensor):
        self.active = True
        self._hidden = hidden

    def collect(self) -> torch.Tensor:
        return self._hidden

    def clear(self) -> None:
        pass


def _dflash_runtime(host_clock):
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

    from nemo_rl.models.automodel.draft.draft_qwen3 import Qwen3DSparkModel
    from nemo_rl.models.automodel.draft.runtime import DSparkRuntime

    config = Qwen3Config(
        hidden_size=HIDDEN,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        vocab_size=VOCAB,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        attention_bias=False,
    )
    config._attn_implementation = "sdpa"
    config.block_size = 4
    config.sample_from_anchor = False
    config.mask_token_id = VOCAB - 1
    config.target_layer_ids = [-1, 0]
    config.num_anchors = 4
    config.markov_rank = 0
    config.enable_confidence_head = False
    draft_model = Qwen3DSparkModel(config)
    draft_model.register_forward_pre_hook(lambda *args: host_clock.advance(2.0))
    runtime = DSparkRuntime(
        draft_model=draft_model,
        dspark_options={
            "loss_decay_gamma": 4.0,
            "ce_loss_alpha": 0.1,
            "l1_loss_alpha": 0.9,
            "confidence_loss_alpha": 0.0,
        },
        loss_weight=1.0,
        dp_group=None,
    )
    runtime.capture = _StubCapture(torch.randn(1, SEQ_LEN, 2 * HIDDEN))
    runtime.stash_teacher_logits(torch.randn(1, SEQ_LEN, VOCAB), need_clone=False)
    token_mask = torch.zeros(1, SEQ_LEN)
    token_mask[:, 4:] = 1.0
    return runtime, {
        "input_ids": torch.randint(0, VOCAB - 1, (1, SEQ_LEN)),
        "token_mask": token_mask,
    }


class _StubEagle3DraftModel:
    """Stand-in for Eagle3DraftModel whose forward takes two seconds of host time."""

    def __init__(self, host_clock):
        self._host_clock = host_clock

    def get_d2t_target_ids(self) -> torch.Tensor:
        return torch.arange(VOCAB)

    def __call__(self, **kwargs):
        self._host_clock.advance(2.0)
        one = [torch.tensor(1.0)]
        zero = [torch.tensor(0.0)]
        return SimpleNamespace(
            loss_nums=one,
            loss_dens=one,
            full_acc_nums=zero,
            full_acc_dens=one,
            cond_acc_nums=zero,
            cond_acc_dens=one,
        )


def _eagle3_runtime(host_clock):
    from nemo_rl.models.automodel.draft.runtime import Eagle3Runtime
    from nemo_rl.models.policy.draft_config import Eagle3DraftConfig

    runtime = Eagle3Runtime(
        draft_model=_StubEagle3DraftModel(host_clock),
        eagle3_options=Eagle3DraftConfig(
            enabled=True, ttt_steps=1, ttt_step_loss_decay=1.0
        ),
        loss_weight=1.0,
        dp_group=None,
    )
    runtime.capture = _StubCapture(torch.randn(1, SEQ_LEN, HIDDEN))
    runtime.stash_teacher_logits(torch.randn(1, SEQ_LEN, VOCAB), need_clone=False)
    return runtime, {
        "input_ids": torch.randint(0, VOCAB, (1, SEQ_LEN)),
        "input_lengths": torch.tensor([SEQ_LEN]),
        "token_mask": torch.ones(1, SEQ_LEN),
    }


@pytest.mark.parametrize("build_runtime", [_dflash_runtime, _eagle3_runtime])
def test_compute_loss_is_timed(host_clock, build_runtime):
    runtime, data_dict = build_runtime(host_clock)
    runtime.begin_global_batch(1)

    host_clock.advance(5.0)  # outside the drafter's loss: not counted
    runtime.compute_loss(data_dict)
    host_clock.advance(5.0)

    assert runtime.train_timer.drain() == 2.0
    assert runtime.train_timer.drain() == 0.0


def test_worker_reports_the_draft_loss_and_clip_time(host_clock, monkeypatch):
    """train() reports the drafter's loss, gradient sync and clip, not the policy's clip."""
    from nemo_rl.models.policy.workers import automodel_policy_worker as implementation
    from nemo_rl.utils.timer import CudaEventTimer, Timer

    worker = object.__new__(implementation.AutomodelPolicyWorkerImpl)
    worker.cfg = {
        "train_global_batch_size": 2,
        "train_micro_batch_size": 1,
        "automodel_cfg": {},
    }
    worker.dp_size = worker.cp_size = 1
    worker.dp_mesh = Mock()
    worker.device_mesh = worker.pipeline = None
    worker.timer = Timer()
    worker.tokenizer = SimpleNamespace(pad_token_id=0)
    worker.max_grad_norm = 1.0
    worker.dtype = torch.float32
    worker.model = torch.nn.Linear(2, 1)
    worker.draft_model = torch.nn.Linear(2, 1)
    worker.draft_runtime = SimpleNamespace(train_timer=CudaEventTimer())
    worker.optimizer = torch.optim.SGD(
        [
            {"params": worker.model.parameters()},
            {"params": worker.draft_model.parameters()},
        ],
        lr=0.1,
    )
    worker.scheduler = torch.optim.lr_scheduler.StepLR(worker.optimizer, 1)
    worker._make_loss_post_processor = lambda loss_fn, *, draft_runtime: Mock()

    def forward_backward(*args, **kwargs):
        # The drafter's compute_loss times itself on the runtime's timer.
        with worker.draft_runtime.train_timer.time():
            host_clock.advance(2.0)
        x = torch.ones(1, 2)
        loss = (worker.model(x) + worker.draft_model(x)).sum()
        loss.backward()
        return [(loss, {"num_valid_samples": 1, "loss": loss.item()})]

    def clip_policy():
        host_clock.advance(7.0)
        return torch.tensor(1.0)

    def clip_draft(max_norm, models, **kwargs):
        host_clock.advance(0.5)
        return torch.tensor(1.0)

    worker._forward_backward = forward_backward
    worker._clip_policy_grad_norm = clip_policy
    monkeypatch.setattr(implementation, "scale_grads_and_clip_grad_norm", clip_draft)
    monkeypatch.setattr(
        implementation,
        "synchronize_tp_replica_gradients",
        lambda models, mesh: host_clock.advance(0.25),
    )
    monkeypatch.setattr(
        implementation, "check_sequence_dim", lambda data, **kwargs: (1, 2)
    )
    monkeypatch.setattr(
        implementation,
        "process_global_batch",
        lambda data, *args, **kwargs: {
            "batch": data,
            "global_valid_seqs": torch.tensor(2),
            "global_valid_toks": torch.tensor(4),
        },
    )
    monkeypatch.setattr(
        implementation, "get_microbatch_iterator", lambda *args, **kwargs: (None, 1)
    )
    monkeypatch.setattr(
        implementation,
        "aggregate_training_statistics",
        lambda **kwargs: {"global_loss": torch.tensor(kwargs["losses"])},
    )
    tensor_factory = torch.tensor

    def cpu_tensor(*args, **kwargs):
        kwargs.pop("device", None)
        return tensor_factory(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", cpu_tensor)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda name: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: None)
    data = Mock(size=2)
    data.to.return_value = data

    metrics = worker.train(data, loss_fn=Mock())

    assert metrics["draft_train_seconds"] == 2.75


def test_policy_returns_the_first_workers_draft_train_seconds():
    """Policy.train forwards the first worker's draft_train_seconds to GRPO."""
    from nemo_rl.models.policy.lm_policy import Policy

    policy = object.__new__(Policy)
    policy.cfg = {"train_global_batch_size": 2, "train_micro_batch_size": 1}
    policy.flops_tracker = None
    policy._shard_for_train = lambda data, batch_size: [data]
    policy._report_sharded_payload = lambda sharded_data, boundary: None
    policy.worker_group = Mock()
    policy.worker_group.get_all_worker_results.return_value = [
        {
            "global_loss": torch.tensor(0.5),
            "grad_norm": torch.tensor(1.0),
            "all_mb_metrics": {},
            "draft_train_seconds": seconds,
        }
        for seconds in (2.75, 9.0)
    ]

    results = policy.train({}, loss_fn=Mock())

    assert results["draft_train_seconds"] == 2.75
