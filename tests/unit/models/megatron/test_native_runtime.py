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

"""Focused CPU tests of native MLM configuration and RL lifecycle adapters."""

import copy
import random
import time

import numpy as np
import pytest
import torch

pytest.importorskip("megatron.training.config")

from megatron.core.optimizer import OptimizerConfig
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import StragglerDetector
from megatron.training.config import (
    CheckpointConfig,
    LoggerConfig,
    PretrainConfigContainer,
    SchedulerConfig,
    TrainingConfig,
)
from megatron.training.global_vars import destroy_global_vars, set_run_config
from megatron.training.models.gpt import GPTModelConfig
from megatron.training.state import TrainState

from nemo_rl.models.megatron import runtime
from nemo_rl.models.megatron.critic_head import LinearForLastLayer

pytestmark = pytest.mark.mcore


def tiny_config():
    return PretrainConfigContainer(
        model=GPTModelConfig(
            transformer=TransformerConfig(
                num_layers=2,
                hidden_size=32,
                num_attention_heads=4,
                transformer_impl="local",
                use_cpu_initialization=True,
                gradient_accumulation_fusion=False,
                calculate_per_token_loss=True,
            ),
            vocab_size=128,
            seq_length=16,
        ),
        train=TrainingConfig(
            train_iters=10,
            global_batch_size=2,
            micro_batch_size=1,
            exit_signal_handler=False,
            exit_signal_handler_for_training=False,
        ),
        optimizer=OptimizerConfig(
            lr=1e-3, min_lr=1e-4, use_distributed_optimizer=False
        ),
        scheduler=SchedulerConfig(lr_decay_style="linear"),
        logger=LoggerConfig(),
        checkpoint=CheckpointConfig(),
    )


def test_native_config_finalization_and_serialization(tmp_path):
    cfg = tiny_config()
    cfg.finalize()
    assert cfg.model.ffn_hidden_size == 128
    assert cfg.scheduler.lr_decay_steps == 20
    assert cfg.scheduler.wd_incr_steps == 20
    assert cfg.model.calculate_per_token_loss
    before = cfg.to_dict()
    cfg.finalize()
    assert cfg.to_dict() == before
    path = tmp_path / "run_config.yaml"
    cfg.to_yaml(str(path))
    restored = PretrainConfigContainer.from_yaml(str(path))
    restored.finalize()
    assert restored.model.as_dict() == cfg.model.as_dict()
    assert restored.scheduler.lr_decay_steps == 20
    assert "_builder_" in before["model"]


def test_native_scheduler_counts_samples():
    cfg = tiny_config()
    cfg.finalize()
    parameter = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.SGD([parameter], lr=cfg.optimizer.lr)
    set_run_config(cfg)
    try:
        scheduler = runtime.get_optimizer_param_scheduler(optimizer)
        scheduler.step(4)
        assert scheduler.num_steps == 4
        assert optimizer.param_groups[0]["lr"] == pytest.approx(0.00082)
    finally:
        destroy_global_vars()


@pytest.mark.parametrize("restore", [True, False])
def test_load_roles_have_explicit_selectors(monkeypatch, restore):
    cfg = tiny_config()
    cfg.checkpoint = CheckpointConfig(
        load="resume",
        pretrained_checkpoint="base",
        load_optim=True,
        load_rng=True,
    )
    state = runtime.MegatronWorkerState(
        cfg, TrainState(), time.time(), StragglerDetector()
    )
    monkeypatch.setattr(
        runtime, "require_native_checkpoint_metadata", lambda path: None
    )
    before = copy.deepcopy(cfg.checkpoint)
    calls = []
    monkeypatch.setattr(runtime, "checkpoint_exists", lambda path: path == "resume")
    monkeypatch.setattr(
        runtime, "checkpoint_load_selector", lambda path, step: (path, step)
    )
    monkeypatch.setattr(
        runtime, "load_checkpoint", lambda *args, **kwargs: calls.append((args, kwargs))
    )
    runtime.load_worker_checkpoint(
        state, [], None, None, checkpointing_context={}, restore_training_state=restore
    )
    selected = calls[0][1]
    assert selected["load_dir"] == "resume"
    assert selected["pretrained_checkpoint"] is None
    assert selected["non_persistent_ckpt_type"] is None
    assert selected["restore_training_state"] is restore
    assert selected["record_finetune"] is restore
    assert selected["load_optim"] is restore
    assert selected["load_rng"] is restore
    assert selected["finetune"] is False
    assert cfg.checkpoint == before


def test_pretrained_load_is_finetune(monkeypatch):
    cfg = tiny_config()
    cfg.checkpoint.pretrained_checkpoint = "base"
    state = runtime.MegatronWorkerState(cfg, TrainState(), 0, StragglerDetector())
    calls = []
    monkeypatch.setattr(runtime, "checkpoint_exists", lambda path: False)
    monkeypatch.setattr(
        runtime, "checkpoint_load_selector", lambda path, step: (path, step)
    )
    monkeypatch.setattr(
        runtime, "load_checkpoint", lambda *args, **kwargs: calls.append(kwargs)
    )
    runtime.load_worker_checkpoint(
        state, [], None, None, checkpointing_context={}, restore_training_state=False
    )
    assert calls[0]["load_dir"] == "base"
    assert calls[0]["finetune"] is True
    assert calls[0]["load_rng"] is False


def test_direct_checkpoint_iteration_cannot_select_a_different_step(monkeypatch):
    monkeypatch.setattr(
        runtime.dist_checkpointing, "check_is_distributed_checkpoint", lambda _: True
    )
    assert runtime.checkpoint_load_selector("/checkpoint/iter_0000012", None) == (
        "/checkpoint",
        12,
    )
    with pytest.raises(ValueError, match="different iterations"):
        runtime.checkpoint_load_selector("/checkpoint/iter_0000012", 13)
    with pytest.raises(NotImplementedError, match="native iteration selector"):
        runtime.checkpoint_load_selector("/checkpoint/release", None)
    monkeypatch.setattr(
        runtime, "get_load_checkpoint_path", lambda *args: "/checkpoint/iter_0000012"
    )
    with pytest.raises(NotImplementedError, match="iteration zero"):
        runtime.checkpoint_load_selector("/checkpoint/iter_0000000", None)


def test_preserve_rng_restores_cpu_streams_after_error():
    random.seed(2)
    np.random.seed(2)
    torch.manual_seed(2)
    expected = (random.random(), np.random.rand(), torch.rand(3))
    random.seed(2)
    np.random.seed(2)
    torch.manual_seed(2)
    with pytest.raises(RuntimeError):
        with runtime.preserve_rng_state():
            random.random()
            np.random.rand()
            torch.rand(3)
            raise RuntimeError("warmup failure")
    assert random.random() == expected[0]
    assert np.random.rand() == expected[1]
    torch.testing.assert_close(torch.rand(3), expected[2])


def test_critic_projection_matches_linear_forward_and_gradient():
    head = LinearForLastLayer(4, 1, sequence_parallel=False, bias=True)
    value = torch.randn(2, 3, 4, requires_grad=True)
    output, bias = head(value)
    expected = torch.nn.functional.linear(value, head.weight, head.bias)
    torch.testing.assert_close(output, expected)
    assert bias is None
    output.sum().backward()
    torch.testing.assert_close(value.grad, head.weight.expand_as(value))
    assert set(head.state_dict()) == {"weight", "bias"}


def test_legacy_resume_metadata_is_rejected(tmp_path, monkeypatch):
    (tmp_path / "run_config.yaml").write_text("model: {_target_: old.Provider}\n")
    monkeypatch.setattr(runtime, "checkpoint_directory", lambda path: str(tmp_path))
    with pytest.raises(NotImplementedError, match="scheduler-progress"):
        runtime.require_native_checkpoint_metadata(str(tmp_path))
    cfg = tiny_config()
    cfg.to_yaml(str(tmp_path / "run_config.yaml"))
    runtime.require_native_checkpoint_metadata(str(tmp_path))


def test_optimizer_preserves_native_mup_overrides(monkeypatch):
    from megatron.core.optimizer import get_mup_config_overrides
    from types import SimpleNamespace

    cfg = tiny_config()
    cfg.model.use_mup = True
    cfg.model.mup_width_mult = 2
    cfg.finalize()
    model = SimpleNamespace(config=cfg.model.transformer)
    calls = []
    monkeypatch.setattr(
        runtime, "get_megatron_optimizer", lambda *args, **kwargs: calls.append(kwargs)
    )
    monkeypatch.setattr(
        runtime, "get_optimizer_param_scheduler", lambda optimizer: None
    )
    runtime.setup_optimizer(cfg, [model], None)
    expected = get_mup_config_overrides(
        config=cfg.optimizer, mup_width_mult=2, optimizer_type=cfg.optimizer.optimizer
    )
    assert expected
    for key, value in expected.items():
        assert calls[0]["config_overrides"][key] == value


@pytest.mark.parametrize("bounds", [{"max_lr": 2e-3}, {"min_lr": 2e-4}])
def test_resume_cannot_overwrite_draft_lr_bounds(monkeypatch, bounds):
    from types import SimpleNamespace

    cfg = tiny_config()
    cfg.checkpoint = CheckpointConfig(load="resume", load_optim=True)
    cfg.scheduler.override_opt_param_scheduler = True
    state = runtime.MegatronWorkerState(cfg, TrainState(), 0, StragglerDetector())
    monkeypatch.setattr(runtime, "checkpoint_exists", lambda path: True)
    monkeypatch.setattr(
        runtime, "require_native_checkpoint_metadata", lambda path: None
    )
    optimizer = SimpleNamespace(param_groups=[bounds])
    with pytest.raises(NotImplementedError, match="draft parameter-group"):
        runtime.load_worker_checkpoint(
            state,
            [],
            optimizer,
            None,
            checkpointing_context={},
            restore_training_state=True,
        )


def test_weights_only_resume_does_not_apply_scheduler_override_guard(monkeypatch):
    from types import SimpleNamespace

    cfg = tiny_config()
    cfg.checkpoint = CheckpointConfig(load="resume", load_optim=False)
    cfg.scheduler.override_opt_param_scheduler = True
    state = runtime.MegatronWorkerState(cfg, TrainState(), 0, StragglerDetector())
    monkeypatch.setattr(runtime, "checkpoint_exists", lambda path: True)
    monkeypatch.setattr(
        runtime, "require_native_checkpoint_metadata", lambda path: None
    )
    monkeypatch.setattr(
        runtime, "checkpoint_load_selector", lambda path, step: (path, step)
    )
    calls = []
    monkeypatch.setattr(
        runtime, "load_checkpoint", lambda *args, **kwargs: calls.append(kwargs)
    )
    optimizer = SimpleNamespace(param_groups=[{"min_lr": 2e-4}])
    runtime.load_worker_checkpoint(
        state,
        [],
        optimizer,
        None,
        checkpointing_context={},
        restore_training_state=True,
    )
    assert calls[0]["load_optim"] is False
