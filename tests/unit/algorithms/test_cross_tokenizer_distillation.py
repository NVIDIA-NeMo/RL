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
"""Unit tests for ``nemo_rl/algorithms/cross_tokenizer_distillation.py``.

Mirrors the style of ``tests/unit/algorithms/test_distillation.py``:
a single ``mock_xtoken_components`` fixture builds all the Ray/policy/
data plumbing as ``MagicMock``s, then top-level ``def test_*``
functions exercise the high-level invariants the reviewer flagged.
CPU-only, no Ray, no CUDA.

The transport is "always-full": every teacher ships full-vocab logits over
CUDA IPC (``teacher_{i}_full_logits_ipc``) and the loss derives the
microbatch-global top-k subset student-side. There is no per-teacher
``send_full_logits`` flag, no top-K IPC variant, and no ``mode=`` argument on
the IPC producer.
"""

from __future__ import annotations

import math
import os
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from omegaconf import OmegaConf
from pydantic import ValidationError
from torchdata.stateful_dataloader import StatefulDataLoader

import nemo_rl.algorithms.cross_tokenizer_distillation as xt_mod
from nemo_rl.algorithms.cross_tokenizer_distillation import (
    MasterConfig,
    TeacherConfig,
    _default_off_policy_distillation_save_state,
    assert_teacher_student_batch_grid,
    assert_xtoken_ipc_node_local,
    export_teacher_logits_and_pack,
    reduce_mb_metric,
    setup,
    validate,
    xtoken_non_student_seq_keys,
    xtoken_off_policy_distillation_train,
)
from nemo_rl.algorithms.loss.cross_tokenizer.loss_utils import LocalizedAlignment
from nemo_rl.algorithms.loss.cross_tokenizer.projection_based import (
    XTokenLossFn,
)
from nemo_rl.config import EntryPoint, check_unsupported_feature
from nemo_rl.config.validation.unsupported_checks.policy import check_policy
from nemo_rl.data.cross_tokenizer.cross_tokenizer_collate import (
    CrossTokenizerCollator,
    CrossTokenizerCollatorConfig,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.model_utils import cp_shift_next
from nemo_rl.distributed.virtual_cluster import ClusterConfig
from nemo_rl.utils.checkpoint import CheckpointingConfig
from nemo_rl.utils.config import (
    load_config,
    parse_hydra_overrides,
    register_omegaconf_resolvers,
)
from nemo_rl.utils.logger import LoggerConfig


def has_gloo() -> bool:
    """Whether torch.distributed has a usable gloo backend."""
    return torch.distributed.is_available() and torch.distributed.is_gloo_available()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_batch(
    batch_size: int = 1,
    t_student: int = 4,
    t_teacher: int = 4,
    num_teachers: int = 1,
) -> dict:
    """Synthetic batch with every teacher-indexed key the packer reads.

    Each teacher ``i`` is cross-tokenizer here, so it carries
    ``teacher_{i}_*`` tokenization + ``alignment_{i}_*`` keys (matching what
    ``CrossTokenizerCollator`` emits for a cross-tokenizer teacher).
    """
    batch = {
        "input_ids": torch.zeros((batch_size, t_student), dtype=torch.long),
        "input_lengths": torch.full((batch_size,), t_student, dtype=torch.long),
        "token_mask": torch.ones((batch_size, t_student), dtype=torch.long),
        "sample_mask": torch.ones((batch_size,), dtype=torch.long),
    }
    for i in range(num_teachers):
        batch[f"teacher_{i}_input_ids"] = torch.zeros(
            (batch_size, t_teacher), dtype=torch.long
        )
        batch[f"teacher_{i}_input_lengths"] = torch.full(
            (batch_size,), t_teacher, dtype=torch.long
        )
        batch[f"teacher_{i}_token_mask"] = torch.ones(
            (batch_size, t_teacher), dtype=torch.long
        )
        batch[f"alignment_{i}_pair_valid"] = torch.ones(
            (batch_size, 2), dtype=torch.bool
        )
        batch[f"alignment_{i}_pair_is_correct"] = torch.ones(
            (batch_size, 2), dtype=torch.bool
        )
        batch[f"alignment_{i}_student_chunk_id"] = torch.zeros(
            (batch_size, t_student), dtype=torch.long
        )
        batch[f"alignment_{i}_teacher_chunk_id"] = torch.zeros(
            (batch_size, t_teacher), dtype=torch.long
        )
    # validate() pads ragged val batches via BatchedDataDict.size, so the mock
    # batches must be BatchedDataDict (the train path reads them as a dict too).
    return BatchedDataDict(batch)


def _mock_dataloader(num_batches: int) -> MagicMock:
    batch = _make_batch()
    dl = MagicMock(spec=StatefulDataLoader)
    dl.__iter__ = lambda self: iter([batch] * num_batches)
    dl.__len__ = MagicMock(return_value=num_batches)
    dl.state_dict = MagicMock(return_value={})
    return dl


def _make_master_config(
    *,
    max_num_steps: int = 5,
    max_num_epochs: int = 10,
    val_period: int = 100,
    val_at_start: bool = False,
    val_at_end: bool = False,
    save_enabled: bool = False,
) -> MasterConfig:
    """MasterConfig that passes the setup() backend asserts and the
    train loop's lookups. Built via ``MasterConfig.model_construct`` to
    bypass strict TypedDict field validation (matches the pattern used
    in tests/unit/algorithms/test_rm.py).
    """
    return MasterConfig.model_construct(
        **{
            "distillation": {
                "num_prompts_per_step": 1,
                "max_num_steps": max_num_steps,
                "max_num_epochs": max_num_epochs,
                "seed": 42,
                "val_period": val_period,
                "val_at_start": val_at_start,
                "val_at_end": val_at_end,
            },
            "policy": {
                "automodel_cfg": {
                    "enabled": True,
                    "tensor_parallel_size": 1,
                    "context_parallel_size": 1,
                    "pipeline_parallel_size": 1,
                },
                "max_total_sequence_length": 64,
                "make_sequence_length_divisible_by": 8,
                "train_global_batch_size": 1,
                "train_micro_batch_size": 1,
                "offload_optimizer_for_logprob": False,
                "tokenizer": {"name": "student-tok"},
            },
            "teachers": [
                TeacherConfig(
                    **{
                        "aligner": {
                            "projection_matrix_path": "/tmp/dummy-projection.pt"
                        },
                        "weight": 1.0,
                        "automodel_cfg": {
                            "enabled": True,
                            "tensor_parallel_size": 1,
                            "context_parallel_size": 1,
                            "pipeline_parallel_size": 1,
                        },
                        "max_total_sequence_length": 64,
                        "make_sequence_length_divisible_by": 8,
                        "train_global_batch_size": 1,
                        "train_micro_batch_size": 1,
                        "tokenizer": {"name": "teacher-tok"},
                    }
                )
            ],
            "loss_fn": {
                "temperature": 1.0,
                "vocab_topk": 8,
                "uncommon_topk": 4,
                "reverse_kl": False,
                "exact_token_match_only": False,
                "kl_loss_weight": 1.0,
                "ce_loss_scale": 1.0,
                "dynamic_loss_scaling": False,
                "kd_loss_mode": "sum",
                "sum_weights_metric": None,
                "alpha": 1.0,
                "normalize_teacher_by_vocab": False,
            },
            "data": {
                "shuffle": False,
                "num_workers": 0,
            },
            "logger": LoggerConfig(log_dir="/tmp/logger"),
            "cluster": ClusterConfig(num_nodes=1, gpus_per_node=1),
            "checkpointing": CheckpointingConfig.model_construct(
                enabled=save_enabled,
                checkpoint_must_save_by=None,
                save_period=100,
                metric_name=None,
            ),
        }
    )


def _make_tokenizer(vocab_size: int) -> MagicMock:
    tok = MagicMock()
    tok.__len__ = MagicMock(return_value=vocab_size)
    return tok


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_xtoken_components():
    student_policy = MagicMock()
    student_policy.data_parallel_size = 1
    student_policy.train.return_value = {
        "loss": torch.tensor(0.5),
        "grad_norm": torch.tensor(1.0),
        "all_mb_metrics": {"global_valid_toks": [10], "kl_loss": [0.3]},
    }

    teacher_policy = MagicMock()
    teacher_policy.data_parallel_size = 1
    teacher_policy.get_full_logits_ipc.return_value = [{"payload_ipc": (4, 32)}]

    train_dataloader = _mock_dataloader(num_batches=10)
    val_dataloader = _mock_dataloader(num_batches=2)

    # The trainer reads per-teacher metadata off the loss fn to build the
    # skip-keys set and drive the teacher-forward loop. One cross-tokenizer
    # teacher: non-null projection path (every teacher ships full logits).
    loss_fn = MagicMock()
    loss_fn.num_teachers = 1
    loss_fn.projection_matrix_paths = ["/tmp/dummy-projection.pt"]
    # The trainer also asks the loss fn how to reduce each metric it returns.
    loss_fn.metric_reduction = XTokenLossFn.metric_reduction
    logger = MagicMock()

    checkpointer = MagicMock()
    checkpointer.save_optimizer = False

    return SimpleNamespace(
        student_policy=student_policy,
        teacher_policy=teacher_policy,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        loss_fn=loss_fn,
        logger=logger,
        checkpointer=checkpointer,
        save_state=_default_off_policy_distillation_save_state(),
        master_config=_make_master_config(),
    )


# ---------------------------------------------------------------------------
# setup() backend & vocab-injection asserts
# ---------------------------------------------------------------------------


def _patched_setup_call(master_config, *, student_vocab=32, teacher_vocab=24):
    """Drive setup() with every heavy collaborator patched out."""
    student_tok = _make_tokenizer(student_vocab)
    teacher_tokenizers = [
        _make_tokenizer(
            student_vocab
            if teacher.aligner.projection_matrix_path is None
            else teacher_vocab
        )
        for teacher in master_config.teachers
    ]
    train_ds = MagicMock()
    train_ds.__len__ = MagicMock(return_value=4)
    val_ds = MagicMock()
    val_ds.__len__ = MagicMock(return_value=2)

    with (
        patch.object(xt_mod, "RayVirtualCluster") as mock_cluster,
        patch.object(xt_mod, "Policy") as mock_policy_cls,
        patch.object(xt_mod, "Logger"),
        patch.object(xt_mod, "CheckpointManager") as mock_cp_cls,
        patch.object(xt_mod, "TokenAligner"),
        patch.object(
            xt_mod, "CrossTokenizerCollator", wraps=CrossTokenizerCollator
        ) as mock_collator_cls,
        patch.object(xt_mod, "XTokenLossFn") as mock_loss_cls,
        patch.object(xt_mod, "StatefulDataLoader") as mock_dl_cls,
        patch.object(xt_mod, "assert_teacher_student_batch_grid"),
        patch.object(xt_mod, "assert_xtoken_ipc_node_local"),
    ):
        mock_cp_cls.return_value.get_latest_checkpoint_path.return_value = None
        mock_cp_cls.return_value.load_training_info.return_value = None
        mock_cp_cls.return_value.get_resume_paths.return_value = (None, None)
        mock_dl_cls.side_effect = lambda *a, **kw: MagicMock(spec=StatefulDataLoader)
        mock_policy_cls.side_effect = lambda *a, **kw: MagicMock(data_parallel_size=1)

        result = setup(
            master_config,
            student_tokenizer=student_tok,
            teacher_tokenizers=teacher_tokenizers,
            train_dataset=train_ds,
            val_dataset=val_ds,
        )
        return result, {
            "cluster": mock_cluster,
            "policy": mock_policy_cls,
            "loss": mock_loss_cls,
            "collator": mock_collator_cls,
            "dataloader": mock_dl_cls,
            "checkpointer": mock_cp_cls,
        }


@pytest.mark.parametrize(
    "config_name",
    [
        "xtoken_off_policy_distillation.yaml",
        "xtoken_multiteacher_off_policy_distillation.yaml",
    ],
)
def test_collator_cli_overrides_reach_setup(config_name: str) -> None:
    """Both documented recipes accept ordinary overrides before schema loading."""
    register_omegaconf_resolvers()
    config_path = Path(__file__).resolve().parents[3] / "examples/configs" / config_name
    loaded = load_config(config_path)
    overridden = parse_hydra_overrides(
        loaded,
        [
            "collator.mode=chat",
            "collator.include_thinking_in_loss=true",
            "collator.native_thinking_alignment=true",
            "collator.kd_alignment_regions=[reasoning,close,answer,eot]",
            "collator.num_packed_rows=1",
        ],
    )
    config = MasterConfig.model_validate(
        OmegaConf.to_container(overridden, resolve=True)
    )

    _, mocks = _patched_setup_call(config)

    assert isinstance(config.collator, CrossTokenizerCollatorConfig)
    assert mocks["collator"].call_args.kwargs["config"] is config.collator
    collator = mocks["dataloader"].call_args_list[0].kwargs["collate_fn"]
    assert isinstance(collator, CrossTokenizerCollator)
    assert collator.mode == "chat"
    assert collator.include_thinking_in_loss is True
    assert config.collator.model_dump() == {
        "mode": "chat",
        "include_thinking_in_loss": True,
        "native_thinking_alignment": True,
        "kd_alignment_regions": ["reasoning", "close", "answer", "eot"],
        "num_packed_rows": 1,
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"mode": "invalid"},
        {"include_thinking_in_loss": "invalid"},
        {"kd_alignment_regions": ["unknown"]},
        {"num_packed_rows": 0},
    ],
)
def test_collator_config_rejects_invalid_values(overrides: dict) -> None:
    with pytest.raises(ValidationError):
        CrossTokenizerCollatorConfig.model_validate(overrides)


@pytest.mark.parametrize(
    "overrides,error,match",
    [
        ({"native_thinking_alignment": True}, ValueError, "requires mode='chat'"),
        (
            {"kd_alignment_regions": ["answer"]},
            ValueError,
            "requires native_thinking_alignment=true",
        ),
        ({"num_packed_rows": 2}, NotImplementedError, "lockstep packing"),
    ],
)
def test_collator_config_preserves_unsupported_feature_guards(
    overrides: dict, error: type[Exception], match: str
) -> None:
    config = _make_master_config()
    config.collator = CrossTokenizerCollatorConfig.model_validate(overrides)
    with pytest.raises(error, match=match):
        _patched_setup_call(config)


def test_teacher_aligner_config_explicit_values_serialize_and_stay_out_of_policy():
    teacher = TeacherConfig(
        model_name="teacher",
        aligner={
            "projection_matrix_path": "/tmp/projection.pt",
            "drop_first_assistant_chunk_kl": True,
        },
    )

    dumped = teacher.model_dump()
    assert dumped["aligner"] == {
        "projection_matrix_path": "/tmp/projection.pt",
        "drop_first_assistant_chunk_kl": True,
    }
    assert "projection_matrix_path" not in dumped
    assert "aligner" not in teacher.policy_config()


def test_empty_teachers_list_rejected_at_config_load():
    """An empty ``teachers:`` list fails validation at config load."""
    with pytest.raises(ValidationError) as exc_info:
        MasterConfig(teachers=[])
    assert any(
        e["loc"] == ("teachers",) and e["type"] == "too_short"
        for e in exc_info.value.errors()
    )


def test_setup_injects_vocab_sizes_into_loss_config():
    cfg = _make_master_config()
    cfg.teachers[0] = cfg.teachers[0].model_copy(update={"gold_loss": True})
    original_loss_cfg = deepcopy(cfg.loss_fn)

    _, mocks = _patched_setup_call(cfg, student_vocab=128, teacher_vocab=256)

    mocks["loss"].assert_called_once()
    injected_cfg = mocks["loss"].call_args.args[0]
    assert injected_cfg["student_vocab_size"] == 128
    # Per-teacher metadata is injected as parallel lists (one teacher here).
    assert injected_cfg["teacher_vocab_sizes"] == [256]
    assert injected_cfg["projection_matrix_paths"] == ["/tmp/dummy-projection.pt"]
    assert injected_cfg["teacher_weights"] == [1.0]
    assert injected_cfg["teacher_gold_loss"] == [True]
    assert injected_cfg["teacher_xtoken_loss"] == [False]
    assert mocks["collator"].call_args.kwargs[
        "drop_first_assistant_chunk_kl_by_teacher"
    ] == [False]
    # Original master_config not mutated by the injection.
    assert cfg.loss_fn == original_loss_cfg


@pytest.mark.parametrize(
    "val_dataset, val_period, val_at_start, val_at_end, expect_loader",
    [
        ("present", 0, False, False, False),  # all gates off
        (None, 100, True, True, False),  # no dataset
        ("present", 100, False, False, True),  # val_period > 0
        ("present", 0, True, False, True),  # val_at_start
        ("present", 0, False, True, True),  # val_at_end
    ],
)
def test_setup_val_dataloader_gating(
    val_dataset, val_period, val_at_start, val_at_end, expect_loader
):
    cfg = _make_master_config(
        val_period=val_period, val_at_start=val_at_start, val_at_end=val_at_end
    )

    ds = MagicMock()
    ds.__len__ = MagicMock(return_value=2)
    val_ds = ds if val_dataset is not None else None
    student_tok = _make_tokenizer(32)
    teacher_tok = _make_tokenizer(24)
    train_ds = MagicMock()
    train_ds.__len__ = MagicMock(return_value=4)

    with (
        patch.object(xt_mod, "RayVirtualCluster"),
        patch.object(xt_mod, "Policy") as mock_policy_cls,
        patch.object(xt_mod, "Logger"),
        patch.object(xt_mod, "CheckpointManager") as mock_cp_cls,
        patch.object(xt_mod, "TokenAligner"),
        patch.object(xt_mod, "CrossTokenizerCollator"),
        patch.object(xt_mod, "XTokenLossFn"),
        patch.object(xt_mod, "StatefulDataLoader") as mock_dl_cls,
        patch.object(xt_mod, "assert_teacher_student_batch_grid"),
        patch.object(xt_mod, "assert_xtoken_ipc_node_local"),
    ):
        mock_cp_cls.return_value.get_latest_checkpoint_path.return_value = None
        mock_cp_cls.return_value.load_training_info.return_value = None
        mock_cp_cls.return_value.get_resume_paths.return_value = (None, None)
        mock_dl_cls.side_effect = lambda *a, **kw: MagicMock(spec=StatefulDataLoader)
        mock_policy_cls.side_effect = lambda *a, **kw: MagicMock(data_parallel_size=1)

        (
            _student,
            _teacher,
            _train_dl,
            val_dl,
            *_,
        ) = setup(
            cfg,
            student_tokenizer=student_tok,
            teacher_tokenizers=[teacher_tok],
            train_dataset=train_ds,
            val_dataset=val_ds,
        )

    if expect_loader:
        assert val_dl is not None
    else:
        assert val_dl is None


# ---------------------------------------------------------------------------
# Setup checks: batch grid and IPC node locality
# ---------------------------------------------------------------------------


class TestAssertTeacherStudentBatchGrid:
    def _check(self, **kw):
        args = dict(
            global_batch_size=8,
            student_gbs=8,
            teacher_gbs=8,
            student_dp=4,
            teacher_dp=2,
            student_mbs=1,
            teacher_mbs=1,
        )
        args.update(kw)
        assert_teacher_student_batch_grid(**args)

    def test_valid_passes(self):
        self._check()

    def test_gbs_disagreement_raises(self):
        with pytest.raises(AssertionError):
            self._check(student_gbs=4)

    def test_not_divisible_by_dp_raises(self):
        with pytest.raises(AssertionError):
            self._check(global_batch_size=6, student_gbs=6, teacher_gbs=6)

    def test_not_divisible_by_mbs_raises(self):
        with pytest.raises(AssertionError):
            self._check(student_mbs=3)


class TestAssertXtokenIpcNodeLocal:
    def _check(self, **kw):
        args = dict(
            num_nodes=2,
            gpus_per_node=4,
            student_tp=2,
            student_cp=2,
            teacher_tp=2,
            teacher_cp=2,
            student_dp=1,
            teacher_dp=1,
        )
        args.update(kw)
        assert_xtoken_ipc_node_local(**args)

    def test_single_node_always_ok(self):
        # Even an otherwise-disallowed multi-node grid passes on one node.
        self._check(num_nodes=1, student_dp=1, teacher_dp=2, teacher_tp=4, teacher_cp=2)

    def test_multinode_matched_grid_ok(self):
        self._check()

    def test_multinode_mismatched_dp_raises(self):
        with pytest.raises(AssertionError):
            self._check(student_dp=1, teacher_dp=2)

    def test_multinode_mismatched_group_raises(self):
        with pytest.raises(AssertionError):
            self._check(student_tp=1, teacher_tp=2)  # groups 2 vs 4

    def test_multinode_group_exceeds_node_raises(self):
        with pytest.raises(AssertionError):
            self._check(
                gpus_per_node=2, student_tp=2, student_cp=2, teacher_tp=2, teacher_cp=2
            )  # group 4 > 2

    def test_multinode_group_not_node_aligned_raises(self):
        with pytest.raises(AssertionError):
            self._check(
                gpus_per_node=6, student_tp=2, student_cp=2, teacher_tp=2, teacher_cp=2
            )  # 6 % 4 != 0


# ---------------------------------------------------------------------------
# Training loop: exit conditions
# ---------------------------------------------------------------------------


def _run_train(c):
    xtoken_off_policy_distillation_train(
        c.student_policy,
        [c.teacher_policy],
        c.train_dataloader,
        c.val_dataloader,
        c.loss_fn,
        c.logger,
        c.checkpointer,
        c.save_state,
        c.master_config,
    )


def test_exit_on_max_steps(mock_xtoken_components):
    mock_xtoken_components.master_config.distillation["max_num_steps"] = 3
    mock_xtoken_components.master_config.distillation["max_num_epochs"] = 10

    _run_train(mock_xtoken_components)

    assert mock_xtoken_components.student_policy.train.call_count == 3


def test_ft_save_period_triggers_periodic_saves(mock_xtoken_components):
    """ft_save_period triggers checkpoint saves independent of save_period."""
    c = mock_xtoken_components
    c.master_config.distillation["max_num_steps"] = 5
    c.master_config.distillation["max_num_epochs"] = 1
    c.master_config.checkpointing.enabled = True
    c.master_config.checkpointing.save_period = 100  # only the final step saves
    c.master_config.checkpointing.ft_save_period = 2
    c.master_config.checkpointing.metric_name = None
    c.checkpointer.init_tmp_checkpoint.return_value = "/tmp/ft_ckpt_test/tmp_step"

    with patch("nemo_rl.algorithms.cross_tokenizer_distillation.save_dataloader_state"):
        _run_train(c)

    # ft_save_period=2 -> steps 2, 4; save_period=100 contributes only the last step (5).
    saved_steps = [
        call.args[0] for call in c.checkpointer.init_tmp_checkpoint.call_args_list
    ]
    assert saved_steps == [2, 4, 5]


def test_exit_on_max_epochs(mock_xtoken_components):
    # max_num_steps high so it doesn't fire first; max_num_epochs caps the loop.
    mock_xtoken_components.master_config.distillation["max_num_steps"] = 10_000
    mock_xtoken_components.master_config.distillation["max_num_epochs"] = 2
    # Two batches per epoch * 2 epochs = 4 student.train calls.
    mock_xtoken_components.train_dataloader = _mock_dataloader(num_batches=2)

    _run_train(mock_xtoken_components)

    assert mock_xtoken_components.student_policy.train.call_count == 4


def test_exit_on_timeout(mock_xtoken_components, capsys, tmp_path):
    mock_xtoken_components.master_config.distillation["max_num_steps"] = 100
    mock_xtoken_components.master_config.checkpointing.enabled = True
    mock_xtoken_components.master_config.checkpointing.metric_name = None
    mock_xtoken_components.checkpointer.init_tmp_checkpoint.return_value = str(
        tmp_path / "tmp_step"
    )

    with (
        patch("nemo_rl.algorithms.cross_tokenizer_distillation.save_dataloader_state"),
        patch.object(xt_mod, "TimeoutChecker") as mock_timeout_class,
    ):
        mock_timeout_instance = MagicMock()
        # False for 4 steps, then True (timeout).
        mock_timeout_instance.check_save.side_effect = [False] * 4 + [True]
        mock_timeout_class.return_value = mock_timeout_instance

        _run_train(mock_xtoken_components)

    # Loop should have run exactly 5 steps before tripping the timeout return.
    assert mock_xtoken_components.student_policy.train.call_count == 5
    assert (
        mock_xtoken_components.student_policy.save_checkpoint.call_args.kwargs[
            "is_final_checkpoint"
        ]
        is False
    )

    captured = capsys.readouterr()
    assert "Timeout reached, stopping training early." in captured.out


# ---------------------------------------------------------------------------
# Training loop: student optimizer offload and per-step metric reduction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("offload", [True, False], ids=["offload", "resident"])
def test_student_optimizer_offloaded_after_each_step(mock_xtoken_components, offload):
    """``policy.offload_optimizer_for_logprob`` moves the student optimizer off
    the GPU after every optimizer step, before the next teacher forward."""
    c = mock_xtoken_components
    c.master_config.distillation["max_num_steps"] = 3
    c.master_config.policy["offload_optimizer_for_logprob"] = offload

    _run_train(c)

    calls = [
        name
        for name, _, _ in c.student_policy.mock_calls
        if name in ("train", "offload_before_refit")
    ]
    step = ["train", "offload_before_refit"] if offload else ["train"]
    # The trainer also offloads once before the first teacher forward: a
    # resumed run's setup() loads the optimizer state onto the GPU.
    assert calls == (["offload_before_refit"] if offload else []) + step * 3


@pytest.mark.parametrize("offload", [True, False], ids=["offload", "resident"])
def test_resumed_run_first_teacher_forward_finds_optimizer_offloaded(
    mock_xtoken_components, offload
):
    """A resumed student loads its optimizer state onto the GPU in setup(); with
    ``offload_optimizer_for_logprob`` the first teacher forward of the resumed
    run must not find it there."""
    c = mock_xtoken_components
    c.save_state["total_steps"] = 1
    c.master_config.distillation["max_num_steps"] = 2
    c.master_config.policy["offload_optimizer_for_logprob"] = offload
    calls = MagicMock()
    calls.attach_mock(c.student_policy, "student")
    calls.attach_mock(c.teacher_policy, "teacher")

    _run_train(c)

    names = [
        name
        for name, _, _ in calls.mock_calls
        if name in ("student.offload_before_refit", "teacher.get_full_logits_ipc")
    ]
    first_forward = names.index("teacher.get_full_logits_ipc")
    assert ("student.offload_before_refit" in names[:first_forward]) is offload


@pytest.mark.parametrize("offload", [True, False], ids=["offload", "resident"])
def test_teacher_forwards_run_with_student_optimizer_offloaded(
    mock_xtoken_components, tmp_path, offload
):
    """Train steps and checkpoint saves each bring the student optimizer back
    to the GPU; with ``offload_optimizer_for_logprob`` every teacher forward,
    in training and in validation, still finds it offloaded."""
    c = mock_xtoken_components
    c.master_config.distillation["max_num_steps"] = 2
    c.master_config.distillation["val_period"] = 1
    c.master_config.policy["offload_optimizer_for_logprob"] = offload
    c.master_config.checkpointing.enabled = True
    c.master_config.checkpointing.save_period = 1
    c.checkpointer.init_tmp_checkpoint.return_value = str(tmp_path / "tmp_step")
    calls = MagicMock()
    calls.attach_mock(c.student_policy, "student")
    calls.attach_mock(c.teacher_policy, "teacher")

    with patch.object(xt_mod, "save_dataloader_state"):
        _run_train(c)

    optimizer_on_gpu = False
    on_gpu_at_teacher_forward = []
    for name, _, _ in calls.mock_calls:
        if name == "student.prepare_for_training":
            optimizer_on_gpu = True
        elif name == "student.offload_before_refit":
            optimizer_on_gpu = False
        elif name == "teacher.get_full_logits_ipc":
            on_gpu_at_teacher_forward.append(optimizer_on_gpu)
    # Per step: one train forward and two validation forwards.
    expected = [False] * 6 if offload else [False] + [True] * 5
    assert on_gpu_at_teacher_forward == expected


@pytest.mark.parametrize(
    "key,expected",
    [
        ("weight_t0", 0.5),
        ("selected_teacher", 0.5),
        ("selected_t1", 0.5),
        ("kl_common_t0", 0.5),
        ("proj_accuracy_t1", 0.5),
        ("draft_lr", 0.5),
        ("kl_loss", 2.0),
        ("kl_loss_t0", 2.0),
        ("teacher_0/weighted_kl", 2.0),
        ("total_loss", 2.0),
        ("draft_loss", 2.0),
        ("draft_accept_rate_num@1", 2.0),
    ],
)
def test_reduce_mb_metric_averages_rates_and_sums_loss_shares(key, expected):
    """Rates, per-chunk averages, teacher weights and learning rates are averaged
    over the per-(microbatch, DP rank) list; loss shares and counts, a draft
    model's included, are summed."""
    reduced = reduce_mb_metric(key, [0.25, 0.75, 0.25, 0.75], XTokenLossFn)
    assert reduced == pytest.approx(expected)


def test_reduce_mb_metric_rejects_undeclared_loss_metric():
    """A metric the loss fn does not declare raises instead of being summed."""
    with pytest.raises(KeyError):
        reduce_mb_metric("undeclared_t0", [0.25, 0.75], XTokenLossFn)


# ---------------------------------------------------------------------------
# validate() loss-path branches
# ---------------------------------------------------------------------------


def _make_train_results_with(mb_metrics: dict) -> dict:
    return {
        "loss": torch.tensor(0.5),
        "grad_norm": torch.tensor(1.0),
        "all_mb_metrics": mb_metrics,
    }


def test_validate_emits_pkl_metrics_only(mock_xtoken_components):
    c = mock_xtoken_components
    c.student_policy.train.return_value = _make_train_results_with(
        {"kl_loss": [0.3], "ce_loss": [0.4]}
    )

    metrics, _timings = validate(
        c.student_policy,
        [c.teacher_policy],
        c.val_dataloader,
        c.loss_fn,
        c.master_config,
        skip_keys=xtoken_non_student_seq_keys(c.loss_fn),
    )

    assert "loss" in metrics
    assert "kl_loss" in metrics
    assert "ce_loss" in metrics
    assert "kl_common" not in metrics
    assert "l1_uncommon" not in metrics


def test_validate_collects_only_aggregate_metrics(mock_xtoken_components):
    c = mock_xtoken_components
    # validate summarizes only the aggregate loss / kl_loss / ce_loss / the
    # aggregate gold path's kl_common / l1_uncommon. The per-teacher suffixed
    # components (kl_common_t{i} / l1_uncommon_t{i}) are not collected here, so
    # they don't appear in the val metrics.
    c.student_policy.train.return_value = _make_train_results_with(
        {"kl_common_t0": [0.2], "l1_uncommon_t0": [0.1], "ce_loss": [0.4]}
    )

    metrics, _timings = validate(
        c.student_policy,
        [c.teacher_policy],
        c.val_dataloader,
        c.loss_fn,
        c.master_config,
        skip_keys=xtoken_non_student_seq_keys(c.loss_fn),
    )

    assert "loss" in metrics
    assert "ce_loss" in metrics
    assert "kl_common" not in metrics
    assert "l1_uncommon" not in metrics
    assert "kl_loss" not in metrics


def test_validate_pads_ragged_batch_to_both_grids(mock_xtoken_components):
    # Student grid 4 (DP 2 x MBS 2) and teacher grid 9 (DP 3 x MBS 3) tile together
    # first at 36; one grid alone, or one dropped DP or MBS, pads to another size.
    c = mock_xtoken_components
    c.student_policy.data_parallel_size = 2
    c.master_config.policy["train_micro_batch_size"] = 2
    c.teacher_policy.data_parallel_size = 3
    c.master_config.teachers[0].train_micro_batch_size = 3
    batch = _make_batch(batch_size=5)
    batch["input_ids"] = torch.arange(5).unsqueeze(1).repeat(1, 4)
    val_dataloader = MagicMock(spec=StatefulDataLoader)
    val_dataloader.__iter__ = lambda self: iter([batch])
    exported = []

    def _export(teacher_policies, loss_fn, padded, teacher_mbs, *, timer):
        exported.append(padded)
        return padded

    with patch.object(xt_mod, "export_teacher_logits_and_pack", side_effect=_export):
        validate(
            c.student_policy,
            [c.teacher_policy],
            val_dataloader,
            c.loss_fn,
            c.master_config,
            skip_keys=xtoken_non_student_seq_keys(c.loss_fn),
        )

    (padded,) = exported
    assert padded.size == 36
    assert padded["sample_mask"].tolist() == [1] * 5 + [0] * 31
    assert torch.equal(padded["input_ids"][35], padded["input_ids"][4])
    assert all(v.shape[0] == 36 for v in padded.values() if torch.is_tensor(v))
    assert c.student_policy.train.call_args.kwargs["gbs"] == 36


# ---------------------------------------------------------------------------
# IPC buffer release-on-failure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_teachers", [1, 2])
def test_ipc_buffer_released_for_every_teacher_on_train_failure(
    mock_xtoken_components, num_teachers
):
    c = mock_xtoken_components
    c.student_policy.train.side_effect = RuntimeError("boom")
    c.master_config.distillation["max_num_steps"] = 1
    # No validation passes, so release is driven solely by the failing train
    # step's finally (one release per teacher).
    c.master_config.distillation["val_at_start"] = False
    c.master_config.distillation["val_period"] = 0
    c.master_config.distillation["val_at_end"] = False

    # N same-vocab teachers: the release loop is teacher-type-agnostic, and
    # same-vocab teachers reuse the student tokenization (the mock batch only
    # carries teacher_0_* keys, so this stays valid for any N).
    teacher_policies = [MagicMock(data_parallel_size=1) for _ in range(num_teachers)]
    for t in teacher_policies:
        t.get_full_logits_ipc.return_value = [{"payload_ipc": (4, 32)}]
    c.loss_fn.num_teachers = num_teachers
    c.loss_fn.projection_matrix_paths = [None] * num_teachers
    # teacher_mbs is derived per entry in master_config.teachers, so it must
    # have one entry per teacher policy.
    c.master_config.teachers = [
        c.master_config.teachers[0] for _ in range(num_teachers)
    ]

    with pytest.raises(RuntimeError):
        xtoken_off_policy_distillation_train(
            c.student_policy,
            teacher_policies,
            c.train_dataloader,
            c.val_dataloader,
            c.loss_fn,
            c.logger,
            c.checkpointer,
            c.save_state,
            c.master_config,
        )

    # The finally must release EVERY teacher's IPC buffer, not just the first
    # (a misplaced finally / early break that frees only teacher 0 would pass a
    # `>= 1` check while leaking the rest).
    for t in teacher_policies:
        assert t.release_ipc_buffer.call_count == 1


# ---------------------------------------------------------------------------
# Multi-teacher wiring (CPU-only, no GPU loss math)
# ---------------------------------------------------------------------------


class _FakeLossFn:
    """Minimal stand-in exposing the per-teacher metadata the trainer reads.

    Every teacher ships full logits (always-full transport), so the only
    per-teacher knob the trainer / skip-keys builder need is the projection
    path (``None`` => same-vocab teacher).
    """

    def __init__(self, projection_matrix_paths):
        self.num_teachers = len(projection_matrix_paths)
        self.projection_matrix_paths = projection_matrix_paths


def test_skip_keys_builder_cross_and_same_vocab():
    # teacher 0 cross-tokenizer (full logits); teacher 1 same-vocab.
    loss_fn = _FakeLossFn(projection_matrix_paths=["/p0.pt", None])
    keys = xtoken_non_student_seq_keys(loss_fn)
    # Cross-tokenizer teacher 0: IPC handle list + teacher tokens + the
    # teacher-seq / max_pairs alignment keys are skipped.
    assert "teacher_0_full_logits_ipc" in keys
    assert "teacher_0_input_ids" in keys
    assert "teacher_0_token_mask" in keys
    assert "alignment_0_pair_valid" in keys
    assert "alignment_0_teacher_chunk_id" in keys
    # Student-seq alignment keys ([B, T_s]) are NOT skipped.
    assert "alignment_0_student_chunk_id" not in keys
    # Same-vocab teacher 1 also ships full logits over IPC, so its handle-list
    # key (a non-tensor) is skipped; it reuses the student tokenization, so it
    # has no teacher-seq token keys and no teacher-indexed alignment keys.
    assert "teacher_1_full_logits_ipc" in keys
    assert not any(k.startswith("alignment_1_") for k in keys)
    assert "teacher_1_input_ids" not in keys


def test_skip_keys_builder_same_vocab_full_logits():
    loss_fn = _FakeLossFn(projection_matrix_paths=[None])
    # Same-vocab full-logits teacher: only the IPC handle list is skipped.
    assert xtoken_non_student_seq_keys(loss_fn) == frozenset(
        {"teacher_0_full_logits_ipc"}
    )


def test_export_teacher_logits_packs_indexed_keys_and_runs_serially():
    # teacher 0 cross-tokenizer; teacher 1 same-vocab. Both ship full-vocab
    # logits over the unified get_full_logits_ipc producer (always-full).
    loss_fn = _FakeLossFn(projection_matrix_paths=["/p0.pt", None])
    # Attach both teacher mocks to one parent so their calls land in a single
    # ordered list (lets us assert the serial interleaving below). Configure
    # the child return values after attaching.
    parent = MagicMock()
    t0 = MagicMock()
    t1 = MagicMock()
    parent.attach_mock(t0, "t0")
    parent.attach_mock(t1, "t1")
    t0.get_full_logits_ipc.return_value = [{"payload_ipc": 0}]
    t1.get_full_logits_ipc.return_value = [{"payload_ipc": 1}]
    # Cross-tokenizer teacher 0 needs teacher_0_*/alignment_0_*; same-vocab
    # teacher 1 reuses the student tokenization (no teacher_1_* token keys).
    batch = _make_batch(num_teachers=1)

    train_data = export_teacher_logits_and_pack(
        [t0, t1], loss_fn, batch, teacher_mbs=[1, 1]
    )

    # Cross-tokenizer teacher 0 -> full-logits IPC + its alignment payload.
    assert "teacher_0_full_logits_ipc" in train_data
    assert "alignment_0_pair_valid" in train_data
    assert "teacher_0_input_ids" in train_data
    # Same-vocab teacher 1 -> full-logits IPC handle list, no dense tensors,
    # no projection/alignment keys (it reuses the student tokenization).
    assert "teacher_1_full_logits_ipc" in train_data
    assert "teacher_1_input_ids" not in train_data
    assert "alignment_1_pair_valid" not in train_data
    # Both teachers ship full logits via get_full_logits_ipc with their own MBS.
    t0.get_full_logits_ipc.assert_called_once()
    assert t0.get_full_logits_ipc.call_args.kwargs["micro_batch_size"] == 1
    t1.get_full_logits_ipc.assert_called_once()
    assert t1.get_full_logits_ipc.call_args.kwargs["micro_batch_size"] == 1
    # Serial collocated execution: each teacher onloaded then offloaded, AND
    # teacher 0 is offloaded before teacher 1 is onloaded (never both resident).
    for t in (t0, t1):
        t.prepare_for_lp_inference.assert_called_once()
        t.offload_after_refit.assert_called_once()
    call_names = [c[0] for c in parent.mock_calls]
    assert call_names.index("t0.offload_after_refit") < call_names.index(
        "t1.prepare_for_lp_inference"
    )


def test_setup_preserves_aligner_config_across_interleaved_teacher_types():
    cfg = _make_master_config()
    # Interleave a same-vocab teacher between two cross-tokenizer teachers.
    cfg.teachers.append(
        TeacherConfig(
            **{
                "aligner": {"projection_matrix_path": None},
                "weight": 0.5,
                "automodel_cfg": {
                    "enabled": True,
                    "tensor_parallel_size": 1,
                    "context_parallel_size": 1,
                    "pipeline_parallel_size": 1,
                },
                "max_total_sequence_length": 64,
                "make_sequence_length_divisible_by": 8,
                "train_global_batch_size": 1,
                "train_micro_batch_size": 1,
                "tokenizer": {"name": "student-tok"},
            }
        )
    )
    cfg.teachers.append(
        TeacherConfig(
            **{
                "aligner": {
                    "projection_matrix_path": "/tmp/dummy-projection-2.pt",
                    "drop_first_assistant_chunk_kl": True,
                },
                "weight": 0.25,
                "automodel_cfg": {
                    "enabled": True,
                    "tensor_parallel_size": 1,
                    "context_parallel_size": 1,
                    "pipeline_parallel_size": 1,
                },
                "max_total_sequence_length": 64,
                "make_sequence_length_divisible_by": 8,
                "train_global_batch_size": 1,
                "train_micro_batch_size": 1,
                "tokenizer": {"name": "teacher-2-tok"},
            }
        )
    )
    student_tok = _make_tokenizer(32)
    teacher_toks = [_make_tokenizer(24), _make_tokenizer(32), _make_tokenizer(28)]
    train_ds = MagicMock()
    train_ds.__len__ = MagicMock(return_value=4)

    with (
        patch.object(xt_mod, "RayVirtualCluster") as mock_cluster,
        patch.object(xt_mod, "Policy") as mock_policy_cls,
        patch.object(xt_mod, "Logger"),
        patch.object(xt_mod, "CheckpointManager") as mock_cp_cls,
        patch.object(xt_mod, "TokenAligner") as mock_aligner_cls,
        patch.object(xt_mod, "CrossTokenizerCollator") as mock_collator_cls,
        patch.object(xt_mod, "XTokenLossFn") as mock_loss_cls,
        patch.object(xt_mod, "StatefulDataLoader") as mock_dl_cls,
        patch.object(xt_mod, "assert_teacher_student_batch_grid"),
        patch.object(xt_mod, "assert_xtoken_ipc_node_local"),
    ):
        mock_cp_cls.return_value.get_latest_checkpoint_path.return_value = None
        mock_cp_cls.return_value.load_training_info.return_value = None
        mock_cp_cls.return_value.get_resume_paths.return_value = (None, None)
        mock_dl_cls.side_effect = lambda *a, **kw: MagicMock(spec=StatefulDataLoader)
        mock_policy_cls.side_effect = lambda *a, **kw: MagicMock(data_parallel_size=1)

        (_student, teachers, *_rest) = setup(
            cfg,
            student_tokenizer=student_tok,
            teacher_tokenizers=teacher_toks,
            train_dataset=train_ds,
            val_dataset=None,
        )

    # One teacher Policy per entry (+ the student), and the colocation cap
    # accounts for all teacher groups + the student.
    assert isinstance(teachers, list) and len(teachers) == 3
    assert mock_policy_cls.call_count == 4  # 3 teachers + 1 student
    assert mock_cluster.call_args.kwargs["max_colocated_worker_groups"] == 4
    assert mock_aligner_cls.call_count == 2
    aligners = mock_collator_cls.call_args.kwargs["aligners"]
    assert aligners[0] is not None and aligners[1] is None and aligners[2] is not None
    assert mock_collator_cls.call_args.kwargs[
        "drop_first_assistant_chunk_kl_by_teacher"
    ] == [False, False, True]
    # Per-teacher metadata injected as parallel lists.
    injected_cfg = mock_loss_cls.call_args.args[0]
    assert injected_cfg["projection_matrix_paths"] == [
        "/tmp/dummy-projection.pt",
        None,
        "/tmp/dummy-projection-2.pt",
    ]
    assert injected_cfg["teacher_weights"] == [1.0, 0.5, 0.25]
    assert injected_cfg["teacher_vocab_sizes"] == [24, 32, 28]


def test_setup_rejects_same_vocab_teacher_with_mismatched_vocab():
    # A null-projection (same-vocab) teacher whose vocab != the student's is a
    # config error — same-vocab detection is by null projection path, but the
    # teacher must actually share the student vocab for the direct KL. Caught
    # in setup() (the right place — it has the real tokenizers; tokenizer
    # *names* would wrongly flag Llama-3.2-3B vs -1B, which share a vocab).
    cfg = _make_master_config()
    cfg.teachers[0].aligner.projection_matrix_path = None  # mark same-vocab
    student_tok = _make_tokenizer(32)
    teacher_toks = [_make_tokenizer(24)]  # 24 != 32 -> mismatch
    with (
        patch.object(xt_mod, "RayVirtualCluster") as mock_cluster,
        pytest.raises(AssertionError, match="same-vocab"),
    ):
        setup(
            cfg,
            student_tokenizer=student_tok,
            teacher_tokenizers=teacher_toks,
            train_dataset=MagicMock(),
            val_dataset=None,
        )
    # The check fires before any cluster/policy construction.
    assert mock_cluster.call_count == 0


@pytest.mark.parametrize("draft", [{}, {"enabled": False}])
def test_xtoken_accepts_disabled_teacher_draft(draft):
    cfg = _make_master_config()
    cfg.checkpointing.checkpoint_dir = "results/test"
    cfg.teachers[0].draft = draft
    check_unsupported_feature(cfg, entrypoint=EntryPoint.XTOKEN_OFF_POLICY_DISTILLATION)


def test_xtoken_checks_teacher_draft_refit():
    cfg = _make_master_config()
    teacher = cfg.teachers[0]
    teacher.draft = {"enabled": True}
    teacher.automodel_cfg["cpu_offload"] = False
    teacher.generation = {"refit_transport": "nccl_reshard"}

    with pytest.raises(ValueError, match=r"teachers\.0\.generation\.refit_transport"):
        check_unsupported_feature(
            cfg, entrypoint=EntryPoint.XTOKEN_OFF_POLICY_DISTILLATION
        )


def test_xtoken_rejects_teacher_automodel_pipeline_parallel():
    cfg = _make_master_config()
    cfg.teachers.append(cfg.teachers[0].model_copy(deep=True))
    cfg.teachers[1].automodel_cfg["pipeline_parallel_size"] = 2

    with pytest.raises(
        ValueError, match=r"teachers\.1\.automodel_cfg\.pipeline_parallel_size"
    ):
        check_policy(cfg, entrypoint=EntryPoint.XTOKEN_OFF_POLICY_DISTILLATION)


@pytest.mark.parametrize(
    "student_cp,student_div,teacher_cp,teacher_div,same_vocab,match",
    [
        (
            2,
            1,
            1,
            8,
            False,
            r"^policy\.make_sequence_length_divisible_by \(1\) must be a multiple "
            r"of policy\.automodel_cfg\.context_parallel_size \(2\)\.$",
        ),
        (
            1,
            8,
            2,
            1,
            False,
            r"^teachers\.0\.make_sequence_length_divisible_by \(1\) must be a "
            r"multiple of its automodel_cfg\.context_parallel_size \(2\)\.$",
        ),
        # A same-vocab teacher forwards the student batch, so its own divisor
        # does not apply.
        (
            1,
            1,
            2,
            2,
            True,
            r"^teachers\.0 is a same-vocab teacher, which forwards the student "
            r"batch: policy\.make_sequence_length_divisible_by \(1\) must be a "
            r"multiple of its automodel_cfg\.context_parallel_size \(2\)\.$",
        ),
    ],
)
def test_setup_rejects_divisor_not_divisible_by_context_parallel_size(
    student_cp, student_div, teacher_cp, teacher_div, same_vocab, match
):
    cfg = _make_master_config()
    cfg.policy["automodel_cfg"]["context_parallel_size"] = student_cp
    cfg.policy["make_sequence_length_divisible_by"] = student_div
    teacher = cfg.teachers[0]
    teacher.automodel_cfg["context_parallel_size"] = teacher_cp
    teacher.make_sequence_length_divisible_by = teacher_div
    if same_vocab:
        teacher.aligner.projection_matrix_path = None
    with (
        patch.object(xt_mod, "RayVirtualCluster") as mock_cluster,
        pytest.raises(AssertionError, match=match),
    ):
        setup(
            cfg,
            student_tokenizer=_make_tokenizer(32),
            teacher_tokenizers=[_make_tokenizer(32 if same_vocab else 24)],
            train_dataset=MagicMock(),
            val_dataset=None,
        )
    # The check fires before any cluster/policy construction.
    assert mock_cluster.call_count == 0


# ---------------------------------------------------------------------------
# averaged_logits direct-KL guard
# ---------------------------------------------------------------------------


def _bare_averaged_logits_loss_fn(projection_matrix_paths):
    """A ``XTokenLossFn`` carrying only the attrs the
    ``averaged_logits`` guard reads, built via ``__new__`` to skip the heavy
    config-driven ``__init__``."""
    fn = XTokenLossFn.__new__(XTokenLossFn)
    fn.num_teachers = len(projection_matrix_paths)
    fn.projection_matrix_paths = list(projection_matrix_paths)
    fn.teacher_weights = [1.0] * fn.num_teachers
    return fn


def test_averaged_logits_cross_tokenizer_skips_direct_kl_fast_path(monkeypatch):
    # Two cross-tokenizer teachers (non-null projection paths) whose logits
    # happen to share a shape must NOT take the direct per-position KL fast
    # path: it assumes the student's tokenizer and would mismatch the
    # student's token_mask when the teacher length differs (T_t != T_s).
    fn = _bare_averaged_logits_loss_fn(["t0_proj.pt", "t1_proj.pt"])
    fn.teacher_weights = [2.0, 3.0]  # distinct weights so weighting is exercised

    fallback_calls = []

    def _fallback(i, *args, **kwargs):
        fallback_calls.append(i)
        # Distinct nonzero per-teacher KD so the weighted sum is non-trivial:
        # a "last teacher overwrites" or "weight ignored" bug would change it.
        return torch.tensor(float(i + 1)), {}

    def _fast_path(*args, **kwargs):
        raise AssertionError(
            "same_tokenizer_full_vocab_kl reached for cross-tokenizer teachers"
        )

    fn._compute_teacher_kd = _fallback
    monkeypatch.setattr(
        "nemo_rl.algorithms.loss.cross_tokenizer.base.same_tokenizer_full_vocab_kl",
        _fast_path,
    )

    # Equal-shaped teacher logits (the misleading signal) but teacher length 13
    # vs the student's length 10.
    teacher_logits = torch.zeros(2, 13, 24)
    teacher_full = {0: teacher_logits, 1: teacher_logits.clone()}
    student_logits = torch.zeros(2, 10, 32)

    total_kd, metrics = fn._averaged_logits_kd(
        student_logits,
        {},
        teacher_full,
        {},
        torch.tensor(20.0),
        tp_group=None,
        cp_group=None,
    )
    assert fallback_calls == [0, 1]  # per-teacher fallback path, one call each
    # total_kd = Σ_i weight_i * kd_i = 2*1 + 3*2 = 8.
    assert total_kd.item() == pytest.approx(2.0 * 1.0 + 3.0 * 2.0)
    assert metrics["teacher_0/weighted_kl"] == pytest.approx(2.0)
    assert metrics["teacher_1/weighted_kl"] == pytest.approx(6.0)


def test_averaged_logits_same_tokenizer_takes_direct_kl_fast_path(monkeypatch):
    # All-null projection paths => genuine same-tokenizer teachers, so the
    # averaging + single direct-KL fast path is the correct branch.
    fn = _bare_averaged_logits_loss_fn([None, None])
    # Distinct and not summing to 1, so w_i / sum(w) is checked.
    fn.teacher_weights = [1.0, 3.0]
    fn.temperature = 2.0
    fn.reverse_kl = True
    fn.student_vocab_size = 30

    seen = []

    def _fast_path(student, teacher, **kwargs):
        seen.append(kwargs)
        return torch.tensor(1.23)

    monkeypatch.setattr(
        "nemo_rl.algorithms.loss.cross_tokenizer.base.same_tokenizer_full_vocab_kl",
        _fast_path,
    )
    fn._compute_teacher_kd = MagicMock(
        side_effect=AssertionError("fallback reached for same-tokenizer teachers")
    )

    logits = torch.zeros(2, 10, 32)
    teacher_full = {0: logits.clone(), 1: logits.clone()}
    align, global_valid_toks = MagicMock(), torch.tensor(20.0)
    align.student_kd_token_mask = None

    kd, metrics = fn._averaged_logits_kd(
        logits,
        {},
        teacher_full,
        {0: align},
        global_valid_toks,
        tp_group=None,
        cp_group=None,
    )
    (kwargs,) = seen  # fast path taken exactly once
    assert kwargs["kd_mask"] is align.student_token_mask
    assert kwargs["sample_mask"] is align.sample_mask
    assert kwargs["num_kd_tokens"] is global_valid_toks
    assert kwargs["vocab_size"] == 30
    assert (kwargs["temperature"], kwargs["reverse_kl"]) == (2.0, True)
    assert "kl_loss" in metrics
    assert kd.item() == pytest.approx(1.23)
    assert metrics["teacher_0/weighted_kl"] == pytest.approx(1.23 * 1.0 / 4.0)
    assert metrics["teacher_1/weighted_kl"] == pytest.approx(1.23 * 3.0 / 4.0)


# ---------------------------------------------------------------------------
# teacher weight-metric score masking
# ---------------------------------------------------------------------------


def _weight_score(
    fn: XTokenLossFn,
    logits: torch.Tensor,
    *,
    ids: torch.Tensor,
    token_mask: torch.Tensor,
    sample_mask: torch.Tensor,
) -> torch.Tensor:
    """Score full-sequence inputs as ``_teacher_score_inputs`` hands them over at CP=1."""
    token_mask = token_mask.float()
    return fn._teacher_weight_score(
        logits,
        next_ids=cp_shift_next(ids, None, fill=0),
        next_mask=cp_shift_next(token_mask, None, fill=0.0),
        token_mask=token_mask,
        sample_mask=sample_mask,
    )


@pytest.mark.parametrize("metric", ["ce", "entropy", "max_prob"])
@pytest.mark.parametrize(
    "mask", [[1, 1, 1, 0, 0], [0, 0, 1, 1, 0]], ids=["padding", "chat"]
)
def test_teacher_weight_score_uses_only_scored_positions(
    metric: str, mask: list[int]
) -> None:
    # Context and padding remain available to the model but must not affect
    # teacher weights or selection. Only assistant positions count in chat mode.
    fn = XTokenLossFn.__new__(XTokenLossFn)
    fn.sum_weights_metric = metric

    batch, seqlen, vocab = 2, 5, 8
    logits = torch.zeros(batch, seqlen, vocab)
    ids = torch.ones(batch, seqlen, dtype=torch.long)
    token_mask = torch.tensor([mask] * batch, dtype=torch.float32)
    sample_mask = torch.ones(batch)

    score = _weight_score(
        fn, logits, ids=ids, token_mask=token_mask, sample_mask=sample_mask
    )

    # CE scores the next token, so the preceding logit predicts each target.
    # In particular, the last prompt logit predicts the first assistant token.
    scored_logits = token_mask.bool()
    if metric == "ce":
        scored_logits = torch.zeros_like(scored_logits)
        scored_logits[:, :-1] = token_mask[:, 1:].bool()

    logits_corrupt = logits.clone()
    logits_corrupt[..., 0][~scored_logits] = 10.0
    ids_corrupt = ids.clone()
    ids_corrupt[~token_mask.bool()] = 0
    score_corrupt = _weight_score(
        fn,
        logits_corrupt,
        ids=ids_corrupt,
        token_mask=token_mask,
        sample_mask=sample_mask,
    )

    assert torch.allclose(score, score_corrupt, atol=1e-5)

    # Making the scored predictions confident in the correct token must change
    # the score, ruling out a mask that accidentally excludes the answer too.
    logits_answer = logits.clone()
    logits_answer[..., 1][scored_logits] = 10.0
    score_answer = _weight_score(
        fn, logits_answer, ids=ids, token_mask=token_mask, sample_mask=sample_mask
    )
    assert score_answer > score


def test_teacher_weight_score_masks_dropped_samples():
    # sample_mask=0 rows must not contribute either.
    fn = XTokenLossFn.__new__(XTokenLossFn)
    fn.sum_weights_metric = "max_prob"

    torch.manual_seed(0)
    logits = torch.randn(2, 4, 8)
    ids = torch.randint(0, 8, (2, 4))
    token_mask = torch.ones(2, 4)
    sample_mask = torch.tensor([1.0, 0.0])  # second sample dropped

    score = _weight_score(
        fn, logits, ids=ids, token_mask=token_mask, sample_mask=sample_mask
    )

    logits_corrupt = logits.clone()
    logits_corrupt[1] = 1e4  # corrupt the dropped sample
    score_corrupt = _weight_score(
        fn, logits_corrupt, ids=ids, token_mask=token_mask, sample_mask=sample_mask
    )

    assert torch.allclose(score, score_corrupt, atol=1e-5)


# ---------------------------------------------------------------------------
# sum_weights_metric is a sum-mode-only knob
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["averaged_logits", "select_teacher"])
def test_sum_weights_metric_rejected_outside_sum_mode(mode):
    # Dynamic weighting is only applied in kd_loss_mode="sum" (matching the
    # reference). Combining sum_weights_metric with another mode used to be
    # silently dropped; it must now fail loudly at construction.
    with pytest.raises(ValueError, match="sum_weights_metric"):
        XTokenLossFn({"kd_loss_mode": mode, "sum_weights_metric": "ce"})


@pytest.mark.parametrize("weights", [[0.0, 0.0], [1.0, -1.0]])
def test_averaged_logits_rejects_zero_weight_sum(weights):
    # averaged_logits divides by sum(teacher_weights) to form a convex average,
    # so a zero weight-sum (all zeros, or a signed set cancelling to 0) is
    # rejected at construction with a clear message instead of failing with a
    # deep ZeroDivisionError mid-step.
    with pytest.raises(ValueError, match="must not sum to zero"):
        XTokenLossFn({"kd_loss_mode": "averaged_logits", "teacher_weights": weights})


# ---------------------------------------------------------------------------
# DP-global teacher score (cross-rank agreement primitive)
# ---------------------------------------------------------------------------


def test_dp_global_masked_mean_single_process_is_local_masked_mean():
    # Without a process group the DP all-reduce is a no-op, so the global
    # masked mean reduces to the plain masked mean: padded positions excluded,
    # and the result is detached (it gates selection / weighting, never
    # back-propagated). Cross-rank agreement across DP ranks is verified by
    # ``test_dp_global_masked_mean_agrees_across_ranks`` below.
    fn = XTokenLossFn.__new__(XTokenLossFn)
    values = torch.tensor([[1.0, 2.0, 100.0]], requires_grad=True)
    mask = torch.tensor([[1.0, 1.0, 0.0]])

    out = fn._dp_global_masked_mean(values, mask)

    assert out.item() == pytest.approx(1.5)  # (1+2)/2; padded 100.0 excluded
    assert not out.requires_grad  # detached


def _dp_global_masked_mean_worker(rank, world_size, init_file, q):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        fn = XTokenLossFn.__new__(XTokenLossFn)
        # Deliberately uneven shards: rank 1's masked-out 1e9 must not leak,
        # and the mean must combine across ranks (not stay rank-local).
        if rank == 0:
            values, mask = torch.tensor([[1.0, 2.0]]), torch.tensor([[1.0, 1.0]])
        else:
            values, mask = torch.tensor([[10.0, 1e9]]), torch.tensor([[1.0, 0.0]])
        q.put((rank, fn._dp_global_masked_mean(values, mask).item()))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not has_gloo(), reason="gloo backend unavailable")
def test_dp_global_masked_mean_agrees_across_ranks(tmp_path):
    """Both DP ranks compute the identical DP-global masked mean = 13/3.

    rank 0 contributes (1+2) over 2 valid positions, rank 1 contributes 10 over
    1 (its 1e9 is masked out); the all-reduced sum/count give (3+10)/(2+1),
    proving the score is DP-global (not rank-local) and padding is excluded.
    """
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_dp_global_masked_mean_worker,
            args=(rank, 2, str(tmp_path / "init"), q),
        )
        for rank in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0
    results = dict(q.get() for _ in range(len(procs)))
    assert results[0] == results[1]
    assert results[0] == pytest.approx(13.0 / 3.0)


# ---------------------------------------------------------------------------
# select_teacher chooses the lowest-CE teacher
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("better", [0, 1])
def test_select_teacher_picks_lowest_ce_teacher(better):
    # select_teacher must use the teacher with the lowest next-token CE on its
    # own tokens. Two same-vocab teachers: the "better" one peaks on the true
    # next token (CE ~ 0); the other is uniform (CE = log V). Parametrized over
    # which index is better so it can't pass by always returning 0.
    fn = XTokenLossFn.__new__(XTokenLossFn)
    fn.num_teachers = 2
    fn.projection_matrix_paths = [None, None]  # same-vocab: scored on student ids

    vocab, seqlen = 8, 4
    input_ids = torch.tensor([[1, 2, 3, 0]])
    data = {
        "input_ids": input_ids,
        "token_mask": torch.ones(1, seqlen),
        "sample_mask": torch.ones(1),
    }

    # Same-vocab teachers are scored on the student tokens via the thin
    # alignment (``align.student_input_ids`` / ``align.student_token_mask``).
    align = SimpleNamespace(
        student_input_ids=input_ids,
        student_token_mask=torch.ones(1, seqlen),
        student_kd_token_mask=None,
    )
    aligns_by_idx = {0: align, 1: align}

    confident = torch.full((1, seqlen, vocab), -10.0)
    for t in range(seqlen - 1):
        confident[0, t, input_ids[0, t + 1]] = 10.0  # peak on the true next token
    uniform = torch.zeros(1, seqlen, vocab)
    teacher_full = {better: confident, 1 - better: uniform}

    selected = []

    def _fake_kd(i, *args, **kwargs):
        selected.append(i)
        return torch.tensor(2.5), {"kl_loss": 2.5}

    fn._compute_teacher_kd = _fake_kd

    _kd, metrics = fn._select_teacher_kd(
        torch.zeros(1, seqlen, vocab),
        data,
        teacher_full,
        aligns_by_idx,
        torch.tensor(3.0),
        tp_group=None,
        cp_group=None,
    )

    assert metrics["selected_teacher"] == better
    assert metrics[f"selected_t{better}"] == 1.0
    assert metrics[f"selected_t{1 - better}"] == 0.0
    assert selected == [better]  # KD computed only for the selected teacher
    assert metrics[f"teacher_{better}/weighted_kl"] == pytest.approx(2.5)
    assert metrics[f"teacher_{1 - better}/weighted_kl"] == 0.0


# ---------------------------------------------------------------------------
# sum-mode aggregation: weighted sum + normalize_teacher_by_vocab rescaling
# ---------------------------------------------------------------------------


def _bare_sum_kd_loss_fn(
    *,
    num_teachers,
    teacher_weights,
    normalize_teacher_by_vocab=False,
    teacher_vocab_sizes=None,
):
    """A ``XTokenLossFn`` carrying only the attrs ``_sum_kd``
    reads, built via ``__new__`` to skip the config-driven ``__init__``.
    Static weights only (``sum_weights_metric=None``)."""
    fn = XTokenLossFn.__new__(XTokenLossFn)
    fn.num_teachers = num_teachers
    fn.teacher_weights = list(teacher_weights)
    fn.sum_weights_metric = None
    fn.normalize_teacher_by_vocab = normalize_teacher_by_vocab
    fn.teacher_vocab_sizes = (
        list(teacher_vocab_sizes) if teacher_vocab_sizes else [1] * num_teachers
    )
    return fn


def test_sum_kd_weighted_sum_of_per_teacher_kd():
    # total_kd = Σ_i weight_i * KD_i. Distinct nonzero per-teacher KD + distinct
    # weights so "last teacher overwrites" or "per-teacher weight ignored" can't
    # pass silently.
    fn = _bare_sum_kd_loss_fn(num_teachers=2, teacher_weights=[2.0, 3.0])

    def _fake_kd(i, *args, **kwargs):
        return torch.tensor(float(i + 1)), {"kl_loss": float(i + 1)}

    fn._compute_teacher_kd = _fake_kd

    total_kd, per_metrics = fn._sum_kd(
        torch.zeros(1, 4, 8),  # student_logits_contig (only used for device/dtype)
        {},
        {},
        {},
        torch.tensor(10.0),
        tp_group=None,
        cp_group=None,
    )
    # 2*1 + 3*2 = 8.
    assert total_kd.item() == pytest.approx(2.0 * 1.0 + 3.0 * 2.0)
    # Per-teacher KD metrics are suffixed and the static weights are reported.
    assert per_metrics["kl_loss_t0"] == 1.0
    assert per_metrics["kl_loss_t1"] == 2.0
    assert per_metrics["weight_t0"] == 2.0
    assert per_metrics["weight_t1"] == 3.0
    assert per_metrics["teacher_0/weighted_kl"] == pytest.approx(2.0)
    assert per_metrics["teacher_1/weighted_kl"] == pytest.approx(6.0)


def test_sum_kd_normalize_teacher_by_vocab_rescales_by_log_ratio():
    # With normalize_teacher_by_vocab, each teacher's KD is scaled by
    # log(V_t_i) / log(min_j V_t_j). V0 = min so its scale is exactly 1; V1 = V0^2
    # so its scale = 2. A min<->max or numerator/denominator swap changes this.
    v0, v1 = 100, 10000  # log(v1)/log(v0) == 2
    fn = _bare_sum_kd_loss_fn(
        num_teachers=2,
        teacher_weights=[1.0, 1.0],
        normalize_teacher_by_vocab=True,
        teacher_vocab_sizes=[v0, v1],
    )

    def _fake_kd(i, *args, **kwargs):
        return torch.tensor(float(i + 1)), {}

    fn._compute_teacher_kd = _fake_kd

    total_kd, _ = fn._sum_kd(
        torch.zeros(1, 4, 8),
        {},
        {},
        {},
        torch.tensor(10.0),
        tp_group=None,
        cp_group=None,
    )
    s0 = math.log(v0) / math.log(v0)  # 1.0
    s1 = math.log(v1) / math.log(v0)  # 2.0
    # kd = [1, 2], weights = [1, 1]: 1*1*s0 + 2*1*s1.
    assert total_kd.item() == pytest.approx(1.0 * s0 + 2.0 * s1)


# ---------------------------------------------------------------------------
# dynamic teacher weights: softmax(alpha * per-teacher scores) across teachers
# ---------------------------------------------------------------------------


def _dynamic_weights_fn(alpha, scores):
    """``XTokenLossFn`` stubbed to feed fixed per-teacher
    scores into ``_compute_dynamic_weights`` (isolates the aggregation)."""
    fn = XTokenLossFn.__new__(XTokenLossFn)
    fn.num_teachers = len(scores)
    fn.alpha = alpha
    fn.normalize_teacher_by_vocab = False
    fn._teacher_score_inputs = lambda i, *a, **k: (None, None, None, None)
    it = iter([torch.tensor(float(s)) for s in scores])
    fn._teacher_weight_score = lambda *a, **k: next(it)
    return fn


def test_compute_dynamic_weights_softmax_over_teachers():
    # Weights are softmax(alpha * scores) over the teacher axis. Stubbed scores
    # isolate the aggregation, catching "softmax over wrong axis" or "alpha
    # applied to logits not scores".
    data = {"input_ids": torch.zeros(1, 1), "sample_mask": torch.ones(1)}

    weights = _dynamic_weights_fn(1.0, [1.0, 0.0])._compute_dynamic_weights(
        data, {}, {}, cp_group=None
    )
    expected = torch.softmax(torch.tensor([1.0, 0.0]), dim=0)
    assert len(weights) == 2
    assert weights[0].item() == pytest.approx(expected[0].item())
    assert weights[1].item() == pytest.approx(expected[1].item())
    assert (weights[0] + weights[1]).item() == pytest.approx(1.0)
    assert weights[0].item() > weights[1].item()  # higher score -> higher weight

    # alpha multiplies the scores before softmax: a larger alpha sharpens onto
    # the top-scoring teacher.
    sharp = _dynamic_weights_fn(8.0, [1.0, 0.0])._compute_dynamic_weights(
        data, {}, {}, cp_group=None
    )
    assert sharp[0].item() == pytest.approx(
        torch.softmax(torch.tensor([8.0, 0.0]), dim=0)[0].item()
    )
    assert sharp[0].item() > weights[0].item()


# ---------------------------------------------------------------------------
# teacher scoring with the student at CP>1 matches the unsharded batch
# ---------------------------------------------------------------------------


def _scoring_fixture() -> dict[str, torch.Tensor]:
    """Teacher 0 is cross-tokenizer (its own ids and mask), teacher 1 same-vocab.

    Logits are near uniform, so every next-token CE is close to log(16).
    Teacher 0 predicts its token at position 1 from position 0 well. Teacher 1
    predicts the token at position 3 from position 2 with near certainty, so the
    pair across the CP=2 boundary (positions 2 -> 3) decides select_teacher.
    """
    generator = torch.Generator().manual_seed(0)
    teacher_logits = 0.1 * torch.randn(2, 6, 16, generator=generator)
    teacher_logits[:, 0, 8] += 1.0
    same_vocab_logits = 0.1 * torch.randn(2, 6, 16, generator=generator)
    same_vocab_logits[:, 2, 9] += 20.0
    return {
        "teacher_logits": teacher_logits,
        "teacher_ids": torch.tensor([[0, 8, 3, 0, 5, 0], [1, 8, 4, 0, 6, 0]]),
        "teacher_mask": torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]]),
        "same_vocab_logits": same_vocab_logits,
        "student_ids": torch.tensor([[0, 5, 0, 9, 5, 0], [1, 6, 0, 9, 6, 0]]),
    }


def _scoring_inputs(
    fx: dict[str, torch.Tensor], window: slice
) -> tuple[
    dict[str, torch.Tensor], dict[int, torch.Tensor], dict[int, LocalizedAlignment]
]:
    """Batch, per-teacher logits and alignments for one contiguous window."""
    ids = fx["student_ids"]
    token_mask = torch.ones_like(ids)
    sample_mask = torch.ones(ids.shape[0])
    student_fields = {
        "sample_mask": sample_mask,
        "student_input_ids": ids[:, window],
        "student_token_mask": token_mask[:, window],
    }
    aligns = {
        0: LocalizedAlignment(
            **student_fields,
            teacher_input_ids=fx["teacher_ids"][:, window],
            teacher_token_mask=fx["teacher_mask"][:, window],
        ),
        1: LocalizedAlignment(**student_fields),
    }
    logits = {
        0: fx["teacher_logits"][:, window],
        1: fx["same_vocab_logits"][:, window],
    }
    # The batch carries the full teacher sequence, as the collator emits it.
    data = {
        "input_ids": ids,
        "sample_mask": sample_mask,
        "teacher_0_input_ids": fx["teacher_ids"],
        "teacher_0_token_mask": fx["teacher_mask"],
    }
    return data, logits, aligns


def _expected_scores(
    fx: dict[str, torch.Tensor], metric: str, *, drop_boundary: bool = False
) -> torch.Tensor:
    """Each teacher's score over the whole sequence, computed without CP.

    ``drop_boundary`` leaves out the next-token pair across the CP=2 boundary,
    as a rank-local score would.
    """
    cases = [
        (fx["teacher_logits"], fx["teacher_ids"], fx["teacher_mask"]),
        (
            fx["same_vocab_logits"],
            fx["student_ids"],
            torch.ones_like(fx["student_ids"]),
        ),
    ]
    scores = []
    for logits, ids, mask in cases:
        mask = mask.float()
        if metric == "ce":
            ce = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]),
                ids[:, 1:].reshape(-1),
                reduction="none",
            ).view(ids.shape[0], -1)
            target_mask = mask[:, 1:].clone()
            if drop_boundary:
                target_mask[:, ids.shape[1] // 2 - 1] = 0
            scores.append(-(ce * target_mask).sum() / target_mask.sum())
            continue
        probs = torch.softmax(logits, dim=-1)
        if metric == "entropy":
            value = (probs * torch.log(probs + 1e-10)).sum(dim=-1)
        else:
            value = probs.max(dim=-1).values
        scores.append((value * mask).sum() / mask.sum())
    return torch.stack(scores)


def _run_teacher_scoring_cp(
    rank: int, world_size: int, init_file: str, metric: str | None
) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        cp_group = dist.new_group(ranks=list(range(world_size)))
        fx = _scoring_fixture()
        fn = XTokenLossFn.__new__(XTokenLossFn)
        fn.num_teachers = 2
        fn.alpha = 1.0
        fn.normalize_teacher_by_vocab = False
        fn.sum_weights_metric = metric
        fn.projection_matrix_paths = ["projection.pt", None]
        fn._compute_teacher_kd = lambda i, *args, **kwargs: (torch.tensor(0.0), {})

        width = fx["student_ids"].shape[1] // world_size
        window = slice(rank * width, (rank + 1) * width)
        mode_kd = fn._select_teacher_kd if metric is None else fn._sum_kd
        for group, part in ((None, slice(None)), (cp_group, window)):
            data, logits, aligns = _scoring_inputs(fx, part)
            _, metrics = mode_kd(
                torch.zeros(()),
                data,
                logits,
                aligns,
                torch.tensor(1.0),
                tp_group=None,
                cp_group=group,
            )
            if metric is None:
                # Lowest next-token CE wins; scores are negated CEs.
                expected = int(torch.argmax(_expected_scores(fx, "ce")))
                assert metrics["selected_teacher"] == expected
            else:
                weights = torch.tensor([metrics["weight_t0"], metrics["weight_t1"]])
                expected_weights = torch.softmax(_expected_scores(fx, metric), dim=0)
                torch.testing.assert_close(
                    weights, expected_weights, rtol=1e-5, atol=1e-6
                )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not has_gloo(), reason="gloo backend unavailable")
@pytest.mark.parametrize(
    "metric",
    [None, "ce", "entropy", "max_prob"],
    ids=["select_teacher", "weights_ce", "weights_entropy", "weights_max_prob"],
)
def test_teacher_scoring_on_cp2_matches_cp1(tmp_path, metric):
    """Teacher selection and dynamic weights on CP=2 match the unsharded batch.

    Each CP rank holds its window of every teacher's logits. The window's last
    position is scored against the first token of the next rank's window.
    """
    fx = _scoring_fixture()
    # The pair across the CP boundary must decide the selection, or a
    # rank-local score could pass this test.
    with_boundary = int(torch.argmax(_expected_scores(fx, "ce")))
    without_boundary = int(torch.argmax(_expected_scores(fx, "ce", drop_boundary=True)))
    assert with_boundary != without_boundary
    mp.spawn(
        _run_teacher_scoring_cp,
        args=(2, str(tmp_path / "gloo_init"), metric),
        nprocs=2,
        join=True,
    )


# ---------------------------------------------------------------------------
# same-vocab KD with the student at CP>1 matches the unsharded batch
# ---------------------------------------------------------------------------


def _same_vocab_kd_loss_fn(kd_loss_mode: str, num_teachers: int) -> XTokenLossFn:
    """Same-vocab teachers only, with the KD term scaled to CE every step."""
    return XTokenLossFn(
        {
            "temperature": 2.0,
            "vocab_topk": 4,
            "uncommon_topk": 8192,
            "reverse_kl": False,
            "exact_token_match_only": False,
            "kl_loss_weight": 1.0,
            "ce_loss_scale": 1.0,
            "dynamic_loss_scaling": True,
            "kd_loss_mode": kd_loss_mode,
            "normalize_teacher_by_vocab": False,
            "alpha": 1.0,
            "student_vocab_size": 16,
            "projection_matrix_paths": [None] * num_teachers,
            "teacher_vocab_sizes": [16] * num_teachers,
            "teacher_weights": [1.0, 3.0][:num_teachers],
            "teacher_gold_loss": [False] * num_teachers,
            "teacher_xtoken_loss": [False] * num_teachers,
        }
    )


def _same_vocab_kd_on_window(
    kd_loss_mode: str,
    num_teachers: int,
    window: slice,
    cp_group: dist.ProcessGroup | None,
) -> tuple[dict[str, float], torch.Tensor]:
    """Loss metrics and student-logit gradient for one contiguous window.

    The CE inputs are cut to the window as ``prepare_loss_input`` cuts them on
    the Automodel CP path.
    """
    generator = torch.Generator().manual_seed(0)
    student = torch.randn(2, 8, 16, generator=generator).requires_grad_(True)
    teachers = 3 * torch.randn(2, 2, 8, 16, generator=generator)
    ids = torch.randint(16, (2, 8), generator=generator)
    token_mask = torch.tensor([[1.0] * 6 + [0.0] * 2, [1.0] * 8])
    sample_mask = torch.ones(2)
    next_logprobs = torch.log_softmax(student[:, :-1], dim=-1)
    next_logprobs = next_logprobs.gather(-1, ids[:, 1:, None])[..., 0]
    next_logprobs = torch.cat([next_logprobs, torch.zeros(2, 1)], dim=1)
    next_mask = token_mask.roll(shifts=-1, dims=1)
    next_mask[:, -1] = 0
    align = LocalizedAlignment(
        sample_mask=sample_mask,
        student_input_ids=ids[:, window],
        student_token_mask=token_mask[:, window],
    )
    loss, metrics = _same_vocab_kd_loss_fn(kd_loss_mode, num_teachers)(
        {"input_ids": ids, "token_mask": token_mask, "sample_mask": sample_mask},
        global_valid_seqs=torch.tensor(2.0),
        global_valid_toks=next_mask.sum(),
        logits=student[:, window],
        student_logits_contig=student[:, window],
        teacher_full_logits_by_idx={
            i: teachers[i][:, window] for i in range(num_teachers)
        },
        aligns_by_idx={i: align for i in range(num_teachers)},
        student_next_token_logprobs=next_logprobs[:, window],
        student_next_token_mask=next_mask[:, window],
        cp_group=cp_group,
    )
    loss.backward()
    return metrics, student.grad


def _run_same_vocab_kd_cp(
    rank: int, world_size: int, init_file: str, kd_loss_mode: str, num_teachers: int
) -> None:
    torch.set_num_threads(1)
    # CP=1 reference: the whole sequence, before any process group exists.
    expected, expected_grad = _same_vocab_kd_on_window(
        kd_loss_mode, num_teachers, slice(None), None
    )
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        cp_group = dist.new_group(ranks=list(range(world_size)))
        width = expected_grad.shape[1] // world_size
        window = slice(rank * width, (rank + 1) * width)
        metrics, grad = _same_vocab_kd_on_window(
            kd_loss_mode, num_teachers, window, cp_group
        )
        # Every metric matches, kl_loss (the KD term) and kl_loss_scale (ce / kd)
        # included.
        assert metrics == pytest.approx(expected, rel=1e-5), (rank, metrics, expected)
        # Each rank's gradient covers its own window; summed, they give CP=1's.
        dist.all_reduce(grad, group=cp_group)
        torch.testing.assert_close(grad, expected_grad, rtol=1e-5, atol=1e-7)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not has_gloo(), reason="gloo backend unavailable")
@pytest.mark.parametrize(
    "kd_loss_mode,num_teachers",
    [("sum", 1), ("averaged_logits", 2)],
    ids=["one_teacher", "averaged_logits"],
)
def test_same_vocab_kd_on_cp2_matches_cp1(tmp_path, kd_loss_mode, num_teachers):
    """Same-vocab KD, its dynamic scale and the student gradient on CP=2 match CP=1.

    Each CP rank holds its window of the student and teacher logits. One teacher
    reaches ``_compute_same_vocab_kl``; two in averaged_logits take the direct
    full-vocab fast path.
    """
    mp.spawn(
        _run_same_vocab_kd_cp,
        args=(2, str(tmp_path / "gloo_init"), kd_loss_mode, num_teachers),
        nprocs=2,
        join=True,
    )


# ---------------------------------------------------------------------------
# per-teacher gold/xtoken settings + the xtoken-requires-gold guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode, best",
    [
        ("sum", None),
        ("averaged_logits", None),
        ("select_teacher", 0),
        ("select_teacher", 1),
        ("select_teacher", 2),
    ],
)
def test_every_mode_uses_each_teachers_own_gold_and_xtoken_loss(mode, best):
    """Each teacher takes the loss path its own gold_loss / xtoken_loss pick."""
    settings = [(False, False), (True, False), (True, True)]
    paths = [f"t{i}_proj.pt" for i in range(len(settings))]
    fn = XTokenLossFn.__new__(XTokenLossFn)
    fn.kd_loss_mode = mode
    fn.num_teachers = len(settings)
    fn.projection_matrix_paths = paths
    fn.teacher_vocab_sizes = [8] * len(settings)
    fn.teacher_weights = [1.0] * len(settings)
    fn.sum_weights_metric = None
    fn.normalize_teacher_by_vocab = False
    fn.teacher_gold_loss = [gold for gold, _ in settings]
    fn.teacher_xtoken_loss = [xtoken for _, xtoken in settings]

    taken = {}
    one = torch.tensor(1.0)

    def _fake_gold(*args, projection_matrix_path, xtoken_loss, **kwargs):
        taken[projection_matrix_path] = (True, xtoken_loss)
        return one, one, one, one, one

    def _fake_p_kl(*args, projection_matrix_path, **kwargs):
        taken[projection_matrix_path] = (False, False)
        return one, one, one

    fn._compute_gold = _fake_gold
    fn._compute_p_kl = _fake_p_kl

    # select_teacher keeps the teacher with the lowest CE on its own next
    # tokens: teacher `best` peaks on them and the others are uniform.
    ids = torch.tensor([[1, 2, 3, 0]])
    align = SimpleNamespace(teacher_input_ids=ids, teacher_token_mask=torch.ones(1, 4))
    confident = torch.full((1, 4, 8), -10.0)
    for t in range(3):
        confident[0, t, ids[0, t + 1]] = 10.0
    logits = {
        i: confident if i == best else torch.zeros(1, 4, 8)
        for i in range(len(settings))
    }
    aggregate = {
        "sum": fn._sum_kd,
        "averaged_logits": fn._averaged_logits_kd,
        "select_teacher": fn._select_teacher_kd,
    }[mode]

    aggregate(
        torch.zeros(1, 4, 8),
        {"sample_mask": torch.ones(1)},
        logits,
        {i: align for i in range(len(settings))},
        torch.tensor(3.0),
        tp_group=None,
        cp_group=None,
    )

    ran = range(len(settings)) if best is None else [best]
    assert taken == {paths[i]: settings[i] for i in ran}


def test_compute_teacher_kd_rejects_xtoken_without_gold():
    # A cross-tokenizer teacher set to xtoken_loss=True but gold_loss=False
    # must fail loud per teacher (xtoken is a modifier inside the gold path).
    fn = XTokenLossFn.__new__(XTokenLossFn)
    fn.projection_matrix_paths = ["t0_proj.pt"]  # non-null => cross-tokenizer
    fn.teacher_vocab_sizes = [24]
    fn.teacher_gold_loss = [False]
    fn.teacher_xtoken_loss = [True]

    with pytest.raises(
        ValueError, match="teacher 0: xtoken_loss=True requires gold_loss=True"
    ):
        fn._compute_teacher_kd(
            0,
            torch.zeros(1, 4, 8),
            {},
            {0: torch.zeros(1, 4, 24)},
            {0: MagicMock()},
            torch.tensor(10.0),
            tp_group=None,
            cp_group=None,
        )


def test_teacher_config_rejects_xtoken_loss_without_gold_loss():
    TeacherConfig(gold_loss=True, xtoken_loss=True)
    with pytest.raises(ValueError, match="xtoken_loss=true requires gold_loss=true"):
        TeacherConfig(xtoken_loss=True)
