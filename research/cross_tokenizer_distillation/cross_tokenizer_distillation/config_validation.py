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
"""Configuration validation checks specific to X-Token off-policy distillation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from nemo_rl.config.utils import is_automodel_enabled, is_megatron_enabled
from nemo_rl.config.validation.unsupported_checks.utils import raise_unsupported_feature

if TYPE_CHECKING:
    from cross_tokenizer_distillation.algorithms.cross_tokenizer_distillation import (
        MasterConfig as XTokenMasterConfig,
    )


def validate_xtoken_config(config: XTokenMasterConfig) -> None:
    """Validate X-Token prerequisites, conflicts, and backend support."""
    policy = config.policy
    if is_megatron_enabled(policy.get("megatron_cfg")):
        raise_unsupported_feature(
            feature="Megatron",
            condition="using XToken distillation with policy",
            suggestion="set policy.automodel_cfg.enabled=true and policy.megatron_cfg.enabled=false.",
        )

    automodel = policy.get("automodel_cfg")
    automodel_enabled = is_automodel_enabled(automodel)
    student_div = policy["make_sequence_length_divisible_by"]
    loss_fn = config.loss_fn
    mode = loss_fn.kd_loss_mode

    if loss_fn.xtoken_loss and not loss_fn.gold_loss:
        raise ValueError("loss_fn.xtoken_loss=True requires loss_fn.gold_loss=True.")

    if mode != "sum":
        if loss_fn.sum_weights_metric is not None:
            raise ValueError(
                f"loss_fn.sum_weights_metric={loss_fn.sum_weights_metric!r} "
                f"requires kd_loss_mode=sum, got {mode}."
            )
        if loss_fn.normalize_teacher_by_vocab:
            raise ValueError(
                f"loss_fn.normalize_teacher_by_vocab requires kd_loss_mode=sum, got {mode}."
            )

    if mode == "averaged_logits":
        teacher_weights = [teacher.weight for teacher in config.teachers]
        if sum(teacher_weights) == 0:
            raise ValueError(
                "Teacher weights must not sum to zero in "
                f"kd_loss_mode=averaged_logits, got {teacher_weights}."
            )

    if automodel_enabled:
        student_cp = automodel["context_parallel_size"]
        if student_div % student_cp != 0:
            raise ValueError(
                f"policy.make_sequence_length_divisible_by ({student_div}) must be a "
                f"multiple of policy.automodel_cfg.context_parallel_size ({student_cp})."
            )

    for index, teacher in enumerate(config.teachers):
        if is_megatron_enabled(getattr(teacher, "megatron_cfg", None)):
            raise_unsupported_feature(
                feature="Megatron",
                condition=f"using XToken distillation with teachers.{index}",
                suggestion=(
                    f"set teachers.{index}.automodel_cfg.enabled=true and "
                    f"teachers.{index}.megatron_cfg.enabled=false."
                ),
            )

        teacher_automodel = getattr(teacher, "automodel_cfg", None)
        teacher_automodel_enabled = is_automodel_enabled(teacher_automodel)

        if teacher_automodel_enabled and (
            teacher_automodel.get("pipeline_parallel_size", 1) > 1
        ):
            raise_unsupported_feature(
                feature="Automodel pipeline parallelism",
                condition=f"teachers.{index}.automodel_cfg.pipeline_parallel_size > 1",
                suggestion=f"set teachers.{index}.automodel_cfg.pipeline_parallel_size=1.",
            )

        if mode == "sum" and teacher.aligner.projection_matrix_path is not None:
            gold = (
                teacher.gold_loss
                if teacher.gold_loss is not None
                else loss_fn.gold_loss
            )
            xtoken = (
                teacher.xtoken_loss
                if teacher.xtoken_loss is not None
                else loss_fn.xtoken_loss
            )
            if xtoken and not gold:
                raise ValueError(
                    f"teacher {index}: xtoken_loss=True requires gold_loss=True."
                )

        if teacher_automodel_enabled:
            teacher_cp = teacher_automodel["context_parallel_size"]
            if teacher.aligner.projection_matrix_path is None:
                if student_div % teacher_cp != 0:
                    raise ValueError(
                        f"teachers.{index} is a same-vocab teacher, which forwards the "
                        f"student batch: policy.make_sequence_length_divisible_by "
                        f"({student_div}) must be a multiple of its "
                        f"automodel_cfg.context_parallel_size ({teacher_cp})."
                    )
            else:
                teacher_div = teacher.make_sequence_length_divisible_by
                if teacher_div % teacher_cp != 0:
                    raise ValueError(
                        f"teachers.{index}.make_sequence_length_divisible_by ({teacher_div}) "
                        f"must be a multiple of its automodel_cfg.context_parallel_size "
                        f"({teacher_cp})."
                    )
