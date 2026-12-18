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
"""TRIAGE normalization on SingleController."""

import asyncio
import math

import pytest
import torch

from nemo_rl.algorithms.loss import ClippedPGLossConfig
from nemo_rl.algorithms.loss.triage import TRIAGE_REPAIR_WEIGHT, TriageConfig
from nemo_rl.algorithms.single_controller_utils.advantage_stage import (
    AdvantageStageConfig,
)
from nemo_rl.algorithms.single_controller_utils.config import (
    validate_single_controller_config,
)
from nemo_rl.algorithms.single_controller_utils.setup import _trainer_warmup_kwargs
from nemo_rl.config.validation.unsupported_checks.algo import check_single_controller
from tests.unit.single_controller.test_advantage_stage import (
    GROUP_SIZE,
    _controller,
    _pool_meta,
    _rows,
    _RowStore,
)
from tests.unit.single_controller.test_setup import (
    _make_forest_master_config,
    _make_master_config,
)


def _master_config(**loss_options):
    loss = ClippedPGLossConfig(
        reference_policy_kl_penalty=0.0,
        triage=TriageConfig(enabled=True, repair_segment_size=3),
        **loss_options,
    )
    config = _make_master_config(megatron_enabled=True, loss_cfg=loss)
    config.policy["generation"].update(top_k=None, top_p=1.0, temperature=1.0)
    config.async_rl.trainer_warmup.enabled = True
    return config


@pytest.mark.parametrize(
    "num_actors,normalization", [(0, "sequence_mean"), (3, "global_token_mean")]
)
def test_repair_uses_final_masks_for_the_whole_update(num_actors, normalization):
    config = _master_config(normalization=normalization)
    check_single_controller(config)
    validate_single_controller_config(config)
    config.grpo.num_generations_per_prompt = GROUP_SIZE
    stage = AdvantageStageConfig.from_master_config(config)
    assert not stage.shardable
    assert TRIAGE_REPAIR_WEIGHT in stage.train_fields(config)
    assert _trainer_warmup_kwargs(config, current_step=0) is None

    rows = _rows()
    rows["s0"]["mask_sample"] = torch.tensor(True)
    rows["s1"]["token_mask"][3:] = 0
    store = _RowStore(rows)
    ctrl = _controller("grpo", num_actors, store, stage_config=stage)
    meta, _ = asyncio.run(ctrl._advantage_stage(_pool_meta()))
    assert TRIAGE_REPAIR_WEIGHT in meta.fields
    assert store.rows["s0"]["sample_mask"] == 0
    lengths = [
        row["token_mask"][1:].sum().item()
        for row in store.rows.values()
        if row["sample_mask"]
    ]
    segments = sum(math.ceil(n / 3) for n in lengths)
    outer = sum(lengths) if normalization == "global_token_mean" else len(lengths)
    for row in store.rows.values():
        assert row[TRIAGE_REPAIR_WEIGHT].item() == pytest.approx(outer / segments)


def test_triage_matches_vllm_temperature_without_head_capture():
    config = _master_config()
    generation = config.policy["generation"]
    generation["vllm_cfg"]["logprobs_mode"] = "raw_logprobs"
    validate_single_controller_config(config)
    generation["temperature"] = 0.7
    with pytest.raises(ValueError, match="loss_fn.triage requires.*processed_logprobs"):
        validate_single_controller_config(config)
    generation["vllm_cfg"]["logprobs_mode"] = "processed_logprobs"
    validate_single_controller_config(config)


def test_only_repair_requires_a_full_update():
    config = _master_config()
    config.async_rl.min_groups_for_streaming_train = 1
    with pytest.raises(ValueError, match="min_groups_for_streaming_train"):
        check_single_controller(config)
    config.loss_fn.triage.repair_coef = 0
    check_single_controller(config)
    stage = AdvantageStageConfig.from_master_config(config)
    assert stage.shardable and TRIAGE_REPAIR_WEIGHT not in stage.train_fields(config)
    assert _trainer_warmup_kwargs(config, current_step=0) is not None


def test_forced_ratio_skips_previous_logprobs_with_repair():
    config = _master_config(force_on_policy_ratio=True)
    check_single_controller(config)
    validate_single_controller_config(config)
    stage = AdvantageStageConfig.from_master_config(config)
    assert "prev_logprobs" not in stage.train_fields(config)

    config.grpo.seq_logprob_error_threshold = 2.0
    config.loss_fn.seq_logprob_error_in_loss = True
    with pytest.raises(
        ValueError, match="TRIAGE Repair requires seq_logprob_error_in_loss"
    ):
        check_single_controller(config)
    config.loss_fn.triage.repair_coef = 0
    check_single_controller(config)


def test_group_token_mean_supports_gate_only():
    config = _master_config(normalization="group_token_mean")
    with pytest.raises(ValueError, match="global_token_mean or sequence_mean"):
        check_single_controller(config)
    config.loss_fn.triage.repair_coef = 0
    check_single_controller(config)


def test_reject_sequence_level_ratios():
    config = _master_config(
        normalization="sequence_mean", sequence_level_importance_ratios=True
    )
    with pytest.raises(ValueError, match="sequence_level_importance_ratios"):
        check_single_controller(config)


def test_reject_forest():
    config = _make_forest_master_config()
    config.loss_fn.triage = TriageConfig(enabled=True)
    with pytest.raises(ValueError, match="token_capture.forest.enabled"):
        check_single_controller(config)
