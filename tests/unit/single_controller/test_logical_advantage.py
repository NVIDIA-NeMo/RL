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

"""Exercise Forest advantage estimators through the actual SingleController stage."""

import asyncio
import math
from collections import defaultdict
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from tensordict import TensorDict

from nemo_rl.algorithms.advantage_estimator import (
    AdvEstimatorConfig,
    GAEConfig,
    GeneralizedAdvantageEstimator,
    create_advantage_estimator,
)
from nemo_rl.algorithms.async_utils.replay_buffer import DataPlaneCheckpointBarrier
from nemo_rl.algorithms.forest_utils.utils import pad_forest_step_rows
from nemo_rl.algorithms.grpo import (
    AgentOverrideConfig,
    GRPOConfig,
    exclude_infra_policy_kinds,
)
from nemo_rl.algorithms.loss import ClippedPGLossConfig
from nemo_rl.algorithms.loss.interfaces import make_objective_reduction
from nemo_rl.algorithms.loss.loss_functions import (
    ClippedPGLossFn,
    MseValueLossConfig,
    MseValueLossFn,
)
from nemo_rl.algorithms.ppo import PPOConfig
from nemo_rl.algorithms.single_controller import SingleControllerActor
from nemo_rl.algorithms.single_controller_utils.advantage_stage import (
    AdvantageComputer,
    AdvantageStageConfig,
)
from nemo_rl.algorithms.single_controller_utils.config import (
    AdvantageConfig,
    ForestConfig,
    TokenCaptureConfig,
    validate_forest_objective,
)
from nemo_rl.algorithms.single_controller_utils.debug_writer import DebugWriterConfig
from nemo_rl.algorithms.single_controller_utils.masking_stats import (
    new_masking_stats_accumulator,
)
from nemo_rl.algorithms.single_controller_utils.rollout_stats import (
    new_rollout_stats_accumulator,
)
from nemo_rl.data_plane import KVBatchMeta
from nemo_rl.data_plane.schema import (
    DP_VALUE_TRAIN_FIELDS,
    GROUP_ID_TAG,
    ROUTER_EXCLUDED_ROWS,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.experience.rollouts import infra_failure_flags
from tests.unit.single_controller.test_advantage_stage import _InlineActor, _RowStore


class _DataPlane:
    """Store real stage inputs/outputs; no estimator or controller replacement."""

    def __init__(self, meta: KVBatchMeta, data: TensorDict):
        self.meta, self.data, self.puts = meta, data, []

    def get_samples(self, *, sample_ids, partition_id, select_fields):
        assert sample_ids == self.meta.sample_ids
        assert partition_id == self.meta.partition_id
        return self.data.select(*select_fields)

    def put_samples(self, *, sample_ids, partition_id, fields):
        assert sample_ids == self.meta.sample_ids
        assert partition_id == self.meta.partition_id
        self.puts.append(fields)
        self.data.update(fields)


def _batch(
    groups: list[tuple[str, list[tuple[float, int]]]], *, padding: bool = False
) -> tuple[KVBatchMeta, TensorDict]:
    tags, ids, rewards = [], [], []
    for group, owners in groups:
        for slot, (reward, count) in enumerate(owners):
            for segment in range(count):
                ids.append(f"{group}_g{slot}_s{segment}")
                rewards.append(reward)
                tags.append(
                    dict(
                        dispatch_group_id=group,
                        logical_rollout_id=f"{group}_g{slot}",
                        logical_slot=slot,
                        logical_group_size=len(owners),
                        segment_index=segment,
                        segment_count=count,
                        is_execution_padding=False,
                    )
                )
    if padding:
        ids.append(f"{groups[0][0]}_pad0")
        rewards.append(1000.0)  # Must never contribute to any owner's baseline.
        tags.append(
            dict(
                dispatch_group_id=groups[0][0],
                logical_rollout_id=None,
                logical_slot=None,
                logical_group_size=len(groups[0][1]),
                segment_index=None,
                segment_count=0,
                is_execution_padding=True,
            )
        )
    n = len(ids)
    data = TensorDict(
        {
            "prompt_ids_for_adv": torch.tensor([[17, 42]] * n),
            "total_reward": torch.tensor(rewards),
            "token_mask": torch.tensor([[0.0, 1.0, 1.0]] * n),
            "input_lengths": torch.full((n,), 3),
            "sample_mask": torch.ones(n),
            ROUTER_EXCLUDED_ROWS: torch.tensor(
                [tag["is_execution_padding"] for tag in tags], dtype=torch.bool
            ),
            "mask_sample": torch.zeros(n, dtype=torch.bool),
            "truncated": torch.zeros(n, dtype=torch.bool),
        },
        batch_size=[n],
    )
    if padding:
        data["token_mask"][-1] = 0
        data["sample_mask"][-1] = 0
    for tag in tags:
        tag[GROUP_ID_TAG] = tag["dispatch_group_id"]
    return KVBatchMeta("train", "train", ids, fields=list(data.keys()), tags=tags), data


@pytest.mark.parametrize("policy", ["returned_history", "all_captured"])
def test_forest_selection_config(policy):
    ForestConfig(enabled=True, selection_policy=policy)
    with pytest.raises(ValueError, match="selection_policy"):
        ForestConfig(enabled=True, selection_policy="guess")


def _controller(
    meta, data, *, grpo=None, loss=None, policy_logprobs_required: bool = False
):
    settings = dict(
        num_generations_per_prompt=2,
        masked_reward_policy="exclude",
        adv_estimator=AdvEstimatorConfig(
            normalize_rewards=False, use_leave_one_out_baseline=False
        ),
    )
    if any("logical_group_size" in tag for tag in meta.tags or []):
        settings["num_generations_per_prompt"] = next(
            tag["logical_group_size"]
            for tag in meta.tags
            if "logical_group_size" in tag
        )
    else:
        settings["num_generations_per_prompt"] = 3
    config = GRPOConfig(**(settings | (grpo or {})))
    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._dp_client = _DataPlane(meta, data)
    ctrl._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()
    ctrl._advantage_cfg = AdvantageConfig()
    loss_cfg = ClippedPGLossConfig(**(loss or {}))
    ctrl._advantage_estimator = create_advantage_estimator(
        config.adv_estimator, loss_cfg
    )
    ctrl._algo_cfg = config
    ctrl._master_config = SimpleNamespace(
        grpo=config,
        loss_fn=loss_cfg,
        policy={"generation": {"top_k": None, "top_p": 1.0}},
        token_capture=TokenCaptureConfig(forest=ForestConfig(enabled=True)),
        async_rl=SimpleNamespace(
            log_full_train_data=False, debug_writer=DebugWriterConfig()
        ),
    )
    ctrl._policy_logprobs_required = policy_logprobs_required
    ctrl._reference_logprobs_required = False
    ctrl._teacher_logprobs_required = False
    ctrl._is_ppo = False
    ctrl._message_level_advantage_penalties_enabled = (
        config.invalid_tool_call_advantage is not None
        or config.malformed_thinking_advantage is not None
    )
    ctrl._step_log_dict = defaultdict(list)
    # Use the controller/pool's actual estimator sharding and reduction settings.
    # Only the optional forward-pass columns vary by fixture.
    ctrl._advantage_stage_config = replace(
        AdvantageStageConfig.from_master_config(ctrl._master_config),
        policy_logprobs_required=policy_logprobs_required,
        reference_logprobs_required=False,
    )
    ctrl._advantage_computer = AdvantageComputer(
        ctrl._dp_client,
        config=ctrl._advantage_stage_config,
        advantage_estimator=ctrl._advantage_estimator,
    )
    ctrl._advantage_actors = []
    ctrl._train_data_dump = None
    ctrl._train_data_dump_rows = 0
    ctrl._opd_stat_sum = ctrl._opd_stat_sumsq = ctrl._opd_gap_sum = 0.0
    ctrl._opd_stat_count = 0
    ctrl._masking_stats_acc = new_masking_stats_accumulator()
    ctrl._rollout_stats_acc = new_rollout_stats_accumulator()
    return ctrl


@pytest.mark.parametrize("threshold", [None, 2.0])
@pytest.mark.parametrize("bad_rows", [[], [1], [0, 1, 2, 3]])
@pytest.mark.parametrize("reorder", [False, True])
def test_logprob_error_masks_whole_owner(
    threshold: float | None, bad_rows: list[int], reorder: bool
) -> None:
    meta, data = _batch([("a", [(0.0, 2), (1.0, 1), (3.0, 1)])], padding=True)
    data["prev_logprobs"] = torch.zeros(5, 3)
    data["generation_logprobs"] = torch.zeros(5, 3)
    data["generation_logprobs"][bad_rows, 2] = -5.0
    # Neither replayed context nor ownerless padding may trigger filtering.
    data["token_mask"][0, 1] = 0
    data["generation_logprobs"][0, 1] = -1000.0
    data["generation_logprobs"][-1] = -1000.0
    if reorder:
        order = [4, 2, 1, 3, 0]
        meta, data = meta.subset(order), data[order]
    ctrl = _controller(
        meta,
        data,
        grpo={"seq_logprob_error_threshold": threshold},
        policy_logprobs_required=True,
    )
    _, valid = asyncio.run(ctrl._advantage_stage(meta))
    rejected = set() if threshold is None else ({0} if bad_rows == [1] else set())
    if threshold is not None and len(bad_rows) == 4:
        rejected = {0, 1, 2}
    retained = [slot for slot in range(3) if slot not in rejected]
    rewards = torch.tensor([0.0, 1.0, 3.0])
    baseline = rewards[retained].mean() if retained else 0.0
    for row, tag in enumerate(meta.tags):
        slot = tag["logical_slot"]
        keep = slot is not None and slot in retained
        assert data["sample_mask"][row].item() == float(keep)
        expected = float(rewards[slot] - baseline) if keep else 0.0
        torch.testing.assert_close(data["advantages"][row], torch.full((3,), expected))
    assert valid == bool(retained)
    assert ctrl._step_log_dict["reward_partials"][0].weight == len(retained)


@pytest.mark.parametrize("lengths", [(100,), (99, 1), (40, 40, 20), (20,) * 5])
@pytest.mark.parametrize("reorder", [False, True])
def test_logprob_filtering_pools_owned_tokens_independently_of_segmentation(
    lengths: tuple[int, ...], reorder: bool
) -> None:
    meta, data = _batch(
        [("a", [(0.0, len(lengths)), (1.0, 2), (3.0, 1)])], padding=True
    )
    width = max(lengths) + 2
    counts = [*lengths, 1, 1, 1, 0]
    data["token_mask"] = torch.zeros(len(counts), width)
    data["prev_logprobs"] = torch.zeros(len(counts), width)
    data["generation_logprobs"] = torch.zeros(len(counts), width)
    for row, count in enumerate(counts):
        data["token_mask"][row, 2 : count + 2] = 1
    # Prompts/replayed prefixes and a borrowed padding layout cannot add error.
    data["generation_logprobs"][:, :2] = -1000
    data["generation_logprobs"][-1] = torch.nan
    data["token_mask"][-1] = 1
    # Owner 0: 99 matching tokens and one 1.2-error token, pooled mean 1.002.
    data["generation_logprobs"][len(lengths) - 1, lengths[-1] + 1] = -math.log(1.2)
    # Owner 1: pooled mean 1.1; both of its rows must be filtered.
    data["generation_logprobs"][len(lengths), 2] = -math.log(1.2)
    if reorder:
        order = list(reversed(range(len(counts))))
        meta, data = meta.subset(order), data[order]
    ctrl = _controller(
        meta,
        data,
        grpo={"seq_logprob_error_threshold": 1.05},
        policy_logprobs_required=True,
    )
    _, valid = asyncio.run(ctrl._advantage_stage(meta))
    assert valid
    for row, tag in enumerate(meta.tags):
        slot = tag["logical_slot"]
        keep = slot in (0, 2)
        assert data["sample_mask"][row].item() == float(keep)
        expected = {0: -1.5, 2: 1.5}.get(slot, 0.0)
        torch.testing.assert_close(
            data["advantages"][row], torch.full((width,), expected)
        )
    metrics = ctrl._step_log_dict["seq_logprob_error_metrics"][0]
    assert metrics["num_masked_seqs_by_logprob_error"] == 2
    assert math.isfinite(metrics["max_seq_mult_prob_error"])
    if lengths == (99, 1):
        # Diagnostics retain the short segment's error even though its owner passes.
        assert metrics["max_seq_mult_prob_error_after_mask"] == pytest.approx(1.2)
    assert ctrl._step_log_dict["reward_partials"][0].weight == 2


@pytest.mark.parametrize("empty_rows", [[0], [1], [0, 1]])
@pytest.mark.parametrize("policy_logprobs_required", [False, True])
def test_tokenless_segments_do_not_remove_an_owner_with_training_tokens(
    empty_rows: list[int], policy_logprobs_required: bool
) -> None:
    meta, data = _batch([("a", [(0.0, 2), (1.0, 1), (3.0, 1)])], padding=True)
    data["token_mask"][empty_rows] = 0
    data["prev_logprobs"] = torch.zeros(5, 3)
    data["generation_logprobs"] = torch.zeros(5, 3)
    ctrl = _controller(meta, data, policy_logprobs_required=policy_logprobs_required)
    keep_owner_zero = len(empty_rows) < 2
    baseline = 4 / 3 if keep_owner_zero else 2.0
    for _ in range(2):
        # Reusing already filtered physical rows must preserve logical validity.
        _, valid = asyncio.run(ctrl._advantage_stage(meta))
        assert valid
        for row, tag in enumerate(meta.tags):
            slot = tag["logical_slot"]
            keep = slot is not None and row not in empty_rows
            assert data["sample_mask"][row].item() == float(keep)
            expected = ([0.0, 1.0, 3.0][slot] - baseline) if keep else 0.0
            torch.testing.assert_close(
                data["advantages"][row], torch.full((3,), expected)
            )
        assert ctrl._step_log_dict["reward_partials"][-1].weight == (
            3 if keep_owner_zero else 2
        )


@pytest.mark.parametrize("bounds", [(-0.2, 0.3), (0.2, 0.4), (-0.4, -0.2)])
@pytest.mark.parametrize("reorder", [False, True])
def test_clips_owner_advantages_once_without_activating_padding(bounds, reorder):
    meta, data = _batch([("a", [(0.0, 3), (1.0, 1)])], padding=True)
    if reorder:
        order = [4, 3, 1, 0, 2]
        meta, data = meta.subset(order), data[order]
    grpo = dict(advantage_clip_low=bounds[0], advantage_clip_high=bounds[1])
    validate_forest_objective(GRPOConfig(**grpo), ClippedPGLossConfig())
    ctrl = _controller(meta, data, grpo=grpo)
    _, valid = asyncio.run(ctrl._advantage_stage(meta))
    assert valid
    expected = torch.tensor([-0.5, 0.5]).clamp(*bounds)
    for i, tag in enumerate(meta.tags):
        value = 0.0 if tag["is_execution_padding"] else expected[tag["logical_slot"]]
        torch.testing.assert_close(
            data["advantages"][i], torch.full((3,), float(value))
        )
    assert ctrl._step_log_dict["reward_partials"][0].weight == 2


def test_clipping_does_not_reactivate_filtered_logical_owners():
    meta, data = _batch([("a", [(0.0, 2), (1.0, 1)])], padding=True)
    data["mask_sample"][0] = True
    ctrl = _controller(meta, data, grpo={"advantage_clip_low": 0.2})
    asyncio.run(ctrl._advantage_stage(meta))
    assert data["advantages"][[0, 1, 3]].count_nonzero() == 0
    assert data["sample_mask"].tolist() == [0, 0, 1, 0]


@pytest.mark.parametrize("reorder", [False, True])
def test_deduplicates_unequal_segments_without_pooling_identical_prompts_across_groups(
    reorder,
):
    meta, data = _batch(
        [("a", [(0.0, 2), (0.0, 1)]), ("b", [(1.0, 3), (1.0, 1)])], padding=True
    )
    if reorder:
        order = [4, 1, 6, 0, 7, 5, 3, 2]
        meta = meta.subset(order)
        data = data[order]
    ctrl = _controller(meta, data)
    result, valid = asyncio.run(ctrl._advantage_stage(meta))
    assert valid and "advantages" in result.fields
    assert len(ctrl._dp_client.puts) == 1
    reward_partial = ctrl._step_log_dict["reward_partials"][0]
    assert reward_partial.weighted_total == 2
    assert reward_partial.weight == 4
    assert data["advantages"].count_nonzero() == 0


@pytest.mark.parametrize("reorder", [False, True])
@pytest.mark.parametrize("mask_owner", [False, True])
@pytest.mark.parametrize("actor_count", [0, 2])
def test_forest_reward_scaling_before_owner_baseline(
    reorder: bool, mask_owner: bool, actor_count: int
) -> None:
    meta, data = _batch(
        [
            ("a", [(-1.0, 3), (0.5, 1), (4.0, 2)]),
            ("b", [(-1.0, 1), (0.5, 2), (4.0, 1)]),
        ],
        padding=True,
    )
    if mask_owner:
        data["mask_sample"][0] = True
    order = [0, 1, 2, 3, 4, 5, 10, 6, 7, 8, 9]
    if reorder:
        order.reverse()
    meta, data = meta.subset(order), data[order]
    raw_rewards = data["total_reward"].clone()
    ctrl = _controller(
        meta,
        data,
        grpo={
            "reward_scaling": {
                "enabled": True,
                "source_min": 0.0,
                "source_max": 2.0,
                "target_min": -1.0,
                "target_max": 1.0,
            }
        },
    )
    validate_forest_objective(ctrl._algo_cfg, ctrl._master_config.loss_fn)
    store = _RowStore(
        {
            sid: {name: data[name][i].clone() for name in data.keys()}
            for i, sid in enumerate(meta.sample_ids)
        }
    )
    computer = AdvantageComputer(
        store,
        config=ctrl._advantage_stage_config,
        advantage_estimator=ctrl._advantage_estimator,
    )
    ctrl._advantage_computer = computer
    ctrl._advantage_actors = [_InlineActor(computer) for _ in range(actor_count)]
    ctrl._available_advantage_actors = asyncio.Queue()
    for actor in ctrl._advantage_actors:
        ctrl._available_advantage_actors.put_nowait(actor)
    scaled = torch.tensor([-1.0, -0.5, 1.0])
    for _ in range(2):
        ctrl._step_log_dict.clear()
        _, valid = asyncio.run(ctrl._advantage_stage(meta))
        assert valid
        output = store.get_samples(
            sample_ids=meta.sample_ids,
            select_fields=["advantages", "total_reward", "sample_mask"],
        )
        torch.testing.assert_close(output["total_reward"], raw_rewards)
        for row, tag in enumerate(meta.tags):
            filtered = mask_owner and tag["dispatch_group_id"] == "a"
            slot = tag["logical_slot"]
            keep = slot is not None and not (filtered and slot == 0)
            baseline = scaled[1:].mean() if filtered else scaled.mean()
            expected = float(scaled[slot] - baseline) if keep else 0.0
            torch.testing.assert_close(
                output["advantages"][row], torch.full((3,), expected)
            )
            assert output["sample_mask"][row].item() == float(keep)
        partials = ctrl._step_log_dict["reward_partials"]
        assert sum(p.weight for p in partials) == (5 if mask_owner else 6)
        assert sum(p.weighted_total for p in partials) == pytest.approx(
            0.0 if mask_owner else -1.0
        )
    if actor_count:
        assert sorted(
            size for actor in ctrl._advantage_actors for size in actor.calls
        ) == [4, 4, 7, 7]


@pytest.mark.parametrize("padding", [False, True])
@pytest.mark.parametrize(
    "flagged_rows,expected_count",
    [((), 0), ((0,), 1), ((2,), 1), ((0, 1, 2), 1), ((0, 3), 2)],
)
def test_filter_metric_counts_owners_not_segments_or_padding(
    padding: bool, flagged_rows: tuple[int, ...], expected_count: int
) -> None:
    meta, data = _batch([("a", [(0.0, 3), (1.0, 1)])], padding=padding)
    for row in flagged_rows:
        data["mask_sample"][row] = True
    if padding:
        # Match the finalizer's environment-mask field on execution padding.
        data["mask_sample"][-1] = True
    ctrl = _controller(meta, data)
    with (
        patch(
            "nemo_rl.algorithms.single_controller_utils.advantage_stage.accumulate_masking_stats"
        ) as masking,
        patch(
            "nemo_rl.algorithms.single_controller_utils.advantage_stage.accumulate_rollout_stats"
        ) as rollouts,
    ):
        asyncio.run(ctrl._advantage_stage(meta))
    masking.assert_not_called()
    rollouts.assert_not_called()
    assert ctrl._step_log_dict["num_mask_sample_filtered"] == [expected_count]
    # Per-row reason counts would count segments and padding, so none are kept.
    assert ctrl._step_log_dict["sample_mask_metrics"] == []
    assert (
        data["sample_mask"][:3].tolist()
        == [float(not any(row < 3 for row in flagged_rows))] * 3
    )
    assert data["sample_mask"][3].item() == float(3 not in flagged_rows)
    if padding:
        assert data["sample_mask"][-1].item() == 0


@pytest.mark.parametrize("mask_owner", [False, True])
def test_logical_advantages_match_through_sharded_stage(mask_owner: bool) -> None:
    meta, data = _batch([("a", [(0.0, 3), (2.0, 1)]), ("b", [(1.0, 1), (5.0, 4)])])
    if mask_owner:
        data["mask_sample"][-1] = True
    outputs = []
    for actor_count in (0, 2):
        ctrl = _controller(meta, data)
        store = _RowStore(
            {
                sid: {name: data[name][i].clone() for name in data.keys()}
                for i, sid in enumerate(meta.sample_ids)
            }
        )
        computer = AdvantageComputer(
            store,
            config=ctrl._advantage_stage_config,
            advantage_estimator=ctrl._advantage_estimator,
        )
        ctrl._advantage_computer = computer
        ctrl._advantage_actors = [_InlineActor(computer) for _ in range(actor_count)]
        ctrl._available_advantage_actors = asyncio.Queue()
        for actor in ctrl._advantage_actors:
            ctrl._available_advantage_actors.put_nowait(actor)
        _, valid = asyncio.run(ctrl._advantage_stage(meta))
        assert valid
        assert sum(ctrl._step_log_dict["num_mask_sample_filtered"]) == int(mask_owner)
        if actor_count:
            assert sorted(
                n for actor in ctrl._advantage_actors for n in actor.calls
            ) == [4, 5]
        partials = ctrl._step_log_dict["reward_partials"]
        assert sum(p.weight for p in partials) == (3 if mask_owner else 4)
        assert sum(p.weighted_total for p in partials) == (3 if mask_owner else 8)
        outputs.append(
            store.get_samples(
                sample_ids=meta.sample_ids, select_fields=["advantages", "sample_mask"]
            )
        )
    for field in ("advantages", "sample_mask"):
        torch.testing.assert_close(outputs[0][field], outputs[1][field], rtol=0, atol=0)
    torch.testing.assert_close(outputs[0]["advantages"][:3], torch.full((3, 3), -1.0))
    torch.testing.assert_close(outputs[0]["advantages"][3], torch.ones(3))
    if mask_owner:
        assert outputs[0]["sample_mask"][5:].count_nonzero() == 0


def test_dispatch_identity_must_match_sharding_identity() -> None:
    meta, data = _batch([("a", [(0.0, 2), (1.0, 1)])])
    for tag in meta.tags:
        tag[GROUP_ID_TAG] = "foreign"
    ctrl = _controller(meta, data)
    with pytest.raises(ValueError, match="Forest dispatch identity"):
        asyncio.run(ctrl._advantage_stage(meta))
    assert not ctrl._dp_client.puts


@pytest.mark.parametrize("reorder", [False, True])
@pytest.mark.parametrize("leave_one_out", [False, True])
def test_sibling_rollouts_with_distinct_prompts_share_baseline(
    reorder: bool, leave_one_out: bool
) -> None:
    meta, data = _batch([("a", [(0.0, 3), (1.0, 2)])], padding=True)
    data["prompt_ids_for_adv"][3:5] = torch.tensor([42, 17])
    if reorder:
        order = [4, 1, 5, 0, 3, 2]
        meta, data = meta.subset(order), data[order]
    ctrl = _controller(
        meta,
        data,
        grpo={
            "adv_estimator": {
                "normalize_rewards": False,
                "use_leave_one_out_baseline": leave_one_out,
            },
        },
    )
    asyncio.run(ctrl._advantage_stage(meta))
    magnitude = 1.0 if leave_one_out else 0.5
    for row, tag in enumerate(meta.tags):
        expected = (
            0.0
            if tag["is_execution_padding"]
            else (-magnitude if tag["logical_slot"] == 0 else magnitude)
        )
        torch.testing.assert_close(data["advantages"][row], torch.full((3,), expected))


@pytest.mark.nemo_gym
def test_real_capture_finalizer_rows_feed_sc_at_actual_segment_lengths(
    monkeypatch, tmp_path
):
    # Keep optional Gym integration out of ordinary controller test imports.
    pytest.importorskip("nemo_gym", reason="requires the nemo_gym extra")
    from nemo_rl.data_plane.tq_token_sink import TQTokenSink, TQTokenSource
    from nemo_rl.experience.rollout_reassembler import RolloutReassembler
    from tests.unit.experience.test_logical_owner_finalization import (
        PublicationDataPlane,
        capture_segment,
        decide_capture_input,
        finalize,
        gym_harness,
    )

    data_plane = PublicationDataPlane()
    source = TQTokenSource(data_plane, staging_partition="staged")
    harness = gym_harness.make_capture_harness(
        monkeypatch,
        tmp_path,
        sink=TQTokenSink(data_plane, staging_partition="staged"),
        fetch_prefix=lambda keys: source.fetch_prefix_chains(keys).expanded,
        root_prompt=[10, 11],
        decide_input=decide_capture_input,
    )
    try:
        owners = [
            [
                capture_segment(harness, "group_g0", child=True),
                capture_segment(harness, "group_g0"),
            ],
            [capture_segment(harness, "group_g1")],
        ]
        finalizer = RolloutReassembler(
            data_plane,
            partition_id="canonical",
            staging_partition="staged",
            pad_token_id=0,
            max_seq_len=1024,
        )
        result = finalize(finalizer, owners)
        meta = result.meta
        assert meta is not None and not result.dropped
        assert meta.sequence_lengths == [6, 3, 3]
        data = data_plane.get_samples(
            sample_ids=meta.sample_ids,
            partition_id=meta.partition_id,
            select_fields=meta.fields,
        )
        ctrl = _controller(meta, data)
        _, valid = asyncio.run(ctrl._advantage_stage(meta))
        assert valid and data["advantages"].is_nested
        for row, expected, length in zip(
            data["advantages"].unbind(), [-0.5, -0.5, 0.5], meta.sequence_lengths
        ):
            torch.testing.assert_close(row, torch.full((length,), expected))
        assert data["sample_mask"].tolist() == [1, 1, 1]
        for token_mask in data["token_mask"].unbind():
            assert token_mask[:2].count_nonzero() == 0
            assert token_mask[2:].count_nonzero() > 0
    finally:
        harness.client.close()
        asyncio.run(harness.ledger.close())


def test_sibling_prompt_lengths_do_not_split_the_sampling_group():
    meta, data = _batch([("a", [(0.0, 2), (1.0, 1)])])
    data["prompt_ids_for_adv"] = torch.nested.as_nested_tensor(
        [torch.tensor([17, 42])] * 2 + [torch.tensor([17, 42, 0])],
        layout=torch.jagged,
    )
    ctrl = _controller(meta, data)
    asyncio.run(ctrl._advantage_stage(meta))
    torch.testing.assert_close(
        data["advantages"][:, 0], torch.tensor([-0.5, -0.5, 0.5])
    )


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("leave_one_out", [False, True])
def test_preserves_existing_grpo_normalization_and_leave_one_out(
    normalize, leave_one_out
):
    meta, data = _batch([("a", [(0.0, 2), (1.0, 3), (3.0, 1)])])
    ctrl = _controller(
        meta,
        data,
        grpo={
            "adv_estimator": {
                "normalize_rewards": normalize,
                "use_leave_one_out_baseline": leave_one_out,
            }
        },
    )
    expected = ctrl._advantage_estimator.compute_advantage(
        prompt_ids=torch.tensor([[17, 42]] * 3),
        rewards=torch.tensor([0.0, 1.0, 3.0]),
        mask=torch.ones(3, 3),
        valid_mask=torch.ones(3),
    )
    asyncio.run(ctrl._advantage_stage(meta))
    torch.testing.assert_close(data["advantages"], expected[[0, 0, 1, 1, 1, 2]])


def test_agent_overrides_apply_to_whole_forest_owners():
    """grpo.agent_overrides on Forest owners: each group comes out as a run with
    its agent's settings run-wide, and a truncated segment drops its whole owner
    only for the agent that filters."""

    def run(overlong: bool, normalize: bool, overrides=None):
        meta, data = _batch(
            [
                ("a", [(0.0, 2), (1.0, 2), (3.0, 1)]),
                ("b", [(0.0, 1), (2.0, 1), (5.0, 1)]),
            ]
        )
        for tag in meta.tags:
            tag["agent_name"] = "graded" if tag["dispatch_group_id"] == "a" else "other"
        data["truncated"][1] = True  # second segment of owner a_g0
        data["truncated"][6] = True  # owner b_g1
        grpo = {
            "overlong_filtering": overlong,
            "adv_estimator": AdvEstimatorConfig(
                normalize_rewards=normalize, use_leave_one_out_baseline=False
            ),
            "agent_overrides": overrides,
        }
        asyncio.run(_controller(meta, data, grpo=grpo)._advantage_stage(meta))
        return data["advantages"], data["sample_mask"]

    mixed_adv, mixed_mask = run(
        False,
        True,
        {
            "graded": AgentOverrideConfig(
                overlong_filtering=True, normalize_rewards=False
            )
        },
    )
    graded_adv, graded_mask = run(True, False)
    other_adv, other_mask = run(False, True)
    torch.testing.assert_close(mixed_adv[:5], graded_adv[:5])
    torch.testing.assert_close(mixed_mask[:5], graded_mask[:5])
    torch.testing.assert_close(mixed_adv[5:], other_adv[5:])
    torch.testing.assert_close(mixed_mask[5:], other_mask[5:])
    assert mixed_mask.tolist() == [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]


@pytest.mark.parametrize("filter_field", ["sample_mask", "mask_sample", "truncated"])
@pytest.mark.parametrize("ordinary", [False, True])
def test_masked_owner_is_excluded_from_baseline_and_loss(filter_field, ordinary):
    expected = [-1.0, 1.0]
    counts = [1, 1, 1] if ordinary else [2, 1, 2]
    meta, data = _batch([("a", list(zip([0.0, 2.0, 10.0], counts)))])
    if ordinary:
        meta.tags = [{GROUP_ID_TAG: "a"} for _ in meta.sample_ids]
    data[filter_field][-1] = 0 if filter_field == "sample_mask" else 1
    ctrl = _controller(meta, data, grpo={"overlong_filtering": True})
    _, valid = asyncio.run(ctrl._advantage_stage(meta))
    assert valid
    assert ctrl._step_log_dict["num_mask_sample_filtered"] == [
        int(filter_field == "mask_sample")
    ]
    torch.testing.assert_close(data["advantages"][0], torch.full((3,), expected[0]))
    torch.testing.assert_close(
        data["advantages"][counts[0]], torch.full((3,), expected[1])
    )
    assert data["sample_mask"][-counts[-1] :].count_nonzero() == 0
    assert (data["token_mask"] * data["sample_mask"].unsqueeze(-1))[
        -counts[-1] :
    ].count_nonzero() == 0


@pytest.mark.parametrize("policy", ["include", "exclude"])
@pytest.mark.parametrize("ordinary", [False, True])
@pytest.mark.parametrize(
    "filter_field", ["mask_sample", "truncated", "logprob_error", "placeholder"]
)
def test_masked_reward_policy_counts_each_rollout_once(policy, ordinary, filter_field):
    counts = [1, 1, 1] if ordinary else [2, 1, 3]
    meta, data = _batch([("a", list(zip([0.0, 2.0, 10.0], counts)))], padding=True)
    if ordinary:
        meta = meta.subset(range(3))
        data = data[:3]
        meta.tags = [{GROUP_ID_TAG: "a"} for _ in meta.sample_ids]
    last = sum(counts) - 1
    if filter_field == "placeholder":
        data["sample_mask"][sum(counts[:2]) : last + 1] = 0
        data["token_mask"][sum(counts[:2]) : last + 1] = 0
    elif filter_field != "logprob_error":
        data[filter_field][last] = True
    data["prev_logprobs"] = torch.zeros_like(data["token_mask"])
    data["generation_logprobs"] = torch.zeros_like(data["token_mask"])
    if filter_field == "logprob_error":
        data["generation_logprobs"][last, 2] = -5
    ctrl = _controller(
        meta,
        data,
        grpo={
            "masked_reward_policy": policy,
            "overlong_filtering": True,
            "seq_logprob_error_threshold": 1.05,
        },
        policy_logprobs_required=True,
    )
    _, valid = asyncio.run(ctrl._advantage_stage(meta))
    assert valid
    baseline = 4.0 if policy == "include" and filter_field != "placeholder" else 1.0
    torch.testing.assert_close(data["advantages"][0], torch.full((3,), -baseline))
    torch.testing.assert_close(
        data["advantages"][counts[0]], torch.full((3,), 2 - baseline)
    )
    assert data["sample_mask"][sum(counts[:2]) :].count_nonzero() == 0
    effective_advantages = data["advantages"] * data["sample_mask"].unsqueeze(-1)
    assert effective_advantages[sum(counts[:2]) :].count_nonzero() == 0


def test_all_invalid_owners_take_existing_no_training_path():
    meta, data = _batch([("a", [(0.0, 2), (1.0, 1)])], padding=True)
    data["mask_sample"][:] = True
    ctrl = _controller(meta, data)
    _, valid = asyncio.run(ctrl._advantage_stage(meta))
    assert not valid
    assert data["advantages"].count_nonzero() == 0
    assert data["sample_mask"].count_nonzero() == 0


def test_failed_owner_single_placeholder_is_excluded_from_baseline_and_loss():
    meta, data = _batch([("a", [(0.0, 2), (2.0, 1), (10.0, 1)])])
    data["sample_mask"][-1] = 0
    data["token_mask"][-1] = 0
    ctrl = _controller(meta, data)
    _, valid = asyncio.run(ctrl._advantage_stage(meta))
    assert valid
    assert data["advantages"][0, 1].item() == -1.0
    assert data["sample_mask"][-1].item() == 0
    assert data["token_mask"][-1].count_nonzero() == 0


@pytest.mark.parametrize(
    "bad_case",
    [
        "missing_tag",
        "mixed",
        "missing_owner",
        "missing_segment",
        "duplicate_segment",
        "wrong_owner",
        "wrong_row_id",
        "wrong_group_size",
        "nonfinite",
        "reward_disagreement",
        "prompt_disagreement",
        "prompt_length_disagreement",
        "padding_owner",
        "padding_mask",
        "nonbinary_mask",
        "duplicate_row_id",
        "boolean_segment",
        "boolean_group_size",
        "padding_only",
    ],
)
def test_rejects_incomplete_or_inconsistent_inputs_before_writing(bad_case):
    meta, data = _batch([("a", [(0.0, 2), (1.0, 1)])], padding=True)
    if bad_case == "missing_tag":
        del meta.tags[0]["segment_count"]
    elif bad_case == "mixed":
        meta.tags[0] = {GROUP_ID_TAG: "a"}
    elif bad_case in {"missing_owner", "missing_segment"}:
        keep = [0, 1, 3] if bad_case == "missing_owner" else [0, 2, 3]
        meta, data = meta.subset(keep), data[keep]
    elif bad_case == "duplicate_segment":
        meta.tags[1]["segment_index"] = 0
    elif bad_case == "wrong_owner":
        meta.tags[1]["logical_rollout_id"] = "foreign_g0"
    elif bad_case == "wrong_row_id":
        meta.sample_ids[0] = "foreign_g0_s0"
    elif bad_case == "wrong_group_size":
        meta.tags[1]["logical_group_size"] = 3
    elif bad_case == "nonfinite":
        data["total_reward"][0] = float("nan")
    elif bad_case == "reward_disagreement":
        data["total_reward"][1] = 99
    elif bad_case == "prompt_disagreement":
        data["prompt_ids_for_adv"][1, 0] = 99
    elif bad_case == "prompt_length_disagreement":
        data["prompt_ids_for_adv"] = torch.nested.as_nested_tensor(
            [
                torch.tensor([17, 42]),
                torch.tensor([17, 42, 0]),
                torch.tensor([17, 42]),
                torch.tensor([17, 42]),
            ],
            layout=torch.jagged,
        )
    elif bad_case == "padding_owner":
        meta.tags[-1]["logical_rollout_id"] = "a_g0"
    elif bad_case == "padding_mask":
        data["sample_mask"][-1] = 1
    elif bad_case == "nonbinary_mask":
        data["sample_mask"][0] = 0.5
    elif bad_case == "duplicate_row_id":
        meta.sample_ids[1] = meta.sample_ids[0]
    elif bad_case == "boolean_segment":
        meta.tags[0]["segment_index"] = False
    elif bad_case == "boolean_group_size":
        meta.tags[1]["logical_group_size"] = True
    elif bad_case == "padding_only":
        meta, data = meta.subset([3]), data[[3]]
    ctrl = _controller(meta, data)
    with pytest.raises(ValueError, match="Forest"):
        asyncio.run(ctrl._advantage_stage(meta))
    assert not ctrl._dp_client.puts


@pytest.mark.parametrize(
    "grpo,loss",
    [
        ({"adv_estimator": {"name": "gdpo"}}, {}),
        ({"use_dynamic_sampling": True}, {}),
        ({"reward_shaping": {"enabled": True, "stop_properly_penalty_coef": 0.5}}, {}),
        ({"calculate_advantages_on_gpu": True}, {}),
        ({"invalid_tool_call_advantage": -5.0}, {}),
        ({"malformed_thinking_advantage": 0.0}, {}),
        ({}, {"normalization": "sequence_mean"}),
        ({}, {"sequence_level_importance_ratios": True}),
        ({}, {"truncated_importance_sampling_type": "seq-mask-tis"}),
        ({}, {"use_kl_in_reward": True}),
        ({}, {"positive_example_nll_weight": 1}),
    ],
)
def test_unsupported_forest_estimator_or_objective_is_rejected(grpo, loss):
    setting = ("grpo." + next(iter(grpo))) if grpo else ("loss_fn." + next(iter(loss)))
    with pytest.raises(ValueError, match=setting):
        validate_forest_objective(GRPOConfig(**grpo), ClippedPGLossConfig(**loss))
    meta, data = _batch([("a", [(0.0, 2), (1.0, 1)])])
    ctrl = _controller(meta, data, grpo=grpo, loss=loss)
    with pytest.raises(ValueError, match="Forest"):
        asyncio.run(ctrl._advantage_stage(meta))
    assert not ctrl._dp_client.puts


def _ppo_controller(
    meta,
    data,
    *,
    masked_reward_policy: str | None = None,
    overlong_filtering: bool = False,
    seq_logprob_error_threshold: float | None = None,
    policy_logprobs_required: bool = False,
    **gae,
):
    """The GRPO harness above, switched to PPO with per-row GAE."""
    ctrl = _controller(meta, data, policy_logprobs_required=policy_logprobs_required)
    ppo_kwargs: dict[str, Any] = {
        "num_generations_per_prompt": ctrl._algo_cfg.num_generations_per_prompt,
        "overlong_filtering": overlong_filtering,
        "seq_logprob_error_threshold": seq_logprob_error_threshold,
        "adv_estimator": GAEConfig(gae_lambda=1.0, gae_gamma=1.0, **gae),
    }
    if masked_reward_policy is not None:
        ppo_kwargs["masked_reward_policy"] = masked_reward_policy
    config = PPOConfig(**ppo_kwargs)
    ctrl._algo_cfg = config
    ctrl._is_ppo = True
    ctrl._advantage_estimator = GeneralizedAdvantageEstimator(
        config.adv_estimator, ClippedPGLossConfig()
    )
    ctrl._advantage_stage_config = AdvantageStageConfig(
        advantage=ctrl._advantage_cfg,
        algo=config,
        is_ppo=True,
        policy_logprobs_required=policy_logprobs_required,
        reference_logprobs_required=False,
        teacher_logprobs_required=False,
        message_level_advantage_penalties_enabled=False,
        opd_full_enabled=False,
        shardable=False,
        objective_reduction=make_objective_reduction(
            ctrl._master_config.loss_fn.resolved_normalization
        ),
        train_data_dump_dir=None,
    )
    ctrl._advantage_computer = AdvantageComputer(
        ctrl._dp_client,
        config=ctrl._advantage_stage_config,
        advantage_estimator=ctrl._advantage_estimator,
    )
    return ctrl


def _with_values(data: TensorDict, seed: int = 0) -> TensorDict:
    generator = torch.Generator().manual_seed(seed)
    data["values"] = torch.rand(data.batch_size[0], 3, generator=generator)
    return data


@pytest.mark.parametrize("reorder", [False, True])
def test_forest_ppo_runs_gae_per_row_and_masks_whole_owner(reorder: bool) -> None:
    meta, data = _batch([("a", [(0.0, 2), (1.0, 1), (3.0, 2)])], padding=True)
    data = _with_values(data)
    # A flagged segment filters every row of its owner (slot 2).
    data["mask_sample"][3] = True
    if reorder:
        order = [5, 3, 0, 4, 2, 1]
        meta, data = meta.subset(order), data[order]
    inputs = data.clone()
    ctrl = _ppo_controller(meta, data)
    _, valid = asyncio.run(ctrl._advantage_stage(meta))
    assert valid
    keep = torch.tensor([float(tag["logical_slot"] in (0, 1)) for tag in meta.tags])
    torch.testing.assert_close(data["sample_mask"], keep)
    expected, returns = ctrl._advantage_estimator.compute_advantage(
        prompt_ids=None,
        rewards=inputs["total_reward"].float(),
        mask=inputs["token_mask"] * keep.unsqueeze(-1),
        values=inputs["values"],
    )
    torch.testing.assert_close(data["advantages"], expected)
    torch.testing.assert_close(data["returns"], returns)
    # Segments of one owner keep their own values, so their advantages differ.
    first = [i for i, tag in enumerate(meta.tags) if tag["logical_slot"] == 0]
    assert not torch.equal(data["advantages"][first[0]], data["advantages"][first[1]])
    padding = [i for i, tag in enumerate(meta.tags) if tag["is_execution_padding"]]
    assert data["advantages"][padding].count_nonzero() == 0
    # Owner-level reward metrics: two retained owners, padding never votes.
    assert ctrl._step_log_dict["reward_partials"][0].weight == 2


def test_forest_ppo_whitening_excludes_masked_rows_and_execution_padding() -> None:
    meta, data = _batch([("a", [(0.0, 2), (1.0, 1)])], padding=True)
    data = _with_values(data, seed=1)
    data["mask_sample"][2] = True
    # Live padding tokens and a huge reward would dominate any statistic.
    data["token_mask"][-1] = torch.tensor([0.0, 1.0, 1.0])
    inputs = data.clone()
    ctrl = _ppo_controller(meta, data)
    asyncio.run(ctrl._advantage_stage(meta))
    keep = torch.tensor([1.0, 1.0, 0.0, 0.0])
    estimator = ctrl._advantage_estimator
    expected, _ = estimator.compute_advantage(
        prompt_ids=None,
        rewards=inputs["total_reward"].float(),
        mask=inputs["token_mask"] * keep.unsqueeze(-1),
        values=inputs["values"],
    )
    torch.testing.assert_close(data["advantages"], expected)
    assert data["advantages"][2:].count_nonzero() == 0


def _ordinary_participation_batch() -> tuple[KVBatchMeta, TensorDict]:
    """Six non-Forest rows spanning every participation category:
    0-1 trainable, 2 pre-filter zero-weight, 3 policy-fault mask_sample,
    4 infra-fault mask_sample, 5 overlong-truncated."""
    rewards = torch.tensor([1.0, 2.0, 50.0, 0.0, -50.0, 0.5])
    n = rewards.numel()
    data = TensorDict(
        {
            "prompt_ids_for_adv": torch.tensor([[17, 42]] * n),
            "total_reward": rewards,
            "token_mask": torch.tensor([[0.0, 1.0, 1.0]] * n),
            "input_lengths": torch.full((n,), 3),
            "sample_mask": torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0, 1.0]),
            "mask_sample": torch.tensor([False, False, False, True, True, False]),
            "truncated": torch.tensor([False, False, False, False, False, True]),
            "prev_logprobs": torch.full((n, 3), -0.5),
            "generation_logprobs": torch.full((n, 3), -0.5),
        },
        batch_size=[n],
    )
    data = _with_values(data, seed=3)
    meta = KVBatchMeta(
        "train",
        "train",
        [f"r{i}" for i in range(n)],
        fields=list(data.keys()),
        tags=[{GROUP_ID_TAG: "a"} for _ in range(n)],
    )
    return meta, data


def _forest_participation_batch() -> tuple[KVBatchMeta, TensorDict]:
    """Six Forest owners + execution padding spanning every participation category:
    slots 0-1 trainable, slot 2 pre-filter zero-weight, slot 3 policy-fault
    mask_sample, slot 4 infra-fault mask_sample, slot 5 overlong-truncated,
    last row execution padding with live token_mask and huge reward."""
    meta, data = _batch(
        [("a", [(1.0, 2), (2.0, 1), (50.0, 1), (0.0, 1), (-50.0, 1), (0.5, 1)])],
        padding=True,
    )
    data = _with_values(data, seed=4)
    data["sample_mask"][3] = 0.0
    data["mask_sample"][4] = True
    data["mask_sample"][5] = True
    data["truncated"][6] = True
    data["token_mask"][-1] = torch.tensor([0.0, 1.0, 1.0])
    n = data.batch_size[0]
    data["prev_logprobs"] = torch.full((n, 3), -0.5)
    data["generation_logprobs"] = torch.full((n, 3), -0.5)
    meta = KVBatchMeta(
        "train", "train", meta.sample_ids, fields=list(data.keys()), tags=meta.tags
    )
    return meta, data


def _apply_ingestion_infra_mask(
    data: TensorDict, algo_cfg: GRPOConfig | PPOConfig, infra_row: int, policy_row: int
) -> TensorDict:
    """Mirror rollout ingestion zeroing sample_mask on infra failures under exclude_infra."""
    out = data.clone()
    kinds = exclude_infra_policy_kinds(algo_cfg)
    if kinds is not None:
        env_extras = [{} for _ in range(out.batch_size[0])]
        env_extras[policy_row] = {"mask_sample": True, "failure_kind": "agent_timeout"}
        env_extras[infra_row] = {"mask_sample": True}
        out["sample_mask"][infra_failure_flags(env_extras, kinds)] = 0.0
    return out


@pytest.mark.parametrize("layout", ["ordinary", "forest"])
@pytest.mark.parametrize("policy", [None, "exclude", "include", "exclude_infra"])
def test_unified_masked_reward_participation_across_grpo_and_ppo(
    layout: str, policy: str | None
) -> None:
    """Default and explicit policies apply identical row participation rules to
    GRPO and PPO across ordinary and Forest layouts without altering loss masks."""
    if layout == "ordinary":
        meta, base = _ordinary_participation_batch()
        policy_row, infra_row, seq_err_row = 3, 4, 1
        keep_mask = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        votes_by_policy = {
            "exclude": torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            "exclude_infra": torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
            "include": torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0, 1.0]),
        }
        trainable_slice = slice(0, 1)
        masked_indices = [1, 2, 3, 4, 5]
    else:
        meta, base = _forest_participation_batch()
        policy_row, infra_row, seq_err_row = 4, 5, 2
        keep_mask = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        votes_by_policy = {
            "exclude": torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            "exclude_infra": torch.tensor([1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]),
            "include": torch.tensor([1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0]),
        }
        trainable_slice = slice(0, 2)
        masked_indices = [2, 3, 4, 5, 6, 7]

    # Trigger post-filter seq_logprob_error masking on one otherwise-trainable row.
    base["generation_logprobs"][seq_err_row] = torch.tensor([-0.5, -5.0, -5.0])

    effective_grpo = "exclude_infra" if policy is None else policy
    grpo_kwargs: dict[str, Any] = {
        "overlong_filtering": True,
        "seq_logprob_error_threshold": 2.0,
    }
    if policy is not None:
        grpo_kwargs["masked_reward_policy"] = policy
    grpo_probe = GRPOConfig(**grpo_kwargs)
    assert grpo_probe.masked_reward_policy == effective_grpo
    grpo_data = _apply_ingestion_infra_mask(base, grpo_probe, infra_row, policy_row)
    grpo_ctrl = _controller(
        meta,
        grpo_data,
        grpo=({"masked_reward_policy": grpo_probe.masked_reward_policy} | grpo_kwargs),
        policy_logprobs_required=True,
    )
    asyncio.run(grpo_ctrl._advantage_stage(meta))
    torch.testing.assert_close(grpo_data["sample_mask"], keep_mask)
    if layout == "forest":
        assert grpo_data["advantages"][masked_indices].count_nonzero() == 0
    if layout == "ordinary":
        owner_rewards = base["total_reward"]
        owner_votes = votes_by_policy[effective_grpo]
    else:
        owner_rewards = base["total_reward"][[0, 2, 3, 4, 5, 6]]
        owner_votes = votes_by_policy[effective_grpo][[0, 2, 3, 4, 5, 6]]
    expected_baseline = (owner_rewards * owner_votes).sum() / owner_votes.sum()
    expected_grpo = (base["total_reward"][0] - expected_baseline).expand_as(
        grpo_data["advantages"][trainable_slice]
    )
    torch.testing.assert_close(
        grpo_data["advantages"][trainable_slice][:, 1:],
        expected_grpo[:, 1:],
    )

    effective_ppo = "exclude" if policy is None else policy
    ppo_probe = PPOConfig(
        **({"masked_reward_policy": policy} if policy is not None else {})
    )
    assert ppo_probe.masked_reward_policy == effective_ppo
    ppo_data = _apply_ingestion_infra_mask(base, ppo_probe, infra_row, policy_row)
    ppo_inputs = ppo_data.clone()
    ppo_ctrl = _ppo_controller(
        meta,
        ppo_data,
        masked_reward_policy=policy,
        overlong_filtering=True,
        seq_logprob_error_threshold=2.0,
        policy_logprobs_required=True,
    )
    asyncio.run(ppo_ctrl._advantage_stage(meta))
    torch.testing.assert_close(ppo_data["sample_mask"], keep_mask)
    assert ppo_data["advantages"][masked_indices].count_nonzero() == 0
    expected_gae, _ = ppo_ctrl._advantage_estimator.compute_advantage(
        prompt_ids=None,
        rewards=ppo_inputs["total_reward"].float(),
        mask=ppo_inputs["token_mask"] * votes_by_policy[effective_ppo].unsqueeze(-1),
        values=ppo_inputs["values"],
    )
    torch.testing.assert_close(
        ppo_data["advantages"],
        expected_gae * ppo_inputs["token_mask"] * keep_mask.unsqueeze(-1),
    )


@pytest.mark.parametrize("layout", ["ordinary", "forest"])
@pytest.mark.parametrize("policy", ["include", "exclude_infra"])
def test_ppo_statistics_participation_does_not_enable_policy_or_critic_loss(
    layout: str, policy: str
) -> None:
    """Included post-filter rows shift whitening while masked, zero-weight,
    infra-failed, and padding rows produce zero policy and critic gradients."""
    if layout == "ordinary":
        meta, base = _ordinary_participation_batch()
        policy_row, infra_row = 3, 4
        masked_rows = torch.tensor([False, False, True, True, True, True])
    else:
        meta, base = _forest_participation_batch()
        policy_row, infra_row = 4, 5
        masked_rows = torch.tensor([False, False, False, True, True, True, True, True])

    results = {}
    for run_policy in ("exclude", policy):
        cfg = PPOConfig(masked_reward_policy=run_policy, overlong_filtering=True)
        current = _apply_ingestion_infra_mask(base, cfg, infra_row, policy_row)
        ctrl = _ppo_controller(
            meta,
            current,
            masked_reward_policy=run_policy,
            overlong_filtering=True,
        )
        asyncio.run(ctrl._advantage_stage(meta))
        results[run_policy] = current

    assert not torch.allclose(
        results[policy]["advantages"], results["exclude"]["advantages"]
    )
    batch = results[policy]
    loss_mask = batch["token_mask"] * batch["sample_mask"].unsqueeze(-1)
    assert batch["advantages"][masked_rows].count_nonzero() == 0
    data = BatchedDataDict(
        {
            "token_mask": batch["token_mask"],
            "sample_mask": batch["sample_mask"],
            "advantages": batch["advantages"],
            "returns": batch["returns"],
            "values": batch["values"],
            "prev_logprobs": batch["prev_logprobs"],
            "generation_logprobs": batch["generation_logprobs"],
            "reference_policy_logprobs": batch["prev_logprobs"],
            "input_lengths": batch["input_lengths"],
        }
    )
    logprobs = batch["prev_logprobs"][:, 1:].clone().requires_grad_()
    actor_loss, _ = ClippedPGLossFn(ClippedPGLossConfig())(
        next_token_logprobs=logprobs,
        data=data,
        global_valid_seqs=(batch["sample_mask"] != 0).sum(),
        global_valid_toks=loss_mask[:, 1:].sum(),
    )
    actor_grad = torch.autograd.grad(actor_loss, logprobs)[0]
    values = batch["values"].clone().requires_grad_()
    critic_loss, _ = MseValueLossFn(MseValueLossConfig())(
        logits=values,
        data=data,
        global_valid_seqs=(batch["sample_mask"] != 0).sum(),
        global_valid_toks=loss_mask.sum(),
    )
    critic_grad = torch.autograd.grad(critic_loss, values)[0]
    assert torch.isfinite(actor_loss) and torch.isfinite(critic_loss)
    assert actor_grad[masked_rows].count_nonzero() == 0
    assert critic_grad[masked_rows].count_nonzero() == 0
    kept = (~masked_rows).nonzero().flatten()
    retained = data.select_indices(kept)
    retained_actor_loss, _ = ClippedPGLossFn(ClippedPGLossConfig())(
        next_token_logprobs=logprobs[kept],
        data=retained,
        global_valid_seqs=(batch["sample_mask"] != 0).sum(),
        global_valid_toks=loss_mask[:, 1:].sum(),
    )
    retained_critic_loss, _ = MseValueLossFn(MseValueLossConfig())(
        logits=values[kept],
        data=retained,
        global_valid_seqs=(batch["sample_mask"] != 0).sum(),
        global_valid_toks=loss_mask.sum(),
    )
    torch.testing.assert_close(actor_loss, retained_actor_loss)
    torch.testing.assert_close(critic_loss, retained_critic_loss)


def test_ppo_keeps_gae_advantages_for_weighted_rows() -> None:
    """Dataset loss weights reach GAE through the mask; the stage must not reapply them."""
    data = TensorDict(
        {
            "prompt_ids_for_adv": torch.tensor([[17, 42]] * 2),
            "total_reward": torch.tensor([2.0, 6.0]),
            "token_mask": torch.tensor([[0.0, 1.0, 1.0]] * 2),
            "sample_mask": torch.tensor([0.5, 1.0]),
            "mask_sample": torch.zeros(2, dtype=torch.bool),
            "truncated": torch.zeros(2, dtype=torch.bool),
            "values": torch.zeros(2, 3),
            "input_lengths": torch.full((2,), 3),
        },
        batch_size=[2],
    )
    meta = KVBatchMeta(
        "train",
        "train",
        ["r0", "r1"],
        fields=list(data.keys()),
        tags=[{GROUP_ID_TAG: "a"}, {GROUP_ID_TAG: "a"}],
    )
    inputs = data.clone()
    ctrl = _ppo_controller(meta, data, normalize_advantages=False)
    _, valid = asyncio.run(ctrl._advantage_stage(meta))
    assert valid
    expected, returns = ctrl._advantage_estimator.compute_advantage(
        prompt_ids=None,
        rewards=inputs["total_reward"],
        mask=inputs["token_mask"] * inputs["sample_mask"].unsqueeze(-1),
        values=inputs["values"],
    )
    torch.testing.assert_close(data["advantages"], expected)
    torch.testing.assert_close(data["returns"], returns)


class _UniqueIdRowStore(_RowStore):
    """Rejects a data-plane call that repeats a sample ID, as the local backend does."""

    def get_samples(self, *, sample_ids, **kwargs):
        assert len(set(sample_ids)) == len(sample_ids), sample_ids
        return super().get_samples(sample_ids=sample_ids, **kwargs)

    def put_samples(self, *, sample_ids, **kwargs) -> None:
        assert len(set(sample_ids)) == len(sample_ids), sample_ids
        super().put_samples(sample_ids=sample_ids, **kwargs)


def _step_padded(multiple: int = 4):
    """Five real rows in two groups, padded once for the whole batch."""
    meta, data = _batch([("a", [(0.0, 2), (1.0, 1)]), ("b", [(2.0, 1), (3.0, 1)])])
    data = _with_values(data, seed=2)
    meta = KVBatchMeta(
        "train", "train", meta.sample_ids, fields=list(data.keys()), tags=meta.tags
    )
    store = _UniqueIdRowStore(
        {
            sid: {name: data[name][row].clone() for name in data.keys()}
            for row, sid in enumerate(meta.sample_ids)
        }
    )
    padded, pad_meta = asyncio.run(
        pad_forest_step_rows(store, DataPlaneCheckpointBarrier(), meta, multiple)
    )
    return meta, padded, pad_meta, store


def test_forest_step_padding_copies_rows_once_per_batch() -> None:
    meta, padded, pad_meta, store = _step_padded()
    copied = [4, 4, 4]
    assert padded.size == 8 and pad_meta.size == 3
    assert padded.sample_ids == meta.sample_ids + pad_meta.sample_ids
    # Copies of the last row extend the last group, so each group stays contiguous
    # and the advantage stage can still split the batch by group.
    assert [tag["dispatch_group_id"] for tag in padded.tags] == ["a"] * 3 + ["b"] * 5
    for pad_id, row in zip(pad_meta.sample_ids, copied, strict=True):
        pad, real = store.rows[pad_id], store.rows[meta.sample_ids[row]]
        torch.testing.assert_close(pad["token_mask"], real["token_mask"])
        torch.testing.assert_close(pad["values"], real["values"])
        assert pad["sample_mask"] == 0
    for tag, row in zip(pad_meta.tags, copied, strict=True):
        assert tag["is_execution_padding"] and tag["uses_borrowed_input"]
        assert tag["dispatch_group_id"] == meta.tags[row]["dispatch_group_id"]
        assert tag["logical_rollout_id"] is None and tag["segment_count"] == 0
    # A batch already at the multiple is left alone.
    _, unpadded, none, _ = _step_padded(multiple=5)
    assert none is None and unpadded.size == 5


def test_forest_step_padding_copies_are_router_excluded() -> None:
    meta, _, pad_meta, store = _step_padded()
    for pad_id in pad_meta.sample_ids:
        assert store.rows[pad_id][ROUTER_EXCLUDED_ROWS].all()
    assert not store.rows[meta.sample_ids[-1]][ROUTER_EXCLUDED_ROWS].any()


def test_forest_step_padding_whitening_excludes_padding_copies() -> None:
    _, padded, _, store = _step_padded()
    data = store.get_samples(sample_ids=padded.sample_ids, select_fields=padded.fields)
    inputs = data.clone()
    ctrl = _ppo_controller(padded, data)
    _, valid = asyncio.run(ctrl._advantage_stage(padded))
    assert valid
    real = torch.tensor([1.0] * 5 + [0.0] * 3)
    expected, _ = ctrl._advantage_estimator.compute_advantage(
        prompt_ids=None,
        rewards=inputs["total_reward"].float(),
        mask=inputs["token_mask"] * real.unsqueeze(-1),
        values=inputs["values"],
    )
    expected = expected * inputs["token_mask"] * real.unsqueeze(-1)
    torch.testing.assert_close(data["advantages"], expected)
    assert data["advantages"][5:].count_nonzero() == 0


def test_forest_objective_accepts_ppo_gae_only() -> None:
    validate_forest_objective(PPOConfig(), ClippedPGLossConfig())
    with pytest.raises(ValueError, match="ppo.adv_estimator.name"):
        validate_forest_objective(
            PPOConfig(adv_estimator=GAEConfig(name="raw_reward")), ClippedPGLossConfig()
        )
    with pytest.raises(ValueError, match="ppo.use_dynamic_sampling"):
        validate_forest_objective(
            PPOConfig(use_dynamic_sampling=True), ClippedPGLossConfig()
        )


@pytest.mark.parametrize("forest", [False, True])
def test_critic_takes_every_forest_row_as_one_step(forest: bool) -> None:
    meta, data = _batch([("a", [(0.0, 2), (1.0, 1)])], padding=True)
    if not forest:
        tags = [{GROUP_ID_TAG: "a"} for _ in meta.sample_ids]
        meta = KVBatchMeta(
            "train", "train", meta.sample_ids, fields=list(data.keys()), tags=tags
        )
    controller_cls = SingleControllerActor.__ray_metadata__.modified_class
    ctrl = object.__new__(controller_cls)
    ctrl._value = MagicMock()
    ctrl._value.train_from_meta.return_value = {}
    ctrl._value_loss_fn = object()
    ctrl._algo_cfg = SimpleNamespace(value_training_mode="whole_batch")
    ctrl._forest_train_fields = (ROUTER_EXCLUDED_ROWS,) if forest else ()
    asyncio.run(ctrl._value_train_epochs([meta], num_epochs=2))
    calls = ctrl._value.train_from_meta.call_args_list
    assert len(calls) == 2
    assert {call.kwargs["gbs"] for call in calls} == {meta.size if forest else None}
    # Forest critics fetch the rows their routers must not count.
    assert {call.kwargs["train_fields"] for call in calls} == {
        (*DP_VALUE_TRAIN_FIELDS, ROUTER_EXCLUDED_ROWS)
        if forest
        else DP_VALUE_TRAIN_FIELDS
    }


@pytest.mark.parametrize("filtering", [False, True])
def test_forest_ppo_overlong_filter_masks_whole_owner(filtering: bool) -> None:
    meta, data = _batch([("a", [(0.0, 2), (1.0, 1)])], padding=True)
    data = _with_values(data, seed=3)
    data["truncated"][1] = True  # Only slot 0's second segment.
    inputs = data.clone()
    ctrl = _ppo_controller(meta, data)
    # The stage config holds this same PPOConfig object.
    ctrl._algo_cfg.overlong_filtering = filtering
    _, valid = asyncio.run(ctrl._advantage_stage(meta))
    assert valid
    keep = torch.tensor([0.0, 0.0, 1.0, 0.0] if filtering else [1.0, 1.0, 1.0, 0.0])
    torch.testing.assert_close(data["sample_mask"], keep)
    mask = inputs["token_mask"] * keep.unsqueeze(-1)
    expected, returns = ctrl._advantage_estimator.compute_advantage(
        prompt_ids=None,
        rewards=inputs["total_reward"].float(),
        mask=mask,
        values=inputs["values"],
    )
    torch.testing.assert_close(data["advantages"], expected * mask)
    torch.testing.assert_close(data["returns"], returns)
    if filtering:
        assert data["advantages"][:2].count_nonzero() == 0
        assert ctrl._step_log_dict["reward_partials"][0].weight == 1


@pytest.mark.parametrize("failure", ["mask_sample", "placeholder"])
def test_forest_ppo_all_invalid_owners_report_no_training_tokens(failure) -> None:
    """The stage writes zeros; the pump then refuses the step (no optimizer step)."""
    meta, data = _batch([("a", [(0.0, 2), (1.0, 1)])], padding=True)
    data = _with_values(data)
    if failure == "mask_sample":
        data["mask_sample"][:] = True
    else:
        # Every owner is a failed-owner placeholder: no loss rows, no tokens.
        data["sample_mask"][:] = 0
        data["token_mask"][:] = 0
    ctrl = _ppo_controller(meta, data)
    _, valid = asyncio.run(ctrl._advantage_stage(meta))
    assert not valid
    assert data["advantages"].count_nonzero() == 0
    assert data["returns"].count_nonzero() == 0
    assert data["sample_mask"].count_nonzero() == 0
    assert ctrl._step_log_dict["reward_partials"][0].weight == 0


def test_gae_advantage_stage_is_never_sharded() -> None:
    """GAE whitens over the whole batch, so a pool runs it as one call."""
    master_config = SimpleNamespace(
        grpo=None,
        ppo=PPOConfig(),
        loss_fn=ClippedPGLossConfig(),
        on_policy_distillation=None,
        policy={"generation": {"top_k": None, "top_p": 1.0}},
        async_rl=SimpleNamespace(
            log_full_train_data=False, debug_writer=DebugWriterConfig()
        ),
        token_capture=TokenCaptureConfig(forest=ForestConfig(enabled=True)),
    )
    stage_config = AdvantageStageConfig.from_master_config(master_config)
    assert stage_config.is_ppo and not stage_config.shardable
    meta, data = _batch([("a", [(0.0, 3), (2.0, 1)]), ("b", [(1.0, 1), (5.0, 4)])])
    ctrl = _ppo_controller(meta, _with_values(data))
    actors = [_InlineActor(ctrl._advantage_computer) for _ in range(2)]
    ctrl._advantage_actors = actors
    ctrl._available_advantage_actors = asyncio.Queue()
    for actor in actors:
        ctrl._available_advantage_actors.put_nowait(actor)
    _, valid = asyncio.run(ctrl._advantage_stage(meta))
    assert valid
    # Two prompt groups and two actors, yet one call over every row.
    assert sorted(n for actor in actors for n in actor.calls) == [meta.size]


def _forest_reinforce_pp_settings() -> tuple[dict, dict]:
    return (
        {
            "adv_estimator": {"name": "reinforce_plus_plus", "minus_baseline": True},
            "masked_reward_policy": "include",
        },
        {
            "use_importance_sampling_correction": True,
            "truncated_importance_sampling_type": "seq-mask-tis",
            "truncated_importance_sampling_ratio_min": 0.999,
            "truncated_importance_sampling_ratio": 1.002,
            "force_on_policy_ratio": True,
        },
    )


def test_forest_reinforce_plus_plus_matches_token_weighted_baseline_whitening() -> None:
    """Reusing Reinforce++ with minus_baseline=True and owner action-token counts
    produces exact parity with per-owner group-mean baseline followed by
    eligible-token-weighted global whitening across multi-segment owners."""
    grpo_cfg, loss_cfg = _forest_reinforce_pp_settings()
    # Two prompt groups, 2 owners each, with unequal segment counts and token masks.
    meta, data = _batch(
        [("a", [(0.0, 3), (1.0, 1)]), ("b", [(0.0, 1), (3.0, 2)])], padding=True
    )
    # Vary per-row action tokens in token_mask[:, 1:] (2 columns: positions 1 and 2).
    data["token_mask"] = torch.tensor(
        [
            [0.0, 1.0, 1.0],  # a/slot0 seg0 -> 2 tokens
            [0.0, 1.0, 0.0],  # a/slot0 seg1 -> 1 token
            [0.0, 1.0, 1.0],  # a/slot0 seg2 -> 2 tokens (owner total = 5)
            [0.0, 1.0, 0.0],  # a/slot1 seg0 -> 1 token  (owner total = 1)
            [0.0, 1.0, 1.0],  # b/slot0 seg0 -> 2 tokens (owner total = 2)
            [0.0, 1.0, 1.0],  # b/slot1 seg0 -> 2 tokens
            [0.0, 1.0, 0.0],  # b/slot1 seg1 -> 1 token  (owner total = 3)
            [0.0, 1.0, 1.0],  # execution padding -> excluded
        ]
    )
    # Mask owner b/slot0 (row 4): under masked_reward_policy="include" it still
    # participates in group b's baseline ((0 + 3) / 2 = 1.5), has 0 eligible tokens
    # for whitening, and receives advantage 0.
    data["mask_sample"][4] = True

    validate_forest_objective(GRPOConfig(**grpo_cfg), ClippedPGLossConfig(**loss_cfg))
    ctrl = _controller(meta, data, grpo=grpo_cfg, loss=loss_cfg)
    assert not ctrl._advantage_stage_config.shardable

    _, valid = asyncio.run(ctrl._advantage_stage(meta))
    assert valid

    # Reference token-expanded whitening over eligible tokens only:
    # Owner deltas from group means:
    #   a: mean=0.5 -> slot0=-0.5 (5 tokens), slot1=+0.5 (1 token)
    #   b: mean=1.5 -> slot0=-1.5 (masked -> 0 tokens), slot1=+1.5 (3 tokens)
    expanded = torch.tensor([-0.5] * 5 + [0.5] * 1 + [1.5] * 3, dtype=torch.float32)
    ref_mean = expanded.mean()
    ref_var = ((expanded - ref_mean) ** 2).mean()
    ref_rstd = ref_var.clamp(min=1e-8).rsqrt()
    expected_by_owner = {
        ("a", 0): ((-0.5 - ref_mean) * ref_rstd).item(),
        ("a", 1): ((0.5 - ref_mean) * ref_rstd).item(),
        ("b", 0): 0.0,
        ("b", 1): ((1.5 - ref_mean) * ref_rstd).item(),
    }
    for row, tag in enumerate(meta.tags):
        exp = (
            0.0
            if tag["is_execution_padding"]
            else expected_by_owner[(tag["dispatch_group_id"], tag["logical_slot"])]
        )
        torch.testing.assert_close(
            data["advantages"][row], torch.full((3,), exp), rtol=1e-6, atol=1e-6
        )


def test_forest_reinforce_plus_plus_never_shards_across_actors() -> None:
    grpo_cfg, loss_cfg = _forest_reinforce_pp_settings()
    meta, data = _batch([("a", [(0.0, 2), (1.0, 1)]), ("b", [(2.0, 1), (4.0, 2)])])
    ctrl = _controller(meta, data, grpo=grpo_cfg, loss=loss_cfg)
    assert not ctrl._advantage_stage_config.shardable
    actors = [_InlineActor(ctrl._advantage_computer) for _ in range(2)]
    ctrl._advantage_actors = actors
    ctrl._available_advantage_actors = asyncio.Queue()
    for actor in actors:
        ctrl._available_advantage_actors.put_nowait(actor)
    _, valid = asyncio.run(ctrl._advantage_stage(meta))
    assert valid
    assert sorted(n for actor in actors for n in actor.calls) == [meta.size]


@pytest.mark.parametrize(
    "grpo_override,loss_override,expected_error",
    [
        (
            {"adv_estimator": {"name": "reinforce_plus_plus", "minus_baseline": False}},
            {},
            "grpo.adv_estimator.minus_baseline",
        ),
        ({"masked_reward_policy": "exclude"}, {}, "grpo.masked_reward_policy"),
        (
            {},
            {"use_importance_sampling_correction": False},
            "loss_fn.use_importance_sampling_correction",
        ),
        (
            {},
            {"truncated_importance_sampling_type": "tis"},
            "loss_fn.truncated_importance_sampling_type",
        ),
        (
            {},
            {
                "truncated_importance_sampling_ratio_min": 2.0,
                "truncated_importance_sampling_ratio": 1.0,
            },
            "loss_fn.truncated_importance_sampling_ratio_min/ratio",
        ),
        ({}, {"force_on_policy_ratio": False}, "loss_fn.force_on_policy_ratio"),
        ({}, {"disable_ppo_ratio": True}, "loss_fn.disable_ppo_ratio"),
        ({}, {"use_cispo": True}, "loss_fn.use_cispo"),
        (
            {},
            {"use_on_policy_kl_approximation": True},
            "loss_fn.use_on_policy_kl_approximation",
        ),
        ({}, {"use_kl_in_reward": True}, "loss_fn.use_kl_in_reward"),
    ],
)
def test_forest_reinforce_plus_plus_objective_guards(
    grpo_override, loss_override, expected_error
) -> None:
    grpo_cfg, loss_cfg = _forest_reinforce_pp_settings()
    grpo_cfg = {**grpo_cfg, **grpo_override}
    loss_cfg = {**loss_cfg, **loss_override}
    with pytest.raises(ValueError, match=expected_error):
        validate_forest_objective(
            GRPOConfig(**grpo_cfg), ClippedPGLossConfig(**loss_cfg)
        )


def _with_failure_scope(ctrl, scope: str, *, uncontinued_roots: bool = False):
    ctrl._advantage_stage_config = replace(
        ctrl._advantage_stage_config,
        owner_failure_scope=scope,
        finalizer_masks_rows=scope == "row" or uncontinued_roots,
    )
    ctrl._advantage_computer = AdvantageComputer(
        ctrl._dp_client,
        config=ctrl._advantage_stage_config,
        advantage_estimator=ctrl._advantage_estimator,
    )
    return ctrl


@pytest.mark.parametrize("scope", ["owner", "row"])
@pytest.mark.parametrize("filtering", [False, True])
def test_overlong_filter_flag_is_respected_for_all_owner_segments(filtering, scope):
    meta, data = _batch([("a", [(0.0, 2), (1.0, 1)])])
    data["truncated"][1] = True
    ctrl = _with_failure_scope(
        _controller(meta, data, grpo={"overlong_filtering": filtering}), scope
    )
    asyncio.run(ctrl._advantage_stage(meta))
    if not filtering:
        expected = [1, 1, 1]
    else:
        expected = [1, 0, 1] if scope == "row" else [0, 0, 1]
    assert data["sample_mask"].tolist() == expected


@pytest.mark.parametrize("scope", ["owner", "row"])
def test_finalizer_masked_rows_stay_masked_without_failing_their_owner(scope):
    meta, data = _batch([("a", [(0.0, 2), (1.0, 1)])])
    data["sample_mask"][1] = 0  # A retried root the finalizer masked.
    ctrl = _with_failure_scope(_controller(meta, data), scope, uncontinued_roots=True)
    asyncio.run(ctrl._advantage_stage(meta))
    assert data["sample_mask"].tolist() == [1.0, 0.0, 1.0]
    expected = torch.tensor([-0.5, 0.0, 0.5])
    torch.testing.assert_close(data["advantages"][:, 0], expected)


@pytest.mark.parametrize("mask_source", ["overlong", "finalizer"])
def test_forest_reinforce_plus_plus_whitens_only_surviving_segments(
    mask_source: str,
) -> None:
    meta, data = _batch([("a", [(0.0, 3), (1.0, 1)])])
    grpo_cfg, loss_cfg = _forest_reinforce_pp_settings()
    if mask_source == "overlong":
        data["truncated"][1] = True
        grpo_cfg["overlong_filtering"] = True
    else:
        data["sample_mask"][1] = 0
    ctrl = _with_failure_scope(
        _controller(meta, data, grpo=grpo_cfg, loss=loss_cfg), "row"
    )

    _, valid = asyncio.run(ctrl._advantage_stage(meta))

    assert valid
    assert data["sample_mask"].tolist() == [1.0, 0.0, 1.0, 1.0]
    # Four surviving response tokens carry the first owner's delta and two carry the sibling's.
    low = -1 / math.sqrt(2)
    expected = torch.tensor([low, 0.0, low, math.sqrt(2)])
    torch.testing.assert_close(
        data["advantages"], expected[:, None].expand_as(data["advantages"])
    )


@pytest.mark.parametrize("scope", ["owner", "row"])
def test_row_scope_filters_logprob_errors_per_segment(scope):
    meta, data = _batch([("a", [(0.0, 2), (1.0, 1)])])
    data["prev_logprobs"] = torch.zeros(3, 3)
    data["generation_logprobs"] = torch.zeros(3, 3)
    data["generation_logprobs"][1, 2] = -5.0  # Only slot 0's second segment.
    ctrl = _with_failure_scope(
        _controller(
            meta,
            data,
            grpo={"seq_logprob_error_threshold": 2.0},
            policy_logprobs_required=True,
        ),
        scope,
    )
    asyncio.run(ctrl._advantage_stage(meta))
    if scope == "row":
        assert data["sample_mask"].tolist() == [1.0, 0.0, 1.0]
        torch.testing.assert_close(
            data["advantages"][:, 0], torch.tensor([-0.5, 0.0, 0.5])
        )
    else:
        assert data["sample_mask"].tolist() == [0.0, 0.0, 1.0]
        torch.testing.assert_close(data["advantages"][:, 0], torch.zeros(3))
