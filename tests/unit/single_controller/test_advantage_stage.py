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
"""The advantage stage's boundary: what it fetches and what it hands back."""

import asyncio
import json
import math
from collections.abc import Sequence
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from tensordict import TensorDict

from nemo_rl.algorithms.advantage_estimator import (
    AdvEstimatorConfig,
    GAEConfig,
    GDPOAdvantageEstimator,
    GeneralizedAdvantageEstimator,
    GRPOAdvantageEstimator,
    create_advantage_estimator,
)
from nemo_rl.algorithms.async_utils.replay_buffer import DataPlaneCheckpointBarrier
from nemo_rl.algorithms.grpo import (
    GRPOConfig,
    RewardScalingConfig,
    add_grpo_token_loss_masks_and_generation_logprobs,
)
from nemo_rl.algorithms.loss.interfaces import make_objective_reduction
from nemo_rl.algorithms.loss.loss_functions import ClippedPGLossConfig
from nemo_rl.algorithms.metric_utils import REWARD_KEY
from nemo_rl.algorithms.opd import OnPolicyDistillationConfig
from nemo_rl.algorithms.ppo import PPOConfig
from nemo_rl.algorithms.reward_functions import (
    RewardShapingConfig,
    apply_reward_shaping,
)
from nemo_rl.algorithms.single_controller import SingleControllerActor
from nemo_rl.algorithms.single_controller_utils.advantage_stage import (
    AdvantageComputer,
    AdvantageOutcome,
    AdvantageRequest,
    AdvantageStageConfig,
    group_index_column,
    row_group_ids,
    split_meta_by_prompt_group,
)
from nemo_rl.algorithms.single_controller_utils.config import (
    AdvantageConfig,
    ForestConfig,
    TokenCaptureConfig,
)
from nemo_rl.algorithms.single_controller_utils.debug_writer import (
    DebugWriterConfig,
    JsonDebugWriter,
)
from nemo_rl.algorithms.single_controller_utils.masking_stats import (
    new_masking_stats_accumulator,
    reduce_masking_stats,
)
from nemo_rl.algorithms.single_controller_utils.rollout_stats import (
    accumulate_rollout_stats,
    merge_stats_accumulator,
    new_rollout_stats_accumulator,
    reduce_rollout_stats,
    stats_accumulator_to_rpc,
)
from nemo_rl.algorithms.single_controller_utils.utils import (
    AdvantagePartial,
    RewardPartial,
    reduce_advantage_pump_metrics,
)
from nemo_rl.algorithms.utils import calculate_baseline_and_std_per_prompt
from nemo_rl.data_plane import KVBatchMeta
from nemo_rl.data_plane.schema import (
    GROUP_ID_TAG,
    GROUP_TOKEN_MEAN_WEIGHT,
    INPUT_LENGTHS,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.utils.logger import LoggerConfig
from nemo_rl.utils.rpc_guard import assert_metadata_only
from nemo_rl.utils.timer import Timer


def _config(**overrides) -> AdvantageStageConfig:
    base = dict(
        advantage=AdvantageConfig(),
        algo=None,
        is_ppo=False,
        policy_logprobs_required=False,
        reference_logprobs_required=False,
        teacher_logprobs_required=False,
        opd_full_enabled=False,
        message_level_advantage_penalties_enabled=False,
        shardable=True,
        objective_reduction=make_objective_reduction("global_token_mean"),
        train_data_dump_dir=None,
    )
    base.update(overrides)
    return AdvantageStageConfig(**base)


@pytest.mark.parametrize("log_full_train_data", [False, True])
def test_from_master_config_uses_typed_logger(
    tmp_path: Path, log_full_train_data: bool
) -> None:
    master_config = SimpleNamespace(
        grpo=GRPOConfig(num_generations_per_prompt=2),
        ppo=None,
        loss_fn=ClippedPGLossConfig(),
        on_policy_distillation=None,
        policy={"generation": {"top_k": None, "top_p": 1.0}},
        logger=LoggerConfig(log_dir=str(tmp_path)),
        async_rl=SimpleNamespace(
            log_full_train_data=log_full_train_data,
            debug_writer=DebugWriterConfig(target="json"),
        ),
        token_capture=TokenCaptureConfig(),
    )

    config = AdvantageStageConfig.from_master_config(master_config)

    assert config.train_data_dump_dir == (
        str(tmp_path) if log_full_train_data else None
    )


class TestInputFields:
    def test_only_the_always_present_columns_by_default(self) -> None:
        adv = AdvantageConfig()
        assert _config().input_fields() == [
            adv.reward_field,
            adv.token_mask_field,
            adv.sample_mask_field,
            adv.mask_sample_field,
            adv.truncated_field,
            INPUT_LENGTHS,
        ]

    def test_policy_logprobs_pull_both_logprob_columns(self) -> None:
        adv = AdvantageConfig()
        fields = _config(policy_logprobs_required=True).input_fields()
        assert adv.policy_logprobs_field in fields
        assert adv.generation_logprobs_field in fields

    def test_ppo_pulls_values_and_penalties_pull_their_masks(self) -> None:
        adv = AdvantageConfig()
        fields = _config(
            is_ppo=True,
            message_level_advantage_penalties_enabled=True,
        ).input_fields()
        assert adv.values_field in fields
        assert adv.invalid_tool_call_mask_field in fields
        assert adv.malformed_thinking_mask_field in fields

    def test_repeated_batch_fields_do_not_duplicate_the_reward_column(self) -> None:
        adv = AdvantageConfig(repeated_batch_fields=["total_reward"])
        fields = _config(advantage=adv).input_fields()
        assert fields.count("total_reward") == 1


class TestRpcBoundaryStaysMetadataOnly:
    """The actor only helps if nothing cohort-sized crosses to it."""

    def test_request_carries_no_payload(self) -> None:
        request = AdvantageRequest(
            meta=KVBatchMeta(
                partition_id="rollout_data",
                task_name="train",
                sample_ids=["sample-0"],
                fields=["total_reward"],
            ),
        )
        assert_metadata_only(request)

    def test_outcome_carries_no_payload(self) -> None:
        outcome = AdvantageOutcome(
            meta=KVBatchMeta(
                partition_id="rollout_data",
                task_name="train",
                sample_ids=["sample-0"],
                fields=["advantages"],
            ),
            has_valid_training_tokens=True,
            num_mask_sample_filtered=1,
            reward_partial=RewardPartial.from_rows(torch.tensor([1.0, 3.0])),
            advantage_partial=AdvantagePartial.from_values(torch.tensor([0.5, 1.5])),
            seq_logprob_error_metrics={"max_seq_mult_prob_error": 1.25},
            opd_stat_sum=2.0,
            opd_stat_sumsq=2.5,
            opd_stat_count=2,
        )
        assert_metadata_only(outcome)

    def test_outcome_with_row_stats_carries_no_payload(self) -> None:
        stats = new_rollout_stats_accumulator()
        accumulate_rollout_stats(
            stats,
            prompt_ids=torch.tensor([0, 0, 1, 1]),
            rewards=torch.tensor([1.0, 0.0, 1.0, 1.0]),
            sample_mask=torch.ones(4),
            token_mask=torch.tensor([[0, 1, 1], [0, 1, 0], [1, 1, 1], [0, 0, 1]]),
            truncated=torch.zeros(4, dtype=torch.bool),
            seq_lens=torch.tensor([3, 3, 3, 3]),
        )
        outcome = AdvantageOutcome(
            meta=KVBatchMeta(
                partition_id="rollout_data",
                task_name="train",
                sample_ids=["sample-0"],
                fields=["advantages"],
            ),
            has_valid_training_tokens=True,
            num_mask_sample_filtered=0,
            reward_partial=RewardPartial.from_rows(torch.tensor([1.0])),
            advantage_partial=AdvantagePartial.from_values(torch.tensor([0.5])),
            rollout_stats=stats_accumulator_to_rpc(stats),
        )
        assert_metadata_only(outcome)

    def test_a_tensor_on_the_outcome_is_rejected(self) -> None:
        outcome = AdvantageOutcome(
            meta=KVBatchMeta(
                partition_id="rollout_data",
                task_name="train",
                sample_ids=["sample-0"],
                fields=["advantages"],
            ),
            has_valid_training_tokens=True,
            num_mask_sample_filtered=0,
            reward_partial=RewardPartial.from_rows(torch.tensor([1.0])),
            # The regression this guard exists for: handing back the tensor
            # instead of its reduction.
            advantage_partial=torch.zeros(4),  # type: ignore[arg-type]
        )
        with pytest.raises(TypeError, match="torch.Tensor"):
            assert_metadata_only(outcome)


def _meta_for_group_sizes(sizes: Sequence[int]) -> KVBatchMeta:
    """Rows for one contiguous prompt group per entry in ``sizes``.

    Tags carry no ``dataset_source``, matching a dataset whose rows have no
    ``dataset`` key -- the case that made an even earlier, tag-keyed splitter
    decline every time.
    """
    sample_ids: list[str] = []
    tags: list[dict[str, object]] = []
    for group, size in enumerate(sizes):
        for generation in range(size):
            sample_ids.append(f"group-{group}_g{generation}")
            tags.append({"weight_version": 1, GROUP_ID_TAG: f"group-{group}"})
    return KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=sample_ids,
        fields=["total_reward"],
        sequence_lengths=[8] * len(sample_ids),
        tags=tags,
    )


def _grouped_meta(num_groups: int, per_group: int) -> KVBatchMeta:
    """Rows for ``num_groups`` contiguous prompt groups of equal size."""
    return _meta_for_group_sizes([per_group] * num_groups)


def _shard_group_ids(shard: KVBatchMeta) -> list[str]:
    return [tag[GROUP_ID_TAG] for tag in shard.tags]


class TestSplitMetaByPromptGroup:
    def test_shards_cover_every_row_in_original_order(self):
        meta = _grouped_meta(num_groups=8, per_group=4)
        shards = split_meta_by_prompt_group(meta, 4)
        assert shards is not None and len(shards) == 4
        rejoined = [sid for shard in shards for sid in shard.sample_ids]
        assert rejoined == meta.sample_ids
        # Per-sample sidecars travel with the rows they describe.
        assert [t for shard in shards for t in shard.tags] == meta.tags
        assert [n for s in shards for n in s.sequence_lengths] == meta.sequence_lengths

    def test_every_shard_holds_whole_groups(self):
        meta = _grouped_meta(num_groups=8, per_group=4)
        shards = split_meta_by_prompt_group(meta, 3)
        assert shards is not None
        assert all(len(shard.sample_ids) % 4 == 0 for shard in shards)

    def test_splits_without_any_dataset_source_tag(self):
        """Regression: an earlier tag-keyed version declined here and measured
        nothing."""
        meta = _grouped_meta(num_groups=2048, per_group=16)
        shards = split_meta_by_prompt_group(meta, 8)
        assert shards is not None
        assert [len(shard.sample_ids) for shard in shards] == [4096] * 8

    def test_never_returns_more_shards_than_requested(self):
        meta = _grouped_meta(num_groups=7, per_group=2)
        shards = split_meta_by_prompt_group(meta, 4)
        assert shards is not None and len(shards) <= 4
        assert [s for sh in shards for s in sh.sample_ids] == meta.sample_ids

    def test_groups_of_unequal_size_are_never_cut(self):
        """The group-size version assumed every group had
        num_generations_per_prompt rows, so a feature like Never Give Up that
        produces variable-size groups was cut silently."""
        meta = _meta_for_group_sizes([4, 12, 4])
        shards = split_meta_by_prompt_group(meta, 3)
        assert shards is not None
        assert [len(shard.sample_ids) for shard in shards] == [4, 12, 4]
        assert [_shard_group_ids(s)[0] for s in shards] == [
            "group-0",
            "group-1",
            "group-2",
        ]
        assert all(len(set(_shard_group_ids(s))) == 1 for s in shards)

    def test_unequal_groups_pack_whole_into_fewer_shards(self):
        meta = _meta_for_group_sizes([4, 12, 4, 8, 4, 4])
        shards = split_meta_by_prompt_group(meta, 3)
        assert shards is not None and len(shards) <= 3
        assert [s for sh in shards for s in sh.sample_ids] == meta.sample_ids
        # Every group's rows land wholly inside one shard.
        placements = {
            group_id: i
            for i, shard in enumerate(shards)
            for group_id in _shard_group_ids(shard)
        }
        for i, shard in enumerate(shards):
            assert all(placements[g] == i for g in _shard_group_ids(shard))

    def test_declines_when_groups_are_fewer_than_two(self):
        assert split_meta_by_prompt_group(_grouped_meta(1, 16), 8) is None

    def test_declines_without_a_pool_to_spread_across(self):
        meta = _grouped_meta(num_groups=8, per_group=4)
        assert split_meta_by_prompt_group(meta, 1) is None
        assert split_meta_by_prompt_group(meta, 0) is None

    def test_declines_when_groups_are_interleaved(self):
        """An interleaved layout has no contiguous whole-group cut, so it must
        decline rather than reorder rows behind the caller's back."""
        meta = _grouped_meta(num_groups=2, per_group=2)
        interleaved = meta.tags[:]
        interleaved[1], interleaved[2] = interleaved[2], interleaved[1]
        meta = KVBatchMeta(
            partition_id=meta.partition_id,
            task_name=meta.task_name,
            sample_ids=meta.sample_ids,
            fields=meta.fields,
            sequence_lengths=meta.sequence_lengths,
            tags=interleaved,
        )
        assert split_meta_by_prompt_group(meta, 2) is None

    def test_a_partial_group_still_shards_the_groups_it_has(self):
        """The group-size version declined on any row count that was not a
        whole multiple, because it could not tell a trimmed group from a
        different layout. Real boundaries make the first groups shardable."""
        meta = _grouped_meta(num_groups=8, per_group=4).slice(0, 30)
        shards = split_meta_by_prompt_group(meta, 4)
        assert shards is not None
        assert [s for sh in shards for s in sh.sample_ids] == meta.sample_ids


class TestGroupIdIsMandatory:
    """A missing key must raise: falling back to prompt tokens is the bug."""

    def test_untagged_meta_raises(self):
        meta = KVBatchMeta(
            partition_id="rollout_data",
            task_name="train",
            sample_ids=["sample-0"],
        )
        with pytest.raises(ValueError, match="carry no tags"):
            row_group_ids(meta)

    def test_a_row_without_the_tag_raises_and_names_it(self):
        meta = _grouped_meta(num_groups=2, per_group=2)
        stripped = [dict(tag) for tag in meta.tags]
        del stripped[2][GROUP_ID_TAG]
        meta = KVBatchMeta(
            partition_id=meta.partition_id,
            task_name=meta.task_name,
            sample_ids=meta.sample_ids,
            tags=stripped,
        )
        with pytest.raises(ValueError, match="group-1_g0"):
            row_group_ids(meta)


def _baseline(prompt_key: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor:
    baseline, _, _ = calculate_baseline_and_std_per_prompt(
        prompt_key, rewards, torch.ones_like(rewards)
    )
    return baseline


class TestGroupIdIsTheBaselineKey:
    """Two groups can share prompt text; keying on tokens merges them.

    DAPO-Math-17k stores each of its prompts 100 times, so a 512-prompt chunk
    carries roughly seven same-prompt pairs.
    """

    # Groups 0 and 2 are different groups that happen to carry identical
    # prompt tokens. Their reward means differ, so merging them is visible.
    GROUP_SIZE = 4
    TOKENS = {0: [1, 2, 3], 1: [4, 5, 6], 2: [1, 2, 3], 3: [7, 8, 9]}
    # Groups 0 and 2 have different reward means, so a merged baseline is not
    # the same number as either group's own.
    REWARDS = {
        0: [1.0, 0.0, 0.0, 0.0],
        1: [1.0, 1.0, 0.0, 0.0],
        2: [1.0, 1.0, 1.0, 0.0],
        3: [0.0, 0.0, 0.0, 1.0],
    }

    @property
    def meta(self) -> KVBatchMeta:
        return _meta_for_group_sizes([self.GROUP_SIZE] * len(self.TOKENS))

    @property
    def token_key(self) -> torch.Tensor:
        return torch.tensor(
            [
                self.TOKENS[g]
                for g in sorted(self.TOKENS)
                for _ in range(self.GROUP_SIZE)
            ]
        )

    @property
    def rewards(self) -> torch.Tensor:
        return torch.tensor([r for g in sorted(self.REWARDS) for r in self.REWARDS[g]])

    def test_the_token_key_merges_groups_that_share_prompt_text(self) -> None:
        # The same batch keyed so that groups 0 and 2 are deliberately one
        # group. If the token key matches this, it merged them.
        merged = group_index_column(
            [
                f"group-{0 if g == 2 else g}"
                for g in sorted(self.TOKENS)
                for _ in range(self.GROUP_SIZE)
            ]
        )
        assert torch.equal(
            _baseline(self.token_key, self.rewards),
            _baseline(merged, self.rewards),
        )

    def test_the_group_id_key_gives_each_group_its_own_baseline(self) -> None:
        group_key = group_index_column(row_group_ids(self.meta))
        per_group = torch.cat(
            [
                _baseline(
                    group_index_column([f"group-{g}"] * self.GROUP_SIZE),
                    torch.tensor(self.REWARDS[g]),
                )
                for g in sorted(self.REWARDS)
            ]
        )
        assert torch.equal(_baseline(group_key, self.rewards), per_group)
        # And that is not what the token key produced.
        assert not torch.equal(
            _baseline(self.token_key, self.rewards),
            _baseline(group_key, self.rewards),
        )

    def _shardwise(self, key_for) -> torch.Tensor:
        """Baselines computed one shard at a time, rejoined in row order."""
        shards = split_meta_by_prompt_group(self.meta, 2)
        assert shards is not None
        rewards = self.rewards
        pieces, start = [], 0
        for shard in shards:
            stop = start + len(shard.sample_ids)
            pieces.append(_baseline(key_for(shard, start, stop), rewards[start:stop]))
            start = stop
        return torch.cat(pieces)

    def test_sharding_is_exact_under_the_group_id_key(self) -> None:
        """Whole-group shards must preserve group baselines."""
        whole = _baseline(group_index_column(row_group_ids(self.meta)), self.rewards)
        shardwise = self._shardwise(
            lambda shard, start, stop: group_index_column(row_group_ids(shard))
        )
        assert torch.equal(shardwise, whole)

    def test_sharding_was_not_exact_under_the_token_key(self) -> None:
        """Groups 0 and 2 fall in different shards, so the merge the token key
        performs on the whole batch cannot happen shard by shard -- which made
        grpo's advantages a function of num_advantage_workers."""
        token_key = self.token_key
        whole = _baseline(token_key, self.rewards)
        shardwise = self._shardwise(lambda shard, start, stop: token_key[start:stop])
        assert not torch.equal(shardwise, whole)


def test_rpc_dataclass_fields_are_classified() -> None:
    """A new field on either RPC dataclass must be a deliberate choice.

    assert_metadata_only cannot tell a heavy list[int] of token ids from a short
    list of metadata, so FORBIDDEN_RPC_KEYS only covers the names it knows.
    Pinning the inventory makes a new field fail here until someone decides
    whether it is light enough to cross the wire.
    """
    assert {f.name for f in fields(AdvantageRequest)} == {
        "meta",
        # A bare step number, not a payload: the stage writes the training
        # dump and has no other way to learn which step it is writing.
        "train_step",
        # A single bool: whether this call ran the policy-logprob pass.
        "policy_logprobs_required",
    }
    assert {f.name for f in fields(AdvantageOutcome)} == {
        "meta",
        "has_valid_training_tokens",
        "num_mask_sample_filtered",
        # Already reduced to a handful of floats, not the reward tensors.
        "reward_partial",
        "advantage_partial",
        "seq_logprob_error_metrics",
        # A few per-reason masked-row counts, not the masks themselves.
        "sample_mask_metrics",
        # OPD's moments, as this call's contribution rather than a total.
        "opd_stat_sum",
        "opd_stat_sumsq",
        "opd_stat_count",
        "opd_gap_sum",
        # A duration and a receipt, not the rows: the dump itself went to
        # disk shard-side.
        "train_data_dump_s",
        "train_data_dump_receipt",
        # One scalar per row as plain lists (rewards, mask flags, generated
        # tokens, turns, sequence length, group index), never per-token data:
        # the step's percentiles and per-group stats need the rows.
        "masking_stats",
        "rollout_stats",
    }


# ── The pool against the in-process path ─────────────────────────────────
#
# Everything above tests the stage's boundary in isolation. These drive the
# controller's own _advantage_stage so the sharded pool and the in-process
# path are compared on the one thing that matters: identical advantages,
# metrics and writeback. A split that cut a prompt group in half passes every
# test above.

NUM_GROUPS, GROUP_SIZE, SEQ = 6, 4, 5


class _RowStore:
    """In-memory DataPlane keyed by sample id, so shards read and write their own rows."""

    def __init__(self, rows: dict[str, dict[str, torch.Tensor]]) -> None:
        self.rows = rows

    def get_samples(self, *, sample_ids, select_fields, **kwargs) -> TensorDict:
        return TensorDict(
            {
                name: torch.stack([self.rows[sid][name] for sid in sample_ids])
                for name in select_fields
            },
            batch_size=[len(sample_ids)],
        )

    def put_samples(self, *, sample_ids, fields, **kwargs) -> None:
        for row, sid in enumerate(sample_ids):
            for name in fields.keys():
                self.rows.setdefault(sid, {})[name] = fields[name][row].clone()


def _rows() -> dict[str, dict[str, torch.Tensor]]:
    """One distinct prompt group per NUM_GROUPS, with varied rewards.

    Rewards have to vary inside a group and across groups, or a mis-cut shard
    would still produce the same baseline and the comparison would pass.
    """
    gen = torch.Generator().manual_seed(0)
    rows: dict[str, dict[str, torch.Tensor]] = {}
    for group in range(NUM_GROUPS):
        for member in range(GROUP_SIZE):
            rows[f"s{group * GROUP_SIZE + member}"] = {
                "total_reward": torch.rand((), generator=gen).round(),
                "token_mask": torch.ones(SEQ),
                "sample_mask": torch.tensor(1.0),
                "mask_sample": torch.tensor(False),
                "truncated": torch.tensor(False),
                "prev_logprobs": -torch.rand(SEQ, generator=gen),
                "generation_logprobs": -torch.rand(SEQ, generator=gen),
                "teacher_reference_logprobs": -torch.rand(SEQ, generator=gen),
                # Only the training dump reads these three.
                "input_ids": torch.arange(SEQ) + 100 * group + member,
                "input_lengths": torch.tensor(SEQ),
                "prompt_ids_for_adv": torch.tensor([group, member]),
            }
    return rows


def _pool_meta() -> KVBatchMeta:
    """NUM_GROUPS contiguous whole groups, each tagged with its own group id."""
    return KVBatchMeta(
        partition_id="rollout_data",
        task_name="train",
        sample_ids=[f"s{i}" for i in range(NUM_GROUPS * GROUP_SIZE)],
        fields=["total_reward"],
        tags=[
            {"weight_version": 0, GROUP_ID_TAG: f"group-{i // GROUP_SIZE}"}
            for i in range(NUM_GROUPS * GROUP_SIZE)
        ],
    )


@pytest.mark.parametrize("scaling", [False, True])
def test_gdpo_discovers_components_and_matches_legacy(scaling: bool) -> None:
    rows = _rows()
    for i, row in enumerate(rows.values()):
        row["reward/a"] = torch.tensor(float(i % 3))
        row["reward/b"] = torch.tensor(float(i % 4) / 3)
        row["total_reward"] = row["reward/a"] + row["reward/b"]
    store = _RowStore(rows)
    algo = GRPOConfig(
        seq_logprob_error_threshold=None,
        adv_estimator=AdvEstimatorConfig(
            name="gdpo", reward_weights={"a": 0.5, "b": 2.0}
        ),
        reward_scaling=RewardScalingConfig(
            enabled=scaling,
            source_min=0.0,
            source_max=1.0,
            target_min=-1.0,
            target_max=1.0,
        ),
    )
    estimator = GDPOAdvantageEstimator(algo.adv_estimator, ClippedPGLossConfig())
    meta = _pool_meta().with_fields(["reward/b", "reward/a"])
    batch = {
        key: torch.stack([row[key] for row in rows.values()])
        for key in ("total_reward", "reward/a", "reward/b")
    }
    if scaling:
        batch = {key: value.clamp(0, 1) * 2 - 1 for key, value in batch.items()}
    expected = estimator.compute_advantage(
        prompt_ids=torch.arange(NUM_GROUPS).repeat_interleave(GROUP_SIZE).unsqueeze(-1),
        rewards=batch["total_reward"],
        mask=torch.ones(NUM_GROUPS * GROUP_SIZE, SEQ),
        repeated_batch=batch,
        valid_mask=torch.ones(NUM_GROUPS * GROUP_SIZE),
    )
    computer = AdvantageComputer(
        store,
        config=_config(algo=algo, shardable=False),
        advantage_estimator=estimator,
    )
    asyncio.run(computer.run(AdvantageRequest(meta=meta)))
    actual = torch.stack([row["advantages"] for row in rows.values()])
    torch.testing.assert_close(actual, expected)
    assert rows["s2"]["reward/a"].item() == 2.0


def test_gdpo_rejects_a_single_reward_payload() -> None:
    algo = GRPOConfig(
        seq_logprob_error_threshold=None,
        adv_estimator=AdvEstimatorConfig(name="gdpo"),
    )
    computer = AdvantageComputer(
        _RowStore(_rows()),
        config=_config(algo=algo, shardable=False),
        advantage_estimator=GDPOAdvantageEstimator(
            algo.adv_estimator, ClippedPGLossConfig()
        ),
    )
    with pytest.raises(ValueError, match="multiple reward/<name> columns"):
        asyncio.run(computer.run(AdvantageRequest(meta=_pool_meta())))


class _InlineActor:
    """Stands in for an AdvantageActor handle: ``run.remote`` returns an awaitable.

    Runs the computer in this process rather than mocking it, so the shard
    really does read and write its own rows through the shared store.
    """

    def __init__(self, computer: AdvantageComputer, *, fail: bool = False) -> None:
        self.calls: list[int] = []

        async def _run(request: AdvantageRequest) -> AdvantageOutcome:
            self.calls.append(len(request.meta.sample_ids))
            if fail:
                raise RuntimeError("actor died")
            # The real boundary is Ray, which these tests bypass; assert the
            # metadata-only contract here so bypassing it proves nothing less.
            assert_metadata_only(request)
            outcome = await computer.run(request)
            assert_metadata_only(outcome)
            return outcome

        self.run = SimpleNamespace(remote=_run)
        self.dump_row_outputs = SimpleNamespace(remote=computer.dump_row_outputs)
        self.computer = computer


def _controller(
    estimator_name: str,
    num_actors: int,
    store: _RowStore,
    *,
    fail: bool = False,
    dump_dir: str | None = None,
    opd_full_enabled: bool = False,
    seq_logprob_error_threshold: float | None = None,
    reward_scaling: RewardScalingConfig | None = None,
    reward_shaping: RewardShapingConfig | None = None,
    stage_config: AdvantageStageConfig | None = None,
    group_token_mean: bool = False,
    loss_config: ClippedPGLossConfig | None = None,
):
    """Build the controller stub _advantage_stage needs, and nothing more.

    Every attribute assigned here is one the stage path actually reads -- the
    set is enumerated from the source rather than guessed, because the two
    previous versions of these stubs each shipped missing one.
    """
    algo = (
        stage_config.algo
        if stage_config is not None
        else GRPOConfig(
            num_generations_per_prompt=GROUP_SIZE,
            adv_estimator=AdvEstimatorConfig(name=estimator_name),
            seq_logprob_error_threshold=seq_logprob_error_threshold,
            **({} if reward_scaling is None else {"reward_scaling": reward_scaling}),
            **({} if reward_shaping is None else {"reward_shaping": reward_shaping}),
        )
    )
    is_opd = estimator_name == "opd"
    estimator = create_advantage_estimator(
        algo.adv_estimator,
        loss_config or ClippedPGLossConfig(reference_policy_kl_penalty=0.0),
    )
    config = AdvantageStageConfig(
        advantage=AdvantageConfig(),
        algo=algo,
        is_ppo=False,
        policy_logprobs_required=is_opd,
        reference_logprobs_required=False,
        teacher_logprobs_required=is_opd,
        opd_full_enabled=opd_full_enabled,
        message_level_advantage_penalties_enabled=False,
        shardable=not estimator.requires_global_batch,
        objective_reduction=make_objective_reduction(
            "group_token_mean" if group_token_mean else "global_token_mean"
        ),
        train_data_dump_dir=dump_dir,
        # The controller below merges JSONL parts, so the computers write JSONL.
        debug_writer=DebugWriterConfig(target="json"),
    )
    if stage_config is not None:
        config = stage_config
    ctrl = object.__new__(SingleControllerActor.__ray_metadata__.modified_class)
    ctrl._advantage_estimator = estimator
    ctrl._advantage_stage_config = config
    ctrl._advantage_computer = AdvantageComputer(
        store, config=config, advantage_estimator=estimator
    )
    ctrl._train_data_dump = JsonDebugWriter(dump_dir) if dump_dir is not None else None
    ctrl._timer = Timer()
    ctrl._train_data_dump_receipts = []
    ctrl._loss_fn = SimpleNamespace(
        row_output_kinds={"curr_logprobs": "token", "seq_logprob_error": "sample"}
    )
    ctrl._train_steps = 0
    ctrl._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()
    ctrl._advantage_actors = [
        _InlineActor(
            AdvantageComputer(
                store,
                config=config,
                advantage_estimator=estimator,
                # Distinct per actor, as create_advantage_actors assigns them:
                # one shared id would have the shards overwrite each other.
                shard_id=str(index),
            ),
            fail=fail,
        )
        for index in range(num_actors)
    ]
    ctrl._available_advantage_actors = asyncio.Queue()
    for actor in ctrl._advantage_actors:
        ctrl._available_advantage_actors.put_nowait(actor)
    ctrl._opd_stat_sum = ctrl._opd_stat_sumsq = 0.0
    ctrl._opd_stat_count = 0
    ctrl._opd_gap_sum = 0.0
    ctrl._masking_stats_acc = new_masking_stats_accumulator()
    ctrl._rollout_stats_acc = new_rollout_stats_accumulator()
    ctrl._step_log_dict = {
        "reward_partials": [],
        "advantage_partials": [],
        "num_mask_sample_filtered": [],
        "seq_logprob_error_metrics": [],
    }
    return ctrl


def _run(estimator_name: str, num_actors: int):
    """Drive one advantage stage and return everything the step close reads."""
    store = _RowStore(_rows())
    ctrl = _controller(estimator_name, num_actors, store)
    _, has_valid = asyncio.run(ctrl._advantage_stage(_pool_meta()))
    advantages = torch.stack(
        [store.rows[f"s{i}"]["advantages"] for i in range(NUM_GROUPS * GROUP_SIZE)]
    )
    metrics = reduce_advantage_pump_metrics(
        reward_partials=ctrl._step_log_dict["reward_partials"],
        advantage_partials=ctrl._step_log_dict["advantage_partials"],
        sequence_lengths=[],
        num_mask_sample_filtered=ctrl._step_log_dict["num_mask_sample_filtered"],
        # opd turns these on; they reduce count-weighted across calls, so a
        # shard that got them wrong would only show up here.
        seq_logprob_error_metrics=ctrl._step_log_dict["seq_logprob_error_metrics"],
    )
    opd = (ctrl._opd_stat_sum, ctrl._opd_stat_sumsq, ctrl._opd_stat_count)
    stats = (
        reduce_masking_stats(ctrl._masking_stats_acc),
        reduce_rollout_stats(ctrl._rollout_stats_acc),
    )
    return ctrl, advantages, metrics, has_valid, opd, stats


@pytest.mark.parametrize("estimator_name", ["grpo", "opd"])
def test_sharded_pool_matches_in_process(estimator_name: str) -> None:
    """num_advantage_workers=3 must write and log what the in-process path does.

    Exactly, for every row -- these estimators need only intact prompt groups,
    and nothing else in this file checks it end to end. It holds for groups
    that share prompt text too, now that the baseline keys on GROUP_ID_TAG
    rather than on the prompt tokens.
    """
    _, adv_local, metrics_local, valid_local, opd_local, stats_local = _run(
        estimator_name, 0
    )
    ctrl, adv_pool, metrics_pool, valid_pool, opd_pool, stats_pool = _run(
        estimator_name, 3
    )
    # 6 groups over 3 actors: every actor got exactly 2 whole groups.
    assert [actor.calls for actor in ctrl._advantage_actors] == [[8], [8], [8]]
    torch.testing.assert_close(adv_pool, adv_local)
    assert metrics_pool == pytest.approx(metrics_local)
    assert valid_pool == valid_local
    assert opd_pool == pytest.approx(opd_local)
    # Each shard numbers its groups from 0; the controller must re-base them.
    assert stats_pool[1]["groups/count"] == NUM_GROUPS
    assert stats_pool[0]["masking/groups"] == NUM_GROUPS
    assert stats_pool[0] == pytest.approx(stats_local[0])
    assert stats_pool[1] == pytest.approx(stats_local[1])


def test_opd_global_baseline_pool_matches_full_batch() -> None:
    """A global baseline must use the whole batch even with multiple actors."""
    master_config = SimpleNamespace(
        grpo=GRPOConfig(
            num_prompts_per_step=NUM_GROUPS,
            num_generations_per_prompt=GROUP_SIZE,
            adv_estimator=AdvEstimatorConfig(name="opd", subtract_global_baseline=True),
        ),
        ppo=None,
        loss_fn=ClippedPGLossConfig(reference_policy_kl_penalty=0.0),
        on_policy_distillation=OnPolicyDistillationConfig(enabled=True),
        policy={"generation": {"top_k": None, "top_p": 1.0}},
        logger=LoggerConfig(log_dir="/tmp/test-logs"),
        async_rl=SimpleNamespace(
            log_full_train_data=False, debug_writer=DebugWriterConfig()
        ),
        token_capture=TokenCaptureConfig(),
    )
    config = AdvantageStageConfig.from_master_config(master_config)
    gaps = torch.tensor([1.0, 3.0, 5.0, 9.0, 11.0, 13.0]).repeat_interleave(GROUP_SIZE)
    expected = gaps - 7.0
    for num_actors in (0, 1, 2):
        rows = _rows()
        for i, row in enumerate(rows.values()):
            row["token_mask"] = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0])
            row["teacher_reference_logprobs"] = torch.full((SEQ,), -1.0)
            row["prev_logprobs"] = torch.full((SEQ,), -1.0 - gaps[i].item())
            row["generation_logprobs"] = row["prev_logprobs"].clone()
        store = _RowStore(rows)
        ctrl = _controller("opd", num_actors, store, stage_config=config)
        asyncio.run(ctrl._advantage_stage(_pool_meta()))
        advantages = torch.stack(
            [store.rows[f"s{i}"]["advantages"][1] for i in range(len(rows))]
        )
        torch.testing.assert_close(advantages, expected)


@pytest.mark.parametrize("estimator_name", ["grpo", "gdpo"])
@pytest.mark.parametrize("num_actors", [0, 3])
def test_reward_side_kl_reaches_the_stage_exactly_once(
    estimator_name: str, num_actors: int
) -> None:
    """The stage must forward both logprobs to GRPO and GDPO and preserve sharding rules."""
    kl_coef = 0.2
    results: dict[tuple[bool, float], torch.Tensor] = {}
    for use_kl_in_reward, coef in ((False, 0.0), (True, 0.0), (True, kl_coef)):
        loss_config = ClippedPGLossConfig(
            use_kl_in_reward=use_kl_in_reward, reference_policy_kl_penalty=coef
        )
        master_config = SimpleNamespace(
            grpo=GRPOConfig(
                num_prompts_per_step=NUM_GROUPS,
                num_generations_per_prompt=GROUP_SIZE,
                adv_estimator=AdvEstimatorConfig(name=estimator_name),
            ),
            ppo=None,
            loss_fn=loss_config,
            on_policy_distillation=None,
            policy={"generation": {"top_k": None, "top_p": 1.0}},
            logger=LoggerConfig(log_dir="/tmp/test-logs"),
            async_rl=SimpleNamespace(
                log_full_train_data=False, debug_writer=DebugWriterConfig()
            ),
            token_capture=TokenCaptureConfig(),
        )
        config = AdvantageStageConfig.from_master_config(master_config)
        assert config.policy_logprobs_required
        assert config.reference_logprobs_required == (coef > 0)
        assert config.shardable == (estimator_name == "grpo")
        if estimator_name == "gdpo":
            config = replace(
                config,
                advantage=AdvantageConfig(
                    repeated_batch_fields=["reward/correctness", "reward/format"]
                ),
            )
        rows = _rows()
        for idx, row in enumerate(rows.values()):
            row["token_mask"] = torch.tensor([0.0, 1.0, 1.0, 1.0, 0.0])
            row["reference_policy_logprobs"] = row["prev_logprobs"] - 0.5
            row["reward/correctness"] = row["total_reward"]
            row["reward/format"] = torch.tensor(float(idx % 3))
        store = _RowStore(rows)
        ctrl = _controller(
            estimator_name,
            num_actors,
            store,
            stage_config=config,
            loss_config=loss_config,
        )
        asyncio.run(ctrl._advantage_stage(_pool_meta()))
        if num_actors:
            expected_calls = [8, 8, 8] if estimator_name == "grpo" else [24]
            assert [
                call for actor in ctrl._advantage_actors for call in actor.calls
            ] == expected_calls
        results[(use_kl_in_reward, coef)] = torch.stack(
            [store.rows[f"s{i}"]["advantages"] for i in range(len(rows))]
        )

    torch.testing.assert_close(results[(True, 0.0)], results[(False, 0.0)])
    policy = torch.stack([row["prev_logprobs"] for row in _rows().values()])
    kl = torch.exp(torch.tensor(-0.5)) - 1 + 0.5  # k3 for logr = ref - policy = -0.5
    token_mask = torch.tensor([0.0, 1.0, 1.0, 1.0, 0.0]).expand_as(policy)
    penalty = (kl_coef * kl * token_mask).expand_as(policy)
    assert penalty.abs().sum() > 0
    torch.testing.assert_close(results[(True, 0.0)] - results[(True, kl_coef)], penalty)


def test_reward_side_kl_zero_coef_skips_logprobs_under_force_on_policy() -> None:
    """A zero KL coefficient must not force logprob fetches when force_on_policy_ratio is on."""
    loss_config = ClippedPGLossConfig(
        use_kl_in_reward=True,
        reference_policy_kl_penalty=0.0,
        force_on_policy_ratio=True,
    )
    master_config = SimpleNamespace(
        grpo=GRPOConfig(
            num_prompts_per_step=NUM_GROUPS,
            num_generations_per_prompt=GROUP_SIZE,
            adv_estimator=AdvEstimatorConfig(name="grpo"),
            seq_logprob_error_threshold=None,
        ),
        ppo=None,
        loss_fn=loss_config,
        on_policy_distillation=None,
        policy={"generation": {"top_k": None, "top_p": 1.0}},
        logger=LoggerConfig(log_dir="/tmp/test-logs"),
        async_rl=SimpleNamespace(
            log_full_train_data=False, debug_writer=DebugWriterConfig()
        ),
        token_capture=TokenCaptureConfig(),
    )
    config = AdvantageStageConfig.from_master_config(master_config)
    assert not config.policy_logprobs_required
    assert not config.reference_logprobs_required
    rows = _rows()
    for row in rows.values():
        row.pop("prev_logprobs")
    store = _RowStore(rows)
    ctrl = _controller("grpo", 0, store, stage_config=config, loss_config=loss_config)
    asyncio.run(ctrl._advantage_stage(_pool_meta()))
    assert all("advantages" in row for row in store.rows.values())


@pytest.mark.parametrize("normalize_advantages", [False, True])
def test_ppo_pool_preserves_advantages_and_returns(normalize_advantages: bool) -> None:
    """Only unnormalized GAE may split; both modes must preserve the answers."""
    master_config = SimpleNamespace(
        grpo=None,
        ppo=PPOConfig(
            num_prompts_per_step=NUM_GROUPS,
            num_generations_per_prompt=GROUP_SIZE,
            adv_estimator=GAEConfig(normalize_advantages=normalize_advantages),
        ),
        loss_fn=ClippedPGLossConfig(reference_policy_kl_penalty=0.0),
        on_policy_distillation=None,
        policy={"generation": {"top_k": None, "top_p": 1.0}},
        logger=LoggerConfig(log_dir="/tmp/test-logs"),
        async_rl=SimpleNamespace(
            log_full_train_data=False, debug_writer=DebugWriterConfig()
        ),
        token_capture=TokenCaptureConfig(),
    )
    config = AdvantageStageConfig.from_master_config(master_config)
    rewards = torch.arange(NUM_GROUPS * GROUP_SIZE, dtype=torch.float32)
    expected = (
        (rewards - rewards.mean()) / rewards.std() if normalize_advantages else rewards
    )
    for num_actors in (0, 2):
        rows = _rows()
        for i, row in enumerate(rows.values()):
            row["total_reward"] = rewards[i]
            row["values"] = torch.zeros(SEQ)
            row["token_mask"] = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0])
        store = _RowStore(rows)
        ctrl = _controller("gae", num_actors, store, stage_config=config)
        asyncio.run(ctrl._advantage_stage(_pool_meta()))
        advantages = torch.stack(
            [store.rows[f"s{i}"]["advantages"][1] for i in range(len(rows))]
        )
        returns = torch.stack(
            [store.rows[f"s{i}"]["returns"][1] for i in range(len(rows))]
        )
        torch.testing.assert_close(advantages, expected)
        torch.testing.assert_close(returns, rewards)
        if num_actors:
            expected_calls = [24] if normalize_advantages else [12, 12]
            assert [
                call for actor in ctrl._advantage_actors for call in actor.calls
            ] == expected_calls


@pytest.mark.parametrize("full_vocab", [False, True])
@pytest.mark.parametrize("tokenless_sample", [False, True])
def test_opd_normalization_gap_and_tokenless_rows_match_across_shards(
    full_vocab: bool, tokenless_sample: bool
) -> None:
    results = []
    total_rows = NUM_GROUPS * GROUP_SIZE
    for num_actors in (0, 3):
        rows = _rows()
        for row in rows.values():
            row["generation_logprobs"] = row["prev_logprobs"] + math.log(2.5)
        if tokenless_sample:
            rows["s0"]["token_mask"][1:] = 0
        store = _RowStore(rows)
        ctrl = _controller(
            "opd",
            num_actors,
            store,
            opd_full_enabled=full_vocab,
            seq_logprob_error_threshold=2.0,
        )
        _, has_valid = asyncio.run(ctrl._advantage_stage(_pool_meta()))
        masks = torch.stack(
            [store.rows[f"s{i}"]["sample_mask"] for i in range(total_rows)]
        )
        advantages = torch.stack(
            [store.rows[f"s{i}"]["advantages"] for i in range(total_rows)]
        )
        metrics = reduce_advantage_pump_metrics(
            **ctrl._step_log_dict, sequence_lengths=[]
        )
        expected_rows = total_rows - int(tokenless_sample) if full_vocab else 0
        assert has_valid == full_vocab
        assert masks.sum() == expected_rows
        assert ctrl._opd_stat_count == expected_rows * SEQ
        if full_vocab:
            assert metrics["max_seq_mult_prob_error"] == pytest.approx(2.5)
            assert metrics["num_masked_seqs_by_logprob_error"] == 0
        results.append(
            (masks, advantages, metrics, ctrl._opd_stat_sum, ctrl._opd_gap_sum)
        )
    for local, sharded in zip(*results):
        if isinstance(local, torch.Tensor):
            torch.testing.assert_close(local, sharded)
        else:
            assert local == pytest.approx(sharded)


def test_group_token_mean_weights_use_complete_groups_and_final_masks() -> None:
    rows = _rows()
    rows["s0"]["mask_sample"] = torch.tensor(True)
    rows["s1"]["token_mask"][2:] = 0
    # The last group has no surviving response and must carry no group mass.
    for index in range((NUM_GROUPS - 1) * GROUP_SIZE, NUM_GROUPS * GROUP_SIZE):
        rows[f"s{index}"]["sample_mask"] = torch.tensor(0.0)
    store = _RowStore(rows)
    ctrl = _controller("grpo", 3, store, group_token_mean=True)
    asyncio.run(ctrl._advantage_stage(_pool_meta()))
    assert rows["s0"]["sample_mask"].item() == 0.0  # mask_sample reached the row
    for group in range(NUM_GROUPS):
        siblings = [
            rows[f"s{group * GROUP_SIZE + member}"] for member in range(GROUP_SIZE)
        ]
        total_tokens = sum(
            row["token_mask"][1:].sum() * row["sample_mask"] for row in siblings
        )
        expected = 1.0 / total_tokens if total_tokens > 0 else 0.0
        for row in siblings:
            assert row[GROUP_TOKEN_MEAN_WEIGHT].item() == pytest.approx(float(expected))
            assert row[GROUP_TOKEN_MEAN_WEIGHT].dtype == torch.float32

    incomplete = _pool_meta()
    incomplete.sample_ids.pop()
    incomplete.tags.pop()
    with pytest.raises(ValueError, match="incomplete group"):
        asyncio.run(ctrl._advantage_stage(incomplete))


@pytest.mark.parametrize("num_actors", [0, 3])
def test_training_dump_is_complete_however_the_stage_was_split(
    tmp_path: Path, num_actors: int
) -> None:
    """Sharding must not cost the dump a row, a column, or an index.

    The pool writes one part file per shard and the controller merges them,
    so this is the only place that proves the published step is the whole
    cohort exactly once -- a shared part path would silently drop rows.
    """
    store = _RowStore(_rows())
    ctrl = _controller("grpo", num_actors, store, dump_dir=str(tmp_path))
    asyncio.run(ctrl._advantage_stage(_pool_meta()))
    # The stage writes in the background; the controller flushes before merging.
    for computer in [ctrl._advantage_computer] + [
        actor.computer for actor in ctrl._advantage_actors
    ]:
        computer.flush_train_data_dump()
    ctrl._train_data_dump.finish_step(0, ctrl._train_data_dump_receipts)

    rows = [
        json.loads(line)
        for line in (tmp_path / "train_data_step1.jsonl").read_text().splitlines()
    ]
    total = NUM_GROUPS * GROUP_SIZE
    assert [row["idx"] for row in rows] == list(range(total))
    assert sorted(row["sample_id"][0] for row in rows) == sorted(
        f"s{i}" for i in range(total)
    )
    # Every shard's rows carry the advantages that shard actually wrote back.
    for row in rows:
        torch.testing.assert_close(
            torch.tensor(row["advantages"][0]),
            store.rows[row["sample_id"][0]]["advantages"],
        )
    assert not list(tmp_path.glob("*.part-*"))
    # The serialization is timed wherever it ran, and reported back as a
    # number so the controller's metric survives the move onto the pool.
    assert len(ctrl._timer.get_elapsed("train_data_dump")) == max(num_actors, 1)


@pytest.mark.parametrize("trained", [True, False])
@pytest.mark.parametrize("num_actors", [0, 3])
def test_training_dump_adds_each_rows_loss_outputs_after_training(
    tmp_path: Path, num_actors: int, trained: bool
) -> None:
    """Rows are dumped before training; their training-forward outputs join them after.

    A chunk consumed without a training forward has no outputs to add, so its
    rows get an empty per-token column and a null per-sample value instead of
    a failed read.
    """
    store = _RowStore(_rows())
    ctrl = _controller("grpo", num_actors, store, dump_dir=str(tmp_path))
    asyncio.run(ctrl._advantage_stage(_pool_meta()))
    untrained = set() if trained else set(_pool_meta().sample_ids)
    if trained:
        # What the policy workers write back after the step trains.
        for sid, row in store.rows.items():
            row["curr_logprobs"] = -torch.arange(SEQ, dtype=torch.float32) - int(
                sid[1:]
            )
            row["seq_logprob_error"] = torch.tensor(1.5 + int(sid[1:]))
    late_receipts = asyncio.run(ctrl._dump_row_outputs(untrained))
    computers = [ctrl._advantage_computer] + [
        actor.computer for actor in ctrl._advantage_actors
    ]
    for computer in computers:
        computer.flush_train_data_dump()
    ctrl._train_data_dump.finish_step(0, ctrl._train_data_dump_receipts, late_receipts)

    rows = [
        json.loads(line)
        for line in (tmp_path / "train_data_step1.jsonl").read_text().splitlines()
    ]
    assert len(rows) == NUM_GROUPS * GROUP_SIZE
    for row in rows:
        if not trained:
            assert row["curr_logprobs"] == [[]]
            assert row["seq_logprob_error"] == [None]
            continue
        stored = store.rows[row["sample_id"][0]]
        torch.testing.assert_close(
            torch.tensor(row["curr_logprobs"][0]), stored["curr_logprobs"]
        )
        assert row["seq_logprob_error"] == [stored["seq_logprob_error"].item()]
    # A second call has nothing left to add: the rows were handed over once.
    assert asyncio.run(ctrl._dump_row_outputs(set())) == []


def _half(meta, first: bool):
    cut = NUM_GROUPS // 2 * GROUP_SIZE
    sl = slice(0, cut) if first else slice(cut, None)
    return replace(meta, sample_ids=meta.sample_ids[sl], tags=meta.tags[sl])


@pytest.mark.parametrize("num_actors", [0, 3])
def test_one_step_mixes_trained_and_untrained_chunks(
    tmp_path: Path, num_actors: int
) -> None:
    """Two chunks in one step: the trained one gets its logprobs, the other an empty column."""
    store = _RowStore(_rows())
    ctrl = _controller("grpo", num_actors, store, dump_dir=str(tmp_path))
    trained, untrained = _half(_pool_meta(), True), _half(_pool_meta(), False)
    asyncio.run(ctrl._advantage_stage(trained))
    asyncio.run(ctrl._advantage_stage(untrained))
    for sid in trained.sample_ids:
        store.rows[sid]["curr_logprobs"] = -torch.arange(
            SEQ, dtype=torch.float32
        ) - int(sid[1:])
        store.rows[sid]["seq_logprob_error"] = torch.tensor(1.5 + int(sid[1:]))
    late = asyncio.run(ctrl._dump_row_outputs(set(untrained.sample_ids)))
    for computer in [ctrl._advantage_computer] + [
        a.computer for a in ctrl._advantage_actors
    ]:
        computer.flush_train_data_dump()
    ctrl._train_data_dump.finish_step(0, ctrl._train_data_dump_receipts, late)

    rows = [
        json.loads(line)
        for line in (tmp_path / "train_data_step1.jsonl").read_text().splitlines()
    ]
    assert len(rows) == NUM_GROUPS * GROUP_SIZE
    for row in rows:
        sid = row["sample_id"][0]
        if sid in untrained.sample_ids:
            assert row["curr_logprobs"] == [[]]
            assert row["seq_logprob_error"] == [None]
        else:
            torch.testing.assert_close(
                torch.tensor(row["curr_logprobs"][0]), store.rows[sid]["curr_logprobs"]
            )
            assert row["seq_logprob_error"] == [1.5 + int(sid[1:])]


class _JaggedRowStore(_RowStore):
    """A store that returns the sequence columns jagged, as the data plane does for mixed lengths."""

    def get_samples(self, *, sample_ids, select_fields, **kwargs) -> TensorDict:
        data = super().get_samples(
            sample_ids=sample_ids, select_fields=select_fields, **kwargs
        )
        lengths = [int(self.rows[sid]["input_lengths"]) for sid in sample_ids]
        for name in ("input_ids", "generation_logprobs", "prev_logprobs"):
            if name not in data.keys():
                continue
            data[name] = torch.nested.as_nested_tensor(
                [data[name][i, :n] for i, n in enumerate(lengths)],
                layout=torch.jagged,
            )
        return data


@pytest.mark.parametrize("estimator_name", ["grpo", "opd"])
def test_training_dump_takes_jagged_columns_without_padding(
    tmp_path: Path, estimator_name: str
) -> None:
    """The chunk carries the jagged columns as fetched, and the dump rows match them.

    ``opd`` needs the policy logprobs, so only it puts ``prev_logprobs`` in the dump.
    """
    rows = _rows()
    lengths = {sid: SEQ - (i % 3) for i, sid in enumerate(rows)}
    for sid, length in lengths.items():
        rows[sid]["input_lengths"] = torch.tensor(length)
    store = _JaggedRowStore(rows)
    ctrl = _controller(estimator_name, 0, store, dump_dir=str(tmp_path))
    writer = ctrl._advantage_computer._train_data_dump
    with patch.object(writer, "add_chunk", wraps=writer.add_chunk) as add_chunk:
        asyncio.run(ctrl._advantage_stage(_pool_meta()))
    ctrl._advantage_computer.flush_train_data_dump()
    ctrl._train_data_dump.finish_step(0, ctrl._train_data_dump_receipts)

    chunk = add_chunk.call_args.args[0]
    source_column = {
        "token_ids": "input_ids",
        "generation_logprobs": "generation_logprobs",
        "prev_logprobs": "prev_logprobs",
    }
    expected_columns = ["token_ids", "generation_logprobs"] + (
        ["prev_logprobs"] if estimator_name == "opd" else []
    )
    for column in expected_columns:
        assert chunk.sequences[column].is_nested
    dumped = [
        json.loads(line)
        for line in (tmp_path / "train_data_step1.jsonl").read_text().splitlines()
    ]
    assert len(dumped) == len(rows)
    for row in dumped:
        sid = row["sample_id"][0]
        for column in expected_columns:
            source = rows[sid][source_column[column]]
            assert row[column][0] == source[: lengths[sid]].tolist()


def _rows_with_response_lengths(
    lengths: Sequence[int],
) -> dict[str, dict[str, torch.Tensor]]:
    """``_rows`` with a per-row token_mask of ``lengths[i]`` ones, then zeros.

    The stock fixture masks every token of every row, so a length-dependent
    penalty would be the same constant for every row, cancel in the group
    baseline, and leave the advantages untouched -- the test would pass whether
    or not the shaping ran. Varying the length is what makes it observable.
    """
    rows = _rows()
    for index, length in enumerate(lengths):
        mask = torch.zeros(SEQ)
        mask[:length] = 1.0
        rows[f"s{index}"]["token_mask"] = mask
    return rows


def _run_with_shaping(
    reward_shaping: RewardShapingConfig | None,
    num_actors: int,
    lengths: Sequence[int] | None = None,
    scaling: RewardScalingConfig | None = None,
) -> tuple[_RowStore, torch.Tensor, dict[str, float]]:
    """One advantage stage under a reward_shaping block, local or sharded."""
    store = _RowStore(
        _rows() if lengths is None else _rows_with_response_lengths(lengths)
    )
    ctrl = _controller(
        "grpo",
        num_actors,
        store,
        reward_shaping=reward_shaping,
        reward_scaling=scaling,
    )
    asyncio.run(ctrl._advantage_stage(_pool_meta()))
    advantages = torch.stack(
        [store.rows[f"s{i}"]["advantages"] for i in range(NUM_GROUPS * GROUP_SIZE)]
    )
    metrics = reduce_advantage_pump_metrics(
        reward_partials=ctrl._step_log_dict["reward_partials"],
        advantage_partials=ctrl._step_log_dict["advantage_partials"],
        sequence_lengths=[],
        num_mask_sample_filtered=ctrl._step_log_dict["num_mask_sample_filtered"],
        seq_logprob_error_metrics=ctrl._step_log_dict["seq_logprob_error_metrics"],
    )
    return store, advantages, metrics


def test_reward_shaping_length_agrees_on_v1_and_v2() -> None:
    """v1 counts generated assistant tokens; v2 passes token_mask.sum(-1). Must agree."""

    def turn(role: str, n: int, generated: bool = False) -> dict:
        extra = {"generation_logprobs": torch.zeros(n)} if generated else {}
        return {"role": role, "content": "", "token_ids": torch.arange(n), **extra}

    # The history assistant turn has no generation_logprobs: only 3 + 2 tokens count.
    log = [turn("user", 4), turn("assistant", 5), turn("assistant", 3, True)]
    log += [turn("user", 2), turn("assistant", 2, True)]
    cfg = RewardShapingConfig(
        enabled=True,
        overlong_buffer_length=2,
        overlong_buffer_penalty=1,
        max_response_length=4,
    )
    # v1 reads the log before the loss-mask helper backfills generation_logprobs.
    v1 = apply_reward_shaping(
        BatchedDataDict({"total_reward": torch.ones(1), "message_log": [log]}), cfg
    )["total_reward"]
    add_grpo_token_loss_masks_and_generation_logprobs([log])
    lengths = torch.cat([m["token_loss_mask"] for m in log]).sum(dim=-1, keepdim=True)
    v2 = apply_reward_shaping(
        BatchedDataDict(
            {"total_reward": torch.ones(1), "response_token_lengths": lengths}
        ),
        cfg,
    )["total_reward"]
    torch.testing.assert_close(v1, torch.tensor([-0.5]))  # 1 - (5 - 2) / 2
    torch.testing.assert_close(v2, v1)


def _run_ppo_stage(store: _RowStore, algo: PPOConfig) -> dict[str, torch.Tensor]:
    """Run the shared advantage stage with PPO's real GAE estimator."""
    computer = AdvantageComputer(
        store,
        config=_config(algo=algo, is_ppo=True, shardable=False),
        advantage_estimator=GeneralizedAdvantageEstimator(
            algo.adv_estimator, ClippedPGLossConfig()
        ),
    )
    asyncio.run(computer.run(AdvantageRequest(meta=_pool_meta())))
    return {
        name: torch.stack(
            [store.rows[f"s{i}"][name] for i in range(NUM_GROUPS * GROUP_SIZE)]
        )
        for name in ("advantages", "returns")
    }


def _ppo_rows(lengths: Sequence[int]) -> dict[str, dict[str, torch.Tensor]]:
    """Give every comparison arm the same response lengths and critic values."""
    rows = _rows_with_response_lengths(lengths)
    generator = torch.Generator().manual_seed(1)
    for row in rows.values():
        row["values"] = torch.rand(SEQ, generator=generator)
    return rows


class TestRewardShaping:
    """DAPO overlong shaping on the SC path, and where it is applied.

    Lengths come from ``token_mask``; see
    test_token_mask_sum_is_the_response_token_length for why that is the same
    number v1 reads off ``response_token_lengths``.
    """

    # expected_response_length = 4 - 2 = 2, penalty = 1 over a 2-token buffer,
    # so a row of length L is penalised by min(-(L - 2) / 2, 0):
    #   L=2 -> 0.0   L=3 -> -0.5   L=4 -> -1.0   L=5 -> -1.5
    DAPO = RewardShapingConfig(
        enabled=True,
        overlong_buffer_length=2,
        overlong_buffer_penalty=1,
        max_response_length=4,
    )
    LENGTHS = [2, 3, 4, 5] * (NUM_GROUPS * GROUP_SIZE // 4)

    def _expected_penalty(self) -> torch.Tensor:
        return torch.tensor(
            [min(-(length - 2) / 2 * 1, 0) for length in self.LENGTHS],
            dtype=torch.float32,
        )

    @pytest.mark.parametrize("scaling_enabled", [False, True])
    def test_ppo_gae_sees_the_shaped_reward(self, scaling_enabled: bool) -> None:
        scaling = RewardScalingConfig(
            enabled=scaling_enabled, target_min=-1.0, target_max=1.0
        )
        on = _run_ppo_stage(
            _RowStore(_ppo_rows(self.LENGTHS)),
            PPOConfig(
                num_generations_per_prompt=GROUP_SIZE,
                reward_scaling=scaling,
                reward_shaping=self.DAPO,
            ),
        )
        pre_rows = _ppo_rows(self.LENGTHS)
        penalty = self._expected_penalty()
        for index in range(NUM_GROUPS * GROUP_SIZE):
            row = pre_rows[f"s{index}"]
            reward = row["total_reward"].float()
            if scaling_enabled:
                reward = 2 * reward - 1
            row["total_reward"] = reward + penalty[index]
        pre = _run_ppo_stage(
            _RowStore(pre_rows), PPOConfig(num_generations_per_prompt=GROUP_SIZE)
        )
        off = _run_ppo_stage(
            _RowStore(_ppo_rows(self.LENGTHS)),
            PPOConfig(num_generations_per_prompt=GROUP_SIZE, reward_scaling=scaling),
        )

        for field in ("advantages", "returns"):
            torch.testing.assert_close(on[field], pre[field])
            assert not torch.allclose(on[field], off[field])

    def test_disabled_leaves_rewards_and_advantages_alone(self) -> None:
        _, advantages, metrics = _run_with_shaping(None, 0, self.LENGTHS)
        _, off_adv, off_metrics = _run_with_shaping(
            RewardShapingConfig(enabled=False, overlong_buffer_length=2),
            0,
            self.LENGTHS,
        )
        torch.testing.assert_close(advantages, off_adv)
        assert metrics[REWARD_KEY] == pytest.approx(off_metrics[REWARD_KEY])

    def test_the_penalty_is_the_dapo_formula_on_the_token_mask_length(self) -> None:
        # The mean reward must move by the mean per-row penalty.
        _, _, unshaped = _run_with_shaping(None, 0, self.LENGTHS)
        _, _, shaped = _run_with_shaping(self.DAPO, 0, self.LENGTHS)
        assert shaped[REWARD_KEY] == pytest.approx(
            unshaped[REWARD_KEY] + float(self._expected_penalty().mean())
        )

    def test_shaping_runs_before_the_baseline(self) -> None:
        # Pre-shaped rewards must reproduce shaping before baseline/std computation.
        _, by_stage, _ = _run_with_shaping(self.DAPO, 0, self.LENGTHS)

        store = _RowStore(_rows_with_response_lengths(self.LENGTHS))
        penalty = self._expected_penalty()
        for index in range(NUM_GROUPS * GROUP_SIZE):
            row = store.rows[f"s{index}"]
            row["total_reward"] = row["total_reward"].float() + penalty[index]
        ctrl = _controller("grpo", 0, store)
        asyncio.run(ctrl._advantage_stage(_pool_meta()))
        pre_shaped = torch.stack(
            [store.rows[f"s{i}"]["advantages"] for i in range(NUM_GROUPS * GROUP_SIZE)]
        )

        torch.testing.assert_close(by_stage, pre_shaped)
        # And the penalty really did move them: it varies within each group, so
        # it cannot cancel in the baseline the way a uniform shift would.
        _, unshaped, _ = _run_with_shaping(None, 0, self.LENGTHS)
        assert not torch.allclose(by_stage, unshaped)

    def test_stop_properly_penalty_scales_truncated_rows(self) -> None:
        # The other, mutually exclusive mode: it short-circuits before the DAPO
        # block and keys on `truncated`, not on length.
        store = _RowStore(_rows())
        for index in range(0, NUM_GROUPS * GROUP_SIZE, 2):
            store.rows[f"s{index}"]["truncated"] = torch.tensor(True)
        ctrl = _controller(
            "grpo",
            0,
            store,
            reward_shaping=RewardShapingConfig(
                enabled=True, stop_properly_penalty_coef=0.0
            ),
        )
        asyncio.run(ctrl._advantage_stage(_pool_meta()))
        metrics = reduce_advantage_pump_metrics(
            reward_partials=ctrl._step_log_dict["reward_partials"],
            advantage_partials=ctrl._step_log_dict["advantage_partials"],
            sequence_lengths=[],
            num_mask_sample_filtered=ctrl._step_log_dict["num_mask_sample_filtered"],
            seq_logprob_error_metrics=ctrl._step_log_dict["seq_logprob_error_metrics"],
        )
        raw = _rows()
        kept = [
            float(raw[f"s{i}"]["total_reward"])
            for i in range(NUM_GROUPS * GROUP_SIZE)
            if i % 2
        ]
        # Truncated rows contribute 0; the rest are unchanged.
        assert metrics[REWARD_KEY] == pytest.approx(
            sum(kept) / (NUM_GROUPS * GROUP_SIZE)
        )

    def test_the_raw_reward_column_is_not_rewritten(self) -> None:
        # The stage shapes its own view. DataPlane keeps the env's reward, so a
        # re-read row is not penalised twice.
        store, _, _ = _run_with_shaping(self.DAPO, 0, self.LENGTHS)
        raw = torch.stack(
            [
                store.rows[f"s{i}"]["total_reward"]
                for i in range(NUM_GROUPS * GROUP_SIZE)
            ]
        )
        expected = _rows_with_response_lengths(self.LENGTHS)
        torch.testing.assert_close(
            raw,
            torch.stack(
                [
                    expected[f"s{i}"]["total_reward"]
                    for i in range(NUM_GROUPS * GROUP_SIZE)
                ]
            ),
        )

    def test_scaling_is_applied_before_shaping(self) -> None:
        # Reversing the scale/shape order changes this mean.
        scaling = RewardScalingConfig(
            enabled=True,
            source_min=0.0,
            source_max=1.0,
            target_min=0.0,
            target_max=10.0,
        )
        _, _, metrics = _run_with_shaping(self.DAPO, 0, self.LENGTHS, scaling)

        raw = torch.stack(
            [
                _rows_with_response_lengths(self.LENGTHS)[f"s{i}"]["total_reward"]
                for i in range(NUM_GROUPS * GROUP_SIZE)
            ]
        ).float()
        penalty = self._expected_penalty()
        scale_then_shape = float((raw * 10.0 + penalty).mean())
        shape_then_scale = float(((raw + penalty).clamp(0.0, 1.0) * 10.0).mean())

        assert scale_then_shape != pytest.approx(shape_then_scale)
        assert metrics[REWARD_KEY] == pytest.approx(scale_then_shape)

    def test_sharding_is_unaffected(self) -> None:
        # Per-row, so it must not make the stage shard-dependent.
        _, adv_local, metrics_local = _run_with_shaping(self.DAPO, 0, self.LENGTHS)
        _, adv_pool, metrics_pool = _run_with_shaping(self.DAPO, 3, self.LENGTHS)
        torch.testing.assert_close(adv_pool, adv_local)
        assert metrics_pool == pytest.approx(metrics_local)


def test_unshardable_estimator_sends_the_whole_batch_to_one_actor() -> None:
    """A pool buys concurrency across calls, never a split, when shardable is False."""
    store = _RowStore(_rows())
    ctrl = _controller("reinforce_plus_plus", 3, store)
    asyncio.run(ctrl._advantage_stage(_pool_meta()))
    assert sorted(len(actor.calls) for actor in ctrl._advantage_actors) == [0, 0, 1]
    assert [call for actor in ctrl._advantage_actors for call in actor.calls] == [
        NUM_GROUPS * GROUP_SIZE
    ]


def _run_with_scaling(
    reward_scaling: RewardScalingConfig | None, num_actors: int
) -> tuple[_RowStore, torch.Tensor, dict[str, float]]:
    """One advantage stage under a reward_scaling block, local or sharded."""
    store = _RowStore(_rows())
    ctrl = _controller("grpo", num_actors, store, reward_scaling=reward_scaling)
    asyncio.run(ctrl._advantage_stage(_pool_meta()))
    advantages = torch.stack(
        [store.rows[f"s{i}"]["advantages"] for i in range(NUM_GROUPS * GROUP_SIZE)]
    )
    metrics = reduce_advantage_pump_metrics(
        reward_partials=ctrl._step_log_dict["reward_partials"],
        advantage_partials=ctrl._step_log_dict["advantage_partials"],
        sequence_lengths=[],
        num_mask_sample_filtered=ctrl._step_log_dict["num_mask_sample_filtered"],
        seq_logprob_error_metrics=ctrl._step_log_dict["seq_logprob_error_metrics"],
    )
    return store, advantages, metrics


class TestRewardScaling:
    """Reward scaling on the stage path, and where it is applied.

    ``_rows`` rewards are 0/1 and GRPO normalizes by the group std, so an
    affine remap leaves the advantages untouched and a test written on, say,
    target_min=-1 would pass whether or not the scale ran. These use a source
    interval that *clamps* -- the part of the map that is observable.
    """

    # Clamps every reward to source_max, so the batch collapses onto one value.
    COLLAPSING = RewardScalingConfig(
        enabled=True,
        source_min=-5.0,
        source_max=-4.0,
        target_min=0.0,
        target_max=1.0,
    )

    def test_disabled_leaves_rewards_and_advantages_alone(self) -> None:
        _, advantages, metrics = _run_with_scaling(None, 0)
        _, off_adv, off_metrics = _run_with_scaling(
            RewardScalingConfig(enabled=False, source_min=-5.0, source_max=-4.0), 0
        )
        torch.testing.assert_close(advantages, off_adv)
        assert metrics[REWARD_KEY] == pytest.approx(off_metrics[REWARD_KEY])
        # Sanity: unscaled really is the fixture's 0/1, so the cases below
        # measure a change.
        assert metrics[REWARD_KEY] != pytest.approx(1.0)

    def test_scale_runs_before_the_baseline(self) -> None:
        # Collapsed rewards make each group's baseline equal its rows. Scaling
        # after the baseline, or not at all, leaves the 0/1 spread.
        _, advantages, _ = _run_with_scaling(self.COLLAPSING, 0)
        torch.testing.assert_close(advantages, torch.zeros_like(advantages))

    def test_the_logged_reward_is_the_scaled_one(self) -> None:
        # v1 logs metrics["reward"] off the post-scale total_reward.
        _, _, metrics = _run_with_scaling(self.COLLAPSING, 0)
        assert metrics[REWARD_KEY] == pytest.approx(1.0)

    def test_the_raw_reward_column_is_not_rewritten(self) -> None:
        # DataPlane keeps the env's reward, so a re-read row is not scaled twice.
        store, _, _ = _run_with_scaling(self.COLLAPSING, 0)
        raw = torch.stack(
            [
                store.rows[f"s{i}"]["total_reward"]
                for i in range(NUM_GROUPS * GROUP_SIZE)
            ]
        )
        torch.testing.assert_close(raw, torch.stack(list(_raw_rewards())))

    def test_sharding_is_unaffected(self) -> None:
        # Per-row, so it must not make the stage shard-dependent.
        recipe = RewardScalingConfig(
            enabled=True,
            source_min=0.0,
            source_max=1.0,
            target_min=-1.0,
            target_max=1.0,
        )
        _, _, unscaled = _run_with_scaling(None, 0)
        _, adv_local, metrics_local = _run_with_scaling(recipe, 0)
        _, adv_pool, metrics_pool = _run_with_scaling(recipe, 3)
        # The remap moves the logged reward, so the comparison below depends on the scale.
        assert metrics_local[REWARD_KEY] != pytest.approx(unscaled[REWARD_KEY])
        torch.testing.assert_close(adv_pool, adv_local)
        assert metrics_pool == pytest.approx(metrics_local)


def _raw_rewards() -> list[torch.Tensor]:
    """The fixture's unscaled rewards, in sample-id order."""
    rows = _rows()
    return [rows[f"s{i}"]["total_reward"] for i in range(NUM_GROUPS * GROUP_SIZE)]


def test_failed_actor_rpc_raises_and_retires_the_actor(capsys) -> None:
    """A half-finished writeback cannot be retried, so the actor is not reused."""
    store = _RowStore(_rows())
    ctrl = _controller("grpo", 1, store, fail=True)
    with pytest.raises(RuntimeError, match="actor died"):
        asyncio.run(ctrl._advantage_stage(_pool_meta()))
    assert "FATAL: advantage actor RPC failed" in capsys.readouterr().out
    # Not handed back: a later step must not reuse an actor whose writeback is
    # unknown.
    assert ctrl._available_advantage_actors.qsize() == 0
    # The mutation cut is released even on failure.
    assert ctrl._data_plane_checkpoint_barrier.mutation_version == 1


@pytest.mark.parametrize("override", [None, True])
def test_request_override_applies_the_threshold_like_the_separate_pass(override):
    """A PPO critic-warmup step runs the policy-logprob pass under in-loss
    filtering; the override makes the stage mask rejected rows as with the flag off."""
    rows = _rows()
    for row in rows.values():
        row["generation_logprobs"] = row["prev_logprobs"].clone()
    rows["s1"]["generation_logprobs"] = rows["s1"]["prev_logprobs"] - 5.0
    store = _RowStore(rows)
    ctrl = _controller("grpo", 1, store, seq_logprob_error_threshold=2.0)
    assert not ctrl._advantage_stage_config.policy_logprobs_required

    asyncio.run(ctrl._advantage_stage(_pool_meta(), policy_logprobs_required=override))

    masks = [
        store.rows[f"s{i}"]["sample_mask"].item()
        for i in range(NUM_GROUPS * GROUP_SIZE)
    ]
    expected = [1.0] * (NUM_GROUPS * GROUP_SIZE)
    if override:
        expected[1] = 0.0
    assert masks == expected


# ── grpo.masked_reward_policy ──────────────────────────────────────────────


def test_infra_timeout_is_not_counted_as_a_placeholder() -> None:
    meta = _meta_for_group_sizes([2])
    rows = {
        sid: {
            "total_reward": torch.tensor(0.0),
            "token_mask": torch.zeros(SEQ) if index == 0 else torch.ones(SEQ),
            "sample_mask": torch.tensor(0.0),
            "is_placeholder": torch.tensor(index == 0),
            "mask_sample": torch.tensor(index == 1),
            "truncated": torch.tensor(False),
            "input_lengths": torch.tensor(SEQ),
        }
        for index, sid in enumerate(meta.sample_ids)
    }
    meta = meta.with_fields(list(rows[meta.sample_ids[0]]))
    computer = AdvantageComputer(
        _RowStore(rows),
        config=_config(
            algo=GRPOConfig(
                num_generations_per_prompt=2,
                seq_logprob_error_threshold=None,
                masked_reward_policy="exclude_infra",
            )
        ),
        advantage_estimator=_RecordingEstimator(),
    )
    outcome = asyncio.run(computer.run(AdvantageRequest(meta=meta)))
    assert not outcome.has_valid_training_tokens
    assert outcome.masking_stats is not None
    masking = new_masking_stats_accumulator()
    merge_stats_accumulator(masking, outcome.masking_stats)
    metrics = reduce_masking_stats(masking)
    assert metrics["masking/placeholder_rows"] == 1
    assert metrics["masking/env_flag_rows"] == 1
    assert metrics["masking/masked_rows"] == 1
    assert metrics["masking/masked_frac"] == 1.0


class _RecordingEstimator:
    """Records what the stage hands the estimator; returns zero advantages."""

    def __init__(self) -> None:
        self.calls: list[dict[str, torch.Tensor]] = []

    def compute_advantage(self, prompt_ids, rewards, mask, valid_mask=None, **_):
        self.calls.append({"mask": mask.clone(), "valid_mask": valid_mask.clone()})
        return torch.zeros_like(mask)


@pytest.mark.parametrize("policy", ["exclude", "include"])
def test_masked_rows_enter_the_baseline_only_under_include(policy) -> None:
    """An env-flagged row never trains; masked_reward_policy decides its baseline weight."""
    keep_in_baseline = policy == "include"
    meta = _meta_for_group_sizes([4])
    rewards = [1.0, 1.0, 1.0, 0.0]
    rows = {
        sid: {
            "total_reward": torch.tensor(rewards[i]),
            "token_mask": torch.ones(SEQ),
            "sample_mask": torch.tensor(1.0),
            # The failing row is the one the env (or a mask_sample rule) flagged.
            "mask_sample": torch.tensor(i == 3),
            "truncated": torch.tensor(False),
            "input_lengths": torch.tensor(SEQ),
        }
        for i, sid in enumerate(meta.sample_ids)
    }
    estimator = _RecordingEstimator()
    computer = AdvantageComputer(
        _RowStore(rows),
        config=_config(
            algo=GRPOConfig(
                num_generations_per_prompt=4,
                seq_logprob_error_threshold=None,
                masked_reward_policy=policy,
            )
        ),
        advantage_estimator=estimator,
    )
    outcome = asyncio.run(computer.run(AdvantageRequest(meta=meta)))

    (call,) = estimator.calls
    # The flagged row never contributes a gradient either way.
    assert call["mask"][3].sum() == 0
    assert call["mask"][:3].bool().all()
    # Only the policy decides whether its reward counts in the group baseline.
    expected = [1.0, 1.0, 1.0, 1.0 if keep_in_baseline else 0.0]
    assert call["valid_mask"].tolist() == expected

    masking = new_masking_stats_accumulator()
    assert outcome.masking_stats is not None
    merge_stats_accumulator(masking, outcome.masking_stats)
    metrics = reduce_masking_stats(masking)
    assert metrics["masking/env_flag_rows"] == 1.0
    assert metrics["masking/trained_rows"] == 3.0
    assert metrics["masking/baseline_rows"] == (4.0 if keep_in_baseline else 3.0)

    # Group spread follows the baseline rows; per-sample stats stay on trained rows.
    rollout = new_rollout_stats_accumulator()
    assert outcome.rollout_stats is not None
    merge_stats_accumulator(rollout, outcome.rollout_stats)
    stats = reduce_rollout_stats(rollout)
    assert stats["reward/pass_frac"] == 1.0
    if keep_in_baseline:
        assert stats["groups/mixed_count"] == 1.0
        assert stats["groups/all_pass_frac"] == 0.0
        assert stats["groups/zero_advantage_sample_frac"] == 0.0
    else:
        assert stats["groups/mixed_count"] == 0.0
        assert stats["groups/all_pass_frac"] == 1.0
        assert stats["groups/zero_advantage_sample_frac"] == 1.0


class TestAgentOverrides:
    """grpo.agent_overrides: per-environment overlong filtering and normalization.

    Groups 0-2 belong to a graded agent that overrides both settings; groups
    3-5 to an agent that keeps the run-wide ones. Each half must come out
    exactly as a run with that half's settings run-wide.
    """

    GRADED = "rubric_judge_agent"
    OTHER = "other_agent"

    def _rows(self) -> dict[str, dict[str, torch.Tensor]]:
        rows = _rows()
        for index, row in enumerate(rows.values()):
            group, member = divmod(index, GROUP_SIZE)
            # Graded rewards with a small spread in every group.
            row["total_reward"] = torch.tensor(0.6 + 0.05 * member + 0.01 * group)
            # One truncated row in a graded group and one in a pass/fail group.
            row["truncated"] = torch.tensor(index in (1, 3 * GROUP_SIZE + 2))
        return rows

    def _meta(self, tagged: bool = True) -> KVBatchMeta:
        meta = _pool_meta()
        if tagged:
            tags = [
                {
                    **tag,
                    "agent_name": self.GRADED
                    if index // GROUP_SIZE < NUM_GROUPS // 2
                    else self.OTHER,
                }
                for index, tag in enumerate(meta.tags)
            ]
            meta = replace(meta, tags=tags)
        return meta

    def _run(self, algo: GRPOConfig, meta: KVBatchMeta):
        store = _RowStore(self._rows())
        computer = AdvantageComputer(
            store,
            config=_config(algo=algo),
            advantage_estimator=GRPOAdvantageEstimator(algo.adv_estimator, None),
        )
        outcome = asyncio.run(computer.run(AdvantageRequest(meta=meta)))
        ids = meta.sample_ids
        advantages = torch.stack([store.rows[sid]["advantages"] for sid in ids])
        sample_mask = torch.stack([store.rows[sid]["sample_mask"] for sid in ids])
        return outcome, advantages, sample_mask

    def _algo(self, *, overlong: bool, normalize: bool, overrides=None) -> GRPOConfig:
        return GRPOConfig(
            num_generations_per_prompt=GROUP_SIZE,
            overlong_filtering=overlong,
            adv_estimator=AdvEstimatorConfig(name="grpo", normalize_rewards=normalize),
            agent_overrides=overrides,
        )

    def test_each_agent_gets_its_own_settings(self) -> None:
        half = NUM_GROUPS // 2 * GROUP_SIZE
        mixed_outcome, mixed_adv, mixed_mask = self._run(
            self._algo(
                overlong=False,
                normalize=True,
                overrides={
                    self.GRADED: {
                        "overlong_filtering": True,
                        "normalize_rewards": False,
                    }
                },
            ),
            self._meta(),
        )
        _, graded_adv, graded_mask = self._run(
            self._algo(overlong=True, normalize=False), self._meta()
        )
        _, other_adv, other_mask = self._run(
            self._algo(overlong=False, normalize=True), self._meta()
        )
        torch.testing.assert_close(mixed_adv[:half], graded_adv[:half])
        torch.testing.assert_close(mixed_mask[:half], graded_mask[:half])
        torch.testing.assert_close(mixed_adv[half:], other_adv[half:])
        torch.testing.assert_close(mixed_mask[half:], other_mask[half:])
        # The graded agent's truncated row left the loss; the other one did not.
        assert mixed_mask[1].item() == 0.0
        assert mixed_mask[3 * GROUP_SIZE + 2].item() == 1.0
        metrics = mixed_outcome.sample_mask_metrics
        assert metrics[f"num_masked_seqs_by_overlong_filtering/{self.GRADED}"] == 1
        assert f"num_masked_seqs_by_overlong_filtering/{self.OTHER}" not in metrics
        assert metrics["num_masked_seqs_by_overlong_filtering"] == 1
        assert metrics["num_rows_without_agent_tag"] == 0
        # masking/* attributes the row to overlong filtering, not to the seq-logprob check.
        masking = new_masking_stats_accumulator()
        assert mixed_outcome.masking_stats is not None
        merge_stats_accumulator(masking, mixed_outcome.masking_stats)
        masking_metrics = reduce_masking_stats(masking)
        assert masking_metrics["masking/truncated_masked_rows"] == 1.0
        assert masking_metrics["masking/seq_logprob_error_rows"] == 0.0

    def test_overrides_with_the_opposite_run_wide_settings(self) -> None:
        """The reverse direction: the run filters and does not normalize; one agent
        turns both the other way, and the unlisted agent keeps the run's values."""
        half = NUM_GROUPS // 2 * GROUP_SIZE
        _, mixed_adv, mixed_mask = self._run(
            self._algo(
                overlong=True,
                normalize=False,
                overrides={
                    self.OTHER: {"overlong_filtering": False, "normalize_rewards": True}
                },
            ),
            self._meta(),
        )
        _, graded_adv, graded_mask = self._run(
            self._algo(overlong=True, normalize=False), self._meta()
        )
        _, other_adv, other_mask = self._run(
            self._algo(overlong=False, normalize=True), self._meta()
        )
        torch.testing.assert_close(mixed_adv[:half], graded_adv[:half])
        torch.testing.assert_close(mixed_mask[:half], graded_mask[:half])
        torch.testing.assert_close(mixed_adv[half:], other_adv[half:])
        torch.testing.assert_close(mixed_mask[half:], other_mask[half:])
        assert mixed_mask[1].item() == 0.0
        assert mixed_mask[3 * GROUP_SIZE + 2].item() == 1.0

    def test_per_agent_counts_cover_only_rows_overlong_filtering_masked(self) -> None:
        """Each agent's count holds only its own rows, and a row the rollout already
        masked stays in num_masked_seqs_by_loss_multiplier."""
        algo = self._algo(
            overlong=False,
            normalize=True,
            overrides={
                self.GRADED: {"overlong_filtering": True},
                self.OTHER: {"overlong_filtering": True},
            },
        )
        rows = self._rows()
        rows["s2"]["truncated"] = torch.tensor(True)
        rows["s2"]["sample_mask"] = torch.tensor(0.0)
        computer = AdvantageComputer(
            _RowStore(rows),
            config=_config(algo=algo),
            advantage_estimator=GRPOAdvantageEstimator(algo.adv_estimator, None),
        )
        outcome = asyncio.run(computer.run(AdvantageRequest(meta=self._meta())))
        metrics = outcome.sample_mask_metrics
        assert metrics[f"num_masked_seqs_by_overlong_filtering/{self.GRADED}"] == 1
        assert metrics[f"num_masked_seqs_by_overlong_filtering/{self.OTHER}"] == 1
        assert metrics["num_masked_seqs_by_overlong_filtering"] == 2
        assert metrics["num_masked_seqs_by_loss_multiplier"] == 1

    def test_untagged_rows_keep_the_run_wide_settings(self) -> None:
        algo = self._algo(
            overlong=False,
            normalize=True,
            overrides={
                self.GRADED: {"overlong_filtering": True, "normalize_rewards": False}
            },
        )
        outcome, advantages, sample_mask = self._run(algo, self._meta(tagged=False))
        _, run_wide_adv, run_wide_mask = self._run(
            self._algo(overlong=False, normalize=True), self._meta(tagged=False)
        )
        torch.testing.assert_close(advantages, run_wide_adv)
        torch.testing.assert_close(sample_mask, run_wide_mask)
        metrics = outcome.sample_mask_metrics
        assert metrics["num_rows_without_agent_tag"] == NUM_GROUPS * GROUP_SIZE
        assert metrics[f"num_masked_seqs_by_overlong_filtering/{self.GRADED}"] == 0


@pytest.mark.parametrize(
    "forest,expected",
    [
        ({}, False),
        ({"owner_failure_scope": "row"}, True),
        ({"mask_uncontinued_roots": True}, True),
    ],
)
def test_finalizer_masks_rows_follows_row_masking_options(
    tmp_path: Path, forest: dict, expected: bool
) -> None:
    # Every Forest option that lets the finalizer mask single rows of a valid
    # owner must set this flag, or those owners are voided whole.
    master_config = SimpleNamespace(
        grpo=GRPOConfig(num_generations_per_prompt=2),
        ppo=None,
        loss_fn=ClippedPGLossConfig(),
        on_policy_distillation=None,
        policy={"generation": {"top_k": None, "top_p": 1.0}},
        logger=LoggerConfig(log_dir=str(tmp_path)),
        token_capture=TokenCaptureConfig(
            enabled=True, forest=ForestConfig(enabled=True, **forest)
        ),
        async_rl=SimpleNamespace(
            log_full_train_data=False, debug_writer=DebugWriterConfig()
        ),
    )

    config = AdvantageStageConfig.from_master_config(master_config)

    assert config.finalizer_masks_rows is expected
