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
"""The train pump with a policy that shares prompts.

The train pump does not know which packing the policy uses. A step may hold any
number of prompt groups, and the driver packs the rows of every chunk for the ranks.
"""

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

import nemo_rl.algorithms.single_controller as single_controller
from nemo_rl.algorithms.async_utils.staleness_sampler import BaseSampler
from nemo_rl.data_plane import KVBatchMeta
from nemo_rl.data_plane.preshard import shard_meta_for_dp
from nemo_rl.data_plane.schema import (
    GROUP_ID_TAG,
    MICRO_BATCH_INDICES,
    PROMPT_DIGEST_TAG,
    PROMPT_LENGTH_TAG,
    SHARED_PREFIX,
)
from tests.unit.single_controller.test_single_controller_actor import (
    _EmptySampler,
    _NoOpTrainer,
    _train_pump_controller,
)

_DP_WORLD = 4
_ROWS_PER_GROUP = 4
_PROMPT_LENGTH = 80
_PACKING_ARGS: dict[str, Any] = {
    "algorithm": "modified_first_fit_decreasing",
    "input_key": "input_ids",
    "input_lengths_key": "input_lengths",
    "max_tokens_per_microbatch": 1024,
    "sequence_length_pad_multiple": 1,
    "shared_prefix_halo": 1,
}


class _GroupSampler(_EmptySampler):
    """Returns ``min_prompt_groups`` new groups of four rows that share a prompt."""

    def __init__(self) -> None:
        self.next_group = 0

    async def select(self, **kwargs: Any) -> tuple[KVBatchMeta, int]:
        BaseSampler._validate_group_bounds(
            kwargs["min_prompt_groups"], kwargs["max_prompt_groups"]
        )
        count = kwargs["min_prompt_groups"]
        rows = [
            (self.next_group + offset, row)
            for offset in range(count)
            for row in range(_ROWS_PER_GROUP)
        ]
        self.next_group += count
        meta = KVBatchMeta(
            partition_id="rollout_data",
            task_name="train",
            sample_ids=[f"group-{group}_g{row}" for group, row in rows],
            fields=[],
            sequence_lengths=[_PROMPT_LENGTH + 10 + row for _, row in rows],
            tags=[
                {
                    "weight_version": 0,
                    GROUP_ID_TAG: f"group-{group}",
                    PROMPT_LENGTH_TAG: _PROMPT_LENGTH,
                    PROMPT_DIGEST_TAG: group,
                }
                for group, _ in rows
            ],
        )
        return meta, count


class _PackingTrainer(_NoOpTrainer):
    """Packs every chunk for the ranks as ``TQPolicy`` does when prompts are shared.

    The step loses one prompt group while its first chunk trains.
    """

    def __init__(self) -> None:
        self.ctrl: Any = None
        self.chunks: list[list[KVBatchMeta]] = []

    def train_microbatches_from_meta(
        self, meta: KVBatchMeta, *, train_fields: tuple[str, ...]
    ) -> None:
        del train_fields
        if not self.chunks:
            step = self.ctrl._trainer_version
            self.ctrl._rollout_runtime.batch_shortfall[step] = 1
        self.chunks.append(
            shard_meta_for_dp(
                meta, dp_world=_DP_WORLD, sequence_packing_args=dict(_PACKING_ARGS)
            )
        )


def test_a_step_that_loses_a_group_still_trains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A step of 12 groups on 4 ranks trains on the 11 groups that are left."""
    trainer = _PackingTrainer()
    ctrl = _train_pump_controller(sampler=_GroupSampler())
    trainer.ctrl = ctrl
    ctrl._trainer = trainer
    ctrl._algo_cfg.num_prompts_per_step = 12
    ctrl._async_cfg.min_groups_for_streaming_train = 4
    # Rollouts are still running, so the step closes on its target, not on exhaustion.
    ctrl._rollout_exhausted.clear()
    ctrl._buffer_capacity = asyncio.Semaphore(64)
    ctrl._sync_weights = AsyncMock(return_value=0)
    ctrl._logger = MagicMock()
    monkeypatch.setattr(single_controller.ray, "cluster_resources", lambda: {})

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=5.0))

    assert ctrl._train_steps == 1
    train_metrics = ctrl._logger.log_metrics.call_args_list[0].args[0]
    assert train_metrics["dropped_prompt_groups"] == 1
    # The chunks hold 4, 4 and 3 groups: every row of the 11 groups is packed once.
    packed_rows = [
        sample_id
        for shards in trainer.chunks
        for shard in shards
        for sample_id in shard.sample_ids
    ]
    assert len(packed_rows) == len(set(packed_rows)) == 11 * _ROWS_PER_GROUP
    for shards in trainer.chunks:
        assert len(shards) == _DP_WORLD
        # Every rank runs the same number of forwards.
        forwards = {len(shard.extra_info[MICRO_BATCH_INDICES][0]) for shard in shards}
        assert len(forwards) == 1
    assert [
        sum(len(shard.sample_ids) for shard in shards) for shards in trainer.chunks
    ] == [16, 16, 12]
    # A chunk fits one microbatch and each other rank takes one row of it. Those rows
    # and the first row of each group store their prompt whole; the rest are dependent.
    dependent_rows = [
        sum(held > 0 for shard in shards for held in shard.extra_info[SHARED_PREFIX])
        for shards in trainer.chunks
    ]
    assert dependent_rows == [9, 9, 6]
