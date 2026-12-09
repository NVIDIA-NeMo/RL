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

from unittest.mock import MagicMock

import pytest
import torch

from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.policy.lm_policy import Policy


class _ScoringWorkerGroup:
    """Scores each row with its ``row_id`` and records every DP rank's batch size."""

    def __init__(self) -> None:
        self.shard_sizes: list[int] = []

    def run_all_workers_sharded_data(self, method_name, *, data, **kwargs):
        assert method_name == "score"
        self.shard_sizes = [shard.size for shard in data]
        return [
            BatchedDataDict({"scores": shard["row_id"].to(torch.float32)})
            for shard in data
        ]

    def get_all_worker_results(self, futures):
        return futures

    def shutdown(self, **kwargs) -> bool:
        return True


def _policy(dp_size: int) -> tuple[Policy, _ScoringWorkerGroup]:
    policy = Policy.__new__(Policy)
    policy.sharding_annotations = MagicMock()
    policy.sharding_annotations.get_axis_size.return_value = dp_size
    worker_group = _ScoringWorkerGroup()
    policy.worker_group = worker_group
    return policy, worker_group


def _batch(size: int) -> BatchedDataDict:
    return BatchedDataDict(
        {
            "input_ids": torch.ones(size, 4, dtype=torch.long),
            "input_lengths": torch.full((size,), 4),
            "row_id": torch.arange(size),
        }
    )


@pytest.mark.parametrize(
    ("batch_size", "dp_size", "shard_sizes"),
    [
        (1, 2, [1, 1]),  # one SingleController environment step, two DP ranks
        (3, 2, [2, 2]),
        (3, 4, [1, 1, 1, 1]),
        (4, 2, [2, 2]),  # already even: nothing padded
        (1, 1, [1]),
    ],
)
def test_score_pads_uneven_batches_and_returns_only_real_rows(
    batch_size, dp_size, shard_sizes
):
    policy, worker_group = _policy(dp_size)

    result = policy.score(_batch(batch_size))

    assert worker_group.shard_sizes == shard_sizes
    assert result["scores"].tolist() == list(range(batch_size))
