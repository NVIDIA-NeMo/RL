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
"""Policy.get_logits_at_indices and its reference-policy variant."""

from unittest.mock import MagicMock

import pytest
import torch

from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.policy.interfaces import LOGIT_INDICES_KEY
from nemo_rl.models.policy.lm_policy import Policy


def _policy(worker_outputs):
    policy = Policy.__new__(Policy)
    policy.sharding_annotations = MagicMock()
    policy.sharding_annotations.get_axis_size.return_value = len(worker_outputs)
    policy.use_dynamic_batches = False
    policy.use_sequence_packing = False
    policy.worker_group = MagicMock()
    policy.worker_group.get_all_worker_results.return_value = worker_outputs
    return policy


@pytest.mark.parametrize(
    "method",
    ["get_logits_at_indices", "get_reference_policy_logits_at_indices"],
)
def test_ids_travel_with_the_data_and_shards_are_concatenated(method):
    B, S, K = 2, 3, 2
    data = BatchedDataDict(
        {
            "input_ids": torch.arange(B * S).reshape(B, S),
            "input_lengths": torch.tensor([S, S]),
        }
    )
    indices = torch.arange(B * S * K).reshape(B, S, K)
    worker_outputs = [
        {"logits": torch.full((1, S, K), 1.0), "logsumexp": torch.full((1, S), 3.0)},
        {"logits": torch.full((1, S, K), 2.0), "logsumexp": torch.full((1, S), 4.0)},
    ]
    policy = _policy(worker_outputs)

    out = getattr(policy, method)(
        data, indices, micro_batch_size=4, return_logsumexp=True
    )

    call = policy.worker_group.run_all_workers_sharded_data.call_args
    assert call.args == (method,)
    assert call.kwargs["common_kwargs"] == {
        "micro_batch_size": 4,
        "return_logsumexp": True,
    }
    shards = call.kwargs["data"]
    assert torch.equal(
        torch.cat([shard[LOGIT_INDICES_KEY] for shard in shards]), indices
    )
    # The caller's data is left as it was.
    assert LOGIT_INDICES_KEY not in data
    assert out["logits"][:, 0, 0].tolist() == [1.0, 2.0]
    assert out["logsumexp"][:, 0].tolist() == [3.0, 4.0]


def test_logsumexp_is_absent_unless_requested():
    data = BatchedDataDict(
        {
            "input_ids": torch.zeros(1, 2, dtype=torch.long),
            "input_lengths": torch.tensor([2]),
        }
    )
    policy = _policy([{"logits": torch.zeros(1, 2, 1)}])

    out = policy.get_logits_at_indices(data, torch.zeros(1, 2, 1, dtype=torch.long))

    assert set(out.keys()) == {"logits"}


def test_logits_at_indices_are_returned_in_input_order_with_sequence_packing():
    B, S, K = 4, 6, 2
    lengths = torch.tensor([2, 6, 3, 5])  # packing sorts by length
    data = BatchedDataDict(
        {
            "input_ids": torch.zeros(B, S, dtype=torch.long),
            "input_lengths": lengths,
        }
    )
    indices = torch.arange(B * S * K).reshape(B, S, K)

    policy = Policy.__new__(Policy)
    policy.sharding_annotations = MagicMock()
    policy.sharding_annotations.get_axis_size.return_value = 2
    policy.use_dynamic_batches = False
    policy.use_sequence_packing = True
    policy.sequence_packing_args = {
        "algorithm": "modified_first_fit_decreasing",
        "input_key": "input_ids",
        "input_lengths_key": "input_lengths",
        "sequence_length_pad_multiple": 1,
    }
    policy.cfg = {"sequence_packing": {"logprob_mb_tokens": 12}}
    policy.worker_group = MagicMock()
    shards_seen = {}

    def run_all(method, *, data, **kwargs):
        shards_seen["data"] = data
        return "futures"

    policy.worker_group.run_all_workers_sharded_data.side_effect = run_all
    # Each worker echoes its shard's ids as "logits".
    policy.worker_group.get_all_worker_results.side_effect = lambda _: [
        {"logits": shard[LOGIT_INDICES_KEY].float()} for shard in shards_seen["data"]
    ]

    out = policy.get_logits_at_indices(data, indices)

    # Workers saw a permuted order...
    seen = torch.cat([s[LOGIT_INDICES_KEY] for s in shards_seen["data"]])
    assert not torch.equal(seen, indices)
    # ...but the caller gets its own order back.
    assert torch.equal(out["logits"], indices.float())
