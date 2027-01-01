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

from typing import Any, cast
from unittest.mock import MagicMock

import pytest
import torch

from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.policy.draft_config import DFlashDraftConfig, Eagle3DraftConfig
from nemo_rl.models.policy.lm_policy import Policy


def _policy(draft: Any) -> Policy:
    policy = cast(Any, object.__new__(Policy))
    policy.cfg = {"train_global_batch_size": 2, "train_micro_batch_size": 1}
    if draft is not None:
        policy.cfg["draft"] = draft
    policy._shard_for_train = lambda data, batch_size, **kwargs: [data]
    policy._report_sharded_payload = lambda sharded_data, name: None
    policy.flops_tracker = None
    policy.worker_group = MagicMock()
    policy.worker_group.get_all_worker_results.return_value = [
        {
            "global_loss": torch.tensor(0.5),
            "grad_norm": torch.tensor(1.0),
            "all_mb_metrics": {},
        }
    ]
    return cast(Policy, policy)


@pytest.mark.parametrize(
    ("draft", "forwarded"),
    [
        (
            DFlashDraftConfig(
                enabled=True, model_name="draft", train_interval=4, train_burst=1
            ),
            True,
        ),
        (DFlashDraftConfig(enabled=True, model_name="draft"), False),
        (Eagle3DraftConfig(enabled=True, model_name="draft"), False),
        (None, False),
    ],
    ids=["duty_cycle", "every_update", "eagle3", "no_draft"],
)
def test_train_forwards_the_update_index_only_to_a_duty_cycled_drafter(
    draft, forwarded
):
    policy = _policy(draft)

    policy.train(
        BatchedDataDict({"input_ids": torch.zeros(2, 1)}), MagicMock(), draft_update=7
    )

    common_kwargs = policy.worker_group.run_all_workers_sharded_data.call_args.kwargs[
        "common_kwargs"
    ]
    assert common_kwargs.get("draft_update") == (7 if forwarded else None)
    assert set(common_kwargs) - {"draft_update"} == {
        "loss_fn",
        "eval_mode",
        "gbs",
        "mbs",
        "check_dim_skip_keys",
    }
