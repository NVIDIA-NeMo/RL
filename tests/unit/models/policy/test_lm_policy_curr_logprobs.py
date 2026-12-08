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

from nemo_rl.algorithms.loss import ClippedPGLossConfig, ClippedPGLossFn
from nemo_rl.algorithms.loss.interfaces import (
    CURR_LOGPROBS_KEY,
    SEQ_LOGPROB_KEEP_MASK_KEY,
    MetricNormalizer,
)
from nemo_rl.algorithms.loss.utils import pop_curr_logprobs, rescale_loss_metrics
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.policy.lm_policy import _ROW_INDEX_KEY, Policy

SEQ_LEN = 6
INPUT_LENGTHS = [6, 2, 5, 3, 4, 6, 2, 5]


def _loss_data() -> BatchedDataDict:
    return BatchedDataDict(
        {
            "input_ids": torch.zeros(2, 4, dtype=torch.long),
            "token_mask": torch.tensor([[0, 0, 1, 1], [0, 1, 1, 0]]),
            "sample_mask": torch.tensor([1.0, 0.0]),
            "advantages": torch.ones(2, 4),
            "prev_logprobs": torch.zeros(2, 4),
            "generation_logprobs": torch.zeros(2, 4),
        }
    )


def _call_loss(loss_fn: ClippedPGLossFn, next_token_logprobs: torch.Tensor) -> dict:
    _, metrics = loss_fn(
        data=_loss_data(),
        global_valid_seqs=torch.tensor(1.0),
        global_valid_toks=torch.tensor(2.0),
        next_token_logprobs=next_token_logprobs,
    )
    return metrics


def test_loss_emits_unmasked_rows_in_batch_order():
    next_token_logprobs = -torch.arange(1.0, 7.0).reshape(2, 3)
    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(reference_policy_kl_penalty=0.0), emit_curr_logprobs=True
    )

    rows = _call_loss(loss_fn, next_token_logprobs)[CURR_LOGPROBS_KEY]

    assert [row.tolist() for row in rows] == next_token_logprobs.tolist()


def test_loss_omits_rows_by_default():
    loss_fn = ClippedPGLossFn(ClippedPGLossConfig(reference_policy_kl_penalty=0.0))

    assert CURR_LOGPROBS_KEY not in _call_loss(loss_fn, torch.zeros(2, 3))


def test_pop_curr_logprobs_joins_microbatches_and_removes_key():
    metrics = [
        {CURR_LOGPROBS_KEY: [torch.tensor([1.0]), torch.tensor([2.0])], "loss": 1.0},
        {"loss": 0.0},
        {CURR_LOGPROBS_KEY: [torch.tensor([3.0])], "loss": 2.0},
    ]

    rows = pop_curr_logprobs(metrics)

    assert [row.item() for row in rows] == [1.0, 2.0, 3.0]
    assert metrics == [{"loss": 1.0}, {"loss": 0.0}, {"loss": 2.0}]


def test_survivor_rescale_passes_row_outputs_through():
    rows = [torch.tensor([1.0])]
    metrics = {"loss": 4.0, CURR_LOGPROBS_KEY: rows, SEQ_LOGPROB_KEEP_MASK_KEY: [1.0]}

    rescaled = rescale_loss_metrics(
        metrics,
        {"loss": MetricNormalizer.TOKENS},
        token_factor=0.5,
        sequence_factor=1.0,
        loss_divisor_factor=1.0,
    )

    assert rescaled == {
        "loss": 2.0,
        CURR_LOGPROBS_KEY: rows,
        SEQ_LOGPROB_KEEP_MASK_KEY: [1.0],
    }


def _train_batch() -> BatchedDataDict:
    input_ids = torch.arange(len(INPUT_LENGTHS) * SEQ_LEN).reshape(-1, SEQ_LEN) + 100
    return BatchedDataDict(
        {
            "input_ids": input_ids,
            "input_lengths": torch.tensor(INPUT_LENGTHS),
            "token_mask": torch.ones_like(input_ids),
            "sample_mask": torch.ones(len(INPUT_LENGTHS)),
        }
    )


def _expected_curr_logprobs(batch: BatchedDataDict) -> torch.Tensor:
    expected = torch.zeros(batch["input_ids"].shape)
    for i, length in enumerate(INPUT_LENGTHS):
        expected[i, 1:length] = batch["input_ids"][i, 1:length].float()
    return expected


def _fake_worker_rows(shard: BatchedDataDict) -> list[torch.Tensor]:
    return [
        shard["input_ids"][i, 1:length].float()
        for i, length in enumerate(shard["input_lengths"].tolist())
    ]


def _policy(*, dynamic: bool, emit: bool = True, drop_last_row: bool = False) -> Policy:
    policy = cast(Any, object.__new__(Policy))
    policy.cfg = {
        "train_global_batch_size": 4,
        "train_micro_batch_size": 1,
        "dynamic_batching": {"enabled": dynamic, "train_mb_tokens": 12},
        "sequence_packing": {"enabled": False},
    }
    policy.use_dynamic_batches = dynamic
    policy.use_sequence_packing = False
    policy.debug_payload_metrics = False
    policy.dynamic_batching_args = {
        "input_key": "input_ids",
        "input_lengths_key": "input_lengths",
        "sequence_length_round": 1,
        "max_tokens_per_microbatch": 0,
    }
    policy.sequence_packing_args = {}
    policy.sharding_annotations = MagicMock()
    policy.sharding_annotations.get_axis_size.return_value = 2
    policy.flops_tracker = None
    policy.worker_group = MagicMock()

    def run(method: str, *, data: list[BatchedDataDict], **_: Any) -> list[Any]:
        assert all(_ROW_INDEX_KEY not in shard for shard in data)
        return data

    def results(shards: list[BatchedDataDict]) -> list[dict[str, Any]]:
        out = []
        for shard in shards:
            result = {
                "global_loss": torch.tensor(0.5),
                "grad_norm": torch.tensor(1.0),
                "all_mb_metrics": {},
            }
            if emit:
                result[CURR_LOGPROBS_KEY] = _fake_worker_rows(shard)
            out.append(result)
        if drop_last_row:
            out[-1][CURR_LOGPROBS_KEY] = out[-1][CURR_LOGPROBS_KEY][:-1]
        return out

    policy.worker_group.run_all_workers_sharded_data.side_effect = run
    policy.worker_group.get_all_worker_results.side_effect = results
    return cast(Policy, policy)


def _emitting_loss() -> ClippedPGLossFn:
    return ClippedPGLossFn(ClippedPGLossConfig(), emit_curr_logprobs=True)


@pytest.mark.parametrize("dynamic", [False, True])
def test_train_returns_curr_logprobs_in_batch_order(dynamic: bool):
    policy = _policy(dynamic=dynamic)
    batch = _train_batch()
    keys_before = set(batch.keys())

    result = policy.train(batch, _emitting_loss())

    torch.testing.assert_close(
        result[CURR_LOGPROBS_KEY], _expected_curr_logprobs(batch)
    )
    assert set(batch.keys()) == keys_before


def test_train_without_worker_rows_keeps_old_result_shape():
    policy = _policy(dynamic=False, emit=False)

    result = policy.train(_train_batch(), ClippedPGLossFn(ClippedPGLossConfig()))

    assert CURR_LOGPROBS_KEY not in result


def test_failed_sharding_leaves_caller_batch_unchanged(monkeypatch):
    policy = _policy(dynamic=False)
    batch = _train_batch()
    keys_before = set(batch.keys())

    def fail(*_: Any, **__: Any) -> None:
        raise ValueError("bad shard")

    monkeypatch.setattr(BatchedDataDict, "shard_by_batch_size", fail)
    with pytest.raises(ValueError, match="bad shard"):
        policy.train(batch, _emitting_loss())

    assert set(batch.keys()) == keys_before


def test_train_rejects_missing_curr_logprob_rows():
    policy = _policy(dynamic=False, drop_last_row=True)

    with pytest.raises(RuntimeError, match="curr_logprobs rows"):
        policy.train(_train_batch(), _emitting_loss())
