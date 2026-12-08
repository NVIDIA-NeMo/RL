# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
"""Lightweight functional test for the TQ writeback leader gate.

Pins the contract that ``TQWorkerMixin._write_back`` only fires on the
replica-group leader (``_is_replica_leader`` is True). This is the
``-601 ILLEGAL_CLIENT`` regression boundary: any non-leader sibling that
writes back duplicates the upsert and crashes the mooncake_cpu backend.

CPU-only, Ray-free — uses :class:`NoOpDataPlaneClient` and a tiny
mixin subclass that fakes ``_is_replica_leader``.
"""

from __future__ import annotations

import pytest
import torch

from nemo_rl.data_plane import KVBatchMeta
from nemo_rl.data_plane.adapters.noop import NoOpDataPlaneClient
from nemo_rl.data_plane.column_io import kv_first_write, read_columns, write_columns
from nemo_rl.data_plane.preshard import shard_meta_for_dp
from nemo_rl.data_plane.schema import GLOBAL_FORWARD_PAD_SEQLEN
from nemo_rl.data_plane.worker_mixin import TQWorkerMixin
from nemo_rl.distributed.batched_data_dict import BatchedDataDict


class _FakeWorker(TQWorkerMixin):
    def __init__(self, client: NoOpDataPlaneClient, *, is_leader: bool) -> None:
        self._dp_client = client
        self._is_leader = is_leader

    def _is_replica_leader(self) -> bool:  # type: ignore[override]
        return self._is_leader


@pytest.mark.parametrize("budget", [16, 36])
def test_dynamic_logprobs_use_driver_plan_and_preserve_row_order(monkeypatch, budget):
    lengths = torch.tensor([12, 3, 8, 4, 11, 7])
    tokens = torch.arange(6)[:, None] * 100 + torch.arange(12)[None, :]
    batch = BatchedDataDict(
        input_ids=tokens, input_lengths=lengths, sample_mask=torch.ones(6)
    )
    client = NoOpDataPlaneClient()
    client.register_partition(
        partition_id="dynamic",
        fields=[
            "input_ids",
            "input_lengths",
            "sample_mask",
            "prev_logprobs",
            "reference_policy_logprobs",
        ],
        num_samples=6,
        consumer_tasks=["prev_lp", "ref_lp"],
    )
    meta = kv_first_write(
        batch,
        sample_ids=[f"row{row}" for row in range(6)],
        dp_client=client,
        partition_id="dynamic",
    )
    meta.extra_info[GLOBAL_FORWARD_PAD_SEQLEN] = 12
    metas, _ = shard_meta_for_dp(
        meta,
        dp_world=2,
        dynamic_batching_args={
            "input_key": "input_ids",
            "input_lengths_key": "input_lengths",
            "sequence_length_round": 4,
            "max_tokens_per_microbatch": budget,
        },
    )
    shapes = []

    def score(data, *, micro_batch_size):
        results = []
        for microbatch in data.make_microbatch_iterator_with_dynamic_shapes():
            shapes.append(tuple(microbatch["input_ids"].shape))
            output = microbatch["input_ids"].float()
            output = torch.nn.functional.pad(output, (0, 12 - output.shape[1]))
            results.append(output)
        return torch.cat(results)

    worker = _FakeWorker(client, is_leader=True)
    worker.cfg = {"dynamic_batching": {"enabled": True}}

    def no_local_planning(data: BatchedDataDict) -> None:
        pytest.fail("The driver-provided plan should be consumed without replanning")

    monkeypatch.setattr(worker, "_apply_packing_prep_with_order", no_local_planning)
    monkeypatch.setattr(
        worker,
        "get_logprobs",
        lambda **kwargs: BatchedDataDict(logprobs=score(**kwargs)),
        raising=False,
    )
    monkeypatch.setattr(
        worker,
        "get_reference_policy_logprobs",
        lambda **kwargs: BatchedDataDict(reference_logprobs=score(**kwargs) + 0.5),
        raising=False,
    )
    for shard in metas:
        worker.get_logprobs_presharded(shard)
        worker.get_reference_policy_logprobs_presharded(shard)
    outputs = read_columns(
        client, meta, select_fields=["prev_logprobs", "reference_policy_logprobs"]
    )
    valid = torch.arange(12)[None, :] < lengths[:, None]
    torch.testing.assert_close(outputs["prev_logprobs"][valid], tokens.float()[valid])
    torch.testing.assert_close(
        outputs["reference_policy_logprobs"][valid], tokens.float()[valid] + 0.5
    )
    assert set(shapes) == ({(2, 8), (1, 12)} if budget == 16 else {(3, 12)})


def _seed_partition_with_one_sample(client: NoOpDataPlaneClient) -> KVBatchMeta:
    client.register_partition(
        partition_id="train",
        fields=["input_ids", "input_lengths", "token_mask", "prev_logprobs"],
        num_samples=1,
        consumer_tasks=["train"],
    )
    meta = KVBatchMeta(
        partition_id="train",
        task_name="train",
        sample_ids=["s0"],
        fields=["input_ids", "input_lengths"],
        sequence_lengths=[4],
    )
    write_columns(
        client,
        meta,
        {
            "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
            "input_lengths": torch.tensor([4], dtype=torch.long),
            "token_mask": torch.ones(1, 4, dtype=torch.long),
        },
    )
    return meta


@pytest.mark.parametrize(
    "sibling_result",
    [
        # A non-leader holding real values must not write them.
        {"logprobs": torch.full((1, 4), 99.0)},
        # get_logprobs returns an empty result on non-leaders; that must not raise.
        {},
    ],
    ids=["sibling-values", "sibling-empty"],
)
def test_writeback_only_leader_writes(sibling_result):
    """Non-leader sibling write must NOT land — that's the -601 bug class."""
    client = NoOpDataPlaneClient()
    meta = _seed_partition_with_one_sample(client)

    leader = _FakeWorker(client, is_leader=True)
    sibling = _FakeWorker(client, is_leader=False)

    leader._write_back_result_field(
        meta,
        BatchedDataDict({"logprobs": torch.zeros(1, 4)}),
        result_key="logprobs",
        tq_field="prev_logprobs",
    )
    sibling._write_back_result_field(
        meta,
        BatchedDataDict(sibling_result),
        result_key="logprobs",
        tq_field="prev_logprobs",
    )

    fetched = client.get_samples(
        sample_ids=meta.sample_ids,
        partition_id="train",
        select_fields=["prev_logprobs"],
    )
    assert torch.allclose(fetched["prev_logprobs"], torch.zeros(1, 4)), (
        "TQ holds a non-leader value — duplicate-writer condition that "
        "produces -601 ILLEGAL_CLIENT on the Mooncake backend."
    )


@pytest.mark.parametrize("filtering_on", [True, False])
def test_writeback_single_worker_default_is_leader(filtering_on):
    """Single-process worker (no TP/CP/PP) is trivially a leader."""

    class _SingleWorker(TQWorkerMixin):
        def __init__(self, client: NoOpDataPlaneClient, result: dict) -> None:
            self._dp_client = client
            self._result = result

        def _local_coords(self) -> dict[str, int]:
            # No replicated axes — every axis check trivially True.
            return {}

        def get_logprobs(self, data, micro_batch_size=None):
            del data, micro_batch_size
            return BatchedDataDict(self._result)

    client = NoOpDataPlaneClient()
    meta = _seed_partition_with_one_sample(client)
    result = {"logprobs": torch.full((1, 4), 7.5)}
    if filtering_on:
        result["logprobs"][0, 2] = -torch.inf

    _SingleWorker(client, result).get_logprobs_presharded(meta)

    fetched = client.get_samples(
        sample_ids=meta.sample_ids,
        partition_id="train",
        select_fields=["prev_logprobs", "token_mask"],
    )
    torch.testing.assert_close(fetched["prev_logprobs"], result["logprobs"])
    expected_mask = torch.ones(1, 4, dtype=torch.long)
    assert torch.equal(fetched["token_mask"], expected_mask)
    assert fetched["token_mask"].dtype == torch.long


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("keep_on_gpu", [False, True])
def test_writeback_keeps_a_gpu_result_on_gpu_only_when_asked(keep_on_gpu):
    """A GDR PUT can read a GPU result directly; every other write copies it to CPU."""
    client = NoOpDataPlaneClient()
    meta = _seed_partition_with_one_sample(client)
    leader = _FakeWorker(client, is_leader=True)
    written: dict[str, torch.Tensor] = {}
    leader._write_back = lambda meta, fields: written.update(fields)  # type: ignore[method-assign]

    leader._write_back_result_field(
        meta,
        BatchedDataDict({"logprobs": torch.zeros(1, 4, device="cuda")}),
        result_key="logprobs",
        tq_field="teacher_reference_logprobs",
        keep_on_gpu=keep_on_gpu,
    )

    expected = "cuda" if keep_on_gpu else "cpu"
    assert written["teacher_reference_logprobs"].device.type == expected
