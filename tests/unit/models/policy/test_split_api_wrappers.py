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

"""CPU tests for the split-API presharded wrappers and TQPolicy fan-out.

These two layers sit between the SC driver and the backend state machine
and were previously exercised only by the GPU-gated parity test — the
latent bugs the PR #2683 review surfaced (futures consumed with the wrong
API, an unused per-microbatch return) lived exactly here. Pin the
contracts cheaply:
  - ``*_presharded`` wrappers: pass-through begin/finish/abort, the
    fetch → attach → backend chain in ``train_microbatch_presharded``
    (returning None), and the ``is_replica_leader`` tag on finish.
  - TQPolicy driver: single-data futures consumed via ``ray.get``,
    replica-twin dedup in ``finish_train_step`` aggregation, and
    ``train_microbatches_from_meta`` returning None.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from unittest.mock import MagicMock, patch

import pytest
import torch

from nemo_rl.algorithms.loss.interfaces import (
    CURR_LOGPROBS_KEY,
    SEQ_LOGPROB_KEEP_MASK_KEY,
)
from nemo_rl.data_plane import KVBatchMeta
from nemo_rl.data_plane.schema import (
    DP_TRAIN_FIELDS,
    GLOBAL_FORWARD_PAD_SEQLEN,
    MICRO_BATCH_LENGTHS,
    OPD_FULL_HIDDEN_STATES_FIELD,
    OPD_FULL_TEACHER_INDEX_FIELD,
    ROUTED_EXPERTS_FIELD,
)
from nemo_rl.data_plane.worker_mixin import TQWorkerMixin
from nemo_rl.models.policy.tq_policy import TQPolicy


class _SplitStubWorker(TQWorkerMixin):
    """Mixin host recording backend calls; fetch/attach are stubbed."""

    def __init__(
        self,
        is_leader: bool = True,
        *,
        fetched=None,
        row_order=None,
        keep_mask=None,
        curr_logprob_rows=None,
        sample_rows=None,
    ):
        self.calls: list[tuple] = []
        self._leader = is_leader
        self._fetched = fetched
        self._row_order = row_order
        self._row_outputs = {}
        if keep_mask is not None:
            self._row_outputs[SEQ_LOGPROB_KEEP_MASK_KEY] = keep_mask
        if curr_logprob_rows is not None:
            self._row_outputs[CURR_LOGPROBS_KEY] = curr_logprob_rows
        if sample_rows is not None:
            self._row_outputs["seq_logprob_error"] = sample_rows

    def _fetch(self, meta):
        self.calls.append(("fetch", meta))
        return {"data_from": meta} if self._fetched is None else self._fetched

    def _attach_or_repack_with_order(self, data, meta):
        self.calls.append(("attach", meta))
        return data, self._row_order

    def _write_back(self, meta, fields):
        self.calls.append(("write_back", meta, fields))

    def _is_replica_leader(self) -> bool:
        return self._leader

    # backend split API
    def begin_train_step(self, loss_fn, gbs=None, mbs=None):
        self.calls.append(("begin", loss_fn, gbs, mbs))

    def train_microbatch(self, data):
        self.calls.append(("train_microbatch", data))
        return self._row_outputs

    def finish_train_step(self):
        self.calls.append(("finish",))
        return {
            "global_loss": 1.0,
            "grad_norm": 0.5,
            "all_mb_metrics": {"loss": [1.0]},
        }

    def abort_train_step(self):
        self.calls.append(("abort",))


def _meta() -> KVBatchMeta:
    return KVBatchMeta(
        partition_id="train",
        task_name="train",
        sample_ids=["s0", "s1"],
    )


class TestPreshardedWrappers:
    def test_begin_forwards_args(self):
        w = _SplitStubWorker()
        loss_fn = object()
        w.begin_train_step_presharded(loss_fn=loss_fn, gbs=8, mbs=2)
        assert w.calls == [("begin", loss_fn, 8, 2)]

    def test_train_microbatch_fetches_attaches_then_dispatches(self):
        w = _SplitStubWorker()
        meta = _meta()
        out = w.train_microbatch_presharded(meta=meta)
        assert out is None  # metrics accumulate in the open-step state
        assert [c[0] for c in w.calls] == ["fetch", "attach", "train_microbatch"]
        assert w.calls[-1][1] == {"data_from": meta}

    def test_in_loss_rejections_land_in_sample_mask_in_meta_order(self):
        """Packing reordered the rows; the write must follow meta.sample_ids."""
        meta = KVBatchMeta(
            partition_id="train", task_name="train", sample_ids=["s0", "s1", "s2"]
        )
        # Fetched row j is meta row row_order[j] after the local repack.
        w = _SplitStubWorker(
            fetched={"sample_mask": torch.tensor([1.0, 1.0, 0.5])},
            row_order=[2, 0, 1],
            keep_mask=[1.0, 0.0, 1.0],
        )
        w.train_microbatch_presharded(meta=meta)
        name, written_meta, fields = w.calls[-1]
        assert name == "write_back" and written_meta is meta
        # s2 kept (1.0); s0 rejected; s1 kept with its own weight.
        assert fields["sample_mask"].tolist() == [0.0, 0.5, 1.0]

    def test_curr_logprobs_land_in_meta_order_in_the_logprob_layout(self):
        """Packing reordered the rows; each row's logprobs follow its sample id."""
        meta = KVBatchMeta(
            partition_id="train", task_name="train", sample_ids=["s0", "s1", "s2"]
        )
        w = _SplitStubWorker(
            fetched={"input_ids": torch.zeros(3, 4, dtype=torch.long)},
            row_order=[2, 0, 1],
            # A row padded wider than the batch keeps only the batch's width.
            curr_logprob_rows=[
                torch.tensor([-2.0, -2.5, -2.75, -9.0]),
                torch.tensor([-1.0]),
                torch.tensor([-3.0, -3.5]),
            ],
        )
        w.train_microbatch_presharded(meta=meta)
        name, written_meta, fields = w.calls[-1]
        assert name == "write_back" and written_meta is meta
        assert fields["curr_logprobs"].tolist() == [
            [0.0, -1.0, 0.0, 0.0],
            [0.0, -3.0, -3.5, 0.0],
            [0.0, -2.0, -2.5, -2.75],
        ]

    def test_missing_curr_logprobs_rows_fail_loudly(self):
        w = _SplitStubWorker(
            fetched={"input_ids": torch.zeros(2, 3, dtype=torch.long)},
            curr_logprob_rows=[torch.tensor([-1.0])],
        )
        with pytest.raises(RuntimeError, match="1 curr_logprobs rows"):
            w.train_microbatch_presharded(meta=_meta())

    def test_keep_mask_and_curr_logprobs_share_one_write_back(self):
        w = _SplitStubWorker(
            fetched={
                "sample_mask": torch.tensor([1.0, 1.0]),
                "input_ids": torch.zeros(2, 3, dtype=torch.long),
            },
            keep_mask=[0.0, 1.0],
            curr_logprob_rows=[torch.tensor([-1.0, -2.0]), torch.tensor([-3.0])],
        )
        w.train_microbatch_presharded(meta=_meta())
        write_backs = [c for c in w.calls if c[0] == "write_back"]
        assert len(write_backs) == 1
        fields = write_backs[0][2]
        assert fields["sample_mask"].tolist() == [0.0, 1.0]
        assert fields["curr_logprobs"].tolist() == [[0.0, -1.0, -2.0], [0.0, -3.0, 0.0]]

    def test_per_sample_output_is_written_back_in_meta_order(self):
        w = _SplitStubWorker(
            fetched={"input_ids": torch.zeros(2, 3, dtype=torch.long)},
            row_order=[1, 0],
            sample_rows=[0.5, float("nan")],
        )
        w.train_microbatch_presharded(meta=_meta())
        (write_back,) = [c for c in w.calls if c[0] == "write_back"]
        values = write_back[2]["seq_logprob_error"]
        assert values.dtype == torch.float32 and values.shape == (2,)
        assert values[0].isnan() and values[1].item() == 0.5

    @pytest.mark.parametrize(
        ("row_kwargs", "row_order", "name"),
        [
            ({"sample_rows": [0.5]}, None, "seq_logprob_error"),
            ({"sample_rows": [0.5]}, [1, 0], "seq_logprob_error"),
            ({"sample_rows": []}, None, "seq_logprob_error"),
            ({"curr_logprob_rows": []}, None, "curr_logprobs"),
        ],
    )
    def test_row_count_mismatch_fails_loudly(self, row_kwargs, row_order, name):
        w = _SplitStubWorker(
            fetched={"input_ids": torch.zeros(2, 3, dtype=torch.long)},
            row_order=row_order,
            **row_kwargs,
        )
        with pytest.raises(RuntimeError, match=f"{name} rows"):
            w.train_microbatch_presharded(meta=_meta())

    def test_mismatched_keep_mask_fails_loudly(self):
        w = _SplitStubWorker(
            fetched={"sample_mask": torch.tensor([1.0, 1.0])}, keep_mask=[1.0]
        )
        with pytest.raises(RuntimeError, match="keep mask has 1 rows"):
            w.train_microbatch_presharded(meta=_meta())

    def test_finish_tags_replica_leader(self):
        leader = _SplitStubWorker(is_leader=True)
        twin = _SplitStubWorker(is_leader=False)
        assert leader.finish_train_step_presharded()["is_replica_leader"] is True
        result = twin.finish_train_step_presharded()
        assert result["is_replica_leader"] is False
        # backend payload passes through untouched
        assert result["global_loss"] == 1.0

    def test_abort_forwards(self):
        w = _SplitStubWorker()
        w.abort_train_step_presharded()
        assert w.calls == [("abort",)]


def _make_tq_policy() -> tuple[TQPolicy, MagicMock]:
    """Bare TQPolicy with the attributes the split fan-out touches."""
    p = object.__new__(TQPolicy)
    p.cfg = {
        "train_global_batch_size": 8,
        "train_micro_batch_size": 2,
        "make_sequence_length_divisible_by": 1,
    }
    p._router_replay_enabled = False
    # opd_full off, as __init__ leaves it when the config block is absent.
    p._opd_full_field = None
    p._opd_full_teacher_index_field = None
    p._train_step_dispatches = 0
    p.flops_tracker = None
    wg = MagicMock()
    wg.run_all_workers_single_data.return_value = ["f0", "f1"]
    p.worker_group = wg
    p.sharding_annotations = MagicMock()
    p.sharding_annotations.get_axis_size.return_value = 2
    return p, wg


class TestTQPolicySplitFanout:
    @pytest.fixture
    def dynamic_batch(self) -> tuple[TQPolicy, MagicMock, KVBatchMeta]:
        policy, workers = _make_tq_policy()
        policy.dp_client = MagicMock()
        policy.use_dynamic_batches = True
        # Only the logprob budget fits three padded rows per rank.
        policy.cfg["dynamic_batching"] = {
            "enabled": True,
            "train_mb_tokens": 64,
            "logprob_mb_tokens": 192,
            "sequence_length_round": 4,
        }
        policy.dynamic_batching_args = {
            "input_key": "input_ids",
            "input_lengths_key": "input_lengths",
            "sequence_length_round": 4,
            "max_tokens_per_microbatch": 0,
        }
        meta = KVBatchMeta(
            partition_id="train",
            task_name="train",
            sample_ids=[f"s{i}" for i in range(6)],
            sequence_lengths=[64, 8, 48, 12, 24, 16],
        )
        return policy, workers, meta

    @pytest.mark.parametrize(
        "start,stop,train_widths,logprob_widths",
        [
            (0, 6, [24, 64], [64]),
            (0, 4, [12, 64], [64]),
            (4, 6, [24], [24]),
        ],
        ids=["full_batch", "streaming_first", "streaming_last"],
    )
    def test_dynamic_budgets_reach_workers(
        self,
        dynamic_batch: tuple[TQPolicy, MagicMock, KVBatchMeta],
        start: int,
        stop: int,
        train_widths: list[int],
        logprob_widths: list[int],
    ) -> None:
        policy, workers, batch = dynamic_batch
        meta = batch.slice(start, stop)
        policy.get_logprobs_from_meta(meta)
        policy.get_reference_policy_logprobs_from_meta(meta)
        policy.train_microbatches_from_meta(meta)

        calls = workers.run_all_workers_sharded_data.call_args_list
        expected = (logprob_widths, logprob_widths, train_widths)
        for call, widths in zip(calls, expected, strict=True):
            shards = call.kwargs["meta"]
            assert len(shards) == 2
            for shard in shards:
                assert shard.extra_info[MICRO_BATCH_LENGTHS] == [widths]

    def test_dynamic_batch_splits_automatically_at_dp_multiple(
        self, dynamic_batch: tuple[TQPolicy, MagicMock, KVBatchMeta]
    ) -> None:
        policy, workers, meta = dynamic_batch
        # Two rows fit DP=2 but not the static microbatch alignment of four.
        policy.cfg["train_max_physical_rows_per_dispatch"] = 2
        policy.validate_dispatch_limits(train=True, logprobs=True)
        policy.get_logprobs_from_meta(meta)
        policy.get_reference_policy_logprobs_from_meta(meta)
        policy.train_microbatches_from_meta(meta)

        calls = workers.run_all_workers_sharded_data.call_args_list
        assert len(calls) == 9
        for stage, task in enumerate(("prev_lp", "ref_lp", "train")):
            for index, width in enumerate((64, 48, 24)):
                shards = calls[3 * stage + index].kwargs["meta"]
                assert [shard.size for shard in shards] == [1, 1]
                assert {shard.sample_ids[0] for shard in shards} == set(
                    meta.sample_ids[2 * index : 2 * index + 2]
                )
                for shard in shards:
                    assert shard.task_name == task
                    assert shard.extra_info[MICRO_BATCH_LENGTHS] == [[width]]

    def test_dynamic_invalid_metadata_rejected_before_fanout(self):
        policy, worker_group = _make_tq_policy()
        policy.use_dynamic_batches = True
        policy.cfg["dynamic_batching"] = {"train_mb_tokens": 16}
        policy.dynamic_batching_args = {
            "input_key": "input_ids",
            "input_lengths_key": "input_lengths",
            "sequence_length_round": 4,
        }
        meta = _meta()
        meta.sequence_lengths = [8, 17]
        with pytest.raises(ValueError, match="exceeds dynamic token budget"):
            policy.train_microbatches_from_meta(meta)
        worker_group.run_all_workers_sharded_data.assert_not_called()

    @pytest.mark.parametrize(
        "dispatch",
        [
            TQPolicy.get_logprobs_from_meta,
            TQPolicy.get_reference_policy_logprobs_from_meta,
            TQPolicy.train_microbatches_from_meta,
        ],
    )
    def test_cancellation_during_sharding_prevents_submission(
        self, dispatch: Callable[..., None]
    ) -> None:
        policy, workers = _make_tq_policy()
        stop_event = threading.Event()

        def shard(
            meta: KVBatchMeta, **kwargs: object
        ) -> tuple[list[KVBatchMeta], None]:
            stop_event.set()
            return [meta.slice(0, 1), meta.slice(1, 2)], None

        with patch(
            "nemo_rl.models.policy.tq_policy.shard_meta_for_dp", side_effect=shard
        ):
            dispatch(policy, _meta(), stop_event=stop_event)
        assert stop_event.is_set()
        workers.run_all_workers_sharded_data.assert_not_called()

    def test_pause_with_offloading_waits_for_all_workers(self):
        p, wg = _make_tq_policy()
        with (
            patch("nemo_rl.models.policy.tq_policy.ray") as mock_ray,
            patch(
                "nemo_rl.models.policy.tq_policy.trace_context_kwargs",
                return_value={"trace_context": "parent-span"},
            ),
        ):
            assert p.pause_train_step_with_offloading() is None
        wg.run_all_workers_single_data.assert_called_once_with(
            "pause_train_step_with_offloading", trace_context="parent-span"
        )
        mock_ray.get.assert_called_once_with(["f0", "f1"])

    def test_begin_consumes_single_data_futures_with_ray_get(self):
        """run_all_workers_single_data returns plain ObjectRefs, not a
        MultiWorkerFuture — the fan-out must ray.get them (PR #2683
        review; first execution of this path raised AttributeError)."""
        p, wg = _make_tq_policy()
        with patch("nemo_rl.models.policy.tq_policy.ray") as mock_ray:
            p.begin_train_step(loss_fn="LF")
        wg.run_all_workers_single_data.assert_called_once_with(
            "begin_train_step_presharded", loss_fn="LF", gbs=8, mbs=2
        )
        mock_ray.get.assert_called_once_with(["f0", "f1"])
        wg.get_all_worker_results.assert_not_called()

    def test_train_microbatches_from_meta_dispatches_and_returns_none(self):
        p, wg = _make_tq_policy()
        meta = _meta()
        with (
            patch.object(TQPolicy, "_stamp_pad_seqlen"),
            patch.object(TQPolicy, "_packing_args", return_value=(None, None)),
            patch(
                "nemo_rl.models.policy.tq_policy.shard_meta_for_dp",
                return_value=([meta, meta], None),
            ) as mock_shard,
        ):
            out = p.train_microbatches_from_meta(meta)
        assert out is None
        train_meta = mock_shard.call_args.args[0]
        assert train_meta.fields == list(DP_TRAIN_FIELDS)
        assert ROUTED_EXPERTS_FIELD not in train_meta.fields
        assert (
            wg.run_all_workers_sharded_data.call_args.args[0]
            == "train_microbatch_presharded"
        )
        # sharded dispatch returns a MultiWorkerFuture → waited via
        # get_all_worker_results (unlike the single-data fan-outs)
        wg.get_all_worker_results.assert_called_once()

    def test_train_microbatches_bound_physical_rows_per_dispatch(self):
        p, wg = _make_tq_policy()
        # Static batching: dp_world=2, train_micro_batch_size=2 -> alignment=4.
        p.cfg["train_max_physical_rows_per_dispatch"] = 8
        meta = KVBatchMeta(
            partition_id="train",
            task_name="train",
            sample_ids=[f"s{i}" for i in range(12)],
            sequence_lengths=[10 + i for i in range(12)],
        )
        with (
            patch("nemo_rl.models.policy.tq_policy.ray") as mock_ray,
            patch.object(TQPolicy, "_stamp_pad_seqlen"),
            patch.object(TQPolicy, "_packing_args", return_value=(None, None)),
        ):
            mock_ray.get.return_value = [
                {"global_loss": 1.0, "grad_norm": 0.5, "all_mb_metrics": {}}
            ]
            p.begin_train_step(loss_fn="LF")
            assert p.train_microbatches_from_meta(meta) is None
            # Partitions accumulate into the caller's already-open step.
            assert wg.run_all_workers_single_data.call_count == 1
            assert p.finish_train_step()["policy_train_dispatches"] == 2

        # Exercises the real shard_meta_for_dp: partitions of 8 and 4 split into
        # (4, 4) and (2, 2) rows per DP rank, preserving microbatch divisibility.
        assert wg.run_all_workers_sharded_data.call_count == 2
        assert wg.get_all_worker_results.call_count == 2
        dispatched = [
            call.kwargs["meta"]
            for call in wg.run_all_workers_sharded_data.call_args_list
        ]
        assert [[m.sample_ids for m in dp_metas] for dp_metas in dispatched] == [
            [["s0", "s1", "s2", "s3"], ["s4", "s5", "s6", "s7"]],
            [["s8", "s9"], ["s10", "s11"]],
        ]
        assert [[m.sequence_lengths for m in dp_metas] for dp_metas in dispatched] == [
            [[10, 11, 12, 13], [14, 15, 16, 17]],
            [[18, 19], [20, 21]],
        ]

    @pytest.mark.parametrize("configured,override", [(2, 1), (1, 2)])
    def test_train_row_cap_uses_open_step_microbatch_size(
        self, configured: int, override: int
    ) -> None:
        policy, workers = _make_tq_policy()
        policy.cfg["train_micro_batch_size"] = configured
        policy.cfg["train_max_physical_rows_per_dispatch"] = 2
        meta = KVBatchMeta(
            partition_id="train",
            task_name="train",
            sample_ids=[f"s{i}" for i in range(8)],
            sequence_lengths=[16] * 8,
        )
        with patch("nemo_rl.models.policy.tq_policy.ray"):
            policy.begin_train_step(loss_fn="LF", mbs=override)
        assert workers.run_all_workers_single_data.call_args.kwargs["mbs"] == override
        if override == 1:
            policy.train_microbatches_from_meta(meta)
            assert workers.run_all_workers_sharded_data.call_count == 4
        else:
            with pytest.raises(ValueError, match="dispatch alignment 4"):
                policy.train_microbatches_from_meta(meta)
            workers.run_all_workers_sharded_data.assert_not_called()

    def test_train_microbatches_bound_physical_rows_with_packing_real_sharder(self):
        p, wg = _make_tq_policy()
        p.sharding_annotations.get_axis_size.return_value = 8
        p.cfg["train_max_physical_rows_per_dispatch"] = 16
        meta = KVBatchMeta(
            partition_id="train",
            task_name="train",
            sample_ids=[f"s{i}" for i in range(40)],
            sequence_lengths=[16 + (i % 7) * 4 for i in range(40)],
        )
        spa = {
            "max_tokens_per_microbatch": 128,
            "input_key": "input_ids",
            "input_lengths_key": "input_lengths",
            "algorithm": "modified_first_fit_decreasing",
            "sequence_length_pad_multiple": 1,
        }
        with (
            patch.object(TQPolicy, "_stamp_pad_seqlen"),
            patch.object(TQPolicy, "_packing_args", return_value=(spa, None)),
        ):
            assert p.train_microbatches_from_meta(meta) is None

        # 40 rows partitioned by 16 -> 16 + 16 + 8; every partition stays DP=8 aligned.
        assert wg.run_all_workers_sharded_data.call_count == 3
        dispatched = [
            call.kwargs["meta"]
            for call in wg.run_all_workers_sharded_data.call_args_list
        ]
        assert [sum(m.size for m in dp_metas) for dp_metas in dispatched] == [16, 16, 8]
        assert all(len(dp_metas) == 8 for dp_metas in dispatched)
        flattened = [
            sid for dp_metas in dispatched for m in dp_metas for sid in m.sample_ids
        ]
        assert sorted(flattened) == sorted(meta.sample_ids)

    @pytest.mark.parametrize(
        "method",
        ["get_logprobs_from_meta", "get_reference_policy_logprobs_from_meta"],
    )
    def test_logprob_dispatch_bound_defaults_to_the_training_bound(self, method):
        p, wg = _make_tq_policy()
        # The last two rows must make one logprob microbatch on each DP rank.
        p.cfg["logprob_batch_size"] = 1
        p.cfg["train_max_physical_rows_per_dispatch"] = 4
        meta = KVBatchMeta(
            partition_id="train",
            task_name="train",
            sample_ids=[f"s{i}" for i in range(6)],
            sequence_lengths=[10, 11, 12, 13, 14, 15],
            extra_info={GLOBAL_FORWARD_PAD_SEQLEN: 128},
            tags=[{"row": i} for i in range(6)],
        )
        with patch.object(TQPolicy, "_packing_args", return_value=(None, None)):
            getattr(p, method)(meta)

        assert wg.run_all_workers_sharded_data.call_count == 2
        dispatched = [
            call.kwargs["meta"]
            for call in wg.run_all_workers_sharded_data.call_args_list
        ]
        assert [[m.sample_ids for m in dp_metas] for dp_metas in dispatched] == [
            [["s0", "s1"], ["s2", "s3"]],
            [["s4"], ["s5"]],
        ]
        # Each dispatch re-mints its own pad target, without mutating the
        # controller's metadata or detaching the per-row tags from their IDs.
        assert [
            [m.extra_info[GLOBAL_FORWARD_PAD_SEQLEN] for m in dp_metas]
            for dp_metas in dispatched
        ] == [[13, 13], [15, 15]]
        assert [tag for dp_metas in dispatched for m in dp_metas for tag in m.tags] == (
            meta.tags
        )
        assert meta.extra_info[GLOBAL_FORWARD_PAD_SEQLEN] == 128
        assert wg.get_all_worker_results.call_count == 2

        p.cfg["logprob_max_physical_rows_per_dispatch"] = None
        wg.reset_mock()
        with patch.object(TQPolicy, "_packing_args", return_value=(None, None)):
            getattr(p, method)(meta)
        assert wg.run_all_workers_sharded_data.call_count == 1

    @pytest.mark.parametrize(
        "field",
        [
            "train_max_physical_rows_per_dispatch",
            "logprob_max_physical_rows_per_dispatch",
        ],
    )
    def test_invalid_direct_config_is_rejected_before_workers_start(self, field):
        with patch("nemo_rl.models.policy.tq_policy.Policy.__init__") as init:
            with pytest.raises(ValueError, match=field):
                TQPolicy(
                    cluster=MagicMock(),
                    config={field: True},
                    tokenizer=MagicMock(),
                    dp_cfg=MagicMock(),
                )
        init.assert_not_called()

    def test_physical_row_bound_rejects_dp_misalignment(self):
        p, _ = _make_tq_policy()
        # DP=8 with sequence packing -> alignment=8; 40 rows works unsplit,
        # but limit=30 would split into 30+10 and fail DP divisibility.
        p.sharding_annotations.get_axis_size.return_value = 8
        p.cfg["train_max_physical_rows_per_dispatch"] = 30
        meta = KVBatchMeta(
            partition_id="train",
            task_name="train",
            sample_ids=[f"s{i}" for i in range(40)],
            sequence_lengths=[16] * 40,
        )
        spa = {
            "max_tokens_per_microbatch": 128,
            "input_key": "input_ids",
            "input_lengths_key": "input_lengths",
            "algorithm": "modified_first_fit_decreasing",
            "sequence_length_pad_multiple": 1,
        }
        with (
            patch.object(TQPolicy, "_packing_args", return_value=(spa, None)),
            pytest.raises(
                ValueError,
                match="train_max_physical_rows_per_dispatch=30 must be divisible by the dispatch alignment 8",
            ),
        ):
            p.train_microbatches_from_meta(meta)

    def test_physical_row_bound_rejects_static_microbatch_misalignment(self):
        p, _ = _make_tq_policy()
        # Static batching with DP=4, train_micro_batch_size=2 -> alignment=8;
        # limit=12 gives 3 rows per rank, which is not divisible by mbs=2.
        p.sharding_annotations.get_axis_size.return_value = 4
        p.cfg["train_micro_batch_size"] = 2
        p.cfg["train_max_physical_rows_per_dispatch"] = 12
        meta = KVBatchMeta(
            partition_id="train",
            task_name="train",
            sample_ids=[f"s{i}" for i in range(24)],
            sequence_lengths=[16] * 24,
        )
        with (
            patch.object(TQPolicy, "_packing_args", return_value=(None, None)),
            pytest.raises(
                ValueError,
                match="train_max_physical_rows_per_dispatch=12 must be divisible by the dispatch alignment 8",
            ),
        ):
            p.train_microbatches_from_meta(meta)

    @pytest.mark.parametrize(
        "method",
        ["get_logprobs_from_meta", "get_reference_policy_logprobs_from_meta"],
    )
    @pytest.mark.parametrize("explicit", [False, True])
    def test_logprob_row_bound_rejects_static_logprob_batch_size_misalignment(
        self, method, explicit
    ):
        p, wg = _make_tq_policy()
        p.sharding_annotations.get_axis_size.return_value = 4
        if explicit:
            p.cfg["train_micro_batch_size"] = 1
            p.cfg["logprob_batch_size"] = 2
        p.cfg["logprob_max_physical_rows_per_dispatch"] = 12
        meta = KVBatchMeta(
            partition_id="train",
            task_name="train",
            sample_ids=[f"s{i}" for i in range(24)],
            sequence_lengths=[16] * 24,
        )
        with (
            patch.object(TQPolicy, "_packing_args", return_value=(None, None)),
            pytest.raises(
                ValueError,
                match="logprob_max_physical_rows_per_dispatch=12 must be divisible by the dispatch alignment 8",
            ),
        ):
            getattr(p, method)(meta)
        wg.run_all_workers_sharded_data.assert_not_called()

        # A caller override takes precedence over both configured sizes.
        with patch.object(TQPolicy, "_packing_args", return_value=(None, None)):
            getattr(p, method)(meta, micro_batch_size=1)
        dispatches = wg.run_all_workers_sharded_data.call_args_list
        assert [[m.size for m in call.kwargs["meta"]] for call in dispatches] == [
            [3, 3, 3, 3],
            [3, 3, 3, 3],
        ]
        assert [
            call.kwargs["common_kwargs"]["micro_batch_size"] for call in dispatches
        ] == [1, 1]

    def test_train_microbatches_fetches_only_requested_fields(self):
        p, _ = _make_tq_policy()
        meta = _meta()
        train_fields = tuple(
            field
            for field in DP_TRAIN_FIELDS
            if field not in {"prev_logprobs", "reference_policy_logprobs"}
        )
        with (
            patch.object(TQPolicy, "_stamp_pad_seqlen"),
            patch.object(TQPolicy, "_packing_args", return_value=(None, None)),
            patch(
                "nemo_rl.models.policy.tq_policy.shard_meta_for_dp",
                return_value=([meta, meta], None),
            ) as mock_shard,
        ):
            p.train_microbatches_from_meta(meta, train_fields=train_fields)

        train_meta = mock_shard.call_args.args[0]
        assert train_meta.fields == list(train_fields)

    def test_train_microbatches_requests_routed_experts_for_router_replay(self):
        p, _ = _make_tq_policy()
        p._router_replay_enabled = True
        meta = _meta()
        with (
            patch.object(TQPolicy, "_stamp_pad_seqlen"),
            patch.object(TQPolicy, "_packing_args", return_value=(None, None)),
            patch(
                "nemo_rl.models.policy.tq_policy.shard_meta_for_dp",
                return_value=([meta, meta], None),
            ) as mock_shard,
        ):
            p.train_microbatches_from_meta(meta)

        train_meta = mock_shard.call_args.args[0]
        assert train_meta.fields == [*DP_TRAIN_FIELDS, ROUTED_EXPERTS_FIELD]

    def test_finish_dedupes_replica_twins(self):
        """TP/CP twins return identical metric copies; aggregating without
        the is_replica_leader filter inflates every per-token metric."""

        def _result(leader: bool) -> dict:
            return {
                "global_loss": 1.0,
                "grad_norm": 0.5,
                "all_mb_metrics": {"loss": [0.1]},
                "is_replica_leader": leader,
            }

        p, wg = _make_tq_policy()
        with patch("nemo_rl.models.policy.tq_policy.ray") as mock_ray:
            # 2 DP leaders + 2 TP twins
            mock_ray.get.return_value = [
                _result(True),
                _result(False),
                _result(True),
                _result(False),
            ]
            out = p.finish_train_step()
        assert out["all_mb_metrics"]["loss"] == [0.1, 0.1]  # twins dropped
        # _aggregate_train_results surfaces global_loss under "loss"
        assert out["loss"] == 1.0

    def test_finish_surfaces_draft_grad_norm(self):
        p, _ = _make_tq_policy()
        with patch("nemo_rl.models.policy.tq_policy.ray") as mock_ray:
            mock_ray.get.return_value = [
                {
                    "global_loss": 1.0,
                    "grad_norm": 0.5,
                    "draft_grad_norm": 0.25,
                    "all_mb_metrics": {"draft_loss": [0.1]},
                    "is_replica_leader": True,
                }
            ]
            out = p.finish_train_step()

        assert out["draft_grad_norm"] == 0.25

    def test_finish_propagates_mtp_metrics(self):
        """Worker-reduced MTP metrics survive the TQPolicy aggregation layer."""
        p, _ = _make_tq_policy()
        with patch("nemo_rl.models.policy.tq_policy.ray") as mock_ray:
            mock_ray.get.return_value = [
                {
                    "global_loss": 1.0,
                    "grad_norm": 0.5,
                    "all_mb_metrics": {"loss": [0.1]},
                    "mtp_metrics": {
                        "mtp_1_loss": 0.25,
                        "mtp_1_acceptance_rate": 75.0,
                        "grad_norm": 1.25,
                    },
                    "is_replica_leader": True,
                }
            ]
            out = p.finish_train_step()

        assert out["mtp_metrics"] == {
            "mtp_1_loss": 0.25,
            "mtp_1_acceptance_rate": 75.0,
            "grad_norm": 1.25,
        }

    def test_abort_consumes_single_data_futures_with_ray_get(self):
        p, wg = _make_tq_policy()
        with patch("nemo_rl.models.policy.tq_policy.ray") as mock_ray:
            p.abort_train_step()
        wg.run_all_workers_single_data.assert_called_once_with(
            "abort_train_step_presharded"
        )
        mock_ray.get.assert_called_once_with(["f0", "f1"])


class TestTQPolicyOPDFullColumn:
    def test_train_microbatches_request_the_teacher_payload_column(self):
        p, _ = _make_tq_policy()
        p._opd_full_field = OPD_FULL_HIDDEN_STATES_FIELD
        # The hidden-state path also routes per row, so the train fetch has to
        # carry the teacher-identity column: without it the loss silently
        # projects every row through whichever teacher's LM head comes first.
        p._opd_full_teacher_index_field = OPD_FULL_TEACHER_INDEX_FIELD
        meta = _meta()
        with (
            patch.object(TQPolicy, "_stamp_pad_seqlen"),
            patch.object(TQPolicy, "_packing_args", return_value=(None, None)),
            patch(
                "nemo_rl.models.policy.tq_policy.shard_meta_for_dp",
                return_value=([meta, meta], None),
            ) as mock_shard,
        ):
            p.train_microbatches_from_meta(meta)

        train_meta = mock_shard.call_args.args[0]
        assert train_meta.fields == [
            *DP_TRAIN_FIELDS,
            OPD_FULL_HIDDEN_STATES_FIELD,
            OPD_FULL_TEACHER_INDEX_FIELD,
        ]
