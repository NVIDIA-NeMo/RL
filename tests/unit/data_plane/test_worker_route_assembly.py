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
"""Policy-worker deferred route assembly tests."""

from __future__ import annotations

from collections import Counter
from functools import partial

import pytest
import torch
from tensordict import TensorDict

nemo_gym = pytest.importorskip("nemo_gym.token_id_capture.staging")

from nemo_gym.token_id_capture.staging.digest import (  # noqa: E402
    compute_extras_digest,
)

from nemo_rl.data_plane import KVBatchMeta  # noqa: E402
from nemo_rl.data_plane.schema import (  # noqa: E402
    ROUTE_ENCODING_ENVELOPE,
    ROUTE_ENCODING_TENSOR,
    ROUTE_PASSTHROUGH_FLAG,
    ROUTE_PLAN_TAG,
    ROUTED_EXPERTS_ENCODING_FIELD,
    ROUTED_EXPERTS_FIELD,
    ROUTED_EXTRAS_METADATA_FIELD,
)
from nemo_rl.data_plane.worker_mixin import TQWorkerMixin  # noqa: E402
from nemo_rl.distributed.batched_data_dict import BatchedDataDict  # noqa: E402
from nemo_rl.experience.route_assembly import (  # noqa: E402
    RouteFragment,
    RouteLayout,
    execute_route_plan,
)
from nemo_rl.experience.route_plan import (  # noqa: E402
    ROUTE_PLAN_SCHEMA_VERSION,
    RouteAssemblyPlan,
    RouteSpan,
    decode_route_plan,
    encode_route_plan,
)
from nemo_rl.utils.routed_experts_codec import (  # noqa: E402
    encode_routed_experts,
    routed_experts_tensor_metadata,
)
from tests.unit.data_plane.test_leader_broadcast import _run_two_ranks  # noqa: E402

pytestmark = pytest.mark.nemo_gym


class _Rows(dict):
    def __init__(self, routed: list[torch.Tensor], encoding: int) -> None:
        super().__init__(
            {
                ROUTED_EXPERTS_FIELD: routed,
                ROUTED_EXPERTS_ENCODING_FIELD: [
                    torch.tensor([encoding], dtype=torch.int64) for _ in routed
                ],
                ROUTED_EXTRAS_METADATA_FIELD: [
                    torch.tensor(list(b"{}"), dtype=torch.uint8) for _ in routed
                ],
            }
        )
        self.batch_size = (len(routed),)


class _RouteClient:
    def __init__(
        self,
        fragments: dict[str, torch.Tensor],
        encoding: int = ROUTE_ENCODING_ENVELOPE,
    ) -> None:
        self.fragments = fragments
        self.encoding = encoding
        self.calls: list[list[str]] = []

    def get_samples(self, *, sample_ids, partition_id, select_fields):
        assert partition_id == "staging"
        assert select_fields == [
            ROUTED_EXPERTS_FIELD,
            ROUTED_EXPERTS_ENCODING_FIELD,
            ROUTED_EXTRAS_METADATA_FIELD,
        ]
        self.calls.append(list(sample_ids))
        return _Rows([self.fragments[key] for key in sample_ids], self.encoding)


class _Worker(TQWorkerMixin):
    def __init__(
        self,
        client: _RouteClient,
        layout: RouteLayout = RouteLayout.compressed(num_moe_layers=1, top_k=2),
    ) -> None:
        self._dp_client = client
        self._route_fallback_counts = Counter()
        self._layout = layout

    def _routed_experts_layout(self) -> RouteLayout:
        return self._layout


def _plan(
    spans: tuple[RouteSpan, ...], *, expected: int, cleanup: tuple[str, ...]
) -> dict:
    return encode_route_plan(
        RouteAssemblyPlan(
            schema_version=ROUTE_PLAN_SCHEMA_VERSION,
            staging_partition="staging",
            spans=spans,
            cleanup_staging_keys=cleanup,
            expected_token_length=expected,
        )
    )


def _span(
    client: _RouteClient,
    staging_key: str,
    carry_len: int,
    generation_len: int,
    staged_route_len: int,
) -> RouteSpan:
    routes = client.fragments[staging_key]
    extras_digest = compute_extras_digest(
        {
            ROUTED_EXPERTS_FIELD: routed_experts_tensor_metadata(routes)
            if client.encoding == ROUTE_ENCODING_TENSOR
            else encode_routed_experts(routes)
        }
    )
    return RouteSpan(
        staging_key,
        carry_len,
        generation_len,
        staged_route_len,
        extras_digest_version=1,
        extras_digest=extras_digest,
    )


def _meta(plans: list[dict], lengths: list[int]) -> tuple[KVBatchMeta, BatchedDataDict]:
    meta = KVBatchMeta(
        partition_id="canonical",
        task_name="train",
        sample_ids=[f"row{i}" for i in range(len(plans))],
        fields=["input_ids", "input_lengths"],
        sequence_lengths=lengths,
        tags=[{ROUTE_PLAN_TAG: plan} for plan in plans],
        extra_info={ROUTE_PASSTHROUGH_FLAG: True},
    )
    data = BatchedDataDict(
        {
            "input_ids": torch.zeros((len(plans), max(lengths) + 1), dtype=torch.long),
            "input_lengths": torch.tensor(lengths, dtype=torch.long),
        }
    )
    return meta, data


@pytest.mark.parametrize("encoding", [ROUTE_ENCODING_ENVELOPE, ROUTE_ENCODING_TENSOR])
def test_worker_coalesces_keys_and_replays_full_tail_and_placeholder(
    encoding: int,
) -> None:
    fragments = {
        "r/c0": torch.tensor([[[10, 11]], [[12, 13]]], dtype=torch.int16),
        "r/c1": torch.tensor([[[22, 23]]], dtype=torch.int16),
    }
    client = _RouteClient(fragments, encoding)
    worker = _Worker(client)
    plans = [
        _plan(
            (
                _span(client, "r/c0", 0, 2, 2),
                _span(client, "r/c1", 1, 1, 1),
            ),
            expected=4,
            cleanup=("r/c0", "r/c1", "r/off_chain"),
        ),
        _plan((), expected=1, cleanup=("r/rejected",)),
    ]
    meta, data = _meta(plans, [4, 1])

    result = worker._maybe_assemble_routed_experts(meta, data)

    assert client.calls == [["r/c0", "r/c1"]]
    routed = result[ROUTED_EXPERTS_FIELD]
    assert routed.dtype == torch.int16
    rows = routed.unbind()
    assert [tuple(row.shape) for row in rows] == [(4, 1, 2), (1, 1, 2)]
    assert rows[0][:, 0].tolist() == [
        [10, 11],
        [12, 13],
        [-1, -1],
        [22, 23],
    ]
    assert bool(rows[1].eq(-1).all())
    assert not worker._route_fallback_counts


def test_wrong_model_shape_falls_back_for_entire_rollout() -> None:
    client = _RouteClient({"r/c0": torch.tensor([[[10]], [[11]]], dtype=torch.int16)})
    worker = _Worker(client)
    plan = _plan(
        (_span(client, "r/c0", 0, 2, 2),),
        expected=2,
        cleanup=("r/c0",),
    )
    meta, data = _meta([plan], [2])

    routed = worker._maybe_assemble_routed_experts(meta, data)[ROUTED_EXPERTS_FIELD]

    assert bool(routed.values().eq(-1).all())
    assert worker._route_fallback_counts == Counter({"fragment_model_shape": 1})


@pytest.mark.parametrize("encoding", [ROUTE_ENCODING_ENVELOPE, ROUTE_ENCODING_TENSOR])
def test_tampered_fragment_falls_back_for_entire_rollout(encoding: int) -> None:
    client = _RouteClient(
        {"r/c0": torch.tensor([[[10, 11]], [[12, 13]]], dtype=torch.int16)}, encoding
    )
    worker = _Worker(client)
    span = _span(client, "r/c0", 0, 2, 2)
    client.fragments["r/c0"][0, 0, 0] = 999
    meta, data = _meta(
        [_plan((span,), expected=2, cleanup=("r/c0",))],
        [2],
    )

    routed = worker._maybe_assemble_routed_experts(meta, data)[ROUTED_EXPERTS_FIELD]

    assert bool(routed.values().eq(-1).all())
    assert worker._route_fallback_counts == Counter({"fragment_integrity": 1})


def test_full_layer_fragment_keeps_only_moe_columns() -> None:
    """vLLM stages one route column per transformer layer; a hybrid model
    trains only its MoE layers, so the worker must select those columns
    instead of rejecting the fragment as a model-shape mismatch."""
    # 4 transformer layers, MoE at layers 2 and 4, top_k=2. Column values
    # encode (layer, slot) so the selection is checkable by eye.
    fragment = torch.tensor(
        [
            [[10, 11], [20, 21], [30, 31], [40, 41]],
            [[12, 13], [22, 23], [32, 33], [42, 43]],
        ],
        dtype=torch.int16,
    )
    client = _RouteClient({"r/c0": fragment})
    worker = _Worker(
        client,
        RouteLayout(moe_layer_numbers=(2, 4), total_num_layers=4, top_k=2),
    )
    plan = _plan((_span(client, "r/c0", 0, 2, 2),), expected=2, cleanup=("r/c0",))
    meta, data = _meta([plan], [2])

    routed = worker._maybe_assemble_routed_experts(meta, data)[ROUTED_EXPERTS_FIELD]

    [row] = routed.unbind()
    assert row.tolist() == [
        [[20, 21], [40, 41]],
        [[22, 23], [42, 43]],
    ]
    assert not worker._route_fallback_counts


def test_fragment_matching_neither_layout_falls_back() -> None:
    # 3 layers matches neither the 2 MoE layers nor the 4 total layers.
    fragment = torch.tensor(
        [[[10, 11], [20, 21], [30, 31]], [[12, 13], [22, 23], [32, 33]]],
        dtype=torch.int16,
    )
    client = _RouteClient({"r/c0": fragment})
    worker = _Worker(
        client,
        RouteLayout(moe_layer_numbers=(2, 4), total_num_layers=4, top_k=2),
    )
    plan = _plan((_span(client, "r/c0", 0, 2, 2),), expected=2, cleanup=("r/c0",))
    meta, data = _meta([plan], [2])

    routed = worker._maybe_assemble_routed_experts(meta, data)[ROUTED_EXPERTS_FIELD]

    assert bool(routed.eq(-1).all())
    assert worker._route_fallback_counts == Counter({"fragment_model_shape": 1})


def test_executor_assembles_a_row_in_the_callers_tensor() -> None:
    """The worker hands the executor each row's slice of the batch table."""
    fragment = torch.tensor(
        [
            [[10, 11], [20, 21], [30, 31], [40, 41]],
            [[12, 13], [22, 23], [32, 33], [42, 43]],
        ],
        dtype=torch.int16,
    )
    client = _RouteClient({"r/c0": fragment}, ROUTE_ENCODING_TENSOR)
    plan = decode_route_plan(
        _plan((_span(client, "r/c0", 0, 2, 2),), expected=2, cleanup=("r/c0",))
    )
    table = torch.full((4, 2, 2), 7, dtype=torch.int16)

    routed, reason = execute_route_plan(
        plan,
        {"r/c0": RouteFragment(fragment, ROUTE_ENCODING_TENSOR, b"{}")},
        layout=RouteLayout(moe_layer_numbers=(2, 4), total_num_layers=4, top_k=2),
        canonical_len=2,
        out=table[1:3],
    )

    assert reason is None
    assert routed.data_ptr() == table[1:3].data_ptr()
    assert table.tolist() == [
        [[7, 7], [7, 7]],
        [[20, 21], [40, 41]],
        [[22, 23], [42, 43]],
        [[7, 7], [7, 7]],
    ]


class _NestedRouteClient(_RouteClient):
    """Returns columns as the TransferQueue client does: routes nested, the rest stacked."""

    def get_samples(self, *, sample_ids, partition_id, select_fields):
        rows = super().get_samples(
            sample_ids=sample_ids,
            partition_id=partition_id,
            select_fields=select_fields,
        )
        rows[ROUTED_EXPERTS_FIELD] = torch.nested.as_nested_tensor(
            rows[ROUTED_EXPERTS_FIELD], layout=torch.jagged
        )
        for field in (ROUTED_EXPERTS_ENCODING_FIELD, ROUTED_EXTRAS_METADATA_FIELD):
            rows[field] = torch.stack(rows[field])
        return rows


def _two_row_step(
    client_type: type[_RouteClient] = _RouteClient,
) -> tuple[_RouteClient, list[dict], list[int]]:
    client = client_type(
        {
            "r/c0": torch.tensor([[[10, 11]], [[12, 13]]], dtype=torch.int16),
            "s/c0": torch.tensor([[[20, 21]]], dtype=torch.int16),
        }
    )
    plans = [
        _plan((_span(client, "r/c0", 0, 2, 2),), expected=2, cleanup=("r/c0",)),
        _plan((_span(client, "s/c0", 0, 1, 1),), expected=1, cleanup=("s/c0",)),
    ]
    return client, plans, [2, 1]


def test_nested_route_column_gives_the_same_table() -> None:
    tables = []
    for client_type in (_RouteClient, _NestedRouteClient):
        client, plans, lengths = _two_row_step(client_type)
        worker = _Worker(client)
        routed = worker._maybe_assemble_routed_experts(*_meta(plans, lengths))
        tables.append(routed[ROUTED_EXPERTS_FIELD])

    assert torch.equal(tables[0].values(), tables[1].values())
    assert torch.equal(tables[0].offsets(), tables[1].offsets())


def test_rows_are_assembled_in_their_own_part_of_the_table() -> None:
    """More rows than assembly threads, one failing, each of its own length."""
    fragments = {
        f"r{row}/c0": torch.full((row % 5 + 1, 1, 2), row, dtype=torch.int16)
        for row in range(40)
    }
    client = _RouteClient(fragments)
    worker = _Worker(client)
    plans = [
        _plan(
            (_span(client, key, 0, len(routes), len(routes)),),
            expected=len(routes),
            cleanup=(key,),
        )
        for key, routes in fragments.items()
    ]
    client.fragments["r7/c0"][0, 0, 0] = 999
    meta, data = _meta(plans, [len(routes) for routes in fragments.values()])

    routed = worker._maybe_assemble_routed_experts(meta, data)[ROUTED_EXPERTS_FIELD]

    for row, got in enumerate(routed.unbind()):
        assert got.shape == (row % 5 + 1, 1, 2)
        assert bool(got.eq(-1 if row == 7 else row).all())
    assert worker._route_fallback_counts == Counter({"fragment_integrity": 1})


# ── the table a fetch keeps for the next fetch of the same rows ────────────


class _StepClient(_NestedRouteClient):
    """Also serves the step's canonical rows and accepts the logprob write-back."""

    lengths: dict[str, int]

    def get_samples(self, *, sample_ids, partition_id, select_fields):
        if partition_id == "staging":
            return super().get_samples(
                sample_ids=sample_ids,
                partition_id=partition_id,
                select_fields=select_fields,
            )
        lengths = [self.lengths[sample_id] for sample_id in sample_ids]
        return TensorDict(
            {
                "input_ids": torch.nested.as_nested_tensor(
                    [torch.arange(length) for length in lengths], layout=torch.jagged
                ),
                "input_lengths": torch.tensor(lengths),
            },
            batch_size=[len(lengths)],
        )

    def put_samples(self, *, sample_ids, partition_id, fields) -> None:
        pass


class _StepWorker(_Worker):
    """A worker whose model calls record the route table they are handed."""

    group = None
    rank = 0

    def __init__(self, client: _RouteClient) -> None:
        super().__init__(client)
        self.handed: list[torch.Tensor] = []
        self.model_fails = False

    def _get_replica_group(self):
        return self.group

    def _local_coords(self) -> dict[str, int]:
        return {"tensor_parallel": self.rank}

    def _run_model(self, data: BatchedDataDict | None = None) -> None:
        if data is not None:
            self.handed.append(data[ROUTED_EXPERTS_FIELD])
        if self.model_fails:
            raise ArithmeticError("the model failed")

    def get_logprobs(self, data, micro_batch_size=None) -> BatchedDataDict:
        self._run_model(data)
        return BatchedDataDict({"logprobs": torch.zeros(data["input_ids"].shape)})

    def train(self, data, loss_fn, eval_mode=False, gbs=None, mbs=None) -> dict:
        self._run_model(data)
        return {}

    def train_microbatch(self, data) -> None:
        self._run_model(data)

    def finish_train_step(self) -> dict:
        self._run_model()
        return {}

    def abort_train_step(self) -> None:
        self._run_model()


def _step(
    worker_type: type[_StepWorker] = _StepWorker,
) -> tuple[_StepWorker, _StepClient, KVBatchMeta]:
    client, plans, lengths = _two_row_step(_StepClient)
    meta, _ = _meta(plans, lengths)
    client.lengths = dict(zip(meta.sample_ids, lengths, strict=True))
    return worker_type(client), client, meta


def _rows(table: torch.Tensor) -> list:
    return [row[:, 0].tolist() for row in table.unbind()]


_STEP_ROWS = [[[10, 11], [12, 13]], [[20, 21]]]
_STEP_READ = ["r/c0", "s/c0"]


def test_training_pass_reuses_the_table_of_the_logprob_pass() -> None:
    worker, client, meta = _step()

    worker.get_logprobs_presharded(meta)
    worker.train_microbatch_presharded(meta)
    worker.train_microbatch_presharded(meta)  # a second epoch of the open step

    assert client.calls == [_STEP_READ]
    assert worker.handed[1] is worker.handed[0] and worker.handed[2] is worker.handed[0]
    assert _rows(worker.handed[0]) == _STEP_ROWS


@pytest.mark.parametrize("change", ["order", "subset", "plan"])
def test_fetch_of_other_rows_builds_its_own_table(change: str) -> None:
    worker, client, meta = _step()
    worker.get_logprobs_presharded(meta)
    other = {
        # The same rollouts in another order, one of them, and one with another plan.
        "order": meta.subset([1, 0]),
        "subset": meta.subset([1]),
        "plan": KVBatchMeta(
            partition_id=meta.partition_id,
            task_name=meta.task_name,
            sample_ids=meta.sample_ids,
            fields=meta.fields,
            sequence_lengths=meta.sequence_lengths,
            tags=[{ROUTE_PLAN_TAG: _plan((), expected=2, cleanup=())}, meta.tags[1]],
            extra_info=meta.extra_info,
        ),
    }[change]

    worker.train_microbatch_presharded(other)

    assert (
        _rows(worker.handed[1])
        == {
            "order": _STEP_ROWS[::-1],
            "subset": _STEP_ROWS[1:],
            "plan": [[[-1, -1], [-1, -1]], _STEP_ROWS[1]],
        }[change]
    )
    assert len(client.calls) == 2
    # The logprob pass's table is gone, and this training fetch's is kept in its place.
    assert worker._route_table[1] is worker.handed[1]


def test_table_with_a_fallback_is_built_again() -> None:
    worker, client, meta = _step()
    client.fragments["s/c0"][0, 0, 0] = 999

    worker.get_logprobs_presharded(meta)
    assert worker._route_table is None
    worker.train_microbatch_presharded(meta)

    assert [_rows(table) for table in worker.handed] == [
        [_STEP_ROWS[0], [[-1, -1]]]
    ] * 2
    assert client.calls == [_STEP_READ] * 2
    assert worker._route_fallback_counts == Counter({"fragment_integrity": 2})
    assert worker._route_table is None


@pytest.mark.parametrize("end", ["finish", "abort", "finish fails"])
def test_end_of_the_train_step_releases_the_table(end: str) -> None:
    worker, client, meta = _step()
    worker.get_logprobs_presharded(meta)
    worker.train_microbatch_presharded(meta)

    if end == "abort":
        worker.abort_train_step_presharded()
    else:
        worker.model_fails = end == "finish fails"
        if worker.model_fails:
            with pytest.raises(ArithmeticError):
                worker.finish_train_step_presharded()
        else:
            worker.finish_train_step_presharded()

    assert worker._route_table is None
    worker.model_fails = False
    worker.get_logprobs_presharded(meta)
    assert client.calls == [_STEP_READ] * 2


@pytest.mark.parametrize("model_fails", [False, True])
def test_synchronous_training_pass_uses_the_table_and_keeps_none(
    model_fails: bool,
) -> None:
    worker, client, meta = _step()
    worker.get_logprobs_presharded(meta)

    worker.model_fails = model_fails
    if model_fails:
        with pytest.raises(ArithmeticError):
            worker.train_presharded(meta, loss_fn=None)
    else:
        worker.train_presharded(meta, loss_fn=None)

    assert client.calls == [_STEP_READ]
    assert worker.handed[1] is worker.handed[0]
    assert worker._route_table is None


@pytest.mark.parametrize("failing_pass", ["logprob", "training"])
def test_failed_pass_keeps_no_table(failing_pass: str) -> None:
    worker, client, meta = _step()
    if failing_pass == "training":
        worker.get_logprobs_presharded(meta)

    worker.model_fails = True
    with pytest.raises(ArithmeticError):
        if failing_pass == "logprob":
            worker.get_logprobs_presharded(meta)
        else:
            worker.train_microbatch_presharded(meta)

    assert worker._route_table is None


def test_fetch_that_no_other_fetch_follows_keeps_no_table() -> None:
    """Teacher and value workers, and any other caller of ``_fetch``, keep nothing."""
    worker, client, meta = _step()

    for _ in range(2):
        routed = worker._fetch(meta)[ROUTED_EXPERTS_FIELD]
        assert _rows(routed) == _STEP_ROWS
        assert worker._route_table is None

    assert client.calls == [_STEP_READ] * 2


def test_fetch_without_routes_leaves_the_kept_table() -> None:
    """Reference logprobs run between the logprob and training passes, without routes."""
    worker, client, meta = _step()
    worker.get_logprobs_presharded(meta)
    without_routes = KVBatchMeta(
        partition_id=meta.partition_id,
        task_name="ref_lp",
        sample_ids=meta.sample_ids,
        fields=meta.fields,
        sequence_lengths=meta.sequence_lengths,
        tags=meta.tags,
    )

    assert ROUTED_EXPERTS_FIELD not in worker._fetch(without_routes)
    worker.train_microbatch_presharded(meta)

    assert client.calls == [_STEP_READ]
    assert worker.handed[1] is worker.handed[0]


_BACKENDS = [
    "gloo",
    pytest.param(
        "nccl",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available() or torch.cuda.device_count() < 2,
            reason="two CUDA devices are required for NCCL broadcast",
        ),
    ),
]


def _group_worker(rank: int) -> tuple[_StepWorker, _StepClient, KVBatchMeta]:
    worker, client, meta = _step()
    worker.group, worker.rank = torch.distributed.group.WORLD, rank
    return worker, client, meta


def _group_reuse_body(rank: int, *, route_bcast: str) -> None:
    """A step's two passes on one rank of a replica group, then a rank without its table."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("NRL_ROUTE_BCAST", route_bcast)
        worker, client, meta = _group_worker(rank)

        worker.get_logprobs_presharded(meta)
        worker.train_microbatch_presharded(meta)
        assert worker.handed[1] is worker.handed[0]
        assert _rows(worker.handed[0]) == _STEP_ROWS
        # Only the leader reads storage, and only for the logprob pass.
        assert client.calls == ([_STEP_READ] if rank == 0 else [])

        # A rank that lost its table cannot follow a leader that reuses its own.
        if rank == 0:
            worker.train_microbatch_presharded(meta)
        else:
            worker._route_table = None
            with pytest.raises(RuntimeError, match="no table for the same rows"):
                worker.train_microbatch_presharded(meta)
        # The group is still in step: a fetch of other rows works on both ranks.
        worker.get_logprobs_presharded(meta.subset([1, 0]))
        assert _rows(worker.handed[-1]) == _STEP_ROWS[::-1]


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("route_bcast", ["fragments", "dense"])
def test_replica_group_reuses_the_table_on_every_rank(
    tmp_path, route_bcast, backend
) -> None:
    _run_two_ranks(
        partial(_group_reuse_body, route_bcast=route_bcast),
        str(tmp_path / "init_route_table"),
        backend=backend,
    )


def _group_fallback_body(rank: int, *, route_bcast: str) -> None:
    """A step with a damaged fragment: no rank keeps its table, the leader's or its own."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("NRL_ROUTE_BCAST", route_bcast)
        worker, client, meta = _group_worker(rank)
        client.fragments["s/c0"][0, 0, 0] += 1

        worker.get_logprobs_presharded(meta)
        assert _rows(worker.handed[0]) == [_STEP_ROWS[0], [[-1, -1]]]
        assert worker._route_table is None
        worker.train_microbatch_presharded(meta)
        assert worker._route_table is None
        assert client.calls == ([_STEP_READ] * 2 if rank == 0 else [])

        # Once the fragment reads correctly, a rank reading for itself replays its routes.
        client.fragments["s/c0"][0, 0, 0] -= 1
        routed = worker._fetch(meta, fetch_policy="independent")[ROUTED_EXPERTS_FIELD]
        assert _rows(routed) == _STEP_ROWS


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("route_bcast", ["fragments", "dense"])
def test_no_rank_keeps_a_table_in_which_a_row_fell_back(
    tmp_path, route_bcast, backend
) -> None:
    _run_two_ranks(
        partial(_group_fallback_body, route_bcast=route_bcast),
        str(tmp_path / "init_route_fallback"),
        backend=backend,
    )
