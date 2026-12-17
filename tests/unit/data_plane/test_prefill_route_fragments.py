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
"""Prefill and decode engines' MoE routes, staged through TQ and joined per request."""

from types import SimpleNamespace

import pytest
import torch

from nemo_rl.data_plane.tq_token_sink import TQStagingStore
from nemo_rl.models.generation.megatron.route_fragments import (
    PREFILL_ROUTE_FIELDS,
    DecodeRoutes,
    PrefillRoutes,
    TQPrefillRouteSource,
    TQPrefillRouteStager,
    join_routes,
    prefill_route_partition,
)

_PARTITION = prefill_route_partition("route_fragments_staging")
P, G, L, K = 5, 4, 3, 2  # Prompt and generated tokens, MoE layers, top-k.
T = P + G


def _routes(rows, start=0):
    """Distinct ``[rows, L, K]`` routes, so a misplaced row cannot go unnoticed."""
    values = torch.arange(start * L * K, (start + rows) * L * K, dtype=torch.int32)
    return values.reshape(rows, L, K)


@pytest.fixture(scope="module")
def store(_session_tq_client_simple):
    _session_tq_client_simple.register_partition(
        partition_id=_PARTITION,
        fields=list(PREFILL_ROUTE_FIELDS),
        num_samples=16,
        consumer_tasks=["join"],
    )
    return TQStagingStore(_session_tq_client_simple, staging_partition=_PARTITION)


class _Clock:
    """A fake clock that ``sleep`` advances, so a timeout takes no wall time."""

    def __init__(self):
        self.now = 0.0
        self.sleeps = 0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps += 1
        self.now += seconds


def _source(store, clock=None, timeout_s=1.0):
    clock = clock or _Clock()
    return TQPrefillRouteSource(
        store,
        timeout_s=timeout_s,
        poll_interval_s=0.25,
        clock=clock,
        sleep=clock.sleep,
    )


def _fragment(uid, routes, *, policy_epoch=((0, 4),)):
    """Megatron-LM's ``RoutingFragment``, as a prefill engine reports it."""
    return SimpleNamespace(
        request_uid=uid,
        token_offset=0,
        routing_indices=routes.numpy(),
        policy_epoch=[list(boundary) for boundary in policy_epoch],
    )


def test_prefill_routes_round_trip_through_tq_and_join_to_the_aggregated_routes(
    store,
):
    aggregated = _routes(T - 1)
    TQPrefillRouteStager(store, expected_route_dims=(L, K)).stage_routing(
        _fragment("req-1", aggregated[:P])
    )

    prefill = _source(store).take("req-1")

    assert (prefill.token_offset, prefill.weight_version) == (0, 4)
    joined = join_routes(
        prefill,
        DecodeRoutes(request_uid="req-1", token_offset=P, routes=aggregated[P:]),
        prompt_len=P,
        total_tokens=T,
        weight_version=4,
    )
    assert joined.dtype == torch.int32
    assert torch.equal(joined, aggregated)


def test_take_clears_the_row_and_times_out_without_one(store):
    TQPrefillRouteStager(store).stage_routing(_fragment("req-2", _routes(P)))
    _source(store).take("req-2")

    clock = _Clock()
    with pytest.raises(TimeoutError, match="no prefill routes for request req-2"):
        _source(store, clock, timeout_s=1.0).take("req-2")
    # It polled until the deadline, without waiting in real time.
    assert clock.now >= 1.0 and clock.sleeps == 4


def test_take_waits_for_a_write_still_in_flight(store):
    clock = _Clock()
    stager = TQPrefillRouteStager(store)

    def sleep(seconds):
        clock.sleep(seconds)
        if clock.sleeps == 2:  # The prefill engine's write lands mid-wait.
            stager.stage_routing(_fragment("req-3", _routes(P)))

    source = TQPrefillRouteSource(
        store, timeout_s=10.0, poll_interval_s=0.25, clock=clock, sleep=sleep
    )
    assert torch.equal(source.take("req-3").routes, _routes(P))


def test_discard_drops_a_row_and_tolerates_a_missing_one(store):
    TQPrefillRouteStager(store).stage_routing(_fragment("req-4", _routes(P)))
    source = _source(store)
    source.discard("req-4")
    source.discard("req-4")  # Already gone: nothing to do.
    with pytest.raises(TimeoutError):
        source.take("req-4")


def test_the_prefill_stager_rejects_routes_for_another_model(store):
    stager = TQPrefillRouteStager(store, expected_route_dims=(L + 1, K))
    with pytest.raises(ValueError, match="do not match the served model"):
        stager.stage_routing(_fragment("req-5", _routes(P)))
    with pytest.raises(ValueError, match="non-empty uid"):
        TQPrefillRouteStager(store).stage_routing(_fragment("", _routes(P)))


def _join(
    prefill_routes,
    decode_routes,
    *,
    prefill_offset=0,
    decode_offset=P,
    prefill_version=4,
    version=4,
):
    return join_routes(
        PrefillRoutes(
            token_offset=prefill_offset,
            routes=prefill_routes,
            weight_version=prefill_version,
        ),
        DecodeRoutes(request_uid="r", token_offset=decode_offset, routes=decode_routes),
        prompt_len=P,
        total_tokens=T,
        weight_version=version,
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        pytest.param(
            dict(prefill_routes=_routes(P - 1), decode_routes=_routes(G - 1, P)),
            r"prefill routes cover tokens \[0, 4\); expected \[0, 5\)",
            id="short_prefill",
        ),
        pytest.param(
            dict(prefill_routes=_routes(P), decode_routes=_routes(G, P)),
            r"decode routes cover tokens \[5, 9\); expected \[5, 8\)",
            id="decode_covers_the_last_token",
        ),
        pytest.param(
            dict(
                prefill_routes=_routes(P),
                decode_routes=_routes(G - 1, P),
                decode_offset=P - 1,
            ),
            r"decode routes cover tokens \[4, 7\)",
            id="decode_overlaps_prefill",
        ),
        pytest.param(
            dict(prefill_routes=_routes(P), decode_routes=_routes(G - 1, P)[:, :, :1]),
            r"differ from decode's",
            id="different_top_k",
        ),
        pytest.param(
            dict(
                prefill_routes=_routes(P),
                decode_routes=_routes(G - 1, P),
                prefill_version=3,
            ),
            r"recorded at policy epoch 3, the call was admitted at 4",
            id="stale_prefill_weights",
        ),
    ],
)
def test_join_refuses_routes_that_do_not_cover_every_token_once(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _join(**kwargs)


def test_a_one_token_generation_joins_the_prompts_routes_alone():
    """With G = 1, decode samples from prefill's logits and routes no tokens."""
    joined = join_routes(
        PrefillRoutes(token_offset=0, routes=_routes(P), weight_version=4),
        DecodeRoutes(request_uid="r", token_offset=P, routes=torch.zeros(0, L, K)),
        prompt_len=P,
        total_tokens=P + 1,
        weight_version=4,
    )
    assert torch.equal(joined, _routes(P))
