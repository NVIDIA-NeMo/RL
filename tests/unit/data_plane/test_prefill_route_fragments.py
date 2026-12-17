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

from nemo_rl.data_plane.schema import ROUTED_EXPERTS_FIELD
from nemo_rl.data_plane.tq_token_sink import STAGING_FIELDS, TQStagingStore
from nemo_rl.models.generation.megatron.route_fragments import (
    DecodeRoutes,
    TQPrefillRouteSource,
    TQPrefillRouteStager,
    join_routes,
)

# The token-capture staging partition, as the single controller registers it
# with router replay on: prefill routes are extra rows in it.
_PARTITION = "route_fragments_staging"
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
        fields=list(STAGING_FIELDS) + [ROUTED_EXPERTS_FIELD],
        num_samples=16,
        consumer_tasks=["finalize", "prev_lp", "train"],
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


def _fragment(uid, routes, *, token_offset=0):
    """Megatron-LM's ``RoutingFragment``, as a prefill engine reports it."""
    return SimpleNamespace(
        request_uid=uid, token_offset=token_offset, routing_indices=routes.numpy()
    )


def test_prefill_routes_round_trip_through_tq_and_join_to_the_aggregated_routes(
    store,
):
    aggregated = _routes(T - 1)
    TQPrefillRouteStager(store, expected_route_dims=(L, K)).stage_routing(
        _fragment("req-1", aggregated[:P])
    )

    joined = join_routes(
        _source(store).take("req-1"),
        DecodeRoutes(request_uid="req-1", token_offset=P, routes=aggregated[P:]),
        prompt_len=P,
        total_tokens=T,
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
    assert torch.equal(source.take("req-3"), _routes(P))


def test_discard_drops_a_row_and_tolerates_a_missing_one(store):
    TQPrefillRouteStager(store).stage_routing(_fragment("req-4", _routes(P)))
    source = _source(store)
    source.discard("req-4")
    source.discard("req-4")  # Already gone: nothing to do.
    with pytest.raises(TimeoutError):
        source.take("req-4")


@pytest.mark.parametrize(
    ("stager_kwargs", "fragment", "match"),
    [
        pytest.param(
            {"expected_route_dims": (L + 1, K)},
            _fragment("req-5", _routes(P)),
            "do not match the served model",
            id="another_model",
        ),
        pytest.param({}, _fragment("", _routes(P)), "non-empty uid", id="no_uid"),
        pytest.param(
            {},
            _fragment("req-6", _routes(P), token_offset=2),
            "must start at token 0",
            id="not_from_the_start",
        ),
    ],
)
def test_the_prefill_stager_refuses_a_malformed_fragment(
    store, stager_kwargs, fragment, match
):
    with pytest.raises(ValueError, match=match):
        TQPrefillRouteStager(store, **stager_kwargs).stage_routing(fragment)


@pytest.mark.parametrize(
    ("prefill", "decode", "decode_offset", "match"),
    [
        pytest.param(
            _routes(P - 1),
            _routes(G - 1, P),
            P,
            r"prefill routes cover tokens \[0, 4\); expected \[0, 5\)",
            id="short_prefill",
        ),
        pytest.param(
            _routes(P),
            _routes(G, P),
            P,
            r"decode routes cover tokens \[5, 9\); expected \[5, 8\)",
            id="decode_covers_the_last_token",
        ),
        pytest.param(
            _routes(P),
            _routes(G - 1, P),
            P - 1,
            r"decode routes cover tokens \[4, 7\)",
            id="decode_overlaps_prefill",
        ),
        pytest.param(
            _routes(P),
            _routes(G - 1, P)[:, :, :1],
            P,
            r"differ from decode's",
            id="different_top_k",
        ),
    ],
)
def test_join_refuses_routes_that_do_not_cover_every_token_once(
    prefill, decode, decode_offset, match
):
    with pytest.raises(ValueError, match=match):
        join_routes(
            prefill,
            DecodeRoutes(request_uid="r", token_offset=decode_offset, routes=decode),
            prompt_len=P,
            total_tokens=T,
        )


def test_a_one_token_generation_joins_the_prompts_routes_alone():
    """With G = 1, decode samples from prefill's logits and routes no tokens."""
    joined = join_routes(
        _routes(P),
        DecodeRoutes(request_uid="r", token_offset=P, routes=torch.zeros(0, L, K)),
        prompt_len=P,
        total_tokens=P + 1,
    )
    assert torch.equal(joined, _routes(P))
