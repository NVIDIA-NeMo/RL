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
"""MoE routes recorded by Megatron prefill and decode engines, joined per request.

Behind Dynamo, no Megatron engine runs a whole request forward: the prefill
engine runs the prompt, the decode engine the generated tokens, and the KV
handoff between them carries no routes. Each engine reports the routes it
recorded (Megatron-LM's ``RoutingFragment``), keyed by the request's uid, which
the handoff keeps:

- the prefill engine's rank zero stages the prompt's ``[P, L, K]`` routes in a
  dedicated TQ partition (:class:`TQPrefillRouteStager`, Megatron-LM's
  ``routing_stager``), while the KV handoff and decode go on;
- the decode engine's final record carries its own ``[G - 1, L, K]`` routes from
  position ``P`` (:class:`DecodeRoutes`), which the Dynamo adapter keeps in
  its process;
- when the decode engine's adapter stages the captured call, the stager takes
  the prompt's routes (:class:`TQPrefillRouteSource`) and joins both
  (:func:`join_routes`) into the ``[P + G - 1, L, K]`` routes an aggregated
  engine reports, so the call's TQ row, Gym's commitments and the reassembler
  see the same routes as with aggregated inference.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Optional

import torch

from nemo_rl.data_plane.schema import ROUTED_EXPERTS_FIELD
from nemo_rl.data_plane.tq_token_sink import TQStagingStore

TOKEN_OFFSET_FIELD = "route_token_offset"
WEIGHT_VERSION_FIELD = "route_weight_version"
PREFILL_ROUTE_FIELDS = (ROUTED_EXPERTS_FIELD, TOKEN_OFFSET_FIELD, WEIGHT_VERSION_FIELD)
_PARTITION_SUFFIX = "_prefill_routes"
_KEY_PREFIX = "prefill_routes/"

logger = logging.getLogger(__name__)


def prefill_route_partition(staging_partition: str) -> str:
    """The TQ partition prefill engines stage routes in, beside ``staging_partition``."""
    return f"{staging_partition}{_PARTITION_SUFFIX}"


def prefill_route_key(request_uid: str) -> str:
    """The TQ key of one request's prefill routes."""
    if not isinstance(request_uid, str) or not request_uid:
        raise ValueError("a routed request needs a non-empty uid")
    return f"{_KEY_PREFIX}{request_uid}"


def admission_epoch(policy_epoch: Any) -> int:
    """The policy epoch a request was admitted under: its first boundary's."""
    if not isinstance(policy_epoch, (list, tuple)) or not policy_epoch:
        raise ValueError("routes carry no policy_epoch boundaries")
    try:
        return int(policy_epoch[0][1])
    except (IndexError, TypeError, ValueError) as error:
        raise ValueError(
            f"routes carry invalid policy_epoch {policy_epoch!r}"
        ) from error


def _as_routes(routes: Any, *, where: str) -> torch.Tensor:
    """``routes`` as an int32 ``[tokens, layers, topk]`` tensor."""
    tensor = torch.as_tensor(routes)
    if tensor.dim() != 3:
        raise ValueError(
            f"{where} routes must have shape [tokens, layers, topk], "
            f"got {tuple(tensor.shape)}"
        )
    return tensor.to(torch.int32)


@dataclass(frozen=True)
class DecodeRoutes:
    """The routes a decode engine recorded for one request, from ``token_offset``."""

    request_uid: str
    token_offset: int
    routes: Any


@dataclass(frozen=True)
class PrefillRoutes:
    """The routes a prefill engine staged for one request."""

    token_offset: int
    routes: torch.Tensor
    weight_version: int


class TQPrefillRouteStager:
    """Megatron-LM ``RoutingFragmentStager`` writing a prefill engine's routes to TQ.

    The engine calls :meth:`stage_routing` on a worker thread once per prefill
    handoff, without waiting for it, so the write overlaps the KV handoff and
    decode. One row per request, keyed by its uid.
    """

    def __init__(
        self,
        store: TQStagingStore,
        *,
        expected_route_dims: Optional[tuple[int, int]] = None,
    ) -> None:
        self._store = store
        self._expected_route_dims = expected_route_dims

    def stage_routing(self, fragment: Any) -> None:
        """Write one ``RoutingFragment``; raises on a malformed one (the engine logs it)."""
        routes = _as_routes(fragment.routing_indices, where="prefill")
        if self._expected_route_dims is not None and tuple(routes.shape[1:]) != tuple(
            self._expected_route_dims
        ):
            raise ValueError(
                f"prefill routes (layers, top_k) {tuple(routes.shape[1:])} do not "
                f"match the served model's {tuple(self._expected_route_dims)}"
            )
        self._store.put(
            prefill_route_key(fragment.request_uid),
            {
                ROUTED_EXPERTS_FIELD: routes.unsqueeze(0),
                TOKEN_OFFSET_FIELD: torch.tensor([int(fragment.token_offset)]),
                WEIGHT_VERSION_FIELD: torch.tensor(
                    [admission_epoch(fragment.policy_epoch)]
                ),
            },
        )


class TQPrefillRouteSource:
    """Reads, then clears, the prefill routes of requests a decode engine finished.

    A prefill engine stages its routes while the request decodes, so they are
    almost always there when decode finishes; :meth:`take` waits up to
    ``timeout_s`` for a write still in flight.
    """

    def __init__(
        self,
        store: TQStagingStore,
        *,
        timeout_s: float = 60.0,
        poll_interval_s: float = 0.05,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._store = store
        self._timeout_s = timeout_s
        self._poll_interval_s = poll_interval_s
        self._clock = clock
        self._sleep = sleep

    def take(self, request_uid: str) -> PrefillRoutes:
        """Wait for one request's prefill routes, then remove them from TQ.

        Raises:
            TimeoutError: No routes arrived in ``timeout_s``.
        """
        key = prefill_route_key(request_uid)
        deadline = self._clock() + self._timeout_s
        while True:
            try:
                rows = self._store.get([key], select_fields=list(PREFILL_ROUTE_FIELDS))
                break
            except Exception as error:  # noqa: BLE001 — TQ reports a missing key by raising
                if self._clock() >= deadline:
                    raise TimeoutError(
                        f"no prefill routes for request {request_uid} after "
                        f"{self._timeout_s:.0f}s: {type(error).__name__}: {error}"
                    ) from error
                self._sleep(self._poll_interval_s)
        self.discard(request_uid)
        routes = rows[ROUTED_EXPERTS_FIELD]
        routes = routes[0] if routes.dim() == 4 else routes
        return PrefillRoutes(
            token_offset=int(rows[TOKEN_OFFSET_FIELD].reshape(-1)[0].item()),
            routes=_as_routes(routes, where="prefill"),
            weight_version=int(rows[WEIGHT_VERSION_FIELD].reshape(-1)[0].item()),
        )

    def discard(self, request_uid: str) -> None:
        """Remove one request's prefill routes, if any (best effort)."""
        try:
            self._store.clear([prefill_route_key(request_uid)])
        except Exception:  # noqa: BLE001 — a leftover row is harmless
            logger.warning(
                "Could not clear the prefill routes of request %s",
                request_uid,
                exc_info=True,
            )


def join_routes(
    prefill: PrefillRoutes,
    decode: DecodeRoutes,
    *,
    prompt_len: int,
    total_tokens: int,
    weight_version: int,
) -> torch.Tensor:
    """Join both engines' routes into the ``[T - 1, L, K]`` routes of one request.

    Args:
        prefill: The prompt's routes, ``[P, L, K]`` from position 0.
        decode: The generated tokens' routes, ``[T - 1 - P, L, K]`` from ``P``.
        prompt_len: ``P``, the prompt the engines ran.
        total_tokens: ``T``, the prompt plus the generated tokens.
        weight_version: The policy epoch the decode engine stamps the call with.

    Raises:
        ValueError: The fragments do not cover every token exactly once, have
            different layer or top-k dimensions, or came from different weights.
    """
    decode_routes = _as_routes(decode.routes, where="decode")
    if prefill.weight_version != weight_version:
        raise ValueError(
            f"prefill routes were recorded at policy epoch {prefill.weight_version}, "
            f"the call was admitted at {weight_version}"
        )
    if prefill.token_offset != 0 or prefill.routes.shape[0] != prompt_len:
        raise ValueError(
            f"prefill routes cover tokens [{prefill.token_offset}, "
            f"{prefill.token_offset + prefill.routes.shape[0]}); expected [0, {prompt_len})"
        )
    if decode.token_offset != prompt_len or (
        decode_routes.shape[0] != total_tokens - 1 - prompt_len
    ):
        raise ValueError(
            f"decode routes cover tokens [{decode.token_offset}, "
            f"{decode.token_offset + decode_routes.shape[0]}); expected "
            f"[{prompt_len}, {total_tokens - 1})"
        )
    if tuple(prefill.routes.shape[1:]) != tuple(decode_routes.shape[1:]):
        raise ValueError(
            f"prefill routes (layers, top_k) {tuple(prefill.routes.shape[1:])} differ "
            f"from decode's {tuple(decode_routes.shape[1:])}"
        )
    return torch.cat([prefill.routes, decode_routes])
