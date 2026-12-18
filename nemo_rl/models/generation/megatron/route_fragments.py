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
recorded, keyed by the request's uid, which the handoff keeps:

- the prefill engine's rank zero writes the prompt's ``[P, L, K]`` routes to the
  token-capture staging partition, as one extra keyed row in its existing
  ``routed_experts`` column, while the KV handoff and decode go on;
- the decode engine records its own ``[G - 1, L, K]`` routes from position
  ``P`` (:class:`DecodeRoutes`), and its rank zero stages the captured call
  when it finishes, as an aggregated engine does: the stager takes the
  prompt's routes and joins both (:func:`join_routes`) into the
  ``[P + G - 1, L, K]`` routes an aggregated engine reports, so the call's row,
  Gym's commitments and the reassembler see the same routes as with aggregated
  inference. No routes leave either engine's process except to TQ.

Both engines run the same ``TQMegatronTokenStager`` as an aggregated engine, which
moves these rows through :class:`PrefillRouteRows`. Everything on the staging
partition is read and cleared by key, so the extra row is invisible to the
reassembler. The weights need no separate check: the
handoff carries the request's ``policy_epoch``, so the decode engine stamps the
call with the epoch the prefill engine admitted it under.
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

_KEY_PREFIX = "prefill_routes/"

logger = logging.getLogger(__name__)


def prefill_route_key(request_uid: str) -> str:
    """The staging-partition key of one request's prefill routes."""
    if not isinstance(request_uid, str) or not request_uid:
        raise ValueError("a routed request needs a non-empty uid")
    return f"{_KEY_PREFIX}{request_uid}"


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


class PrefillRouteRows:
    """Prefill routes as keyed rows of the token-capture staging partition.

    A prefill engine writes a request's ``[P, L, K]`` prompt routes with :meth:`put`
    (Megatron-LM hands each handoff to its payload stager on a worker thread, without
    waiting, so the write overlaps the KV handoff and decode). The
    decode engine reads them with :meth:`take` when it stages the call, waiting up to
    ``timeout_s`` for a write still in flight, or drops them with :meth:`discard` for a
    call it stages without routes.
    """

    def __init__(
        self,
        store: TQStagingStore,
        *,
        expected_route_dims: Optional[tuple[int, int]] = None,
        timeout_s: float = 60.0,
        poll_interval_s: float = 0.05,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._store = store
        self._expected_route_dims = expected_route_dims
        self._timeout_s = timeout_s
        self._poll_interval_s = poll_interval_s
        self._clock = clock
        self._sleep = sleep

    def put(self, request_uid: str, token_offset: int, routes: Any) -> None:
        """Write one request's prompt routes; raises on malformed ones (the engine logs it).

        Args:
            request_uid: The request's uid, which the handoff keeps.
            token_offset: The routes' first token: 0, since prefill runs the prompt.
            routes: The ``[P, L, K]`` routes.
        """
        if routes is None:
            raise ValueError(f"prefill handoff of request {request_uid} has no routes")
        if token_offset != 0:
            raise ValueError(
                f"prefill routes must start at token 0, got {token_offset}"
            )
        routes = _as_routes(routes, where="prefill")
        if self._expected_route_dims is not None and tuple(routes.shape[1:]) != tuple(
            self._expected_route_dims
        ):
            raise ValueError(
                f"prefill routes (layers, top_k) {tuple(routes.shape[1:])} do not "
                f"match the served model's {tuple(self._expected_route_dims)}"
            )
        self._store.put(
            prefill_route_key(request_uid), {ROUTED_EXPERTS_FIELD: routes.unsqueeze(0)}
        )

    def take(self, request_uid: str) -> torch.Tensor:
        """Wait for one request's ``[P, L, K]`` prefill routes, then remove them from TQ.

        Raises:
            TimeoutError: No routes arrived in ``timeout_s``.
        """
        key = prefill_route_key(request_uid)
        deadline = self._clock() + self._timeout_s
        while True:
            try:
                rows = self._store.get([key], select_fields=[ROUTED_EXPERTS_FIELD])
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
        return _as_routes(routes[0] if routes.dim() == 4 else routes, where="prefill")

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
    prefill_routes: torch.Tensor,
    decode: DecodeRoutes,
    *,
    prompt_len: int,
    total_tokens: int,
) -> torch.Tensor:
    """Join both engines' routes into the ``[T - 1, L, K]`` routes of one request.

    Args:
        prefill_routes: The prompt's routes, ``[P, L, K]`` from position 0.
        decode: The generated tokens' routes, ``[T - 1 - P, L, K]`` from ``P``.
        prompt_len: ``P``, the prompt the engines ran.
        total_tokens: ``T``, the prompt plus the generated tokens.

    Raises:
        ValueError: The fragments do not cover every token exactly once, or have
            different layer or top-k dimensions.
    """
    prefill_routes = _as_routes(prefill_routes, where="prefill")
    decode_routes = _as_routes(decode.routes, where="decode")
    if prefill_routes.shape[0] != prompt_len:
        raise ValueError(
            f"prefill routes cover tokens [0, {prefill_routes.shape[0]}); "
            f"expected [0, {prompt_len})"
        )
    if decode.token_offset != prompt_len or (
        decode_routes.shape[0] != total_tokens - 1 - prompt_len
    ):
        raise ValueError(
            f"decode routes cover tokens [{decode.token_offset}, "
            f"{decode.token_offset + decode_routes.shape[0]}); expected "
            f"[{prompt_len}, {total_tokens - 1})"
        )
    if tuple(prefill_routes.shape[1:]) != tuple(decode_routes.shape[1:]):
        raise ValueError(
            f"prefill routes (layers, top_k) {tuple(prefill_routes.shape[1:])} differ "
            f"from decode's {tuple(decode_routes.shape[1:])}"
        )
    return torch.cat([prefill_routes, decode_routes])
