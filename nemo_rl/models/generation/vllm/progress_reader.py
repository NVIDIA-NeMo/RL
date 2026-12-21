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

"""Read how far each captured call has decoded straight from vLLM's request state."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from nemo_rl_vllm_plugin.actor import install_progress_reads

from nemo_rl.models.generation.prefix_recovery.progress import (
    GenerationProgress,
    ProgressRead,
)
from nemo_rl.models.generation.vllm.utils import extract_generation_logprobs

if TYPE_CHECKING:
    from nemo_rl.models.generation.vllm.vllm_worker_async import _AsyncLLMHTTPClient


class VllmProgressReader:
    """Read captured calls' progress from vLLM's request state on the caller's thread.

    The plugin's ``ProgressReads`` (``nemo_rl_vllm_plugin.actor``) wraps the engine's
    output processor so a read waits for at most one output chunk, and does the
    reads of vLLM's private request state. This maps model call IDs to engine
    requests and times each read.

    Raises:
        RuntimeError: The installed vLLM needs no progress reads, so there is
            nothing to read from, or the plugin cannot wrap the output processor.
        UnsupportedVllmError: The progress reads have no range for the installed
            vLLM.
    """

    def __init__(self, client: _AsyncLLMHTTPClient) -> None:
        reads = install_progress_reads(
            client.output_processor,
            client.is_captured,
            progress_factory=GenerationProgress,
        )
        if reads is None:
            raise RuntimeError(
                "nemo_rl_vllm_plugin has no progress reads for the installed vLLM"
            )
        self._client = client
        self._reads = reads
        # The consumer took the final output before asking for the next one, so
        # its capture state has recorded the tokens.
        client.add_request_done_listener(reads.forget)

    def read(
        self,
        calls: Sequence[tuple[str, int]],
        *,
        timeout_s: float | None,
        route_calls: frozenset[str] = frozenset(),
    ) -> ProgressRead:
        """Copy each captured call's generated token IDs past ``start``, at one boundary.

        Args:
            calls: ``(model call ID, start)`` per call; ``start`` is the
                number of generated tokens the call has already recorded.
            timeout_s: How long to wait for vLLM to finish its current output
                chunk; ``None`` waits indefinitely.
            route_calls: Model call IDs whose router-replay route pieces are
                copied too, from the same request state at the same boundary,
                so a cut needs no route read of its own.

        Raises:
            TimeoutError: vLLM held the lock past ``timeout_s``.
        """
        started = time.perf_counter()
        with self._reads.held(timeout_s):
            acquired = time.perf_counter()
            engine_request_ids = {
                model_call_id: request_id
                for request_id, model_call_id in self._client.captured_request_ids().items()
            }
            progress = {}
            for model_call_id, start in calls:
                request_id = engine_request_ids.get(model_call_id)
                if request_id is None:
                    continue
                one = self._reads.read_request(
                    request_id, start, routes=model_call_id in route_calls
                )
                if one is not None:
                    progress[model_call_id] = one
        return ProgressRead(
            progress, acquired - started, time.perf_counter() - acquired
        )

    def logprobs(
        self, token_ids: Sequence[int], logprobs: Any, *, start: int
    ) -> list[float]:
        return extract_generation_logprobs(token_ids, logprobs, start=start)
