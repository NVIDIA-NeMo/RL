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

"""Progress reads of captured requests in nemo_rl_vllm_plugin.actor.ProgressReads.

These fake vLLM's OutputProcessor; the vLLM layout they rely on is checked in
tests/unit/models/generation/test_vllm_progress_read_layout.py.
"""

import threading
from types import SimpleNamespace

import pytest
from nemo_rl_vllm_plugin import actor


def _request(token_ids, request_id="r1", finish_reason=None):
    final = SimpleNamespace(
        outputs=[SimpleNamespace(finish_reason=finish_reason, stop_reason=None)]
    )
    return SimpleNamespace(
        request_id=f"{request_id}-internal",
        external_req_id=request_id,
        queue=SimpleNamespace(output=final),
        detokenizer=SimpleNamespace(output_token_ids=list(token_ids)),
        logprobs_processor=SimpleNamespace(logprobs=[-0.5] * len(token_ids)),
        routed_experts_chunks=["route"],
    )


class _Processor:
    """The OutputProcessor surface the reads use: live requests and two hooks."""

    def __init__(self, *requests):
        self.request_states = {r.request_id: r for r in requests}
        self.external_req_ids = {r.external_req_id: [r.request_id] for r in requests}
        self.held = []

    def process_outputs(self, reads):
        self.held.append(reads._lock._is_owned())

    def _finish_request(self, req_state):
        self.request_states.pop(req_state.request_id)
        del self.external_req_ids[req_state.external_req_id]


def _reads(processor, captured=("r1",)):
    return actor.ProgressReads(
        processor, lambda request_id: request_id in captured, progress_factory=dict
    )


def test_vllm_processes_outputs_under_the_read_lock():
    processor = _Processor()
    reads = _reads(processor)
    processor.process_outputs(reads)
    assert processor.held == [True]


def test_reads_a_live_request_past_start_with_routes_on_request():
    reads = _reads(_Processor(_request([10, 11, 12])))
    with reads.held(timeout_s=None):
        progress = reads.read_request("r1", 1, routes=True)
        assert reads.read_request("unknown", 0) is None
    assert progress == {
        "token_ids": [11, 12],
        "logprobs": [-0.5, -0.5, -0.5],
        "finish_reason": None,
        "stop_reason": None,
        "route_pieces": ["route"],
    }


def test_a_finished_captured_request_stays_readable_until_forgotten():
    captured, offline = _request([20, 21], "r1", "stop"), _request([30], "r2")
    processor = _Processor(captured, offline)
    reads = _reads(processor, captured=("r1",))

    processor._finish_request(captured)
    processor._finish_request(offline)
    with reads.held(timeout_s=None):
        assert reads.read_request("r1", 1)["finish_reason"] == "stop"
        assert reads.read_request("r2", 0) is None  # not captured, not kept

    reads.forget("r1")
    with reads.held(timeout_s=None):
        assert reads.read_request("r1", 0) is None


def test_held_times_out_while_vllm_holds_the_lock():
    reads = _reads(_Processor())
    busy, release = threading.Event(), threading.Event()

    def vllm_processing_a_chunk():
        with reads._lock:
            busy.set()
            release.wait(timeout=5)

    thread = threading.Thread(target=vllm_processing_a_chunk)
    thread.start()
    busy.wait(timeout=5)
    try:
        with pytest.raises(TimeoutError):
            with reads.held(timeout_s=0.01):
                pass
    finally:
        release.set()
        thread.join()


def test_wraps_an_output_processor_once():
    processor = _Processor()
    _reads(processor)
    with pytest.raises(RuntimeError, match="already wraps"):
        _reads(processor)


def test_refuses_a_processor_without_the_hooks():
    with pytest.raises(RuntimeError, match="does not have"):
        _reads(SimpleNamespace())
