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

"""S2 worker hosting: install_capture wiring, fan-outs, version stamping.

Marked nemo_gym (run with ``--nemo-gym-only``): the hosting seam imports
Gym's capture core. No engine or GPU is needed — the worker methods are
driven unbound against light fakes, and the VllmGeneration fan-outs against
a mock worker group.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
import torch

nemo_gym = pytest.importorskip("nemo_gym.token_id_capture.staging")

from nemo_gym._checkpoint.generation_cut import (  # noqa: E402
    GENERATION_CUT_ROUTE,
    GenerationCutInventory,
    GenerationCutPrefix,
    GenerationCutPrefixAck,
)
from nemo_gym.token_id_capture.staging.capture import (  # noqa: E402
    CaptureError,
    RolloutTokenCapture,
)
from nemo_gym.token_id_capture.staging.records import (  # noqa: E402
    CaptureAdmission,
    StagedCallBaseSnapshot,
    StagedCallRecord,
    StageResult,
)

from nemo_rl.data.captured_media import (  # noqa: E402
    MEDIA_TENSOR_DIGESTS_FIELD,
    CapturedMedia,
    CapturedMediaItem,
    MediaCaptureRejected,
    MediaColumnSpec,
    media_tensor_digests,
)
from nemo_rl.data_plane.generation_cut_rows import (  # noqa: E402
    stage_generation_cut_rows,
)
from nemo_rl.data_plane.schema import (  # noqa: E402
    ROUTE_ENCODING_TENSOR,
    ROUTED_EXPERTS_FIELD,
)
from nemo_rl.data_plane.tq_token_sink import (  # noqa: E402
    FetchedStagedCall,
    StagedPrefix,
    TQTokenSink,
)
from nemo_rl.experience.route_assembly import RouteFragment  # noqa: E402
from nemo_rl.models.generation.prefix_recovery import (  # noqa: E402
    GenerationProgress,
    NoPrefixRecovery,
    PrefixRecovery,
    PrefixRecoveryParts,
    ProgressRead,
)
from nemo_rl.models.generation.prefix_recovery.recovery import (  # noqa: E402
    _ResolvedGenerationCut,
)
from nemo_rl.models.generation.prefix_recovery.restore import (  # noqa: E402
    _build_restored_prefix_terminal_output,
    _classify_restored_prefix_terminal,
    _count_restored_prefix_as_completion,
    _generation_cut_blockers,
    _remaining_generation_limits_after_prefix,
    _restored_prefix_terminal_routes,
    _RestoredPrefixTerminal,
    restore_reply_text,
)
from nemo_rl.models.generation.prefix_recovery.routes import (  # noqa: E402
    _EngineRouteCache,
)
from nemo_rl.models.generation.prefix_recovery.state import (  # noqa: E402
    _FrozenCut,
    _RequestCaptureState,
)
from nemo_rl.models.generation.prefix_recovery.write_pipeline import PREFIX_WRITE_LIMITS
from nemo_rl.models.generation.vllm.generation_cut_route import (  # noqa: E402
    GENERATION_CUT_ROUTE as RL_GENERATION_CUT_ROUTE,
)
from nemo_rl.models.generation.vllm.generation_cut_route import (  # noqa: E402
    held_acks,
    merge_cut_receipts,
)
from nemo_rl.models.generation.vllm.packed_logprobs import (  # noqa: E402
    PackedSelectedLogprobs,
)
from nemo_rl.models.generation.vllm.progress_reader import (  # noqa: E402
    VllmProgressReader,
)
from nemo_rl.models.generation.vllm.utils import (  # noqa: E402
    attach_routed_experts_to_chat_response_choices,
    extract_generation_logprobs,
)
from nemo_rl.models.generation.vllm.vllm_generation import VllmGeneration  # noqa: E402
from nemo_rl.models.generation.vllm.vllm_worker_async import (  # noqa: E402
    _CAPTURED_MODEL_CALL,
    VllmAsyncGenerationWorkerImpl,
    _AsyncLLMHTTPClient,
)
from nemo_rl.utils.routed_experts_codec import (  # noqa: E402
    routed_experts_tensor_metadata,
)

pytestmark = pytest.mark.nemo_gym

# ``setup_token_capture`` takes these from ``rollout_recovery`` with no defaults.
_PREFIX_BATCH_LIMITS = {
    "prefix_write_max_rows": 256,
    "prefix_write_max_tokens": 4_194_304,
    "prefix_writers": 1,
    "prefix_read_max_rows": 256,
}


class _MemorySink:
    def __init__(self) -> None:
        self.records: list[StagedCallRecord] = []
        self.attachments: list[dict[str, torch.Tensor] | None] = []
        self.generation_prefix_records: list[tuple[str, StagedCallRecord]] = []
        self.generation_prefix_attachments: list[dict | None] = []
        self.generation_prefix_keys: list[str] = []
        self.cleared_generation_prefix_keys: list[str] = []

    def stage(
        self,
        record: StagedCallRecord,
        *,
        attachments: dict[str, torch.Tensor] | None = None,
    ) -> StageResult:
        self.records.append(record)
        self.attachments.append(attachments)
        return StageResult(ok=True, staging_key=record.staging_key)

    def _stage_prefix_row(
        self,
        record: StagedCallRecord,
        *,
        checkpoint_id: str,
        chunk_sequence: int,
        attachments: dict | None = None,
    ) -> str:
        self.generation_prefix_records.append((checkpoint_id, record))
        self.generation_prefix_attachments.append(attachments)
        key = (
            f"__generation_cut__/{checkpoint_id}/{record.capture_key}/"
            f"{record.model_call_id}/{chunk_sequence}"
        )
        self.generation_prefix_keys.append(key)
        return key

    def stage_generation_prefix_batch(
        self,
        records: list[StagedCallRecord],
        *,
        checkpoint_id: str,
        chunk_sequences: list[int],
        attachments: list[dict | None] | None = None,
    ) -> list[str]:
        if attachments is None:
            attachments = [None] * len(records)
        written: list[str] = []
        try:
            for record, sequence, row_attachments in zip(
                records, chunk_sequences, attachments, strict=True
            ):
                written.append(
                    self._stage_prefix_row(
                        record,
                        checkpoint_id=checkpoint_id,
                        chunk_sequence=sequence,
                        attachments=row_attachments,
                    )
                )
        except Exception:
            # Like TQTokenSink: a failed batch discards what it wrote, then raises.
            self.clear(written)
            raise
        return written

    def stage_generation_cut_rows(self, rows, *, checkpoint_id):
        return stage_generation_cut_rows(self, rows, checkpoint_id=checkpoint_id)

    def clear(self, staging_keys: list[str]) -> None:
        self.cleared_generation_prefix_keys.extend(staging_keys)


class _ByteTokenizer:
    """Byte-level stand-in: each token ID is one UTF-8 byte of the output."""

    def decode(self, token_ids: list[int], **kwargs) -> str:
        return bytes(token_ids).decode("utf-8", errors="replace")


class _NoCallsInVllm:
    """A progress reader none of whose captured calls has reached the engine."""

    def read(self, calls, *, timeout_s, route_calls=frozenset()):
        return ProgressRead({}, 0.0, 0.0)

    def logprobs(self, token_ids, logprobs, *, start):
        return extract_generation_logprobs(token_ids, logprobs, start=start)


def _fake_worker(*, is_model_owner: bool = True) -> VllmAsyncGenerationWorkerImpl:
    """A real worker's token-capture state, minus the engine."""
    worker = object.__new__(VllmAsyncGenerationWorkerImpl)
    worker._init_token_capture_state()
    worker.cfg = {"vllm_cfg": {}}
    worker.is_model_owner = is_model_owner
    worker._http_engine_client = None
    worker._api_server_pool = None
    return worker


def _rebuild(recovery, admission, prefix_token_ids):
    """Rebuild a restored prefix from the rows its admission names."""
    chunks = recovery._fetch_rows(list(admission.generation_cut.staging_keys))
    return recovery._rebuild_prefix(admission, prefix_token_ids, chunks)


def _resolve(recovery, admission, prefix_token_ids):
    """Resolve one restore on its own event loop, as a serving loop would."""
    return asyncio.run(recovery.resolve_restore(admission, prefix_token_ids))


def _cuts(
    worker,
    *,
    staging_source=None,
    progress_reader=None,
    tokenizer=None,
    batch_size=None,
    batch_max_tokens=None,
    read_max_rows=None,
) -> PrefixRecovery:
    """The worker's prefix recovery, turning generation-prefix cuts on if off.

    Passing a part rebuilds it with that part; the rest are the test worker's.
    """
    recovery = worker._prefix_recovery
    if isinstance(recovery, PrefixRecovery) and (
        staging_source is progress_reader is tokenizer is None
        and batch_size is batch_max_tokens is read_max_rows is None
    ):
        return recovery
    recovery = PrefixRecovery(
        PrefixRecoveryParts(
            capture=worker.token_capture,
            sink=worker._capture_sink,
            staging_source=staging_source or worker._staging_source,
            registry=worker._capture_registry,
            tokenizer=tokenizer or _ByteTokenizer(),
            weight_version=lambda: worker._rollout_weight_version,
            control_token="secret",
            control_timeout_s=None,
            progress_reader=progress_reader or _NoCallsInVllm(),
            prefix_row_extras=worker._generation_cut_record_payload,
            router_replay=worker._cut_routes_dtype is not None,
            sampler_top_k=worker._capture_top_logprobs,
            prefix_write_max_rows=batch_size or 256,
            prefix_write_max_tokens=batch_max_tokens or 4_194_304,
            prefix_read_max_rows=read_max_rows or 256,
            write_limits=PREFIX_WRITE_LIMITS,
        )
    )
    worker._prefix_recovery = recovery
    return recovery


def test_generation_cut_route_matches_gym():
    """The worker serves cuts where Gym sends them; a drifted route 404s every cut."""
    assert RL_GENERATION_CUT_ROUTE == GENERATION_CUT_ROUTE


def test_setup_token_capture_installs_capture_with_vllm_adapter(monkeypatch):
    sink = _MemorySink()
    segment_sizes = []
    monkeypatch.setattr(
        "nemo_rl.data_plane.build_data_plane_client",
        lambda dp_cfg, bootstrap, segment_size=None: (
            segment_sizes.append(segment_size) or MagicMock(name="dp_client")
        ),
    )
    monkeypatch.setattr(
        "nemo_rl.data_plane.tq_token_sink.TQTokenSink",
        lambda dp_client,
        *,
        staging_partition,
        capture_media,
        media_pixel_dtype=None: sink,
    )
    worker = _fake_worker()

    installed = asyncio.run(
        VllmAsyncGenerationWorkerImpl.setup_token_capture(
            worker,
            dp_cfg={"backend": "simple"},
            staging_partition="rollout_staging",
            top_logprobs=4,
            **_PREFIX_BATCH_LIMITS,
        )
    )

    assert installed is None  # text-only capture pins no media column
    # The capture client owns no Mooncake memory, so no save waits on vLLM.
    assert segment_sizes == [0]
    assert isinstance(worker.token_capture, RolloutTokenCapture)
    assert worker.token_capture.adapter is not None
    # The top-k count stays on the worker for the request path.
    assert worker._capture_top_logprobs == 4
    # The adapter is the vLLM one (prefix ids enter via the worker's field).
    payload = worker.token_capture.adapter.enter_prefix({}, [1, 2])
    assert payload["required_prefix_token_ids"] == [1, 2]


def test_setup_packed_capture_requires_an_http_server() -> None:
    worker = _fake_worker()
    worker.cfg["vllm_cfg"]["packed_capture_logprobs"] = True
    with pytest.raises(ValueError, match="Packed captured logprobs require"):
        asyncio.run(worker.setup_token_capture({}, "staging", **_PREFIX_BATCH_LIMITS))


@pytest.mark.parametrize("top_logprobs", [0, 4])
@pytest.mark.parametrize("child_frontends", [False, True])
def test_setup_packed_capture_installs_on_engine_loop(
    monkeypatch: pytest.MonkeyPatch, child_frontends: bool, top_logprobs: int
) -> None:
    worker = _fake_worker()
    worker.cfg["vllm_cfg"]["packed_capture_logprobs"] = True
    sink = _MemorySink()
    monkeypatch.setattr(
        "nemo_rl.data_plane.build_data_plane_client",
        lambda *args, **kwargs: MagicMock(),
    )
    monkeypatch.setattr(
        "nemo_rl.data_plane.tq_token_sink.TQTokenSink", lambda *args, **kwargs: sink
    )
    processor = object()
    installs = []

    async def on_engine_loop(operation):
        installs.append("engine_loop")
        return await operation()

    def install_hook(output_processor, is_captured, *, history_factory):
        assert output_processor is processor
        # Set both values here: an earlier test in the session may leave one set.
        token = _CAPTURED_MODEL_CALL.set(None)
        try:
            assert not is_captured()
            _CAPTURED_MODEL_CALL.set("captured-call")
            assert is_captured()
        finally:
            _CAPTURED_MODEL_CALL.reset(token)
        installs.append(history_factory)
        return MagicMock()

    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.vllm_worker_async.PackedCaptureLogprobs",
        install_hook,
    )
    worker._http_engine_client = SimpleNamespace(
        output_processor=processor, _run_on_engine_loop=on_engine_loop
    )
    if child_frontends:
        # Each child frontend runs this same setup on its own output processor.
        worker._api_server_pool = SimpleNamespace(
            command=AsyncMock(side_effect=lambda name, *args: installs.append(name))
        )
    assert (
        asyncio.run(
            worker.setup_token_capture(
                {}, "staging", top_logprobs=top_logprobs, **_PREFIX_BATCH_LIMITS
            )
        )
        is None
    )
    assert installs[:2] == ["engine_loop", PackedSelectedLogprobs]
    assert installs[2:] == (["capture"] if child_frontends else [])
    assert worker._packed_capture_hook is not None


def test_setup_token_capture_skips_non_model_owners(monkeypatch):
    worker = _fake_worker(is_model_owner=False)
    installed = asyncio.run(
        VllmAsyncGenerationWorkerImpl.setup_token_capture(
            worker,
            dp_cfg={},
            staging_partition="rollout_staging",
            top_logprobs=0,
            **_PREFIX_BATCH_LIMITS,
        )
    )
    assert installed is None
    assert worker.token_capture is None


def test_weight_version_is_stamped_from_worker_state(monkeypatch):
    """The install closure reads _rollout_weight_version live: a
    set_rollout_weight_version between calls changes the stamp."""
    sink = _MemorySink()
    monkeypatch.setattr(
        "nemo_rl.data_plane.build_data_plane_client",
        lambda dp_cfg, bootstrap, segment_size=None: MagicMock(),
    )
    monkeypatch.setattr(
        "nemo_rl.data_plane.tq_token_sink.TQTokenSink",
        lambda dp_client,
        *,
        staging_partition,
        capture_media,
        media_pixel_dtype=None: sink,
    )
    worker = _fake_worker()
    asyncio.run(
        VllmAsyncGenerationWorkerImpl.setup_token_capture(
            worker,
            dp_cfg={},
            staging_partition="rollout_staging",
            top_logprobs=0,
            **_PREFIX_BATCH_LIMITS,
        )
    )

    asyncio.run(VllmAsyncGenerationWorkerImpl.set_rollout_weight_version(worker, 4))
    first = worker.token_capture.begin_call(
        CaptureAdmission(capture_key="r", model_call_id="c1", mode="text")
    )
    asyncio.run(VllmAsyncGenerationWorkerImpl.set_rollout_weight_version(worker, 5))
    second = worker.token_capture.begin_call(
        CaptureAdmission(capture_key="r", model_call_id="c2", mode="text")
    )

    assert (first.weight_version, second.weight_version) == (4, 5)

    coords = worker.token_capture.complete_call(
        first, prompt_token_ids=[1], generated_token_ids=[2], generated_logprobs=[-0.1]
    )
    assert coords.weight_version == 4
    assert sink.records[0].weight_version == 4


def test_owner_sends_child_frontends_every_capture_setting(monkeypatch):
    """Each child frontend runs ``setup_token_capture`` with what the owner got."""
    monkeypatch.setattr(
        "nemo_rl.data_plane.build_data_plane_client",
        lambda dp_cfg, bootstrap, segment_size=None: MagicMock(),
    )
    monkeypatch.setattr(
        "nemo_rl.data_plane.tq_token_sink.TQTokenSink",
        lambda dp_client,
        *,
        staging_partition,
        capture_media,
        media_pixel_dtype=None: _MemorySink(),
    )
    worker = _fake_worker()
    worker._api_server_pool = MagicMock(command=AsyncMock())
    # Text-only capture without cuts, so no engine or prefix writer is needed.
    owner_kwargs = {
        "top_logprobs": 3,
        "generation_cut_control_token": "control-token",
        "generation_cut_control_timeout_s": 7.0,
        "prefix_write_max_rows": 11,
        "prefix_write_max_tokens": 13,
        "prefix_writers": 19,
        "prefix_read_max_rows": 17,
        "invalidate_rewritten_history": True,
    }

    asyncio.run(
        VllmAsyncGenerationWorkerImpl.setup_token_capture(
            worker, {"impl": "local"}, "stage", **owner_kwargs
        )
    )

    ((_, dp_cfg, partition, sent),) = [
        call.args
        for call in worker._api_server_pool.command.await_args_list
        if call.args[0] == "capture"
    ]
    assert (dp_cfg, partition) == ({"impl": "local"}, "stage")
    # A setting left out would make each child run with its default.
    keyword_only = {
        name
        for name, param in inspect.signature(
            VllmAsyncGenerationWorkerImpl.setup_token_capture
        ).parameters.items()
        # Skip what Ray's tracing adds to an actor method (_ray_trace_ctx).
        if param.kind is inspect.Parameter.KEYWORD_ONLY and not name.startswith("_")
    }
    assert set(sent) == keyword_only
    assert {name: sent[name] for name in owner_kwargs} == owner_kwargs


def _generation_with_mock_group(*, async_engine: bool = True) -> VllmGeneration:
    gen = object.__new__(VllmGeneration)
    gen.cfg = {"vllm_cfg": {"async_engine": async_engine}}
    gen.worker_group = MagicMock()
    gen.worker_group.run_all_workers_single_data.return_value = []
    return gen


def test_generation_setup_token_capture_fans_out(monkeypatch):
    gen = _generation_with_mock_group()
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.vllm_generation.ray.get",
        lambda futures: futures,
    )
    gen.setup_token_capture(
        {"backend": "simple"},
        "rollout_staging",
        top_logprobs=4,
        generation_cut_control_timeout_s=60.0,
        **_PREFIX_BATCH_LIMITS,
    )
    gen.worker_group.run_all_workers_single_data.assert_called_once_with(
        "setup_token_capture",
        dp_cfg={"backend": "simple"},
        staging_partition="rollout_staging",
        capture_media=False,
        media_family=None,
        top_logprobs=4,
        generation_prefix_cuts_enabled=False,
        generation_cut_control_token=None,
        generation_cut_control_timeout_s=60.0,
        **_PREFIX_BATCH_LIMITS,
        invalidate_rewritten_history=False,
        run_rank_0_only_axes=["tensor_parallel", "pipeline_parallel"],
    )


def test_generation_setup_token_capture_forwards_the_media_family(monkeypatch):
    spec = MediaColumnSpec(pixel_dtype=torch.bfloat16, patch_size=14)
    gen = _generation_with_mock_group()
    gen.worker_group.run_all_workers_single_data.return_value = [spec, None]
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.vllm_generation.ray.get",
        lambda futures: futures,
    )
    assert (
        gen.setup_token_capture(
            {"backend": "simple"},
            "rollout_staging",
            capture_media=True,
            media_family="omni",
            **_PREFIX_BATCH_LIMITS,
        )
        is spec
    )
    _, kwargs = gen.worker_group.run_all_workers_single_data.call_args
    assert kwargs["media_family"] == "omni"
    # restart_shard replays the same family to a replacement leader.
    assert gen._token_capture_setup.media_family == "omni"


def test_generation_setup_token_capture_requires_async_engine():
    gen = _generation_with_mock_group(async_engine=False)
    with pytest.raises(AssertionError, match="async vLLM engine"):
        gen.setup_token_capture(
            {}, "rollout_staging", top_logprobs=0, **_PREFIX_BATCH_LIMITS
        )


def test_obsolete_generation_cut_row_flush_fans_out(monkeypatch):
    gen = _generation_with_mock_group()
    gen.worker_group.workers = [object()]
    gen.worker_group.run_all_workers_single_data.return_value = [True]
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.vllm_generation.ray.get",
        lambda futures, timeout=None: futures,
    )

    assert gen.flush_obsolete_generation_cut_rows(3, timeout_s=17.0)
    gen.worker_group.run_all_workers_single_data.assert_called_once_with(
        "flush_obsolete_generation_cut_rows_async",
        run_rank_0_only_axes=["tensor_parallel", "pipeline_parallel"],
        epoch=3,
    )


def test_generation_prefix_restore_counts_sum_over_workers(monkeypatch):
    gen = _generation_with_mock_group()
    gen.worker_group.workers = [object(), object()]
    # The second worker runs two HTTP frontends.
    gen.worker_group.run_all_workers_single_data.return_value = [
        [{"restored_calls": 2, "restored_prefix_tokens": 50, "progress_reads": 1}],
        [
            {"restored_calls": 1, "restored_prefix_tokens": 7, "progress_reads": 0},
            {"restored_calls": 4, "restored_prefix_tokens": 9, "progress_reads": 2},
        ],
    ]
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.vllm_generation.ray.get",
        lambda futures, timeout=None: futures,
    )

    assert gen.get_generation_prefix_counts() == {
        "restored_calls": 7,
        "restored_prefix_tokens": 66,
        "progress_reads": 3,
    }
    gen.worker_group.run_all_workers_single_data.assert_called_once_with(
        "get_generation_prefix_counts_per_frontend",
        run_rank_0_only_axes=["tensor_parallel", "pipeline_parallel"],
    )


def test_prefix_capture_setup_requires_a_control_token(monkeypatch):
    # Prefix recovery with sampler top-k is refused at config/setup.
    monkeypatch.setattr(
        "nemo_rl.data_plane.build_data_plane_client",
        lambda dp_cfg, bootstrap, segment_size=None: MagicMock(),
    )
    worker = _fake_worker()
    with pytest.raises(ValueError, match="control bearer token"):
        asyncio.run(
            VllmAsyncGenerationWorkerImpl.setup_token_capture(
                worker,
                {},
                "rollout_staging",
                generation_prefix_cuts_enabled=True,
                **_PREFIX_BATCH_LIMITS,
            )
        )


@pytest.mark.parametrize(
    ("max_tokens", "min_tokens", "prefix_token_count", "expected"),
    [
        (10, 6, 3, (7, 3)),
        (10, None, 3, (7, None)),
        (10, 2, 3, (7, 0)),
    ],
)
def test_restored_prefix_reduces_remaining_output_limits(
    max_tokens, min_tokens, prefix_token_count, expected
):
    assert (
        _remaining_generation_limits_after_prefix(
            max_tokens=max_tokens,
            min_tokens=min_tokens,
            prefix_token_count=prefix_token_count,
        )
        == expected
    )


def _usage(prompt_tokens: int, completion_tokens: int, cached_tokens: int | None):
    return SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached_tokens),
    )


def test_resumed_call_reports_its_restored_prefix_as_completion():
    # Prompt [1, 2, 3], restored generated prefix [4, 5], regenerated tail of 3.
    usage = _usage(prompt_tokens=5, completion_tokens=3, cached_tokens=5)

    prompt_token_ids = _count_restored_prefix_as_completion(
        usage, [1, 2, 3, 4, 5], restored_token_count=2, terminal=None
    )

    assert (usage.prompt_tokens, usage.completion_tokens) == (3, 5)
    assert usage.total_tokens == 8
    assert usage.prompt_tokens_details.cached_tokens == 3
    assert prompt_token_ids == [1, 2, 3]


def test_terminal_restored_prefix_is_the_whole_completion():
    terminal = _RestoredPrefixTerminal(
        prompt_token_ids=(1, 2, 3, 4, 5),
        prefix_token_count=2,
        reason="eos",
        finish_reason="stop",
    )
    # vLLM served a one-token request on the prefix-extended prompt.
    usage = _usage(prompt_tokens=4, completion_tokens=1, cached_tokens=None)

    prompt_token_ids = _count_restored_prefix_as_completion(
        usage, terminal.prompt_token_ids, restored_token_count=2, terminal=terminal
    )

    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (
        3,
        2,
        5,
    )
    assert prompt_token_ids == [1, 2, 3]


@pytest.mark.parametrize(
    ("requested", "model_max", "finish", "reason"),
    [
        # Room left on both limits: the call resumes decoding.
        (8, 8, None, None),
        (2, 8, None, "output_limit"),
        (None, 4, None, "model_limit"),
        (2, 4, None, "output_and_model_limit"),
        # A finish Gym recorded wins over the limits.
        (2, 4, "stop", "observed_stop"),
    ],
)
def test_restored_prefix_terminal_outcomes(requested, model_max, finish, reason):
    # Two prompt tokens, then the two-token restored prefix.
    terminal = _classify_restored_prefix_terminal(
        prompt_token_ids=[1, 2, 3, 4],
        prefix_token_count=2,
        requested_output_tokens=requested,
        model_max_tokens=model_max,
        terminal_finish_reason=finish,
    )

    if reason is None:
        assert terminal is None
        return
    assert terminal.reason == reason
    assert terminal.finish_reason == (finish or "length")
    assert terminal.original_prompt_token_count == 2


@pytest.mark.parametrize(
    ("prefix", "requested", "model_max", "match"),
    [
        (5, None, 8, "more generated tokens than the restored engine prompt"),
        (3, 2, 8, r"exceeds the restored request output budget \(2\)"),
        (2, None, 3, r"exceeds restored model capacity \(3\)"),
    ],
)
def test_restored_prefix_that_cannot_fit_is_refused(
    prefix, requested, model_max, match
):
    with pytest.raises(ValueError, match=match):
        _classify_restored_prefix_terminal(
            prompt_token_ids=[1, 2, 3, 4],
            prefix_token_count=prefix,
            requested_output_tokens=requested,
            model_max_tokens=model_max,
        )


def _stopped_terminal(
    finish_reason: str = "stop", stop_reason: str | int | None = None
) -> _RestoredPrefixTerminal:
    return _RestoredPrefixTerminal(
        prompt_token_ids=(1, 2),
        prefix_token_count=1,
        reason=f"observed_{finish_reason}",
        finish_reason=finish_reason,
        stop_reason=stop_reason,
    )


def test_restored_call_replays_its_prefix_with_the_original_settings(monkeypatch):
    """The prefix is replayed against the original prompt with the call's settings.

    The replay itself is vLLM's detokenizer; test_vllm_restored_prefix_replay.py
    checks it reproduces the uninterrupted response.
    """
    replays = []

    def replay(tokenizer, **kwargs):
        replays.append((tokenizer, kwargs))
        return "answer: 4"

    monkeypatch.setattr(
        "nemo_rl.models.generation.prefix_recovery.restore._detokenize_restored_prefix",
        replay,
    )
    tokenizer = object()
    terminal = _stopped_terminal(stop_reason="</answer>")
    request = SimpleNamespace(
        _restored_prefix_terminal=terminal,
        # Admission reduces min_tokens by the prefix length; the replay needs
        # the call's original value, which gated its stop strings.
        _original_min_tokens=4,
        min_tokens=2,
        stop=["</answer>"],
        include_stop_str_in_output=True,
        skip_special_tokens=False,
        spaces_between_special_tokens=False,
    )
    # The engine is skipped for a call that already stopped: its tail is empty.
    output = SimpleNamespace(token_ids=[], text="")

    restore_reply_text(
        request,
        SimpleNamespace(outputs=[output]),
        prefix_token_ids=[12, 13],
        # The engine prompt ends with the spliced prefix.
        engine_prompt_token_ids=[10, 11, 12, 13],
        tokenizer=tokenizer,
    )

    assert output.text == "answer: 4"
    assert replays == [
        (
            tokenizer,
            {
                "original_prompt_token_ids": [10, 11],
                "prefix_token_ids": [12, 13],
                "terminal": terminal,
                "stop": ["</answer>"],
                "min_tokens": 4,
                "include_stop_str_in_output": True,
                "skip_special_tokens": False,
                "spaces_between_special_tokens": False,
            },
        )
    ]


def _captured_text_call(
    worker,
    model_call_id: str = "c1",
    prompt_token_ids: tuple[int, ...] = (10, 11),
    *,
    media: CapturedMedia | None = None,
) -> _FakeRequest:
    """Begin capturing a parentless text-mode call of rollout ``r0``."""
    request = _FakeRequest(
        ng_capture={"rollout_id": "r0", "model_call_id": model_call_id, "mode": "text"},
        stream=False,
    )
    VllmAsyncGenerationWorkerImpl._begin_request_capture(
        worker, request, list(prompt_token_ids), media=media
    )
    return request


def _live_call(
    worker,
    generated_token_ids: list[int],
    logprobs: list[float],
    *,
    model_call_id: str = "c1",
    prompt_token_ids: tuple[int, ...] = (10, 11),
    media: CapturedMedia | None = None,
):
    """Begin one captured call that has decoded ``generated_token_ids``."""
    request = _captured_text_call(worker, model_call_id, prompt_token_ids, media=media)
    state = worker._capture_registry.get(request)
    state.set_effective_output_limit(8)
    state.record(generated_token_ids, logprobs)
    return request, state


def test_finished_output_records_only_tokens_past_the_last_cut():
    worker = _worker_with_capture(_MemorySink())
    _cuts(worker)
    request = _captured_text_call(worker)
    state = worker._capture_registry.get(request)
    state.record([12], [-0.1], start=0)  # read earlier by a cut
    final = SimpleNamespace(
        outputs=[
            SimpleNamespace(
                token_ids=[12, 13, 14],
                logprobs=[
                    {12: SimpleNamespace(logprob=-9.0)},
                    {13: SimpleNamespace(logprob=-0.2)},
                    {14: SimpleNamespace(logprob=-0.3)},
                ],
                finish_reason="stop",
            )
        ]
    )

    _cuts(worker).observe(request, final)

    progress = state.snapshot()
    assert progress.observation_error is None
    assert progress.generated_token_ids == [12, 13, 14]
    assert progress.generated_logprobs == [-0.1, -0.2, -0.3]
    assert progress.terminal_finish_reason == "stop"


def test_tokens_read_by_both_a_cut_and_the_finished_output_are_recorded_once():
    state = _RequestCaptureState(None, [1])
    state.record([12, 13], [-0.1, -0.2], start=0)
    state.record([12, 13, 14], [-0.1, -0.2, -0.3], start=0)
    state.record([14], [-0.3], start=2)

    progress = state.snapshot()
    assert progress.generated_token_ids == [12, 13, 14]
    assert progress.generated_logprobs == [-0.1, -0.2, -0.3]
    assert progress.observation_error is None


def _engine_request(
    token_ids: list[int],
    logprobs: list[float],
    *,
    request_id: str = "chatcmpl-1",
    finish_reason: str | None = None,
) -> SimpleNamespace:
    """The RequestState fields a progress read touches."""
    final = SimpleNamespace(
        outputs=[SimpleNamespace(finish_reason=finish_reason, stop_reason=None)]
    )
    return SimpleNamespace(
        request_id=f"{request_id}-internal",
        external_req_id=request_id,
        queue=SimpleNamespace(output=final),
        detokenizer=SimpleNamespace(output_token_ids=list(token_ids)),
        logprobs_processor=SimpleNamespace(
            logprobs=[
                {token_id: SimpleNamespace(logprob=logprob)}
                for token_id, logprob in zip(token_ids, logprobs, strict=True)
            ]
        ),
    )


class _OutputProcessor:
    """vLLM 0.33's OutputProcessor surface: live requests and the two hooks."""

    def __init__(self, *requests: SimpleNamespace) -> None:
        self.request_states = {r.request_id: r for r in requests}
        self.external_req_ids = {r.external_req_id: [r.request_id] for r in requests}
        self.processed_under_lock: list[bool] = []

    def process_outputs(self, reader) -> None:
        self.processed_under_lock.append(reader._lock._is_owned())

    def _finish_request(self, req_state) -> None:
        self.request_states.pop(req_state.request_id)
        del self.external_req_ids[req_state.external_req_id]


def _progress_client(processor) -> _AsyncLLMHTTPClient:
    engine = SimpleNamespace(
        output_processor=processor,
        model_config=None,
        renderer=None,
        input_processor=None,
        vllm_config=None,
    )
    return _AsyncLLMHTTPClient(engine, MagicMock(), flat_logprobs=False)


def _progress_reader(
    monkeypatch, client: _AsyncLLMHTTPClient, *, vllm_version: str = "0.33.0"
) -> VllmProgressReader:
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.progress_reader.importlib.metadata.version",
        lambda name: vllm_version,
    )
    return VllmProgressReader(client)


def test_vllm_processes_outputs_under_the_progress_lock(monkeypatch):
    processor = _OutputProcessor()
    reader = _progress_reader(monkeypatch, _progress_client(processor))

    processor.process_outputs(reader)

    assert processor.processed_under_lock == [True]


def test_finished_request_stays_readable_until_its_consumer_is_done(monkeypatch):
    request = _engine_request([20, 21], [-0.1, -0.2], finish_reason="stop")
    unserved = _engine_request([30], [-0.3], request_id="offline-1")
    processor = _OutputProcessor(request, unserved)
    client = _progress_client(processor)
    reader = _progress_reader(monkeypatch, client)
    client._captured_requests["chatcmpl-1"] = "c1"

    processor._finish_request(request)
    processor._finish_request(unserved)
    read = reader.read([("c1", 1), ("c2", 0)], timeout_s=None)

    finished = read.progress["c1"]
    assert (finished.token_ids, finished.finish_reason) == ([21], "stop")
    # Only captured requests are kept after they finish.
    assert "c2" not in read.progress
    assert "offline-1" not in reader._finished_requests


def test_finished_request_is_released_once_its_consumer_has_the_output(monkeypatch):
    request = _engine_request([20], [-0.1], finish_reason="length")
    processor = _OutputProcessor(request)
    client = _progress_client(processor)
    reader = _progress_reader(monkeypatch, client)

    async def consume() -> list:
        client._engine_loop = asyncio.get_running_loop()
        seen = []

        async def engine_generate(*args, **kwargs):
            processor._finish_request(request)
            yield "final output"

        client._engine_client.generate = engine_generate
        _CAPTURED_MODEL_CALL.set("c1")
        async for output in client._generate("prompt", None, "chatcmpl-1", {}):
            # The consumer records the output while vLLM's state is still kept.
            seen.append(reader._finished_requests["chatcmpl-1"].finish_reason)
        return seen

    assert asyncio.run(consume()) == ["length"]
    assert reader._finished_requests == {}
    assert client._captured_requests == {}


def test_progress_reads_refuse_an_unchecked_vllm(monkeypatch):
    with pytest.raises(RuntimeError, match="checked on vLLM 0.33.x"):
        _progress_reader(
            monkeypatch, _progress_client(_OutputProcessor()), vllm_version="0.34.1"
        )


def test_progress_reads_refuse_a_vllm_without_the_wrapped_hooks(monkeypatch):
    class Processor:  # no process_outputs / _finish_request
        pass

    with pytest.raises(RuntimeError, match="does not have"):
        _progress_reader(monkeypatch, _progress_client(Processor()))


def test_progress_reads_wrap_an_output_processor_once(monkeypatch):
    processor = _OutputProcessor()
    reader = _progress_reader(monkeypatch, _progress_client(processor))

    with pytest.raises(RuntimeError, match="already wraps"):
        _progress_reader(monkeypatch, _progress_client(processor))
    processor.process_outputs(reader)
    assert processor.processed_under_lock == [True]


def test_cut_reads_each_call_progress_from_vllm_request_state(monkeypatch):
    worker = _worker_with_capture(_MemorySink())
    decoding, resumed, finished, unsubmitted = (
        worker._capture_registry.get(_captured_text_call(worker, call_id))
        for call_id in ("c1", "c2", "c3", "c4")
    )
    resumed.record([30], [-0.3])  # recorded by an earlier cut
    done = _engine_request(
        [40, 41], [-0.5, -0.6], request_id="chatcmpl-3", finish_reason="stop"
    )
    processor = _OutputProcessor(
        _engine_request([20, 21], [-0.1, -0.2]),
        # The earlier cut's position is not read again.
        _engine_request([30, 31], [-9.0, -0.4], request_id="chatcmpl-2"),
        done,
    )
    client = _progress_client(processor)
    recovery = _cuts(worker, progress_reader=_progress_reader(monkeypatch, client))
    # c4 has not reached vLLM yet, so the HTTP client has no request for it.
    client._captured_requests.update(
        {"chatcmpl-1": "c1", "chatcmpl-2": "c2", "chatcmpl-3": "c3"}
    )
    processor._finish_request(done)

    recovery._record_progress([decoding, resumed, finished, unsubmitted], deadline=None)

    assert (
        decoding.snapshot().generated_token_ids,
        decoding.snapshot().generated_logprobs,
    ) == (
        [20, 21],
        [-0.1, -0.2],
    )
    assert (
        resumed.snapshot().generated_token_ids,
        resumed.snapshot().generated_logprobs,
    ) == (
        [30, 31],
        [-0.3, -0.4],
    )
    # Finished but not yet taken by its consumer: read whole, with its reason.
    assert finished.snapshot().generated_token_ids == [40, 41]
    assert finished.snapshot().terminal_finish_reason == "stop"
    # Never submitted: it keeps what it recorded.
    assert unsubmitted.snapshot().generated_token_ids == []
    assert all(
        state.snapshot().observation_error is None
        for state in (decoding, resumed, finished, unsubmitted)
    )
    counts = worker.get_generation_prefix_counts()
    assert (counts["progress_reads"], counts["progress_read_calls"]) == (1, 4)


def test_cut_past_its_deadline_skips_reading_vllm_progress(monkeypatch, caplog):
    worker = _worker_with_capture(_MemorySink())
    state = worker._capture_registry.get(_captured_text_call(worker))
    client = _progress_client(_OutputProcessor(_engine_request([20], [-0.1])))
    reader = _progress_reader(monkeypatch, client)
    client._captured_requests["chatcmpl-1"] = "c1"
    recovery = _cuts(worker, progress_reader=reader)
    vllm_busy, release = threading.Event(), threading.Event()

    def process_a_long_chunk():
        with reader._lock:
            vllm_busy.set()
            release.wait(timeout=5)

    vllm = threading.Thread(target=process_a_long_chunk)
    vllm.start()
    vllm_busy.wait(timeout=5)
    try:
        with caplog.at_level(logging.WARNING):
            recovery._record_progress([state], deadline=time.monotonic())
    finally:
        release.set()
        vllm.join(timeout=5)

    assert state.snapshot().generated_token_ids == []
    assert "could not read the engine's progress before its deadline" in caplog.text


def test_terminal_token_without_a_logprob_makes_its_call_uncuttable():
    worker = _worker_with_capture(_MemorySink())
    _cuts(worker)
    request = _captured_text_call(worker)
    # Nothing appends after the terminal step, so this logprob never arrives.
    final = SimpleNamespace(
        outputs=[
            SimpleNamespace(
                token_ids=[12, 13],
                logprobs=[{12: SimpleNamespace(logprob=-0.1)}],
                finish_reason="stop",
            )
        ]
    )

    _cuts(worker).observe(request, final)

    state = worker._capture_registry.get(request)
    assert "token_count=2, logprob_count=1" in state.snapshot().observation_error
    assert state.snapshot().terminal_finish_reason is None


def test_generation_cut_stages_only_tokens_past_the_last_sealed_cut():
    state = _RequestCaptureState(None, [1], effective_output_limit=8)
    state.record([10, 11], [-0.1, -0.2])

    with state.lifecycle() as owned:
        _, first = owned.freeze("c1")
        assert first == _FrozenCut(
            "active/c1/0", 0, [10, 11], [-0.1, -0.2], [10, 11], [-0.1, -0.2]
        )
        state.record([12], [-0.3])  # decoding continues during the TQ write
        owned.seal("c1", "chunk-0")
    state.record([13], [-0.4])

    with state.lifecycle() as owned:
        _, second = owned.freeze("c2")
        assert (
            second.chunk_key,
            second.chunk_sequence,
            second.chunk_token_ids,
            second.chunk_logprobs,
            second.generated_token_ids,
        ) == ("active/c2/1", 1, [12, 13], [-0.3, -0.4], [10, 11, 12, 13])
        owned.rollback("c2")

    # A failed cut's tokens stay unstaged, and its chunk name is never reused.
    with state.lifecycle() as owned:
        _, third = owned.freeze("c3")
        assert (third.chunk_key, third.chunk_sequence, third.chunk_token_ids) == (
            "active/c3/2",
            2,
            [12, 13],
        )
    progress = state.snapshot()
    assert progress.staged_token_count == 2
    assert progress.staging_keys == ("chunk-0",)
    # Leaving the block rolled the unsealed cut back.
    assert not progress.cut_in_progress


def test_call_lifecycle_works_only_while_it_is_held():
    state = _RequestCaptureState(SimpleNamespace(model_call_id="c1"), [1])
    with state.lifecycle() as owned:
        assert owned.begin_terminal() == ()
        with pytest.raises(RuntimeError, match="already started terminal"):
            owned.begin_terminal()
        # Another holder must wait, so a non-blocking try gets nothing.
        with state.try_lifecycle() as other:
            assert other is None

    with pytest.raises(RuntimeError, match="no longer held"):
        owned.seal("c1", None)
    with state.try_lifecycle() as again:
        assert again is not None and again.terminal_started


def test_only_the_call_record_touches_its_locks_and_fields():
    """A new call site must use the record's methods, never its locks or fields."""
    import ast
    import inspect

    from nemo_rl.models.generation.prefix_recovery import recovery, restore, state
    from nemo_rl.models.generation.vllm import progress_reader, vllm_worker_async

    private = set(_RequestCaptureState.__slots__)
    owners = {"_RequestCaptureState", "_CallLifecycle"}
    offenders = []
    for module in (state, recovery, restore, progress_reader, vllm_worker_async):
        for top in ast.parse(inspect.getsource(module)).body:
            if isinstance(top, ast.ClassDef) and top.name in owners:
                continue
            # A class's own fields are its business; another object's are not.
            offenders.extend(
                f"{module.__name__}:{node.lineno} {ast.unparse(node)}"
                for node in ast.walk(top)
                if isinstance(node, ast.Attribute)
                and node.attr in private
                and not (isinstance(node.value, ast.Name) and node.value.id == "self")
            )

    assert offenders == []


def test_call_state_cannot_be_written_from_outside():
    state = _RequestCaptureState(None, [1])
    with pytest.raises(AttributeError):
        state.call = "other"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        state.terminal_started = True  # type: ignore[attr-defined]


def _flush_retired_rows(worker) -> None:
    """Run the next snapshot's delete of retired chunk rows."""
    _cuts(worker)._flush_retired(_cuts(worker)._flushed_epoch + 1)


def test_flush_deletes_rows_retired_before_its_snapshot_once():
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    _cuts(worker).retire(("a/0", "a/1"))
    _cuts(worker).retire(("b/0",))

    assert asyncio.run(worker.flush_obsolete_generation_cut_rows_async(1))
    # One clear for every call that ended before the snapshot.
    assert sink.cleared_generation_prefix_keys == ["a/0", "a/1", "b/0"]

    # A late flush from that snapshot must not delete rows retired since.
    _cuts(worker).retire(("c/0",))
    assert asyncio.run(worker.flush_obsolete_generation_cut_rows_async(1))
    assert sink.cleared_generation_prefix_keys == ["a/0", "a/1", "b/0"]
    assert asyncio.run(worker.flush_obsolete_generation_cut_rows_async(2))
    assert sink.cleared_generation_prefix_keys == ["a/0", "a/1", "b/0", "c/0"]


class _BlockingClearSink(_MemorySink):
    def __init__(self) -> None:
        super().__init__()
        self.clearing = threading.Event()
        self.release = threading.Event()

    def clear(self, staging_keys: list[str]) -> None:
        self.clearing.set()
        assert self.release.wait(10)
        super().clear(staging_keys)


def test_flush_returns_only_once_its_clear_is_done():
    """TQ must not clear rows while the snapshot that follows is saved."""

    async def scenario():
        sink = _BlockingClearSink()
        worker = _worker_with_capture(sink)
        _cuts(worker).retire(("a/0",))
        try:
            flush = asyncio.ensure_future(
                worker.flush_obsolete_generation_cut_rows_async(1)
            )
            assert await asyncio.to_thread(sink.clearing.wait, 5)
            assert not flush.done()
            sink.release.set()
            assert await asyncio.wait_for(flush, timeout=5)
            assert sink.cleared_generation_prefix_keys == ["a/0"]
        finally:
            sink.release.set()

    asyncio.run(scenario())


def test_flush_is_not_queued_behind_a_running_cut():
    async def scenario():
        worker = _worker_with_capture(_MemorySink())
        recovery = _cuts(worker)
        stale_cut_running = threading.Event()
        release_stale_cut = threading.Event()
        try:
            # A cut still holding the pipeline's write thread, as a stale one would.
            stale_cut = asyncio.wrap_future(
                recovery._pipeline._writers.submit(
                    lambda: (stale_cut_running.set(), release_stale_cut.wait(10))
                )
            )
            assert await asyncio.to_thread(stale_cut_running.wait, 5)
            await asyncio.wait_for(
                worker.flush_obsolete_generation_cut_rows_async(1), timeout=5
            )
            assert not stale_cut.done()
            release_stale_cut.set()
            await stale_cut
        finally:
            release_stale_cut.set()
            recovery.shutdown()

    asyncio.run(scenario())


class _FailingClearSink(_MemorySink):
    def clear(self, staging_keys: list[str]) -> None:
        raise RuntimeError("tq unavailable")


def test_failed_flush_clear_is_logged_and_dropped(caplog):
    worker = _worker_with_capture(_FailingClearSink())
    _cuts(worker).retire(("a/0",))

    with caplog.at_level(logging.ERROR):
        assert asyncio.run(worker.flush_obsolete_generation_cut_rows_async(1))

    # The next restore clears what a failed delete left behind.
    assert "failed to clear 1 obsolete generation chunk rows" in caplog.text
    assert _cuts(worker)._obsolete_keys == []


@pytest.mark.parametrize(
    ("top_logprobs", "prefix_cuts"), [(0, False), (4, False), (0, True)]
)
def test_generation_setup_token_capture_keeps_its_arguments_for_restarts(
    monkeypatch, top_logprobs, prefix_cuts
):
    gen = _generation_with_mock_group()
    gen.worker_group.run_all_workers_single_data.return_value = [None, None]
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.vllm_generation.ray.get",
        lambda futures: futures,
    )
    cut_arguments = (
        {
            "generation_prefix_cuts_enabled": True,
            "generation_cut_control_token": "secret",
            "generation_cut_control_timeout_s": 60.0,
        }
        if prefix_cuts
        else {
            "generation_prefix_cuts_enabled": False,
            "generation_cut_control_token": None,
            "generation_cut_control_timeout_s": None,
        }
    )
    gen.setup_token_capture(
        {"backend": "simple"},
        "rollout_staging",
        top_logprobs=top_logprobs,
        **cut_arguments,
        **_PREFIX_BATCH_LIMITS,
    )
    # A restarted shard replays these, so a prefix run's shard keeps cutting.
    assert asdict(gen._token_capture_setup) == {
        "dp_cfg": {"backend": "simple"},
        "staging_partition": "rollout_staging",
        "capture_media": False,
        "media_family": None,
        "top_logprobs": top_logprobs,
        **cut_arguments,
        **_PREFIX_BATCH_LIMITS,
        "invalidate_rewritten_history": False,
    }
    assert gen._token_capture_media is None
    gen.worker_group.run_all_workers_single_data.assert_called_once_with(
        "setup_token_capture",
        **asdict(gen._token_capture_setup),
        run_rank_0_only_axes=["tensor_parallel", "pipeline_parallel"],
    )


def _generation_with_leaders(
    num_shards: int, *, membership=None, fleet_monitor=None
) -> tuple[VllmGeneration, list[MagicMock]]:
    """One worker per shard, so each worker is its shard's DP leader."""
    gen = object.__new__(VllmGeneration)
    gen.cfg = {"vllm_cfg": {"async_engine": True}}
    leaders = [MagicMock(name=f"leader{i}") for i in range(num_shards)]
    for i, leader in enumerate(leaders):
        leader.set_rollout_weight_version.remote.return_value = f"ref{i}"
    gen.worker_group = SimpleNamespace(workers=list(leaders))
    gen.dp_size = num_shards
    gen._refit_membership = membership
    gen.fleet_monitor = fleet_monitor
    gen._rollout_weight_version = None
    return gen, leaders


def test_generation_set_rollout_weight_version_fans_out(monkeypatch):
    gen, leaders = _generation_with_leaders(2)
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.vllm_generation.ray.get", lambda ref: ref
    )
    gen.set_rollout_weight_version(7)
    for leader in leaders:
        leader.set_rollout_weight_version.remote.assert_called_once_with(version=7)
    assert gen._rollout_weight_version == 7


def test_set_rollout_weight_version_skips_shards_outside_the_refit(monkeypatch):
    # Shard 1 is dead or still restarting: the rebuilt refit left it out.
    membership = SimpleNamespace(workers_per_shard=1, shard_prefixes={0: 0})
    gen, leaders = _generation_with_leaders(2, membership=membership)
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.vllm_generation.ray.get", lambda ref: ref
    )
    gen.set_rollout_weight_version(7)
    leaders[0].set_rollout_weight_version.remote.assert_called_once_with(version=7)
    leaders[1].set_rollout_weight_version.remote.assert_not_called()


def test_set_rollout_weight_version_skips_a_shard_condemned_since_the_refit(
    monkeypatch,
):
    # Shard 1 was a refit member, then died and is restarting: its handle may already be
    # a replacement that is still loading, and must not be waited on.
    monitor = MagicMock()
    monitor.absent_shards.return_value = [1]
    gen, leaders = _generation_with_leaders(2, fleet_monitor=monitor)
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.vllm_generation.ray.get", lambda ref: ref
    )
    gen.set_rollout_weight_version(7)
    leaders[0].set_rollout_weight_version.remote.assert_called_once_with(version=7)
    leaders[1].set_rollout_weight_version.remote.assert_not_called()
    assert gen._rollout_weight_version == 7


def test_set_rollout_weight_version_records_a_death_since_the_refit(monkeypatch):
    import ray

    def get(ref):
        if ref == "ref1":
            raise ray.exceptions.ActorDiedError()
        return ref

    monitor = MagicMock()
    gen, leaders = _generation_with_leaders(2, fleet_monitor=monitor)
    monkeypatch.setattr("nemo_rl.models.generation.vllm.vllm_generation.ray.get", get)
    gen.set_rollout_weight_version(7)
    leaders[0].set_rollout_weight_version.remote.assert_called_once_with(version=7)
    monitor.record_actor_death.assert_called_once()
    assert monitor.record_actor_death.call_args.args == (1,)


def test_set_rollout_weight_version_raises_a_death_without_fleet_health(
    monkeypatch,
):
    import ray

    def get(ref):
        raise ray.exceptions.ActorDiedError()

    gen, _ = _generation_with_leaders(1)
    monkeypatch.setattr("nemo_rl.models.generation.vllm.vllm_generation.ray.get", get)
    with pytest.raises(ray.exceptions.ActorDiedError):
        gen.set_rollout_weight_version(7)


# ---------------------------------------------------------------------------
# S4: the request-path hookup (begin -> finish/abort around a served call)
# ---------------------------------------------------------------------------


class _FakeRequest(SimpleNamespace):
    pass


def _uncut_reasons(caplog) -> dict[str, int]:
    """Why calls were left uncut, from the cut's one INFO summary line."""
    (summary,) = [
        record
        for record in caplog.records
        if record.levelno == logging.INFO
        and record.getMessage().startswith("generation cut ")
    ]
    return summary.args[-1]


def _single_call_inventory(
    model_call_id: str = "c1",
    *,
    checkpoint_id: str = "checkpoint-1",
    attempt: int = 0,
) -> GenerationCutInventory:
    """Gym's inventory naming one active call of rollout ``r0``."""
    return GenerationCutInventory.build(
        checkpoint_id=checkpoint_id,
        server_name="policy_model",
        active_prefixes=[
            GenerationCutPrefix(
                ticket_id="ticket-1",
                rollout_id="r0",
                attempt=attempt,
                model_call_id=model_call_id,
                admitted_at=1.0,
            )
        ],
    )


def _worker_with_capture(sink: _MemorySink):
    """A real worker, minus the engine, with in-memory token capture."""
    from nemo_gym.token_id_capture.adapters.vllm import VLLMCaptureAdapter

    worker = _fake_worker()
    worker._capture_sink = sink
    worker.token_capture = RolloutTokenCapture(
        sink=sink,
        weight_version_fn=lambda: worker._rollout_weight_version,
        adapter=VLLMCaptureAdapter(),
    )
    return worker


@pytest.mark.parametrize(
    ("logprobs", "top_logprobs"),
    [(False, 4), (True, None), (True, 0), (True, 2), (True, 8)],
)
def test_capture_rejects_mismatched_http_topk(logprobs, top_logprobs):
    worker = _worker_with_capture(_MemorySink())
    worker._capture_top_logprobs = 4
    request = SimpleNamespace(logprobs=logprobs, top_logprobs=top_logprobs)
    admission = CaptureAdmission(capture_key="r0", model_call_id="c1", mode="text")

    with pytest.raises(ValueError, match="top_logprobs=4 over HTTP"):
        VllmAsyncGenerationWorkerImpl._begin_request_capture(
            worker, request, [10, 11], admission=admission
        )
    assert len(worker._capture_registry) == 0


def test_capture_accepts_matching_http_topk():
    worker = _worker_with_capture(_MemorySink())
    worker._capture_top_logprobs = 4
    request = SimpleNamespace(logprobs=True, top_logprobs=4)
    admission = CaptureAdmission(capture_key="r0", model_call_id="c1", mode="text")

    VllmAsyncGenerationWorkerImpl._begin_request_capture(
        worker, request, [10, 11], admission=admission
    )
    assert request in worker._capture_registry
    assert request.top_logprobs == 4


class _MemoryPrefixSource:
    def __init__(
        self,
        deltas: dict[str, list[int]],
        *,
        records: dict[str, StagedCallRecord] | None = None,
        sampler_topk: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> None:
        self.deltas = deltas
        self.records = records or {}
        self.sampler_topk = sampler_topk or {}
        self.calls: list[list[str]] = []

    def fetch_prefix_chains(self, staging_keys: list[str]) -> StagedPrefix:
        """Text-only chains: the vLLM worker never stages media through this source."""
        self.calls.append(list(staging_keys))
        return StagedPrefix(
            expanded=[token for key in staging_keys for token in self.deltas[key]]
        )

    def fetch_for_finalization(
        self,
        staging_keys: list[str],
        *,
        include_route_fragments: bool = False,
        include_sampler_topk: bool = False,
    ) -> list[FetchedStagedCall]:
        assert not include_route_fragments
        self.calls.append(list(staging_keys))
        return [
            FetchedStagedCall(
                staging_key=key,
                snapshot=self.records[key],
                routed_len=0,
                extras=self.records[key].extras,
                sampler_topk=(
                    self.sampler_topk.get(key) if include_sampler_topk else None
                ),
            )
            for key in staging_keys
        ]


def _served_content(gen_ids, logprobs):
    return {
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "x"},
                "logprobs": {
                    "content": [
                        {"token": f"token_id:{t}", "logprob": lp}
                        for t, lp in zip(gen_ids, logprobs)
                    ]
                },
            }
        ]
    }


@pytest.mark.parametrize("with_message_tokens", [False, True])
@pytest.mark.parametrize("with_routed_experts", [False, True])
def test_request_capture_round_trip_stages_and_rides_coords(
    with_message_tokens: bool, with_routed_experts: bool
) -> None:
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    request = _captured_text_call(worker, "c1", (10, 11, 12))
    content = _served_content([13, 14], [-0.1, -0.2])
    content["choices"][0]["routed_experts"] = None  # vLLM's choice-level field
    message = content["choices"][0]["message"]
    if with_message_tokens:
        # The HTTP serializer preserves these dynamic fields on the message.
        message.update(
            prompt_token_ids=[10, 11, 12],
            generation_token_ids=[13, 14],
            generation_log_probs=[-0.1, -0.2],
        )
    if with_routed_experts:
        message["routed_experts"] = torch.zeros((5, 1, 1), dtype=torch.int16)
    content = VllmAsyncGenerationWorkerImpl._finish_request_capture(
        worker, request, content
    )
    # Bytes were staged before the coords existed (fail-closed ordering).
    assert len(sink.records) == 1
    assert sink.records[0].token_ids_delta == [10, 11, 12, 13, 14]
    assert sink.records[0].token_mask_delta == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert sink.records[0].generation_log_probs_delta == [
        0.0,
        0.0,
        0.0,
        -0.1,
        -0.2,
    ]
    if with_routed_experts:
        metadata = sink.records[0].extras["routed_experts"]
        assert metadata["dtype"] == "int16"
        assert metadata["shape"] == [5, 1, 1]
        torch.testing.assert_close(
            sink.attachments[0]["routed_experts"],
            torch.zeros((5, 1, 1), dtype=torch.int16),
        )
    else:
        assert sink.records[0].extras is None
        assert sink.attachments[0] is None
    coords = content["ng_commit_coords"]
    assert coords["disposition"] == "staged"
    assert (coords["delta_len"], coords["cum_len"]) == (5, 5)
    # Coords are token-free: hashes ride the wire, deltas stay in the sink.
    assert "token_ids_delta" not in coords
    assert coords["chain_hash"] == sink.records[0].chain_hash
    assert coords["cumulative_hash"] == sink.records[0].cumulative_hash
    # Only the ordinary response fields and coords transit worker -> gate.
    assert content["choices"] == [
        {"index": 0, "message": {"role": "assistant", "content": "x"}}
    ]
    assert len(worker._capture_registry) == 0


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("root_cause", ["no_prefix_match", "boundary"])
@pytest.mark.parametrize("wire_roundtrip", [False, True])
@pytest.mark.asyncio
async def test_rewritten_history_call_is_served_but_fails_its_capture(
    monkeypatch, enabled: bool, root_cause: str, wire_roundtrip: bool
) -> None:
    from nemo_gym.token_id_capture.replay import replay_context

    from tests.unit.experience.test_capture_context import candidate
    from tests.unit.models.generation.test_vllm_chat_template_wiring import (
        _build_server,
        _OnlineRenderer,
    )

    renderer = _build_server(monkeypatch, {})[0][0]
    from nemo_rl.models.generation.vllm import chat_server
    from nemo_rl.models.generation.vllm.prompt_and_capture import PreparedPrompt

    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    worker._invalidate_rewritten_history = enabled
    renderer._host = worker
    renderer.renderer = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=2))
    renderer.model_config = SimpleNamespace(max_model_len=4096)
    history = [
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "earlier answer"},
        {"role": "user", "content": "next"},
    ]
    admission = CaptureAdmission(
        capture_key="r0",
        model_call_id="c2",
        mode="text",
        root_reason="no_prefix_match",
        request_replay=replay_context(history, render_digest="b" * 64),
    )
    messages = history
    if root_cause == "boundary":
        admission = candidate()
        messages = [{"role": "user", "content": "converted history and observation"}]
    request = _FakeRequest(
        ng_capture=admission.model_dump(mode="json"),
        stream=False,
    )
    request.model_copy = lambda *, update: _FakeRequest(**(vars(request) | update))

    async def render(self, **kwargs):
        return messages, [{"prompt_token_ids": [10, 11]}]

    monkeypatch.setattr(_OnlineRenderer, "preprocess_chat", render, raising=False)
    start_capture = chat_server.start_capture

    async def start_from_wire(host, request, engine_prompt, plan, **kwargs):
        assert plan.rewritten_history
        assert plan.admission.request_replay is None
        assert plan.admission.root_reason is None
        restored = PreparedPrompt.from_json(
            json.loads(json.dumps(plan.to_json())),
            prompt_token_ids=plan.prompt_token_ids,
            parse_admission=lambda raw: (
                None if raw is None else CaptureAdmission.model_validate(raw)
            ),
        )
        await start_capture(host, request, engine_prompt, restored, **kwargs)

    if wire_roundtrip:
        monkeypatch.setattr(chat_server, "start_capture", start_from_wire)
    await renderer.preprocess_chat(request, messages, None, "string", {})
    content = VllmAsyncGenerationWorkerImpl._finish_request_capture(
        worker, request, _served_content([12], [-0.1])
    )
    # The harness still gets the completion; with the option on the ledger
    # records a failure, which masks the rollout.
    assert content["choices"][0]["message"]["content"] == "x"
    assert content["ng_commit_coords"]["disposition"] == (
        "capture_failed" if enabled else "staged"
    )
    assert len(sink.records) == (0 if enabled else 1)
    assert len(worker._capture_registry) == 0


def test_generation_cut_stages_prefix_then_terminal_row_replaces_it():
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    request, state = _live_call(worker, [20, 21], [-0.1, -0.2])

    inventory = _single_call_inventory()
    receipt = _cuts(worker).checkpoint_cut(inventory)
    replayed = _cuts(worker).checkpoint_cut(inventory)

    assert replayed is receipt
    assert len(sink.generation_prefix_records) == 1
    assert receipt.prefixes[0].disposition == "durable_prefix"
    assert receipt.prefixes[0].prefix_token_count == 2
    assert sink.generation_prefix_records[0][1].token_ids_delta == [10, 11, 20, 21]
    assert list(state.snapshot().staging_keys) == sink.generation_prefix_keys

    content = VllmAsyncGenerationWorkerImpl._finish_request_capture(
        worker,
        request,
        _served_content([20, 21, 22], [-0.1, -0.2, -0.3]),
    )
    assert content["ng_commit_coords"]["disposition"] == "staged"
    assert sink.records[-1].token_ids_delta == [10, 11, 20, 21, 22]
    # The snapshot in progress may name the chunk rows; the next one deletes them.
    assert sink.cleared_generation_prefix_keys == []
    _flush_retired_rows(worker)
    assert sink.cleared_generation_prefix_keys == sink.generation_prefix_keys
    assert len(worker._capture_registry) == 0
    assert worker._capture_registry.get_by_model_call_id("c1") is None


def test_generation_cut_stages_the_tokens_it_reads_from_vllm(monkeypatch):
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    request = _captured_text_call(worker)
    state = worker._capture_registry.get(request)
    state.set_effective_output_limit(8)
    client = _progress_client(_OutputProcessor(_engine_request([20, 21], [-0.1, -0.2])))
    _cuts(worker, progress_reader=_progress_reader(monkeypatch, client))
    client._captured_requests["chatcmpl-1"] = "c1"
    inventory = _single_call_inventory()

    receipt = _cuts(worker).checkpoint_cut(inventory)

    assert receipt.prefixes[0].disposition == "durable_prefix"
    assert receipt.prefixes[0].prefix_token_count == 2
    assert sink.generation_prefix_records[0][1].token_ids_delta == [10, 11, 20, 21]
    assert sink.generation_prefix_records[0][1].generation_log_probs_delta[2:] == [
        -0.1,
        -0.2,
    ]


@pytest.mark.parametrize(
    ("completed_capture_key", "matches"), [("r0-a1", True), ("r0", False)]
)
def test_completed_retry_is_matched_by_its_attempt_qualified_capture_key(
    completed_capture_key: str, matches: bool
):
    """A retry's terminal row is keyed ``<rollout>-a<attempt>``, as Gym keys it."""
    worker = _worker_with_capture(_MemorySink())
    _cuts(worker)
    _cuts(worker).remember_completed(
        "c2",
        SimpleNamespace(
            capture_key=completed_capture_key,
            disposition="staged",
            staging_key="terminal-key",
            digest="a" * 64,
        ),
        3,
        effective_output_limit=128,
        terminal_finish_reason="stop",
    )
    prefix = GenerationCutPrefix(
        ticket_id="ticket-1",
        rollout_id="r0",
        attempt=1,
        model_call_id="c2",
        admitted_at=1.0,
    )

    if not matches:
        with pytest.raises(RuntimeError, match="does not match the completed call"):
            _cuts(worker)._completed_ack(prefix, "checkpoint-1", Counter())
        return
    uncut: Counter[str] = Counter()
    ack = _cuts(worker)._completed_ack(prefix, "checkpoint-1", uncut)

    assert ack.disposition == "durable_prefix"
    assert ack.cut_kind == "terminal_completion"
    assert ack.staging_keys == ("terminal-key",)
    assert ack.prefix_token_count == 3
    assert not uncut


def test_generation_cut_past_its_deadline_fails_uncut_calls_without_staging(caplog):
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    _, state = _live_call(worker, [11, 12], [-0.1, -0.2], prompt_token_ids=(10,))
    inventory = _single_call_inventory()

    # Gym has already stopped waiting: the queued cut must not stage rows.
    with caplog.at_level(logging.INFO):
        receipt = _cuts(worker).checkpoint_cut(
            inventory, deadline=time.monotonic() - 1.0
        )

    receipt.validate_for(inventory)
    assert [ack.disposition for ack in receipt.prefixes] == ["durable_failure"]
    assert sink.generation_prefix_records == []
    assert not state.snapshot().cut_in_progress
    assert state.snapshot().generated_token_ids == [11, 12]
    assert "uncut=1 of 1 model_call_ids=['c1']" in caplog.text
    assert _uncut_reasons(caplog) == {"control_deadline": 1}


def test_a_cut_runs_to_the_deadline_its_caller_gives_it():
    """The Dynamo frontend hands every engine the deadline it waits to itself."""
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    _live_call(worker, [11, 12], [-0.1, -0.2], prompt_token_ids=(10,))
    inventory = _single_call_inventory()

    # This worker sets no control timeout of its own.
    receipt = asyncio.run(
        _cuts(worker).run_cut(inventory, deadline=time.monotonic() - 1.0)
    )

    assert [ack.disposition for ack in receipt.prefixes] == ["durable_failure"]
    assert sink.generation_prefix_records == []


def _active_call_inventory(
    worker, *calls: tuple[str, list[int]], output_limit: int | None = 16
) -> tuple[GenerationCutInventory, list]:
    """Admit one live call per (model_call_id, generated IDs) and inventory them."""
    states = []
    prefixes = []
    for index, (model_call_id, generated) in enumerate(calls):
        request = _FakeRequest(
            ng_capture={
                "rollout_id": f"r{index}",
                "model_call_id": model_call_id,
                "mode": "text",
            },
            stream=False,
        )
        VllmAsyncGenerationWorkerImpl._begin_request_capture(worker, request, [10])
        state = worker._capture_registry.get(request)
        if output_limit is not None:
            state.set_effective_output_limit(output_limit)
        state.record(generated, [-0.1] * len(generated))
        states.append(state)
        prefixes.append(
            GenerationCutPrefix(
                ticket_id=f"ticket-{index}",
                rollout_id=f"r{index}",
                attempt=0,
                model_call_id=model_call_id,
                admitted_at=1.0,
            )
        )
    inventory = GenerationCutInventory.build(
        checkpoint_id="checkpoint-1",
        server_name="policy_model",
        active_prefixes=prefixes,
    )
    return inventory, states


def test_frontends_cut_their_own_calls_into_one_receipt(caplog):
    # Each HTTP frontend holds the calls whose requests it accepted.
    sinks = [_MemorySink(), _MemorySink()]
    owner, child = (_worker_with_capture(sink) for sink in sinks)
    _active_call_inventory(owner, ("c1", [11, 12]))
    # The child also holds a call still prefilling, which it cannot cut yet.
    _active_call_inventory(child, ("c2", [13, 14]), ("prefilling", []))
    inventory = GenerationCutInventory.build(
        checkpoint_id="checkpoint-1",
        server_name="policy_model",
        active_prefixes=[
            GenerationCutPrefix(
                ticket_id=f"ticket-{model_call_id}",
                rollout_id="r0",
                attempt=0,
                model_call_id=model_call_id,
                admitted_at=1.0,
            )
            for model_call_id in ("c1", "c2", "prefilling", "not-arrived")
        ],
    )

    with caplog.at_level(logging.INFO):
        answers = [
            held_acks(_cuts(frontend).checkpoint_cut(inventory, held_only=True))
            for frontend in (owner, child)
        ]
        receipt = merge_cut_receipts(inventory, answers)

    receipt.validate_for(inventory)
    dispositions = {ack.ticket_id: ack.disposition for ack in receipt.prefixes}
    assert dispositions == {
        "ticket-c1": "durable_prefix",
        "ticket-c2": "durable_prefix",
        "ticket-prefilling": "durable_failure",
        "ticket-not-arrived": "durable_failure",
    }
    # Each frontend staged only its own call's row.
    assert [len(sink.generation_prefix_records) for sink in sinks] == [1, 1]
    # Frontends stay quiet about each other's calls. The child logs its own
    # uncut call; the merge warns once, only about the call no frontend holds.
    assert "cannot cut completed model call" not in caplog.text
    assert "generation cut checkpoint-1 left 1 of 2 model calls uncut" in caplog.text
    assert caplog.text.count("no engine holds") == 1
    assert (
        "generation cut checkpoint-1: no engine holds 1 of 4 model calls; they "
        "regenerate after a restore: ['not-arrived']"
    ) in caplog.text
    # A frontend's cut wins over another's failure for the same call.
    failure = GenerationCutPrefixAck.failure(inventory.active_prefixes[0])
    again = merge_cut_receipts(inventory, [[failure.model_dump(mode="json")], *answers])
    assert {ack.ticket_id: ack.disposition for ack in again.prefixes} == dispositions


def test_held_only_cut_answers_for_the_calls_this_frontend_finished(caplog):
    worker = _worker_with_capture(_MemorySink())
    _cuts(worker).remember_completed(
        "finished",
        SimpleNamespace(
            capture_key="r0",
            disposition="staged",
            staging_key="terminal-key",
            digest="a" * 64,
        ),
        3,
        effective_output_limit=128,
        terminal_finish_reason="stop",
    )
    inventory = GenerationCutInventory.build(
        checkpoint_id="checkpoint-1",
        server_name="policy_model",
        active_prefixes=[
            GenerationCutPrefix(
                ticket_id=f"ticket-{model_call_id}",
                rollout_id="r0",
                attempt=0,
                model_call_id=model_call_id,
                admitted_at=1.0,
            )
            for model_call_id in ("elsewhere", "finished")
        ],
    )

    with caplog.at_level(logging.INFO):
        receipt = _cuts(worker).checkpoint_cut(inventory, held_only=True)

    # Another frontend holds "elsewhere"; this one answers only for its own.
    ((model_call_id, cut_kind),) = [
        (ack.model_call_id, ack.cut_kind) for ack in receipt.prefixes
    ]
    assert (model_call_id, cut_kind) == ("finished", "terminal_completion")
    assert "elsewhere" not in caplog.text


def test_generation_cut_refuses_a_prefix_ending_inside_a_character(caplog):
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    dinosaur = list("🦖".encode())
    inventory, (split, whole) = _active_call_inventory(
        worker,
        ("split", list(b"Sure ") + dinosaur[:2]),
        ("whole", list(b"Sure ") + dinosaur),
    )

    with caplog.at_level(logging.INFO):
        receipt = _cuts(worker).checkpoint_cut(inventory)

    # vLLM would prime the resumed tail on half a character and echo the
    # prompt into the response, so that call regenerates instead.
    assert [ack.disposition for ack in receipt.prefixes] == [
        "durable_failure",
        "durable_prefix",
    ]
    assert len(sink.generation_prefix_records) == 1
    assert not split.snapshot().cut_in_progress
    assert split.snapshot().generated_token_ids == list(b"Sure ") + dinosaur[:2]
    assert list(whole.snapshot().staging_keys) == sink.generation_prefix_keys
    assert (
        "cannot cut model call split: its 7 generated tokens end inside a "
        "multi-byte character"
    ) in caplog.text
    assert "model call whole" not in caplog.text
    assert _uncut_reasons(caplog) == {"incomplete_utf8_boundary": 1}


def test_generation_cut_of_a_call_with_no_tokens_logs_at_debug(caplog):
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    inventory, (empty,) = _active_call_inventory(worker, ("empty", []))

    with caplog.at_level(
        logging.DEBUG, logger="nemo_rl.models.generation.prefix_recovery.recovery"
    ):
        receipt = _cuts(worker).checkpoint_cut(inventory)

    assert [ack.disposition for ack in receipt.prefixes] == ["durable_failure"]
    assert _uncut_reasons(caplog) == {"zero_generated_tokens": 1}
    assert sink.generation_prefix_records == []
    assert not empty.snapshot().cut_in_progress
    # Still prefilling is expected, so it stays out of WARNING.
    [record] = [r for r in caplog.records if "model call empty" in r.getMessage()]
    assert record.levelno == logging.DEBUG
    assert "it has no generated tokens yet" in record.getMessage()


def test_completed_calls_are_not_kept_without_prefix_cuts():
    """Only a generation cut reads completed calls, so turn runs keep none."""
    worker = _worker_with_capture(_MemorySink())

    worker._prefix_recovery.remember_completed(
        "c2", SimpleNamespace(capture_key="r0", disposition="staged"), 3
    )

    # Without cuts the worker holds the do-nothing recovery, which keeps nothing.
    assert isinstance(worker._prefix_recovery, NoPrefixRecovery)
    assert not hasattr(worker._prefix_recovery, "_completed")


@pytest.mark.parametrize(
    ("completed", "reason", "category"),
    [
        (None, "this worker has no record of it", "no_capture_or_completed_state"),
        (
            {"disposition": "capture_failed"},
            "its terminal write ended as 'capture_failed'",
            "completed_not_staged",
        ),
        (
            {"effective_output_limit": None},
            "vLLM did not resolve its effective output limit",
            "completed_missing_output_limit",
        ),
        (
            {"terminal_finish_reason": None},
            "it finished without a stop or length finish reason",
            "completed_missing_finish_reason",
        ),
    ],
)
def test_completed_call_that_cannot_be_cut_logs_why(
    completed, reason, category, caplog
):
    worker = _worker_with_capture(_MemorySink())
    _cuts(worker)
    if completed is not None:
        _cuts(worker).remember_completed(
            "c2",
            SimpleNamespace(
                capture_key="r0",
                disposition=completed.get("disposition", "staged"),
                staging_key="terminal-key",
                digest="a" * 64,
            ),
            3,
            effective_output_limit=completed.get("effective_output_limit", 128),
            terminal_finish_reason=completed.get("terminal_finish_reason", "stop"),
        )
    prefix = GenerationCutPrefix(
        ticket_id="ticket-1",
        rollout_id="r0",
        attempt=0,
        model_call_id="c2",
        admitted_at=1.0,
    )

    uncut: Counter[str] = Counter()
    with caplog.at_level(logging.WARNING):
        ack = _cuts(worker)._completed_ack(prefix, "checkpoint-1", uncut)

    assert ack.disposition == "durable_failure"
    assert f"cannot cut completed model call c2: {reason}" in caplog.text
    assert uncut == {category: 1}


def test_call_with_a_recording_error_is_not_cut(caplog):
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    inventory, (poisoned, healthy) = _active_call_inventory(
        worker, ("poisoned", [11, 12]), ("healthy", [13, 14])
    )
    poisoned.record_error("RuntimeError: vLLM returned no logprobs")

    with caplog.at_level(logging.INFO):
        receipt = _cuts(worker).checkpoint_cut(inventory)

    assert [ack.disposition for ack in receipt.prefixes] == [
        "durable_failure",
        "durable_prefix",
    ]
    assert not poisoned.snapshot().cut_in_progress
    assert list(healthy.snapshot().staging_keys) == sink.generation_prefix_keys
    assert _uncut_reasons(caplog) == {"observation_error": 1}


class _WordTokenizer:
    """One token per whitespace-separated word, the shape vLLM's expansion reads."""

    max_token_id = 1000

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        return [len(word) for word in text.split()]


class _SamplingParams(SimpleNamespace):
    """The SamplingParams surface the cut checks read."""

    _bad_words_token_ids = None

    def clone(self) -> "_SamplingParams":
        return _SamplingParams(**vars(self))

    def update_from_tokenizer(self, tokenizer) -> None:
        self._bad_words_token_ids = [
            tokenizer.encode(word, add_special_tokens=False) for word in self.bad_words
        ]


def _sampling_params(**overrides) -> _SamplingParams:
    defaults = dict(stop=[], bad_words=[], seed=None, max_tokens=16)
    return _SamplingParams(**{**defaults, **overrides})


def _record_cut_constraints(state, sampling_params) -> None:
    """Run the sampling-settings hook for one call, as vLLM resolves its params."""
    PrefixRecovery(
        PrefixRecoveryParts(
            capture=None,
            sink=None,
            staging_source=None,
            registry=SimpleNamespace(get=lambda request: state),
            tokenizer=_WordTokenizer(),
            weight_version=lambda: 0,
            control_token=None,
            control_timeout_s=None,
            progress_reader=_NoCallsInVllm(),
            prefix_row_extras=lambda state: None,
            router_replay=False,
            sampler_top_k=0,
            prefix_write_max_rows=256,
            prefix_write_max_tokens=4_194_304,
            prefix_read_max_rows=256,
            write_limits=PREFIX_WRITE_LIMITS,
        )
    ).on_sampling_params(object(), sampling_params)


@pytest.mark.parametrize(
    "setting",
    [
        {"stop": ["</answer>"]},
        {"bad_words": ["forbidden word"]},
    ],
)
def test_sampling_settings_a_resumed_tail_cannot_honor_keep_the_call_uncut(
    setting, monkeypatch, caplog
):
    monkeypatch.setattr(
        "nemo_rl.models.generation.prefix_recovery.recovery._LOGGED_UNCUTTABLE_REASONS",
        set(),
    )
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    inventory, (constrained, plain) = _active_call_inventory(
        worker, ("constrained", [11, 12]), ("plain", [13, 14])
    )
    _record_cut_constraints(constrained, _sampling_params(**setting))
    _record_cut_constraints(plain, _sampling_params())
    assert constrained.snapshot().uncuttable_reason is not None
    assert plain.snapshot().uncuttable_reason is None

    with caplog.at_level(logging.INFO):
        receipt = _cuts(worker).checkpoint_cut(inventory)

    # The constrained call regenerates after a restore instead of resuming a
    # tail that would miss a straddling stop string or uncount its prefix.
    assert [ack.disposition for ack in receipt.prefixes] == [
        "durable_failure",
        "durable_prefix",
    ]
    assert not constrained.snapshot().cut_in_progress
    assert constrained.snapshot().generated_token_ids == [11, 12]
    assert list(plain.snapshot().staging_keys) == sink.generation_prefix_keys
    assert _uncut_reasons(caplog) == {"uncuttable_request": 1}


@pytest.mark.vllm
@pytest.mark.parametrize(
    ("seed", "temperature", "blocked"),
    [
        # A restored call would restart the seeded generator and reuse its draws.
        (7, 1.0, True),
        # vLLM raises this to its minimum temperature and still samples.
        (7, 1e-6, True),
        # Greedy decoding draws nothing, so the seed is irrelevant.
        (7, 0.0, False),
        # Unseeded calls draw from the engine's shared generator.
        (None, 1.0, False),
    ],
)
def test_only_a_seeded_sampled_call_is_kept_out_of_cuts(seed, temperature, blocked):
    """vLLM's own sampling type decides, so a change to its rule fails here."""
    pytest.importorskip("vllm")
    from vllm import SamplingParams

    blockers = _generation_cut_blockers(
        SamplingParams(seed=seed, temperature=temperature), _WordTokenizer()
    )

    assert ("seed" in blockers) is blocked


@pytest.mark.parametrize(
    ("bad_words", "blocked"),
    [
        # Banned at every step whatever precedes it, before or after a cut.
        (["forbidden", "banned"], False),
        # Its first token can sit in the restored prefix, where vLLM no longer looks.
        (["forbidden", "two words"], True),
    ],
)
def test_only_multi_token_bad_words_keep_a_call_uncut(bad_words, blocked):
    sampling_params = _sampling_params(bad_words=bad_words)

    blockers = _generation_cut_blockers(sampling_params, _WordTokenizer())

    assert ("multi-token bad_words" in blockers) is blocked
    # The check runs on a copy; vLLM tokenizes the request's own params later.
    assert sampling_params._bad_words_token_ids is None


@pytest.mark.vllm
def test_bad_word_check_uses_vllms_own_expansion():
    # Both dependency markers select the combined vLLM + Gym lane.
    pytest.importorskip("vllm")
    from vllm import SamplingParams

    class SpaceSplitsTokenizer(_WordTokenizer):
        # " split" encodes as two tokens, "split" as one.
        def encode(self, text: str, add_special_tokens: bool) -> list[int]:
            ids = super().encode(text, add_special_tokens)
            return [999, *ids] if text == " split" else ids

    tokenizer = SpaceSplitsTokenizer()

    assert not _generation_cut_blockers(
        SamplingParams(bad_words=["forbidden"]), tokenizer
    )
    assert "multi-token bad_words" in _generation_cut_blockers(
        SamplingParams(bad_words=["two words"]), tokenizer
    )
    # vLLM drops a space-prefixed form whose length differs, so only "split"
    # (one token) is enforced and the call stays cuttable.
    assert not _generation_cut_blockers(SamplingParams(bad_words=["split"]), tokenizer)


def test_uncuttable_sampling_settings_warn_once_per_reason(monkeypatch, caplog):
    monkeypatch.setattr(
        "nemo_rl.models.generation.prefix_recovery.recovery._LOGGED_UNCUTTABLE_REASONS",
        set(),
    )
    states = [_RequestCaptureState(None, [1]), _RequestCaptureState(None, [1])]

    with caplog.at_level(logging.WARNING):
        for state in states:
            _record_cut_constraints(state, _sampling_params(stop=["x"]))

    assert all(state.snapshot().uncuttable_reason for state in states)
    assert caplog.text.count("are not cut; they regenerate after a restore") == 1


def _captured_image_media() -> CapturedMedia:
    tensors = {
        "imgs": torch.ones(1, 2, 3),
        "imgs_sizes": torch.tensor([[1, 2]], dtype=torch.int32),
    }
    # As _capture_request_media returns it when prefix cuts are enabled.
    return CapturedMedia(
        items=(
            CapturedMediaItem(
                modality="image",
                placeholder_offset=0,
                placeholder_length=2,
                placeholder_digest=hashlib.sha256(
                    json.dumps([18, 18], separators=(",", ":")).encode()
                ).hexdigest(),
                token_id=18,
                embedding_spans=((0, 2),),
                imgs_sizes=((1, 2),),
            ),
        ),
        tensors=tensors,
        tensor_digests=media_tensor_digests(tensors),
    )


def _live_image_call(worker, media: CapturedMedia | None = None):
    """An active call whose prompt is one image's two placeholder tokens."""
    media = media or _captured_image_media()
    request, state = _live_call(
        worker, [20], [-0.1], prompt_token_ids=(18, 18), media=media
    )
    return request, state, media


def test_generation_cut_stages_media_digests_only_with_first_prefix_row():
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    _, state, media = _live_image_call(worker)

    first_receipt = _cuts(worker).checkpoint_cut(
        _single_call_inventory(checkpoint_id="checkpoint-1")
    )
    state.record([21], [-0.2])
    second_receipt = _cuts(worker).checkpoint_cut(
        _single_call_inventory(checkpoint_id="checkpoint-2")
    )

    first, second = [record for _, record in sink.generation_prefix_records]
    assert first.extras == {
        "media_spans": [media.items[0].to_dict()],
        MEDIA_TENSOR_DIGESTS_FIELD: media.tensor_digests,
    }
    assert second.extras is None
    # Prefix rows never hold pixels; only the terminal row stages them.
    assert sink.generation_prefix_attachments == [None, None]
    assert second_receipt.prefixes[0].staging_keys == (
        *first_receipt.prefixes[0].staging_keys,
        sink.generation_prefix_keys[-1],
    )
    assert state.snapshot().staging_keys == second_receipt.prefixes[0].staging_keys
    assert not sink.cleared_generation_prefix_keys


def test_generation_cut_refuses_media_captured_without_digests(caplog):
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    _, state, _ = _live_image_call(
        worker, replace(_captured_image_media(), tensor_digests=None)
    )

    with caplog.at_level(logging.ERROR):
        receipt = _cuts(worker).checkpoint_cut(
            _single_call_inventory(checkpoint_id="checkpoint-1")
        )

    # Only this call is left uncut; it regenerates after a restore.
    assert [ack.disposition for ack in receipt.prefixes] == ["durable_failure"]
    assert "without tensor digests" in caplog.text
    assert not sink.generation_prefix_records
    assert not state.snapshot().cut_in_progress
    assert state.snapshot().staged_token_count == 0


def _restore_request(ack, *, source=("r0", "c1"), model_call_id="c2") -> _FakeRequest:
    """The call Gym sends to resume ``ack``'s cut of ``source``."""
    return _FakeRequest(
        ng_capture={
            "rollout_id": "r0-a1",
            "model_call_id": model_call_id,
            "mode": "text",
            "generation_cut": {
                "source_capture_key": source[0],
                "source_model_call_id": source[1],
                "staging_keys": list(ack.staging_keys),
                "prefix_token_count": ack.prefix_token_count,
                "prefix_digest": ack.prefix_digest,
                "effective_output_limit": ack.effective_output_limit,
            },
        },
        stream=False,
    )


def _cut_again_after_restore(sink, worker, ack, monkeypatch):
    """Restore an image call's cut, reprocess its image, and cut the resumed call.

    The second cut's cumulative record takes its extras from the reprocessed
    media, while a restore rebuilds them from the first run's row.
    """
    records = {
        key: record
        for key, record in zip(
            sink.generation_prefix_keys,
            (record for _, record in sink.generation_prefix_records),
            strict=True,
        )
    }
    resumed = _resumed_worker(
        sink, records=records, weight_version=worker._rollout_weight_version
    )
    resumed._capture_media = resumed._hash_captured_media = True
    request = _restore_request(ack)
    admission, resolved = _resolve(
        _cuts(resumed), resumed._capture_admission(request), []
    )
    assert resolved is not None
    snapshot = resolved.snapshot
    # vLLM reprocesses the same image; the worker hashes it and checks it
    # against the digests the first run's row saved.
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.vllm_worker_async.capture_processed_media",
        lambda *args, **kwargs: replace(_captured_image_media(), tensor_digests=None),
    )
    media = resumed._capture_restored_media(
        {"prompt_token_ids": [18, 18, 20]},
        admission=admission,
        splice=None,
        snapshot=snapshot,
    )
    VllmAsyncGenerationWorkerImpl._begin_request_capture(
        resumed,
        request,
        [18, 18, 20],
        admission=admission,
        prefix_token_ids=[],
        media=media,
        generation_cut=snapshot,
        resumed_generation_token_ids=[20],
    )
    resumed._capture_registry.get(request).record([21], [-0.2])
    (second,) = (
        _cuts(resumed)
        .checkpoint_cut(
            _single_call_inventory("c2", checkpoint_id="checkpoint-2", attempt=1)
        )
        .prefixes
    )
    # The first run's row, then the resumed call's new chunk.
    assert len(second.staging_keys) == 2
    assert second.staging_keys[0] == ack.staging_keys[0]
    return second


@pytest.mark.parametrize(
    ("cuts", "resumed"),
    [(1, False), (2, False), (1, True)],
    ids=["image_one_cut", "image_two_cuts", "image_resumed_then_cut"],
)
def test_generation_cut_digest_written_at_the_cut_is_the_one_restore_rebuilds(
    cuts: int, resumed: bool, monkeypatch
):
    # test_usable_restored_prefix_is_resumed covers a text call's digest.
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    _, state, _ = _live_image_call(worker)
    for index in range(cuts):
        if index:
            state.record([21], [-0.2])
        receipt = _cuts(worker).checkpoint_cut(
            _single_call_inventory(checkpoint_id=f"checkpoint-{index + 1}")
        )
    (ack,) = receipt.prefixes
    source = ("r0", "c1")
    if resumed:
        ack = _cut_again_after_restore(sink, worker, ack, monkeypatch)
        source = ("r0-a1", "c2")
    records = dict(
        zip(
            sink.generation_prefix_keys,
            (record for _, record in sink.generation_prefix_records),
            strict=True,
        )
    )
    assert list(records) == list(ack.staging_keys)
    first = records[ack.staging_keys[0]]
    assert MEDIA_TENSOR_DIGESTS_FIELD in first.extras

    def resolve(staged: dict[str, StagedCallRecord]):
        resumed = _resumed_worker(
            sink, records=staged, weight_version=worker._rollout_weight_version
        )
        request = _restore_request(ack, source=source)
        return _rebuild(
            _cuts(resumed), resumed._capture_admission(request), []
        ).snapshot

    # Restore recomputes the cumulative digest from the staged chunks, the
    # first chunk's media extras included, and must reach the cut's digest:
    # Gym's begin_call rejects a restored snapshot whose digest differs.
    assert resolve(records).digest == ack.prefix_digest
    # The tensor digests are covered: a changed one changes the digest.
    digests = dict(first.extras[MEDIA_TENSOR_DIGESTS_FIELD])
    digests["imgs"] = {**digests["imgs"], "sha256": "0" * 64}
    tampered = first.model_copy(
        update={"extras": {**first.extras, MEDIA_TENSOR_DIGESTS_FIELD: digests}}
    )
    assert (
        resolve({**records, ack.staging_keys[0]: tampered}).digest != ack.prefix_digest
    )


class _BlockingPrefixSink(_MemorySink):
    def __init__(self) -> None:
        super().__init__()
        self.prefix_write_started = threading.Event()
        self.release_prefix_write = threading.Event()

    def _stage_prefix_row(self, *args, **kwargs) -> str:
        self.prefix_write_started.set()
        assert self.release_prefix_write.wait(5)
        return super()._stage_prefix_row(*args, **kwargs)


def _assert_stages_captured_tensors(attachments, tensors) -> None:
    """The terminal row stages the captured media tensors themselves, not copies.

    The worker builds a fresh attachments dict (it may add sampler top-k), so
    compare the tensors, not the dict.
    """
    assert attachments.keys() == tensors.keys()
    assert all(attachments[name] is tensor for name, tensor in tensors.items())


def test_media_terminal_completion_waits_for_prefix_cut_then_replaces_it():
    sink = _BlockingPrefixSink()
    worker = _worker_with_capture(sink)
    request, _, media = _live_image_call(worker)
    terminal_entered = threading.Event()
    terminal_finished = threading.Event()

    def complete():
        terminal_entered.set()
        try:
            return VllmAsyncGenerationWorkerImpl._finish_request_capture(
                worker, request, _served_content([20, 21], [-0.1, -0.2])
            )
        finally:
            terminal_finished.set()

    with ThreadPoolExecutor(max_workers=2) as executor:
        cut = executor.submit(
            _cuts(worker).checkpoint_cut,
            _single_call_inventory(checkpoint_id="checkpoint-1"),
        )
        assert sink.prefix_write_started.wait(5)
        terminal = executor.submit(complete)
        assert terminal_entered.wait(5)
        assert not terminal_finished.wait(0.05)
        sink.release_prefix_write.set()
        receipt = cut.result(timeout=5)
        content = terminal.result(timeout=5)

    assert receipt.prefixes[0].disposition == "durable_prefix"
    assert content["ng_commit_coords"]["disposition"] == "staged"
    assert sink.generation_prefix_attachments == [None]
    _assert_stages_captured_tensors(sink.attachments[0], media.tensors)
    assert sink.cleared_generation_prefix_keys == []
    _flush_retired_rows(worker)
    assert sink.cleared_generation_prefix_keys == list(receipt.prefixes[0].staging_keys)


def test_canonical_media_row_survives_prefix_cleanup_failure(caplog):
    sink = _FailingClearSink()
    worker = _worker_with_capture(sink)
    request, _, media = _live_image_call(worker)
    _cuts(worker).checkpoint_cut(_single_call_inventory(checkpoint_id="checkpoint-1"))

    content = VllmAsyncGenerationWorkerImpl._finish_request_capture(
        worker, request, _served_content([20, 21], [-0.1, -0.2])
    )
    with caplog.at_level(logging.ERROR):
        _flush_retired_rows(worker)

    assert content["ng_commit_coords"]["disposition"] == "staged"
    assert sink.records[-1].staging_key == "r0/c1"
    _assert_stages_captured_tensors(sink.attachments[-1], media.tensors)
    assert "failed to clear 1 obsolete generation chunk rows" in caplog.text


def test_generation_cut_during_media_preprocessing_redispatches_call():
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    worker._capture_media = True

    # begin_request_capture runs only after vLLM finishes media preprocessing.
    # A cut that arrives in that window sees no active state and must tell Gym
    # to redispatch the model call instead of advertising an empty prefix.
    receipt = _cuts(worker).checkpoint_cut(
        _single_call_inventory(checkpoint_id="checkpoint-before-preprocess")
    )

    assert receipt.prefixes[0].disposition == "durable_failure"
    assert not sink.generation_prefix_records
    assert not sink.generation_prefix_attachments


class _FailOncePrefixSink(_MemorySink):
    def __init__(self) -> None:
        super().__init__()
        self._fail_next_prefix = True

    def _stage_prefix_row(self, *args, **kwargs) -> str:
        if self._fail_next_prefix:
            self._fail_next_prefix = False
            raise RuntimeError("injected generation-prefix staging failure")
        return super()._stage_prefix_row(*args, **kwargs)


def test_generation_cut_rolls_back_tokens_after_staging_failure(caplog):
    sink = _FailOncePrefixSink()
    worker = _worker_with_capture(sink)
    _, state = _live_call(worker, [11, 12], [-0.1, -0.2], prompt_token_ids=(10,))

    def inventory(checkpoint_id: str) -> GenerationCutInventory:
        return _single_call_inventory(checkpoint_id=checkpoint_id)

    # The failed call is acknowledged, not raised, and its buffer rolls back.
    with caplog.at_level(logging.INFO):
        failed = _cuts(worker).checkpoint_cut(inventory("checkpoint-1"))
    assert [ack.disposition for ack in failed.prefixes] == ["durable_failure"]
    assert not state.snapshot().cut_in_progress
    assert state.snapshot().generated_token_ids == [11, 12]
    assert state.snapshot().staged_token_count == 0
    assert _uncut_reasons(caplog) == {"cut_error": 1}

    with caplog.at_level(logging.INFO):
        receipt = _cuts(worker).checkpoint_cut(inventory("checkpoint-2"))
    assert receipt.prefixes[0].prefix_token_count == 2
    # A cut that leaves no call uncut adds no summary line.
    assert _uncut_reasons(caplog) == {"cut_error": 1}
    assert sink.generation_prefix_records[-1][1].token_ids_delta == [10, 11, 12]


class _FailingCallPrefixSink(_MemorySink):
    """Fails every prefix row of one call, as a corrupt row would."""

    def __init__(self, model_call_id: str) -> None:
        super().__init__()
        self._model_call_id = model_call_id

    def _stage_prefix_row(self, record, **kwargs) -> str:
        if record.model_call_id == self._model_call_id:
            raise RuntimeError("injected generation-prefix staging failure")
        return super()._stage_prefix_row(record, **kwargs)


def test_one_failed_call_does_not_fail_the_rest_of_the_cut():
    sink = _FailingCallPrefixSink("failing")
    worker = _worker_with_capture(sink)
    inventory, (failing, healthy) = _active_call_inventory(
        worker, ("failing", [11, 12]), ("healthy", [13, 14])
    )

    receipt = _cuts(worker).checkpoint_cut(inventory)

    assert [ack.disposition for ack in receipt.prefixes] == [
        "durable_failure",
        "durable_prefix",
    ]
    assert not failing.snapshot().cut_in_progress
    assert list(healthy.snapshot().staging_keys) == sink.generation_prefix_keys


def test_call_without_an_output_limit_is_not_frozen_for_the_cut(caplog):
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    inventory, (state,) = _active_call_inventory(
        worker, ("c1", [11, 12]), output_limit=None
    )

    with caplog.at_level(logging.INFO):
        receipt = _cuts(worker).checkpoint_cut(inventory)

    assert [ack.disposition for ack in receipt.prefixes] == ["durable_failure"]
    assert not state.snapshot().cut_in_progress
    assert sink.generation_prefix_records == []
    assert _uncut_reasons(caplog) == {"missing_output_limit": 1}


def test_call_that_finishes_while_being_cut_falls_back_to_its_completed_record(
    caplog,
):
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    inventory, (state,) = _active_call_inventory(worker, ("c1", [11, 12]))
    with state.lifecycle() as owned:  # its terminal write won the lifecycle
        owned.begin_terminal()

    with caplog.at_level(logging.INFO):
        receipt = _cuts(worker).checkpoint_cut(inventory)

    # It falls back to the completed-call path, which has no record of it yet.
    assert [ack.disposition for ack in receipt.prefixes] == ["durable_failure"]
    assert _uncut_reasons(caplog) == {"no_capture_or_completed_state": 1}


def test_unexpected_error_after_the_freeze_rolls_the_call_back():
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    inventory, (state,) = _active_call_inventory(worker, ("c1", [11, 12]))

    class _BrokenTokenizer:
        def decode(self, token_ids, **kwargs):
            raise ValueError("injected decode failure")

    receipt = _cuts(worker, tokenizer=_BrokenTokenizer()).checkpoint_cut(inventory)

    assert [ack.disposition for ack in receipt.prefixes] == ["durable_failure"]
    # Without the rollback, every later cut of this call would fail to freeze.
    assert not state.snapshot().cut_in_progress
    retried = _cuts(worker, tokenizer=_ByteTokenizer()).checkpoint_cut(
        GenerationCutInventory.build(
            checkpoint_id="checkpoint-2",
            server_name="policy_model",
            active_prefixes=list(inventory.active_prefixes),
        )
    )
    assert [ack.disposition for ack in retried.prefixes] == ["durable_prefix"]


def _restorable_cut(sink: _MemorySink):
    """Cut one call at weight version 7 and return what a restore would send."""
    worker = _worker_with_capture(sink)
    worker._rollout_weight_version = 7
    inventory, (state,) = _active_call_inventory(worker, ("c1", [12, 13]))
    receipt = _cuts(worker).checkpoint_cut(inventory)
    (ack,) = receipt.prefixes
    (cut_key,) = ack.staging_keys
    cut_record = sink.generation_prefix_records[-1][1]
    request = _FakeRequest(
        ng_capture={
            "rollout_id": "r0-a1",
            "model_call_id": "c2",
            "mode": "text",
            "generation_cut": {
                "source_capture_key": "r0",
                "source_model_call_id": "c1",
                "staging_keys": [cut_key],
                "prefix_token_count": ack.prefix_token_count,
                "prefix_digest": cut_record.digest,
                "effective_output_limit": ack.effective_output_limit,
            },
        },
        stream=False,
    )
    return cut_key, cut_record, request


def _resumed_worker(sink, *, records, weight_version: int = 9):
    worker = _worker_with_capture(sink)
    worker._rollout_weight_version = weight_version
    worker._staging_source = _MemoryPrefixSource({}, records=records)
    _cuts(worker, staging_source=worker._staging_source)
    return worker


def test_usable_restored_prefix_is_resumed():
    sink = _MemorySink()
    cut_key, cut_record, request = _restorable_cut(sink)
    worker = _resumed_worker(sink, records={cut_key: cut_record})
    admission = worker._capture_admission(request)

    served, resolved = _resolve(_cuts(worker), admission, [])

    assert served is admission
    assert resolved.snapshot.digest == cut_record.digest
    _flush_retired_rows(worker)
    assert sink.cleared_generation_prefix_keys == []


@pytest.mark.parametrize(
    "failure",
    [
        "missing chunk",
        "chunk newer than the worker",
        "digest mismatch",
    ],
)
def test_unusable_restored_prefix_regenerates_instead_of_failing(failure, caplog):
    sink = _MemorySink()
    cut_key, cut_record, request = _restorable_cut(sink)
    worker = _resumed_worker(
        sink,
        records={} if failure == "missing chunk" else {cut_key: cut_record},
        weight_version=0 if failure == "chunk newer than the worker" else 9,
    )
    admission = worker._capture_admission(request)
    if failure == "digest mismatch":
        admission = admission.model_copy(
            update={
                "generation_cut": admission.generation_cut.model_copy(
                    update={"prefix_digest": "0" * 64}
                )
            }
        )
    with caplog.at_level(logging.WARNING):
        served, resolved = _resolve(_cuts(worker), admission, [])

    assert resolved is None
    assert served.generation_cut is None
    assert "regenerating it from its turn boundary" in caplog.text
    # The regenerated call is admitted as an ordinary call from its boundary.
    VllmAsyncGenerationWorkerImpl._begin_request_capture(
        worker, request, [10], admission=served, prefix_token_ids=[]
    )
    assert list(worker._capture_registry.get(request).snapshot().staging_keys) == []
    # The restored rows it will never extend are retired for the next snapshot.
    _flush_retired_rows(worker)
    assert sink.cleared_generation_prefix_keys == [cut_key]


def test_restored_generation_cut_is_extended_and_retired_on_completion(
    caplog, monkeypatch
):
    caplog.set_level(logging.INFO)
    sink = _MemorySink()
    cut_key, cut_record, request = _restorable_cut(sink)
    resumed_worker = _resumed_worker(sink, records={cut_key: cut_record})
    admission = resumed_worker._capture_admission(request)
    with caplog.at_level(logging.INFO):
        cut = _rebuild(_cuts(resumed_worker), admission, []).snapshot
    expected_sha = hashlib.sha256(b"12,13").hexdigest()
    assert f"prefix_ids_sha256={expected_sha}" in caplog.text
    # Gym's begin_call rejects a cut whose digest disagrees with its admission.
    bad_digest_admission = admission.model_copy(
        update={
            "generation_cut": admission.generation_cut.model_copy(
                update={"prefix_digest": "0" * 64}
            )
        }
    )
    with pytest.raises(CaptureError, match="identity does not match admission"):
        VllmAsyncGenerationWorkerImpl._begin_request_capture(
            resumed_worker,
            request,
            [10, 12, 13],
            admission=bad_digest_admission,
            prefix_token_ids=[],
            generation_cut=_rebuild(
                _cuts(resumed_worker), bad_digest_admission, []
            ).snapshot,
            resumed_generation_token_ids=[12, 13],
        )
    VllmAsyncGenerationWorkerImpl._begin_request_capture(
        resumed_worker,
        request,
        [10, 12, 13],
        admission=admission,
        prefix_token_ids=[],
        generation_cut=cut,
        resumed_generation_token_ids=[12, 13],
    )
    # Only the restore Gym accepted counts.
    counts = VllmAsyncGenerationWorkerImpl.get_generation_prefix_counts(resumed_worker)
    assert (counts["restored_calls"], counts["restored_prefix_tokens"]) == (1, 2)
    replays = []

    def replay(tokenizer, **kwargs):
        replays.append(kwargs)
        return "partial"

    monkeypatch.setattr(
        "nemo_rl.models.generation.prefix_recovery.restore._detokenize_restored_prefix",
        replay,
    )
    # vLLM's processed tail: EOS and any matched stop string already stripped.
    output = SimpleNamespace(token_ids=[14, 151645], text=" tail")
    resumed = resumed_worker._capture_registry.get(request)
    restore_reply_text(
        request,
        SimpleNamespace(outputs=[output]),
        prefix_token_ids=resumed.resumed_generation_token_ids,
        engine_prompt_token_ids=resumed.prompt_token_ids,
        tokenizer=_ByteTokenizer(),
    )
    (replay_kwargs,) = replays
    assert replay_kwargs["original_prompt_token_ids"] == [10]
    assert replay_kwargs["prefix_token_ids"] == [12, 13]
    assert replay_kwargs["terminal"] is None
    assert output.text == "partial tail"

    # A second checkpoint taken before the resumed call finishes must retain
    # the original cut key and append the newly generated tail. Gym v2 stores
    # this complete key list in the replacement attempt's model record.
    resumed.record([14], [-0.3])
    second_receipt = _cuts(resumed_worker).checkpoint_cut(
        _single_call_inventory("c2", checkpoint_id="checkpoint-2", attempt=1)
    )
    assert second_receipt.prefixes[0].prefix_token_count == 3
    assert second_receipt.prefixes[0].staging_keys[0] == cut_key
    assert len(second_receipt.prefixes[0].staging_keys) == 2

    content = VllmAsyncGenerationWorkerImpl._finish_request_capture(
        resumed_worker,
        request,
        _served_content([14], [-0.3]),
    )

    final_record = sink.records[-1]
    assert content["ng_commit_coords"]["capture_key"] == "r0-a1"
    assert final_record.token_ids_delta == [10, 12, 13, 14]
    assert final_record.token_mask_delta == [0.0, 1.0, 1.0, 1.0]
    assert final_record.generation_log_probs_delta == [0.0, -0.1, -0.1, -0.3]
    assert final_record.weight_version == 7
    assert content["ng_commit_coords"]["weight_version"] == 7
    assert _cuts(resumed_worker)._completed["c2"].generation_token_count == 3
    _flush_retired_rows(resumed_worker)
    assert sink.cleared_generation_prefix_keys == list(
        second_receipt.prefixes[0].staging_keys
    )
    assert "generation prefix restored:" in caplog.text


def _route_fetched_call(
    staging_key: str, record: StagedCallRecord, routes: torch.Tensor
) -> FetchedStagedCall:
    """A cut chunk as the staging source reads it back, its routes popped out."""
    extras = dict(record.extras or {})
    del extras[ROUTED_EXPERTS_FIELD]
    snapshot = StagedCallBaseSnapshot.model_validate(
        record.model_dump(exclude={"extras"})
    )
    return FetchedStagedCall(
        staging_key=staging_key,
        snapshot=snapshot,
        routed_len=int(routes.shape[0]),
        fragment=RouteFragment(
            routes=routes,
            encoding=ROUTE_ENCODING_TENSOR,
            extras_metadata_json=json.dumps(
                extras, sort_keys=True, separators=(",", ":")
            ).encode(),
        ),
        extras=extras,
    )


# Router replay: one layer and top-1, so each route row is a single expert ID.
_ROUTER_REPLAY_CALL = {"rollout_id": "r0", "model_call_id": "c1", "mode": "text"}


def _routes(*experts: int) -> torch.Tensor:
    return torch.tensor(experts, dtype=torch.int16).view(-1, 1, 1)


def _staged_routes(attachments: dict[str, torch.Tensor] | None) -> list[int]:
    assert attachments is not None
    return attachments[ROUTED_EXPERTS_FIELD].flatten().tolist()


def _route_pieces(routes: torch.Tensor) -> list[torch.Tensor]:
    """Split routes into one piece per row, as vLLM appends them while decoding."""
    return [routes[row : row + 1] for row in range(routes.shape[0])]


class _EngineRoutes:
    """vLLM's per-call route pieces, as a cut's progress read copies them.

    A progress reader that reads no new tokens (tests record them through
    ``_observe``). ``by_call`` holds each model call's routes so far; tests
    only ever extend them, as vLLM only appends.
    """

    def __init__(self) -> None:
        self.by_call: dict[str, torch.Tensor] = {}
        self.reads: list[str] = []
        self._pieces: dict[str, list[torch.Tensor]] = {}

    def read(self, calls, *, timeout_s, route_calls=frozenset()):
        return ProgressRead(
            {
                model_call_id: GenerationProgress(
                    token_ids=[],
                    logprobs=None,
                    finish_reason=None,
                    stop_reason=None,
                    route_pieces=(
                        self._read_pieces(model_call_id)
                        if model_call_id in route_calls
                        else None
                    ),
                )
                for model_call_id, _ in calls
            },
            0.0,
            0.0,
        )

    def logprobs(self, token_ids, logprobs, *, start):
        if not token_ids:
            return []
        return extract_generation_logprobs(token_ids, logprobs, start=start)

    def _read_pieces(self, model_call_id: str) -> list[torch.Tensor] | None:
        self.reads.append(model_call_id)
        routes = self.by_call.get(model_call_id)
        if routes is None:
            return None
        # vLLM keeps each published piece and only appends, so a later read
        # returns the same piece objects followed by the new ones. Routes a
        # test replaced outright stand for a different request's pieces.
        pieces = self._pieces.get(model_call_id, [])
        if len(pieces) > routes.shape[0] or not all(
            torch.equal(piece, routes[row : row + 1])
            for row, piece in enumerate(pieces)
        ):
            pieces = []
        pieces.extend(_route_pieces(routes)[len(pieces) :])
        self._pieces[model_call_id] = pieces
        return list(pieces)


def _router_replay_worker(
    sink: _MemorySink, *, weight_version: int
) -> VllmAsyncGenerationWorkerImpl:
    worker = _worker_with_capture(sink)
    worker._cut_routes_dtype = torch.int16
    worker._rollout_weight_version = weight_version
    return worker


def _router_replay_call(
    sink: _MemorySink,
    *,
    ng_capture: dict[str, Any] = _ROUTER_REPLAY_CALL,
    prompt: tuple[int, ...] = (10, 11),
) -> tuple[VllmAsyncGenerationWorkerImpl, _FakeRequest, _EngineRoutes]:
    """An active router-replay call whose cuts take routes from ``_EngineRoutes``."""
    worker = _router_replay_worker(sink, weight_version=7)
    engine_routes = _EngineRoutes()
    _cuts(worker, progress_reader=engine_routes)
    request = _FakeRequest(ng_capture=dict(ng_capture), stream=False)
    VllmAsyncGenerationWorkerImpl._begin_request_capture(worker, request, list(prompt))
    worker._capture_registry.get(request).set_effective_output_limit(128)
    return worker, request, engine_routes


def _cumulative_output(token_ids: list[int]) -> SimpleNamespace:
    return SimpleNamespace(
        request_id="engine-request",
        outputs=[
            SimpleNamespace(
                token_ids=token_ids,
                logprobs=[
                    {token_id: SimpleNamespace(logprob=-0.1)} for token_id in token_ids
                ],
            )
        ],
    )


def _observe(
    worker: VllmAsyncGenerationWorkerImpl, request: _FakeRequest, token_ids: list[int]
) -> None:
    _cuts(worker).observe(request, _cumulative_output(token_ids))


def _cut(
    worker: VllmAsyncGenerationWorkerImpl,
    checkpoint_id: str,
    *,
    model_call_id: str = "c1",
) -> GenerationCutPrefixAck:
    (ack,) = (
        _cuts(worker)
        .checkpoint_cut(
            _single_call_inventory(model_call_id, checkpoint_id=checkpoint_id)
        )
        .prefixes
    )
    return ack


def _staged_route_chunks(
    sink: _MemorySink, staging_keys: tuple[str, ...]
) -> list[FetchedStagedCall]:
    staged = {
        key: (record, attachments)
        for key, (_, record), attachments in zip(
            sink.generation_prefix_keys,
            sink.generation_prefix_records,
            sink.generation_prefix_attachments,
            strict=True,
        )
    }
    return [
        _route_fetched_call(key, staged[key][0], staged[key][1][ROUTED_EXPERTS_FIELD])
        for key in staging_keys
    ]


class _FetchedChunks:
    """A staging source that returns already-built chunks, as a restore reads them."""

    def __init__(self, chunks: list[FetchedStagedCall]) -> None:
        self.chunks = chunks

    def fetch_for_finalization(
        self, staging_keys: list[str], **include: bool
    ) -> list[FetchedStagedCall]:
        assert [chunk.staging_key for chunk in self.chunks] == list(staging_keys)
        return self.chunks


def _rebuild_from_chunks(
    worker: VllmAsyncGenerationWorkerImpl,
    admission: Any,
    prefix_token_ids: list[int],
    chunks: list[FetchedStagedCall],
) -> _ResolvedGenerationCut:
    """Rebuild a restored prefix on ``worker`` from the given fetched chunks."""
    return _cuts(worker)._rebuild_prefix(admission, prefix_token_ids, chunks)


def _resumed_request(
    ack: GenerationCutPrefixAck, source: dict[str, Any], **fields: Any
) -> _FakeRequest:
    """The re-sent call Gym makes to resume ``source`` from the cut ``ack`` saved."""
    return _FakeRequest(
        ng_capture={
            **source,
            "rollout_id": f"{source['rollout_id']}-a1",
            "model_call_id": f"{source['model_call_id']}-resumed",
            "generation_cut": {
                "source_capture_key": source["rollout_id"],
                "source_model_call_id": source["model_call_id"],
                "staging_keys": list(ack.staging_keys),
                "prefix_token_count": ack.prefix_token_count,
                "prefix_digest": ack.prefix_digest,
                "effective_output_limit": ack.effective_output_limit,
                "terminal_finish_reason": ack.terminal_finish_reason,
            },
        },
        stream=False,
        **fields,
    )


def _restore_through_start_capture(
    worker: VllmAsyncGenerationWorkerImpl, request: _FakeRequest
) -> tuple[_ResolvedGenerationCut, Any]:
    """Restore ``request`` through ``start_capture``, as native and Dynamo serving do.

    Returns the verified cut and the terminal ``start_capture`` served for a
    prefix that had already finished (None when the call decodes on).
    """
    from nemo_rl.models.generation.vllm.prompt_and_capture import (
        PreparedPrompt,
        start_capture,
    )

    recovery = _cuts(worker)
    resolve_restore = recovery.resolve_restore
    resolved = []

    async def recording_resolve_restore(admission, prefix_token_ids):
        served, cut = await resolve_restore(admission, prefix_token_ids)
        resolved.append(cut)
        return served, cut

    recovery.resolve_restore = recording_resolve_restore
    # The re-sent call's budget fields, which a restore rewrites.
    request.max_tokens = request.max_completion_tokens = request.min_tokens = None
    admission = worker._capture_admission(request)
    plan = PreparedPrompt(
        prompt_token_ids=[],
        splice=None,
        prefix_len=0,
        measure_only=False,
        request_max_tokens=None,
        max_tokens=None,
        admission=admission,
        serving_admission=admission,
        verify_retained_media=False,
        rewritten_history=False,
    )
    asyncio.run(
        start_capture(
            worker, request, {"prompt_token_ids": []}, plan, max_model_len=4096
        )
    )
    (cut,) = resolved
    assert cut is not None
    return cut, getattr(request, "_restored_prefix_terminal", None)


def _resume(
    sink: _MemorySink,
    ack: GenerationCutPrefixAck,
    *,
    source: dict[str, Any] = _ROUTER_REPLAY_CALL,
    prefix_token_ids: tuple[int, ...] = (),
) -> tuple[VllmAsyncGenerationWorkerImpl, _FakeRequest, _ResolvedGenerationCut]:
    """Restore a cut on a new worker and begin its resumed call."""
    worker = _router_replay_worker(sink, weight_version=9)
    request = _resumed_request(ack, source)
    admission = worker._capture_admission(request)
    resolved = _rebuild_from_chunks(
        worker,
        admission,
        list(prefix_token_ids),
        _staged_route_chunks(sink, ack.staging_keys),
    )
    cut = resolved.snapshot
    VllmAsyncGenerationWorkerImpl._begin_request_capture(
        worker,
        request,
        [*prefix_token_ids, *cut.token_ids_delta],
        admission=admission,
        prefix_token_ids=list(prefix_token_ids),
        generation_cut=cut,
        generation_cut_routed_experts=resolved.routed_experts,
        resumed_generation_token_ids=[
            token_id
            for token_id, mask in zip(
                cut.token_ids_delta, cut.token_mask_delta, strict=True
            )
            if mask == 1.0
        ],
    )
    return worker, request, resolved


def _finish_with_routes(
    worker: VllmAsyncGenerationWorkerImpl,
    request: _FakeRequest,
    generated_token_ids: list[int],
    routes: torch.Tensor | None,
) -> tuple[StagedCallRecord, dict[str, torch.Tensor] | None]:
    """Finish a call with vLLM's routes from its boundary row on; return its staged row."""
    content = _served_content(generated_token_ids, [-0.4] * len(generated_token_ids))
    if routes is not None:
        content["choices"][0]["message"]["routed_experts"] = routes
    VllmAsyncGenerationWorkerImpl._finish_request_capture(worker, request, content)
    return worker._capture_sink.records[-1], worker._capture_sink.attachments[-1]


def test_router_replay_survives_repeated_prefix_cuts_and_resume(caplog) -> None:
    sink = _MemorySink()
    worker, request, engine_routes = _router_replay_call(sink)
    _observe(worker, request, [12, 13])
    # Decoding observes no routes; only a cut reads them.
    assert engine_routes.reads == []
    # vLLM already routed a token the call has not recorded; the cut keeps only
    # the frozen tokens' rows (both prompt tokens and the first generated one).
    engine_routes.by_call["c1"] = _routes(1, 2, 3, 4)
    assert len(_cut(worker, "checkpoint-1").staging_keys) == 1
    # vLLM outputs are cumulative, and so are its routes.
    _observe(worker, request, [12, 13, 14])
    engine_routes.by_call["c1"] = _routes(1, 2, 3, 4)
    ack = _cut(worker, "checkpoint-2")
    # The first chunk carries the full routes and the final placeholder; the
    # next one route per new token, replacing that placeholder.
    assert [
        _staged_routes(attachments)
        for attachments in sink.generation_prefix_attachments
    ] == [[1, 2, 3, -1], [4]]

    with caplog.at_level(logging.INFO):
        resumed, resumed_request, resolved = _resume(sink, ack)
    assert resolved.routed_experts.flatten().tolist() == [1, 2, 3, 4, -1]

    first, second = _staged_route_chunks(sink, ack.staging_keys)
    tampered = first.fragment.routes.clone()
    tampered[0, 0, 0] = 99
    with pytest.raises(RuntimeError, match="failed integrity check"):
        _rebuild_from_chunks(
            resumed,
            resumed._capture_admission(resumed_request),
            [],
            [replace(first, fragment=replace(first.fragment, routes=tampered)), second],
        )

    with caplog.at_level(logging.INFO):
        staged, attachments = _finish_with_routes(
            resumed, resumed_request, [15], _routes(90, 91, 92, 93, 5, 0)
        )
    # The restored prefix keeps the routes it was sampled under.
    assert _staged_routes(attachments) == [1, 2, 3, 4, 5, 0]
    assert staged.weight_version == 7
    # The completion log reports that the staged row kept those routes.
    assert re.findall(
        r"generation prefix completed: .*prefix_routes=(\S+)", caplog.text
    ) == ["kept"]


def test_progress_read_copies_route_pieces_only_for_router_replay_calls(
    monkeypatch,
):
    routed = _engine_request([20, 21], [-0.1, -0.2])
    routed.routed_experts_chunks = _route_pieces(_routes(1, 2))
    text = _engine_request([30], [-0.3], request_id="chatcmpl-2")
    text.routed_experts_chunks = _route_pieces(_routes(5))
    client = _progress_client(_OutputProcessor(routed, text))
    reader = _progress_reader(monkeypatch, client)
    client._captured_requests.update({"chatcmpl-1": "c1", "chatcmpl-2": "c2"})

    read = reader.read(
        [("c1", 0), ("c2", 0)], timeout_s=None, route_calls=frozenset({"c1"})
    )

    with_routes, without_routes = read.progress["c1"], read.progress["c2"]
    assert with_routes.route_pieces == routed.routed_experts_chunks
    # vLLM keeps appending to its list; the copy does not grow with it.
    assert with_routes.route_pieces is not routed.routed_experts_chunks
    assert without_routes.route_pieces is None


def test_router_replay_cut_takes_routes_from_its_progress_read(monkeypatch) -> None:
    sink = _MemorySink()
    worker = _router_replay_worker(sink, weight_version=7)
    decoding = _engine_request([12, 13], [-0.1, -0.2])
    # Prefill routed both prompt tokens, then decode routed the first sample;
    # the last sampled token is not routed until the next step prefills it.
    routes = _routes(1, 2, 3)
    decoding.routed_experts_chunks = [routes[:2], routes[2:]]
    client = _progress_client(_OutputProcessor(decoding))
    _cuts(worker, progress_reader=_progress_reader(monkeypatch, client))
    request = _captured_text_call(worker)
    worker._capture_registry.get(request).set_effective_output_limit(128)
    client._captured_requests["chatcmpl-1"] = "c1"

    assert _cut(worker, "checkpoint-1").disposition == "durable_prefix"
    # Tokens and routes came from one read at the same output boundary.
    (_, record) = sink.generation_prefix_records[0]
    assert record.token_ids_delta[-2:] == [12, 13]
    assert _staged_routes(sink.generation_prefix_attachments[0]) == [1, 2, 3, -1]


def test_router_replay_bad_routes_fail_only_that_call_and_every_checkpoint_goes_on() -> (
    None
):
    sink = _MemorySink()
    worker, bad_request, engine_routes = _router_replay_call(sink)
    good_request = _FakeRequest(
        ng_capture={"rollout_id": "r1", "model_call_id": "c2", "mode": "text"},
        stream=False,
    )
    VllmAsyncGenerationWorkerImpl._begin_request_capture(worker, good_request, [10, 11])
    worker._capture_registry.get(good_request).set_effective_output_limit(128)
    _observe(worker, bad_request, [12])
    _observe(worker, good_request, [12])
    # Not [tokens, layers, topk]: a route error, not a caller bug.
    engine_routes.by_call["c1"] = torch.tensor([1, 2], dtype=torch.int16)
    engine_routes.by_call["c2"] = _routes(1, 2)

    def cut(checkpoint_id: str) -> dict[str, str]:
        receipt = _cuts(worker).checkpoint_cut(
            GenerationCutInventory.build(
                checkpoint_id=checkpoint_id,
                server_name="policy_model",
                active_prefixes=[
                    GenerationCutPrefix(
                        ticket_id=f"{checkpoint_id}-{model_call_id}",
                        rollout_id=rollout_id,
                        attempt=0,
                        model_call_id=model_call_id,
                        admitted_at=1.0,
                    )
                    for rollout_id, model_call_id in (("r0", "c1"), ("r1", "c2"))
                ],
            )
        )
        return {ack.model_call_id: ack.disposition for ack in receipt.prefixes}

    assert cut("checkpoint-1") == {"c1": "durable_failure", "c2": "durable_prefix"}


def test_router_replay_route_buffer_copies_only_new_rows_as_it_grows() -> None:
    """A cut costs the rows decoded since the last one, not the history."""
    cache = _EngineRouteCache(torch.int16)
    pieces = _route_pieces(_routes(1, 2, 3))

    first = cache.absorb(pieces)
    assert len(cache._buffer) == 3
    # Full, so the next rows double the buffer once. Joined pieces are not
    # read again: a changed old piece is ignored, only the new one is read.
    pieces[0] = _routes(99)
    pieces.append(_routes(4))
    second = cache.absorb(pieces)
    grown = cache._buffer
    assert len(grown) == 6
    # Within capacity, rows land in the same buffer without copying the rest.
    pieces.append(_routes(5))
    third = cache.absorb(pieces)
    assert cache._buffer is grown
    assert third.flatten().tolist() == [1, 2, 3, 4, 5]
    # Routes a cut already read never change.
    assert first.flatten().tolist() == [1, 2, 3]
    assert second.flatten().tolist() == [1, 2, 3, 4]
    assert third.dtype == torch.int16


@pytest.mark.parametrize(
    ("pieces", "match"),
    [
        (
            [
                torch.zeros((2, 4, 2), dtype=torch.int16),
                torch.zeros((1, 3, 2), dtype=torch.int16),
            ],
            r"integer \[rows, layers, topk\]",
        ),
        ([torch.zeros(3, dtype=torch.int16)], r"integer \[rows, layers, topk\]"),
        ([torch.zeros((2, 4, 2))], r"integer \[rows, layers, topk\]"),
        ([], "has not routed any token"),
    ],
    ids=["mismatched", "not_3d", "not_integer", "empty"],
)
def test_vllm_route_pieces_that_do_not_fit_are_a_route_error(pieces, match) -> None:
    cache = _EngineRouteCache(torch.int16)

    with pytest.raises(ValueError, match=match):
        cache.absorb(pieces)
    # A rejected read leaves the buffer as it was.
    assert (cache._buffer, cache._piece_count) == (None, 0)


@pytest.mark.parametrize(
    ("piece_dtypes", "routed_experts_dtype"),
    [
        ((np.uint8, np.uint8), torch.int16),
        ((np.uint8, np.uint8), torch.int8),
        ((np.uint16, np.uint16), torch.int16),
        ((np.uint8, np.int32), torch.int16),
    ],
    ids=["uint8_to_int16", "uint8_to_int8", "uint16", "mixed_dtypes"],
)
def test_vllm_numpy_route_pieces_join_in_bulk_and_only_once(
    piece_dtypes, routed_experts_dtype
) -> None:
    """vLLM publishes unsigned numpy pieces; the cache keeps signed routes."""
    cache = _EngineRouteCache(routed_experts_dtype)
    pieces = [
        np.full((2, 3, 2), value, dtype=dtype)
        for value, dtype in enumerate(piece_dtypes, start=1)
    ]

    first = cache.absorb(pieces).clone()
    pieces.append(np.full((1, 3, 2), 7, dtype=piece_dtypes[0]))
    second = cache.absorb(pieces)

    assert second.dtype == routed_experts_dtype
    assert second[:, 0, 0].tolist() == [1, 1, 2, 2, 7]
    assert torch.equal(second[:4], first)
    assert cache._piece_count == 3


@pytest.mark.parametrize(
    ("later_read", "match"),
    [
        (
            lambda pieces: [*pieces, torch.zeros((1, 2, 1), dtype=torch.int16)],
            "changed model dimensions",
        ),
        (lambda pieces: pieces[:-1], "shrank"),
        (lambda pieces: [*pieces[:-1], _routes(3)], "replaced"),
        # Numpy would wrap expert 200 into the int8 cache as -56, a wrong expert.
        (lambda pieces: [*pieces, _routes(200)], "do not fit"),
    ],
    ids=["other_model_dims", "shrank", "replaced", "id_overflow"],
)
def test_vllm_later_route_reads_that_do_not_fit_are_a_route_error(
    later_read, match
) -> None:
    """Rows already joined are never read again, so a bad later read fails the
    cut and leaves the buffer as it was, instead of drifting from vLLM."""
    cache = _EngineRouteCache(torch.int8)
    pieces = _route_pieces(_routes(1, 2, 3))
    joined = cache.absorb(pieces).clone()

    with pytest.raises(ValueError, match=match):
        cache.absorb(later_read(pieces))
    assert (cache._piece_count, cache._rows) == (3, 3)
    assert torch.equal(torch.from_numpy(cache._buffer[:3]), joined)


@pytest.mark.parametrize("engine_routes_served", ["missing", "short"])
def test_router_replay_cut_without_full_engine_routes_fails_and_retries(
    engine_routes_served: str,
) -> None:
    """Padding missing rows would put routes on the wrong tokens, and a later
    cut would stage rows that no longer line up, failing the restore digest."""
    sink = _MemorySink()
    worker, request, engine_routes = _router_replay_call(sink)
    _observe(worker, request, [12, 13])
    # Two prompt rows and the first generated token's row are needed. Missing:
    # vLLM finished the request before the cut read it, and the HTTP layer had
    # not yet observed the final output.
    if engine_routes_served == "short":
        engine_routes.by_call["c1"] = _routes(1, 2)

    assert _cut(worker, "checkpoint-1").disposition == "durable_failure"
    assert engine_routes.reads == ["c1"]
    assert sink.generation_prefix_records == []
    progress = worker._capture_registry.get(request).snapshot()
    assert (progress.cut_in_progress, progress.staged_token_count) == (False, 0)

    # Once vLLM's routes cover the frozen tokens, the call is cut again, and
    # each later cut's chunks rebuild exactly the digest it advertised.
    engine_routes.by_call["c1"] = _routes(1, 2, 3)
    first = _cut(worker, "checkpoint-2")
    assert _resume(sink, first)[2].snapshot.digest == first.prefix_digest
    _observe(worker, request, [12, 13, 14])
    engine_routes.by_call["c1"] = _routes(1, 2, 3, 4)
    second = _cut(worker, "checkpoint-3")
    assert len(second.staging_keys) == 2
    assert _resume(sink, second)[2].snapshot.digest == second.prefix_digest


@pytest.mark.parametrize("served_routes", ["missing", "other_model_dims"])
def test_router_replay_resumed_call_with_unfit_routes_still_finishes(
    served_routes: str, caplog
) -> None:
    """Like routes the delta alignment rejects, routes the restored prefix
    cannot be merged into are dropped, not raised: the handler stages after
    its abort path has closed, so a raise would fail the call and leak it."""
    sink = _MemorySink()
    worker, request, engine_routes = _router_replay_call(sink)
    _observe(worker, request, [12, 13])
    engine_routes.by_call["c1"] = _routes(1, 2, 3)
    resumed, resumed_request, _ = _resume(sink, _cut(worker, "checkpoint-1"))
    # The right length, so the delta alignment keeps it, but two layers where
    # the restored prefix has one: only the merge can reject it.
    routes = (
        torch.zeros((5, 2, 1), dtype=torch.int16)
        if served_routes == "other_model_dims"
        else None
    )

    with caplog.at_level(logging.WARNING):
        staged, attachments = _finish_with_routes(
            resumed, resumed_request, [14], routes
        )

    assert staged.model_call_id == "c1-resumed"
    assert ROUTED_EXPERTS_FIELD not in (staged.extras or {})
    assert ROUTED_EXPERTS_FIELD not in (attachments or {})
    assert len(resumed._capture_registry) == 0
    assert (
        "restored prefix does not fit"
        if served_routes == "other_model_dims"
        else "staged no routed_experts"
    ) in caplog.text


def test_router_replay_prefix_cut_after_the_final_token_resumes_with_routes(
    monkeypatch,
) -> None:
    """A restored prefix that is already finished never reaches the engine;
    its built output must still carry routes, or router replay fails the call."""
    # vLLM's output types, minus vLLM: CompletionOutput has routed_experts.
    monkeypatch.setitem(
        sys.modules,
        "vllm.outputs",
        SimpleNamespace(
            CompletionOutput=lambda **kwargs: SimpleNamespace(**kwargs),
            RequestOutput=lambda **kwargs: SimpleNamespace(**kwargs),
        ),
    )
    sink = _MemorySink()
    worker, request, engine_routes = _router_replay_call(sink)
    # The cut lands after vLLM's final token, before terminal staging.
    final_output = _cumulative_output([12, 13])
    final_output.outputs[0].finish_reason = "length"
    final_output.outputs[0].stop_reason = None
    # As vLLM returns them on finish: the prompt's and generated tokens' routes.
    final_output.outputs[0].routed_experts = _routes(1, 2, 3)
    _cuts(worker).observe(request, final_output)
    ack = _cut(worker, "checkpoint-1")
    # The final output carried the routes; the engine was not asked.
    assert engine_routes.reads == []
    assert ack.terminal_finish_reason == "length"

    resumed, resumed_request, resolved = _resume(sink, ack)
    assert resolved.routed_experts.flatten().tolist() == [1, 2, 3, -1]
    terminal = replace(
        _classify_restored_prefix_terminal(
            prompt_token_ids=[10, 11, 12, 13],
            prefix_token_count=2,
            requested_output_tokens=ack.effective_output_limit,
            model_max_tokens=4096,
            terminal_finish_reason="length",
        ),
        routed_experts=_restored_prefix_terminal_routes(
            resolved.routed_experts, prev_len=0
        ),
    )
    choice = SimpleNamespace(index=0, message=SimpleNamespace(routed_experts=None))
    attach_routed_experts_to_chat_response_choices(
        SimpleNamespace(choices=[choice]),
        _build_restored_prefix_terminal_output("request", terminal),
        device=torch.device("cpu"),
        routed_experts_dtype=torch.int16,
        encode_for_wire=False,
    )
    # The restored prefix's routes, and no route for the final token, as an
    # uninterrupted call's response has.
    assert choice.message.routed_experts.flatten().tolist() == [1, 2, 3, -1]

    _, attachments = _finish_with_routes(
        resumed, resumed_request, [], choice.message.routed_experts
    )
    assert _staged_routes(attachments) == [1, 2, 3, -1]


def test_router_replay_prefix_resume_keeps_the_parent_boundary_route() -> None:
    """A multi-turn call's cut chunks stage one route per token; its resumed
    canonical row also carries the parent's last-token route, which the
    reassembler writes back over the parent's placeholder."""
    sink = _MemorySink()
    # A real sink checks every row's route length; only its TQ store is mocked.
    validating_sink = TQTokenSink(MagicMock(), staging_partition="staging")
    validating_sink._store = MagicMock()
    ng_capture = {
        "rollout_id": "r0",
        "model_call_id": "c2",
        "parent_call_id": "c1",
        "prev_len": 3,
        "mode": "token_in",
        "required_prefix_token_ids": [10, 11, 12],
        "parent_chain_hash": "1" * 64,
    }
    worker, request, engine_routes = _router_replay_call(
        sink, ng_capture=ng_capture, prompt=(10, 11, 12, 20, 21)
    )
    # Engine rows cover positions 2..5: they start at the parent's last token
    # (position 2), which this call's prefill routes, but the delta starts at
    # position 3.
    assert request.routed_experts_prompt_start == 2
    _observe(worker, request, [22, 23])
    engine_routes.by_call["c2"] = _routes(3, 4, 5, 6)
    _cut(worker, "checkpoint-1", model_call_id="c2")
    _observe(worker, request, [22, 23, 24])
    engine_routes.by_call["c2"] = _routes(3, 4, 5, 6, 7)
    ack = _cut(worker, "checkpoint-2", model_call_id="c2")
    cut_records = [record for _, record in sink.generation_prefix_records]
    assert [record.prev_len for record in cut_records] == [3, 3]
    assert [
        _staged_routes(attachments)
        for attachments in sink.generation_prefix_attachments
    ] == [[4, 5, 6, -1], [7]]
    for sequence, (record, attachments) in enumerate(
        zip(cut_records, sink.generation_prefix_attachments, strict=True)
    ):
        # Raises if the row's route length does not match its tokens.
        validating_sink.stage_generation_prefix_batch(
            [record],
            checkpoint_id="checkpoint",
            chunk_sequences=[sequence],
            attachments=[attachments],
        )

    resumed, resumed_request, resolved = _resume(
        sink, ack, source=ng_capture, prefix_token_ids=(10, 11, 12)
    )
    assert resolved.routed_experts.flatten().tolist() == [4, 5, 6, 7, -1]

    # Current-policy routes for positions 2..7 plus the unrouted final token.
    assert resumed_request.routed_experts_prompt_start == 2
    staged, attachments = _finish_with_routes(
        resumed,
        resumed_request,
        [25],
        _routes(92, 93, 94, 95, 96, 97, 0),
    )
    # Parent boundary (position 2) and the generated tail come from this
    # call; the restored prefix keeps the routes it was sampled under.
    assert _staged_routes(attachments) == [92, 4, 5, 6, 7, 97, 0]
    assert validating_sink.stage(staged, attachments=attachments).ok


@pytest.mark.vllm
@pytest.mark.parametrize("finished", [False, True])
def test_router_replay_restore_through_start_capture_stages_the_saved_routes(
    finished,
) -> None:
    """Native and Dynamo serving both restore through ``start_capture``. The
    trained row keeps the saved prefix's routes, and a prefix that had already
    finished stages them instead of failing for want of engine routes."""
    # Both dependency markers select the combined vLLM + Gym lane.
    pytest.importorskip("vllm")
    sink = _MemorySink()
    worker, request, engine_routes = _router_replay_call(sink)
    if finished:
        # The cut lands after vLLM's final token, before terminal staging.
        final_output = _cumulative_output([12, 13])
        final_output.outputs[0].finish_reason = "length"
        final_output.outputs[0].stop_reason = None
        final_output.outputs[0].routed_experts = _routes(1, 2, 3)
        _cuts(worker).observe(request, final_output)
        ack = _cut(worker, "checkpoint-1")
    else:
        _observe(worker, request, [12, 13])
        engine_routes.by_call["c1"] = _routes(1, 2, 3, 4)
        _cut(worker, "checkpoint-1")
        _observe(worker, request, [12, 13, 14])
        ack = _cut(worker, "checkpoint-2")

    resumed = _router_replay_worker(sink, weight_version=9)
    _cuts(
        resumed,
        staging_source=_FetchedChunks(_staged_route_chunks(sink, ack.staging_keys)),
    )
    resumed_request = _resumed_request(ack, _ROUTER_REPLAY_CALL)
    resolved, terminal = _restore_through_start_capture(resumed, resumed_request)

    if finished:
        assert resolved.routed_experts.flatten().tolist() == [1, 2, 3, -1]
        # The engine never runs: start_capture gave the answer the saved routes.
        assert terminal is not None
        choice = SimpleNamespace(index=0, message=SimpleNamespace(routed_experts=None))
        attach_routed_experts_to_chat_response_choices(
            SimpleNamespace(choices=[choice]),
            _build_restored_prefix_terminal_output("request", terminal),
            device=torch.device("cpu"),
            routed_experts_dtype=torch.int16,
            encode_for_wire=False,
        )
        _, attachments = _finish_with_routes(
            resumed, resumed_request, [], choice.message.routed_experts
        )
        assert _staged_routes(attachments) == [1, 2, 3, -1]
    else:
        assert terminal is None
        _, attachments = _finish_with_routes(
            resumed, resumed_request, [15], _routes(90, 91, 92, 93, 5, 0)
        )
        # The restored prefix keeps the routes it was sampled under.
        assert _staged_routes(attachments) == [1, 2, 3, 4, 5, 0]


@pytest.mark.parametrize("dtype", [torch.int8, torch.int16, torch.int32])
def test_request_capture_token_in_prev_len_chains_without_codec(monkeypatch, dtype):
    def reject_codec(*args, **kwargs):
        pytest.fail("worker-owned capture must not encode or decode route envelopes")

    monkeypatch.setattr(
        "nemo_rl.utils.routed_experts_codec.encode_routed_experts", reject_codec
    )
    monkeypatch.setattr(
        "nemo_rl.utils.routed_experts_codec.decode_routed_experts", reject_codec
    )
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    request = _FakeRequest(
        ng_capture={
            "capture_key": "r0",
            "model_call_id": "c2",
            "parent_call_id": "c1",
            "prev_len": 3,
            "mode": "token_in",
            "required_prefix_token_ids": [10, 11, 12],
            "parent_chain_hash": "1" * 64,
        },
        stream=False,
    )
    spliced_prompt = [10, 11, 12, 20, 21]  # exact prefix + fresh suffix
    VllmAsyncGenerationWorkerImpl._begin_request_capture(
        worker, request, spliced_prompt
    )
    content = _served_content([22], [-0.5])
    # The whole sequence's routes; the engine returns them from the call's
    # routed_experts_prompt_start, the previous turn's last token, on.
    routes = torch.arange(12, dtype=dtype).reshape(6, 1, 2)
    assert request.routed_experts_prompt_start == 2
    engine_routes = routes[2:]
    content["choices"][0]["message"]["routed_experts"] = engine_routes
    content = VllmAsyncGenerationWorkerImpl._finish_request_capture(
        worker, request, content
    )
    coords = content["ng_commit_coords"]
    assert coords["parent_call_id"] == "c1"
    assert (coords["delta_len"], coords["cum_len"]) == (3, 6)
    assert sink.records[0].token_ids_delta == [20, 21, 22]
    staged_routes = sink.attachments[0]["routed_experts"]
    # Include the previous turn's last token, now routed by this call's prefill.
    torch.testing.assert_close(staged_routes, routes[2:])
    # Staging reuses the engine's rows, preserving the compact dtype without a copy.
    assert staged_routes.data_ptr() == engine_routes.data_ptr()
    assert sink.records[0].extras["routed_experts"]["shape"] == [4, 1, 2]
    assert "routed_experts" not in content["choices"][0]["message"]


@pytest.mark.parametrize(
    "routes",
    [torch.zeros(3, dtype=torch.int16), torch.zeros((2, 1, 1), dtype=torch.int16)],
)
def test_request_capture_drops_routes_with_wrong_rank_or_length(routes, caplog):
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    request = _FakeRequest(
        ng_capture={"capture_key": "r", "model_call_id": "c", "mode": "text"},
        stream=False,
    )
    VllmAsyncGenerationWorkerImpl._begin_request_capture(worker, request, [1, 2])
    content = _served_content([3], [-0.1])
    content["choices"][0]["message"]["routed_experts"] = routes

    content = VllmAsyncGenerationWorkerImpl._finish_request_capture(
        worker, request, content
    )

    assert content["ng_commit_coords"]["disposition"] == "staged"
    assert sink.records[0].extras is None
    assert sink.attachments[0] is None
    assert "dropping invalid routed_experts" in caplog.text


def _staging_chain_request(prev_len: int = 3) -> _FakeRequest:
    return _FakeRequest(
        ng_capture={
            "capture_key": "r0",
            "model_call_id": "c3",
            "parent_call_id": "c2",
            "prev_len": prev_len,
            "mode": "token_in",
            "staging_chain": ["r0/c1", "r0/c2"],
            "parent_chain_hash": "2" * 64,
        },
        stream=False,
    )


def test_staging_chain_prefix_flows_through_adapter_and_begin_call():
    """The prefix resolved from the staging chain is the one begin_call checks."""
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    source = _MemoryPrefixSource({"r0/c1": [10, 11], "r0/c2": [12]})
    worker._chain_prefix.install(source)
    request = _staging_chain_request()
    context_before = dict(request.ng_capture)

    admission = worker._capture_admission(request)
    prefix = worker._resolve_admission_prefix(admission)
    VllmAsyncGenerationWorkerImpl._begin_request_capture(
        worker,
        request,
        prefix + [20],
        admission=admission,
        prefix_token_ids=prefix,
    )

    assert prefix == [10, 11, 12]
    assert source.calls == [["r0/c1", "r0/c2"]]
    # Never patched back into the wire context.
    assert request.ng_capture == context_before
    assert admission.required_prefix_token_ids == []
    state = worker._capture_registry.get(request)
    assert state.call.prefix_token_ids == prefix
    assert state.prompt_token_ids == [10, 11, 12, 20]


def test_inline_prefix_admission_resolves_without_a_fetch():
    worker = _worker_with_capture(_MemorySink())
    source = _MemoryPrefixSource({})
    worker._chain_prefix.install(source)
    request = _FakeRequest(
        ng_capture={
            "capture_key": "r0",
            "model_call_id": "c2",
            "parent_call_id": "c1",
            "prev_len": 2,
            "mode": "token_in",
            "required_prefix_token_ids": [10, 11],
            "parent_chain_hash": "1" * 64,
        },
        stream=False,
    )
    admission = worker._capture_admission(request)
    assert worker._resolve_admission_prefix(admission) == [10, 11]
    assert source.calls == []
    text_root = worker._capture_admission(
        _FakeRequest(
            ng_capture={"capture_key": "r0", "model_call_id": "c1", "mode": "text"}
        )
    )
    assert worker._resolve_admission_prefix(text_root) == []


def test_staging_chain_cache_fetches_only_uncached_suffix():
    worker = _worker_with_capture(_MemorySink())
    source = _MemoryPrefixSource({"r0/c1": [10, 11], "r0/c2": [12]})
    worker._chain_prefix.install(source)

    first = VllmAsyncGenerationWorkerImpl._fetch_chain_prefix(worker, ["r0/c1"])
    second = VllmAsyncGenerationWorkerImpl._fetch_chain_prefix(
        worker, ["r0/c1", "r0/c2"]
    )

    assert first == [10, 11]
    assert second == [10, 11, 12]
    assert source.calls == [["r0/c1"], ["r0/c2"]]


def test_staging_chain_prefix_length_mismatch_is_rejected_by_begin_call():
    """Gym's begin_call rejects a fetched prefix whose length is not prev_len."""
    worker = _worker_with_capture(_MemorySink())
    worker._chain_prefix.install(_MemoryPrefixSource({"r0/c1": [10, 11], "r0/c2": []}))
    request = _staging_chain_request(prev_len=3)
    context_before = dict(request.ng_capture)

    admission = worker._capture_admission(request)
    prefix = worker._resolve_admission_prefix(admission)
    assert prefix == [10, 11]
    with pytest.raises(CaptureError, match="does not equal prev_len 3"):
        VllmAsyncGenerationWorkerImpl._begin_request_capture(
            worker, request, prefix + [20], admission=admission, prefix_token_ids=prefix
        )

    assert request.ng_capture == context_before
    assert len(worker._capture_registry) == 0


def test_staging_chain_admission_requires_the_resolved_prefix_keyword():
    worker = _worker_with_capture(_MemorySink())
    request = _staging_chain_request()

    with pytest.raises(
        CaptureError,
        match="requires the caller to pass the resolved prefix_token_ids",
    ):
        VllmAsyncGenerationWorkerImpl._begin_request_capture(
            worker, request, [10, 11, 12, 20]
        )

    assert len(worker._capture_registry) == 0


@pytest.mark.parametrize("capture_enabled", [False, True])
def test_request_capture_is_a_noop_without_context_or_capture(
    capture_enabled: bool,
) -> None:
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    plain = _FakeRequest(stream=False)  # no ng_capture attribute
    if not capture_enabled:
        worker.token_capture = None
        plain.ng_capture = {"capture_key": "r0", "model_call_id": "c1", "mode": "text"}
    VllmAsyncGenerationWorkerImpl._begin_request_capture(worker, plain, [1, 2])
    content = _served_content([3], [-0.1])
    content["choices"][0]["message"].update(
        prompt_token_ids=[1, 2],
        generation_token_ids=[3],
        generation_log_probs=[-0.1],
        routed_experts=[[[0]]] * 3,
    )
    original = deepcopy(content)
    out = VllmAsyncGenerationWorkerImpl._finish_request_capture(worker, plain, content)
    assert out == original
    assert len(worker._capture_registry) == 0
    assert sink.records == []


def _text_root_request() -> _FakeRequest:
    return _FakeRequest(
        ng_capture={
            "capture_key": "r0",
            "model_call_id": "c1",
            "parent_call_id": None,
            "prev_len": 0,
            "mode": "text",
        },
        stream=False,
    )


def _content_with_topk(gen_ids, logprobs):
    content = _served_content(gen_ids, logprobs)
    content["choices"][0]["message"].update(
        sampler_topk_token_ids=torch.tensor(
            [[token_id, 1] for token_id in gen_ids], dtype=torch.int32
        ),
        sampler_topk_logprobs=torch.tensor([[lp, -5.0] for lp in logprobs]),
    )
    return content


def test_request_capture_stages_topk_with_the_call():
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    request = _text_root_request()
    VllmAsyncGenerationWorkerImpl._begin_request_capture(worker, request, [10, 11, 12])
    content = _content_with_topk([13, 14], [-0.1, -0.2])
    ids = content["choices"][0]["message"]["sampler_topk_token_ids"]
    logprobs = content["choices"][0]["message"]["sampler_topk_logprobs"]

    content = VllmAsyncGenerationWorkerImpl._finish_request_capture(
        worker, request, content
    )

    assert content["ng_commit_coords"]["disposition"] == "staged"
    assert len(sink.records) == 1
    assert sink.attachments == [
        {"sampler_topk_token_ids": ids, "sampler_topk_logprobs": logprobs}
    ]
    # It never crosses the worker -> gate hop.
    assert content["choices"] == [
        {"index": 0, "message": {"role": "assistant", "content": "x"}}
    ]


def test_request_capture_skips_topk_when_the_call_did_not_stage():
    class _RejectingSink(_MemorySink):
        def stage(self, record: StagedCallRecord, *, attachments=None) -> StageResult:
            assert attachments["sampler_topk_token_ids"].shape == (1, 2)
            return StageResult(ok=False, staging_key=record.staging_key, error="down")

    sink = _RejectingSink()
    worker = _worker_with_capture(sink)
    request = _text_root_request()
    VllmAsyncGenerationWorkerImpl._begin_request_capture(worker, request, [10, 11, 12])

    content = VllmAsyncGenerationWorkerImpl._finish_request_capture(
        worker, request, _content_with_topk([13], [-0.1])
    )

    assert content["ng_commit_coords"]["disposition"] == "capture_failed"
    assert sink.records == []
    assert "sampler_topk_token_ids" not in content["choices"][0]["message"]


def test_request_capture_drops_topk_from_uncaptured_responses():
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    plain = _FakeRequest(stream=False)  # no ng_capture attribute

    out = VllmAsyncGenerationWorkerImpl._finish_request_capture(
        worker, plain, _content_with_topk([3], [-0.1])
    )

    assert "sampler_topk_token_ids" not in out["choices"][0]["message"]
    assert "sampler_topk_logprobs" not in out["choices"][0]["message"]
    assert sink.records == []


def test_request_capture_missing_required_topk_fails_before_staging():
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    request = _text_root_request()
    VllmAsyncGenerationWorkerImpl._begin_request_capture(worker, request, [10, 11, 12])
    worker._capture_top_logprobs = 2
    out = VllmAsyncGenerationWorkerImpl._finish_request_capture(
        worker, request, _served_content([13], [-0.1])
    )
    assert out["ng_commit_coords"]["disposition"] == "capture_failed"
    assert sink.records == []
    assert len(worker._capture_registry) == 0


def test_request_capture_topk_partial_write_returns_capture_failed():
    sink = object.__new__(TQTokenSink)
    sink._capture_media = False
    sink._store = MagicMock()

    def failed_put(key, fields, **kwargs):
        assert "token_ids_delta" in fields
        assert "sampler_topk_token_ids" in fields
        raise RuntimeError("top-k storage unavailable")

    sink._store.put.side_effect = failed_put
    worker = _worker_with_capture(sink)
    request = _text_root_request()
    VllmAsyncGenerationWorkerImpl._begin_request_capture(worker, request, [10, 11, 12])
    content = VllmAsyncGenerationWorkerImpl._finish_request_capture(
        worker, request, _content_with_topk([13], [-0.1])
    )
    assert content["ng_commit_coords"]["disposition"] == "capture_failed"
    sink._store.put.assert_called_once()
    sink._store.clear.assert_called_once_with(["r0/c1"])
    assert "sampler_topk_token_ids" not in content["choices"][0]["message"]
    assert "sampler_topk_logprobs" not in content["choices"][0]["message"]
    assert len(worker._capture_registry) == 0


def _score_centering_worker(
    sink: _MemorySink, *, weight_version: int, staging_source=None
) -> VllmAsyncGenerationWorkerImpl:
    worker = _worker_with_capture(sink)
    worker._capture_top_logprobs = 2
    worker._rollout_weight_version = weight_version
    _cuts(worker, staging_source=staging_source)
    return worker


def _score_centering_request(ng_capture: dict[str, Any]) -> _FakeRequest:
    return _FakeRequest(
        ng_capture=ng_capture, stream=False, logprobs=True, top_logprobs=2
    )


def _sampler_rows(token_ids: list[int]) -> list[dict[int, SimpleNamespace]]:
    """vLLM's logprobs for sampled ``token_ids``, each heading its top-2."""
    return [
        {
            token_id: SimpleNamespace(rank=1, logprob=-0.1),
            token_id + 100: SimpleNamespace(rank=2, logprob=-3.0),
        }
        for token_id in token_ids
    ]


def _observe_decoding(
    worker: VllmAsyncGenerationWorkerImpl,
    request: _FakeRequest,
    token_ids: list[int],
    live_logprobs: list[dict[int, SimpleNamespace]],
) -> None:
    """Observe a call's output while vLLM keeps appending to its logprobs."""
    output = SimpleNamespace(token_ids=token_ids, logprobs=live_logprobs)
    _cuts(worker).observe(request, SimpleNamespace(outputs=[output]))


def _staged_topk_ids(attachments: dict[str, torch.Tensor] | None) -> list:
    assert attachments is not None
    return attachments["sampler_topk_token_ids"].tolist()


def test_score_centering_survives_prefix_cuts_and_resume():
    sink = _MemorySink()
    worker = _score_centering_worker(sink, weight_version=7)
    request = _score_centering_request(
        {"rollout_id": "r0", "model_call_id": "c1", "mode": "text"}
    )
    VllmAsyncGenerationWorkerImpl._begin_request_capture(worker, request, [10, 11])
    worker._capture_registry.get(request).set_effective_output_limit(128)
    live = _sampler_rows([12, 13])
    _observe_decoding(worker, request, [12, 13], live)
    _cut(worker, "checkpoint-1")
    live.extend(_sampler_rows([14]))
    _observe_decoding(worker, request, [12, 13, 14], live)
    ack = _cut(worker, "checkpoint-2")
    # Each chunk stages the top-k of only the tokens it adds.
    assert [
        _staged_topk_ids(attachments)
        for attachments in sink.generation_prefix_attachments
    ] == [[[12, 112], [13, 113]], [[14, 114]]]

    records, sampler_topk = {}, {}
    for key, (_, record), attachments in zip(
        sink.generation_prefix_keys,
        sink.generation_prefix_records,
        sink.generation_prefix_attachments,
        strict=True,
    ):
        records[key] = record
        sampler_topk[key] = (
            attachments["sampler_topk_token_ids"],
            attachments["sampler_topk_logprobs"],
        )
    resumed = _score_centering_worker(
        sink,
        weight_version=9,
        staging_source=_MemoryPrefixSource(
            {}, records=records, sampler_topk=sampler_topk
        ),
    )
    resumed_request = _score_centering_request(
        {
            "rollout_id": "r0-a1",
            "model_call_id": "c2",
            "mode": "text",
            "generation_cut": {
                "source_capture_key": "r0",
                "source_model_call_id": "c1",
                "staging_keys": list(ack.staging_keys),
                "prefix_token_count": ack.prefix_token_count,
                "prefix_digest": ack.prefix_digest,
                "effective_output_limit": ack.effective_output_limit,
            },
        }
    )
    admission = resumed._capture_admission(resumed_request)
    served, resolved = _resolve(_cuts(resumed), admission, [])
    assert served is admission
    assert resolved.sampler_topk[0].tolist() == [[12, 112], [13, 113], [14, 114]]

    VllmAsyncGenerationWorkerImpl._begin_request_capture(
        resumed,
        resumed_request,
        list(resolved.snapshot.token_ids_delta),
        admission=admission,
        prefix_token_ids=[],
        generation_cut=resolved.snapshot,
        generation_cut_sampler_topk=resolved.sampler_topk,
        resumed_generation_token_ids=[12, 13, 14],
    )
    VllmAsyncGenerationWorkerImpl._finish_request_capture(
        resumed, resumed_request, _content_with_topk([15], [-0.4])
    )
    # The trained row's top-k covers the restored prefix, then the tail.
    attachments = sink.attachments[-1]
    assert _staged_topk_ids(attachments) == [[12, 112], [13, 113], [14, 114], [15, 1]]
    assert attachments["sampler_topk_logprobs"][:, 1].tolist() == [
        -3.0,
        -3.0,
        -3.0,
        -5.0,
    ]


@pytest.mark.vllm
@pytest.mark.parametrize("finished", [False, True])
def test_score_centering_restore_through_start_capture_stages_the_saved_top_k(
    finished,
):
    """The trained row's sampler top-k starts with the saved prefix's rows; a
    prefix that had already finished stages those rows alone."""
    # Both dependency markers select the combined vLLM + Gym lane.
    pytest.importorskip("vllm")
    sink = _MemorySink()
    worker = _score_centering_worker(sink, weight_version=7)
    source = {"rollout_id": "r0", "model_call_id": "c1", "mode": "text"}
    request = _score_centering_request(dict(source))
    VllmAsyncGenerationWorkerImpl._begin_request_capture(worker, request, [10, 11])
    worker._capture_registry.get(request).set_effective_output_limit(128)
    output = SimpleNamespace(token_ids=[12, 13], logprobs=_sampler_rows([12, 13]))
    if finished:
        output.finish_reason = "length"
        output.stop_reason = None
    _cuts(worker).observe(request, SimpleNamespace(outputs=[output]))
    ack = _cut(worker, "checkpoint-1")
    assert ack.terminal_finish_reason == ("length" if finished else None)

    records, sampler_topk = {}, {}
    for key, (_, record), attachments in zip(
        sink.generation_prefix_keys,
        sink.generation_prefix_records,
        sink.generation_prefix_attachments,
        strict=True,
    ):
        records[key] = record
        sampler_topk[key] = (
            attachments["sampler_topk_token_ids"],
            attachments["sampler_topk_logprobs"],
        )
    resumed = _score_centering_worker(
        sink,
        weight_version=9,
        staging_source=_MemoryPrefixSource(
            {}, records=records, sampler_topk=sampler_topk
        ),
    )
    resumed_request = _resumed_request(ack, source, logprobs=True, top_logprobs=2)
    _, terminal = _restore_through_start_capture(resumed, resumed_request)

    if finished:
        assert terminal is not None
        # The engine never runs, so the call adds no top-k rows of its own.
        content = _served_content([], [])
        content["choices"][0]["message"].update(
            sampler_topk_token_ids=torch.empty((0, 2), dtype=torch.int32),
            sampler_topk_logprobs=torch.empty((0, 2)),
        )
        expected = [[12, 112], [13, 113]]
    else:
        assert terminal is None
        content = _content_with_topk([15], [-0.4])
        expected = [[12, 112], [13, 113], [15, 1]]
    VllmAsyncGenerationWorkerImpl._finish_request_capture(
        resumed, resumed_request, content
    )
    assert _staged_topk_ids(sink.attachments[-1]) == expected


def test_score_centering_batch_cut_restores_each_calls_top_k_in_one_read():
    sink = _MemorySink()
    worker = _score_centering_worker(sink, weight_version=7)
    generated = {"c1": [12, 13], "c2": [14]}
    prefixes = []
    for index, (model_call_id, token_ids) in enumerate(generated.items()):
        request = _score_centering_request(
            {"rollout_id": f"r{index}", "model_call_id": model_call_id, "mode": "text"}
        )
        VllmAsyncGenerationWorkerImpl._begin_request_capture(worker, request, [10])
        worker._capture_registry.get(request).set_effective_output_limit(128)
        _observe_decoding(worker, request, token_ids, _sampler_rows(token_ids))
        prefixes.append(
            GenerationCutPrefix(
                ticket_id=f"ticket-{index}",
                rollout_id=f"r{index}",
                attempt=0,
                model_call_id=model_call_id,
                admitted_at=1.0,
            )
        )
    acks = (
        _cuts(worker)
        .checkpoint_cut(
            GenerationCutInventory.build(
                checkpoint_id="checkpoint-1",
                server_name="policy_model",
                active_prefixes=prefixes,
            )
        )
        .prefixes
    )
    # Both calls' rows, with their top-k, went in one batched write.
    assert [ack.disposition for ack in acks] == ["durable_prefix"] * 2
    assert len(sink.generation_prefix_keys) == 2

    source = _MemoryPrefixSource(
        {},
        records=dict(
            zip(
                sink.generation_prefix_keys,
                [record for _, record in sink.generation_prefix_records],
                strict=True,
            )
        ),
        sampler_topk={
            key: (
                attachments["sampler_topk_token_ids"],
                attachments["sampler_topk_logprobs"],
            )
            for key, attachments in zip(
                sink.generation_prefix_keys,
                sink.generation_prefix_attachments,
                strict=True,
            )
        },
    )
    resumed = _score_centering_worker(sink, weight_version=9, staging_source=source)
    admissions = [
        resumed._capture_admission(
            _score_centering_request(
                {
                    "rollout_id": f"{prefix.rollout_id}-a1",
                    "model_call_id": f"{prefix.model_call_id}-resumed",
                    "mode": "text",
                    "generation_cut": {
                        "source_capture_key": prefix.rollout_id,
                        "source_model_call_id": prefix.model_call_id,
                        "staging_keys": list(ack.staging_keys),
                        "prefix_token_count": ack.prefix_token_count,
                        "prefix_digest": ack.prefix_digest,
                        "effective_output_limit": ack.effective_output_limit,
                    },
                }
            )
        )
        for prefix, ack in zip(prefixes, acks, strict=True)
    ]
    recovery = _cuts(resumed)

    async def restore_both():
        try:
            return await asyncio.gather(
                *(recovery.resolve_restore(admission, []) for admission in admissions)
            )
        finally:
            await recovery.aclose()

    results = asyncio.run(restore_both())
    # One shared read served both restores.
    assert len(source.calls) == 1
    for admission, (served, resolved), token_ids in zip(
        admissions, results, generated.values(), strict=True
    ):
        assert served is admission
        assert resolved.sampler_topk[0].tolist() == [
            [token_id, token_id + 100] for token_id in token_ids
        ]


def test_score_centering_cut_without_the_tokens_top_k_fails_that_call():
    sink = _MemorySink()
    worker = _score_centering_worker(sink, weight_version=7)
    request = _score_centering_request(
        {"rollout_id": "r0", "model_call_id": "c1", "mode": "text"}
    )
    VllmAsyncGenerationWorkerImpl._begin_request_capture(worker, request, [10, 11])
    state = worker._capture_registry.get(request)
    state.set_effective_output_limit(128)
    # vLLM published the token, but the cut never saw the container holding
    # its top-k.
    state.record([12], [-0.1])

    assert _cut(worker, "checkpoint-1").disposition == "durable_failure"
    assert sink.generation_prefix_records == []
    progress = state.snapshot()
    assert (progress.cut_in_progress, progress.staged_token_count) == (False, 0)


@pytest.mark.parametrize("chunk_topk", ["missing", "wrong_rows"])
def test_restored_prefix_without_each_chunks_top_k_regenerates(chunk_topk, caplog):
    sink = _MemorySink()
    cut_key, cut_record, request = _restorable_cut(sink)
    request.logprobs, request.top_logprobs = True, 2
    sampler_topk = {}
    if chunk_topk == "wrong_rows":
        # The chunk staged two generated tokens; one row cannot cover them.
        sampler_topk[cut_key] = (
            torch.zeros(1, 2, dtype=torch.int32),
            torch.zeros(1, 2),
        )
    worker = _score_centering_worker(
        sink,
        weight_version=9,
        staging_source=_MemoryPrefixSource(
            {}, records={cut_key: cut_record}, sampler_topk=sampler_topk
        ),
    )

    with caplog.at_level(logging.WARNING):
        served, resolved = _resolve(
            _cuts(worker), worker._capture_admission(request), []
        )

    assert resolved is None
    assert served.generation_cut is None
    assert "sampler top-k" in caplog.text


def _cut_active_call(worker, sink, model_call_id: str = "c1", **call):
    """Begin one captured call and stage its prefix at a generation cut."""
    request, state = _live_call(
        worker, [20, 21], [-0.1, -0.2], model_call_id=model_call_id, **call
    )
    inventory = _single_call_inventory(model_call_id)
    _cuts(worker).checkpoint_cut(inventory)
    assert list(state.snapshot().staging_keys) == sink.generation_prefix_keys
    return request


def test_aborted_call_clears_its_rows_at_the_next_snapshot():
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    request = _cut_active_call(worker, sink)

    assert VllmAsyncGenerationWorkerImpl._abort_request_capture(
        worker, request, reason="client_disconnected", blocking=False
    )
    assert sink.cleared_generation_prefix_keys == []

    _flush_retired_rows(worker)
    assert sink.generation_prefix_keys
    assert sink.cleared_generation_prefix_keys == sink.generation_prefix_keys


class _FailingTerminalSink(_MemorySink):
    def stage(
        self, record: StagedCallRecord, *, attachments: dict | None = None
    ) -> StageResult:
        self.attachments.append(attachments)
        return StageResult(ok=False, error="tq unavailable")


@pytest.mark.parametrize("media", [False, True], ids=["text", "image"])
def test_call_whose_terminal_staging_fails_clears_its_cut_rows(media: bool):
    sink = _FailingTerminalSink()
    worker = _worker_with_capture(sink)
    image = _captured_image_media() if media else None
    request = _cut_active_call(
        worker,
        sink,
        **({"prompt_token_ids": (18, 18), "media": image} if media else {}),
    )

    content = VllmAsyncGenerationWorkerImpl._finish_request_capture(
        worker,
        request,
        _served_content([20, 21, 22], [-0.1, -0.2, -0.3]),
    )

    assert content["ng_commit_coords"]["disposition"] == "capture_failed"
    if media:
        _assert_stages_captured_tensors(sink.attachments[0], image.tensors)
    _flush_retired_rows(worker)
    assert sink.cleared_generation_prefix_keys == sink.generation_prefix_keys


def test_request_capture_abort_fails_the_call_and_drains_state():
    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    request = _captured_text_call(worker, "c1", (1, 2))
    VllmAsyncGenerationWorkerImpl._abort_request_capture(
        worker, request, reason="engine_error"
    )
    assert len(worker._capture_registry) == 0
    assert sink.records == []
    # A call that was never cut has no chunk rows to clear.
    _flush_retired_rows(worker)
    assert sink.cleared_generation_prefix_keys == []
    # A late finish after abort is a no-op (state already drained).
    out = VllmAsyncGenerationWorkerImpl._finish_request_capture(
        worker, request, _served_content([3], [-0.1])
    )
    assert "ng_commit_coords" not in out


@pytest.mark.vllm
@pytest.mark.parametrize("prefix_cuts", [False, True])
@pytest.mark.parametrize("pruning_rate", [0.0, 0.5])
def test_omni_capture_setup_rejects_video_pruning(
    monkeypatch, pruning_rate, prefix_cuts
):
    # Both dependency markers select the combined vLLM + Gym lane.
    pytest.importorskip("vllm")
    from vllm.model_executor.models.nano_nemotron_vl import NanoNemotronVLProcessingInfo

    info = object.__new__(NanoNemotronVLProcessingInfo)
    monkeypatch.setattr(NanoNemotronVLProcessingInfo, "is_dynamic_tiler", True)
    monkeypatch.setattr(
        NanoNemotronVLProcessingInfo,
        "get_video_pruning_rate",
        lambda self: pruning_rate,
    )
    monkeypatch.setattr(
        NanoNemotronVLProcessingInfo,
        "get_hf_processor",
        lambda self: SimpleNamespace(_img_context_token_ids=[18]),
    )
    monkeypatch.setattr(
        NanoNemotronVLProcessingInfo,
        "get_hf_config",
        lambda self: SimpleNamespace(patch_size=2),
    )
    worker = _fake_worker()
    worker.llm = SimpleNamespace(
        renderer=SimpleNamespace(
            get_mm_processor=lambda: SimpleNamespace(info=info),
            get_tokenizer=lambda: SimpleNamespace(decode=lambda ids: ""),
        ),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        "nemo_rl.data_plane.build_data_plane_client",
        lambda dp_cfg, bootstrap, segment_size=None: MagicMock(),
    )
    kwargs = {
        "staging_partition": "staging",
        "capture_media": True,
        "media_family": "omni",
    }
    if prefix_cuts:
        kwargs.update(
            generation_prefix_cuts_enabled=True,
            generation_cut_control_token="secret",
        )
        # Prefix cuts need the vLLM HTTP server's client; the progress reader it
        # would wrap is covered by the progress-read tests.
        worker._http_engine_client = MagicMock(name="http_engine_client")
        worker._progress_reader = MagicMock(name="progress_reader")
        # Setup checks whether cuts stage router-replay routes; this call has none.
        worker.cfg = {"vllm_cfg": {}}
    if pruning_rate:
        with pytest.raises(ValueError, match="video token pruning"):
            asyncio.run(
                VllmAsyncGenerationWorkerImpl.setup_token_capture(
                    worker, {"impl": "local"}, **kwargs, **_PREFIX_BATCH_LIMITS
                )
            )
    else:
        spec = asyncio.run(
            VllmAsyncGenerationWorkerImpl.setup_token_capture(
                worker, {"impl": "local"}, **kwargs, **_PREFIX_BATCH_LIMITS
            )
        )
        # The engine's model dtype and the HF patch size, as pinned on the sink.
        assert spec == MediaColumnSpec(pixel_dtype=torch.bfloat16, patch_size=2)
        assert worker._capture_image_token_id == 18


@pytest.mark.vllm
def test_pixtral_capture_setup_reads_the_mistral3_config(monkeypatch):
    # Both dependency markers select the combined vLLM + Gym lane.
    pytest.importorskip("vllm")
    from vllm.model_executor.models.mistral3 import Mistral3ProcessingInfo

    info = object.__new__(Mistral3ProcessingInfo)
    # Values other than Mistral3Config's defaults, so each one is read.
    monkeypatch.setattr(
        Mistral3ProcessingInfo,
        "get_hf_config",
        lambda self: SimpleNamespace(
            image_token_index=11,
            spatial_merge_size=3,
            vision_config=SimpleNamespace(patch_size=7),
        ),
    )
    worker = _fake_worker()
    worker.llm = SimpleNamespace(
        renderer=SimpleNamespace(get_mm_processor=lambda: SimpleNamespace(info=info)),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        "nemo_rl.data_plane.build_data_plane_client",
        lambda dp_cfg, bootstrap, segment_size=None: MagicMock(),
    )
    spec = asyncio.run(
        VllmAsyncGenerationWorkerImpl.setup_token_capture(
            worker,
            {},
            staging_partition="staging",
            capture_media=True,
            media_family="pixtral",
            **_PREFIX_BATCH_LIMITS,
        )
    )
    # The engine's model dtype and the vision tower's patch size, as pinned on the sink.
    assert spec == MediaColumnSpec(pixel_dtype=torch.bfloat16, patch_size=7)
    assert worker._capture_media_family == "pixtral"
    assert worker._capture_image_token_id == 11
    assert worker._capture_spatial_merge_size == 3
    # Captured pixels are cast to the same pinned dtype.
    assert worker._capture_cast_pixel_dtype == torch.bfloat16


@pytest.mark.vllm
@pytest.mark.parametrize(
    ("media_family", "info_class", "message"),
    [
        (
            "omni",
            "Mistral3ProcessingInfo",
            "requires vLLM's NanoNemotronVL processor; got Mistral3ProcessingInfo",
        ),
        (
            "pixtral",
            "NanoNemotronVLProcessingInfo",
            "requires vLLM's Mistral3 processor; got NanoNemotronVLProcessingInfo",
        ),
        (None, "Mistral3ProcessingInfo", "Unsupported media capture family None"),
    ],
    ids=["omni-on-mistral3", "pixtral-on-omni", "no-family"],
)
def test_media_capture_setup_checks_the_driver_family(
    monkeypatch, media_family, info_class, message
):
    """The worker does not pick the family: one that disagrees with the engine's
    processor fails setup, naming the processor vLLM built."""
    pytest.importorskip("vllm")
    from vllm.model_executor.models.mistral3 import Mistral3ProcessingInfo
    from vllm.model_executor.models.nano_nemotron_vl import NanoNemotronVLProcessingInfo

    info_type = {
        "Mistral3ProcessingInfo": Mistral3ProcessingInfo,
        "NanoNemotronVLProcessingInfo": NanoNemotronVLProcessingInfo,
    }[info_class]
    info = object.__new__(info_type)
    worker = _fake_worker()
    worker.llm = SimpleNamespace(
        renderer=SimpleNamespace(get_mm_processor=lambda: SimpleNamespace(info=info)),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        "nemo_rl.data_plane.build_data_plane_client",
        lambda dp_cfg, bootstrap, segment_size=None: MagicMock(),
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        asyncio.run(
            VllmAsyncGenerationWorkerImpl.setup_token_capture(
                worker,
                {},
                staging_partition="staging",
                capture_media=True,
                media_family=media_family,
                **_PREFIX_BATCH_LIMITS,
            )
        )
    assert worker.token_capture is None


@dataclass(frozen=True)
class _ImageSpan:
    """The fields capture_processed_media reads from vLLM's PlaceholderRange."""

    offset: int
    length: int
    is_embed: torch.Tensor | None = None


def test_pixtral_request_media_forwards_family_dtype_and_merge_size():
    img, brk, end = 18, 12, 13
    worker = _fake_worker()
    worker._capture_media = True
    worker._capture_media_family = "pixtral"
    worker._capture_image_token_id = img
    worker._capture_patch_size = 14
    worker._capture_spatial_merge_size = 2
    worker._capture_cast_pixel_dtype = torch.bfloat16
    admission = SimpleNamespace(parent_call_id=None, prev_len=0)
    pixels = torch.rand(3, 56, 84)  # 2 rows x 3 columns of 28-pixel merge cells

    def prompt(drop_first_embedding=False):
        image = [img, img, img, brk, img, img, img, end]
        mask = torch.tensor([t == img for t in image])
        mask[0] = not drop_first_embedding
        item = SimpleNamespace(get_data=lambda: {"pixel_values": pixels})
        return {
            "prompt_token_ids": [1, 2, 3, *image, 4],
            "mm_placeholders": {"image": [_ImageSpan(3, len(image), mask)]},
            "mm_kwargs": {"image": [item]},
        }

    media = VllmAsyncGenerationWorkerImpl._capture_request_media(
        worker, prompt(), admission=admission
    )
    (item,) = media.items
    # One embedding run per row: the Omni family would reject this image.
    assert item.embedding_spans == ((3, 3), (7, 3))
    # Cast to the dtype setup pinned on the staging column.
    assert media.tensors["imgs"].dtype == torch.bfloat16
    # The merge size reaches the embedding-count geometry check.
    with pytest.raises(MediaCaptureRejected, match="geometry"):
        VllmAsyncGenerationWorkerImpl._capture_request_media(
            worker, prompt(drop_first_embedding=True), admission=admission
        )


def test_request_capture_text_call_in_media_run_stages_without_attachments():
    from nemo_rl.data.captured_media import CapturedMedia

    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    request = _text_root_request()
    # A text-only call in a media-capture run adds no media tensors.
    VllmAsyncGenerationWorkerImpl._begin_request_capture(
        worker, request, [10, 11, 12], media=CapturedMedia((), None)
    )

    content = VllmAsyncGenerationWorkerImpl._finish_request_capture(
        worker, request, _served_content([13], [-0.1])
    )

    assert content["ng_commit_coords"]["disposition"] == "staged"
    assert sink.attachments == [None]


@pytest.mark.parametrize(
    ("prev_len", "prompt", "start"),
    [
        # A rollout's first call has no parent rows to skip.
        (0, [10, 11], 0),
        # A later call starts at its boundary row: the previous call's last token.
        (3, [10, 11, 12, 20, 21], 2),
        # Never past the prompt's end, which vLLM refuses; capture fails such
        # a call when it stages.
        (3, [10], 1),
    ],
    ids=["first call", "later call", "prompt shorter than the prefix"],
)
def test_captured_call_asks_the_engine_for_routes_from_its_boundary_row(
    prev_len, prompt, start
):
    worker = _worker_with_capture(_MemorySink())
    ng_capture = {"capture_key": "r0", "model_call_id": "c1", "mode": "text"}
    if prev_len:
        ng_capture.update(
            model_call_id="c2",
            parent_call_id="c1",
            prev_len=prev_len,
            mode="token_in",
            required_prefix_token_ids=[10, 11, 12],
            parent_chain_hash="1" * 64,
        )
    request = _FakeRequest(ng_capture=ng_capture, stream=False)

    VllmAsyncGenerationWorkerImpl._begin_request_capture(worker, request, prompt)

    assert request.routed_experts_prompt_start == start


@pytest.mark.parametrize(
    "fields",
    [{"ng_capture": None}, {"ng_measure_only": True}],
    ids=["no capture", "measure only"],
)
def test_call_that_is_not_captured_keeps_the_whole_sequences_routes(fields):
    worker = _worker_with_capture(_MemorySink())
    ng_capture = {"capture_key": "r0", "model_call_id": "c1", "mode": "text"}
    request = _FakeRequest(**{"ng_capture": ng_capture, "stream": False, **fields})

    VllmAsyncGenerationWorkerImpl._begin_request_capture(worker, request, [10, 11])

    assert not hasattr(request, "routed_experts_prompt_start")
    assert len(worker._capture_registry) == 0


def test_route_delta_drops_routes_that_do_not_start_at_the_boundary_row(caplog):
    # The whole sequence's routes, as an engine that ignored the call's
    # routed_experts_prompt_start would return them.
    routes = torch.arange(7, dtype=torch.int16).reshape(7, 1, 1)
    payload = {"choices": [{"message": {"routed_experts": routes}}]}

    staged_routes = VllmAsyncGenerationWorkerImpl._delta_align_routed_experts(
        payload, prev_len=3, prompt_len=5, generated_len=2
    )

    assert staged_routes is None
    assert "routed_experts" not in payload["choices"][0]["message"]
    assert "does not match the 5 rows from the capture boundary" in caplog.text


@pytest.mark.parametrize("prev_len", [0, 3])
def test_route_delta_preserves_actual_predecessor_tail(prev_len):
    from nemo_gym.token_id_capture.adapters.vllm import VLLMCaptureAdapter

    # The engine returns the whole sequence's routes from the boundary row on.
    routes = torch.arange(7, dtype=torch.int16).reshape(7, 1, 1)
    engine_routes = routes[max(0, prev_len - 1) :]
    payload = {
        "choices": [
            {
                "message": {
                    "routed_experts": engine_routes,
                }
            }
        ]
    }
    staged_routes = VllmAsyncGenerationWorkerImpl._delta_align_routed_experts(
        payload,
        prev_len=prev_len,
        prompt_len=5,
        generated_len=2,
    )
    extras = VLLMCaptureAdapter().extract_extras(payload)
    torch.testing.assert_close(staged_routes, engine_routes)
    assert extras["routed_experts"] == routed_experts_tensor_metadata(staged_routes)
    assert "predecessor_tail_route" not in extras


class _BatchPrefixSink(_MemorySink):
    def __init__(self) -> None:
        super().__init__()
        self.batches: list[list[int]] = []
        self.fail_after_write = False
        # Fails every write of more than one row, so rows retry one at a time.
        self.fail_multi_row = False
        self.before_write = lambda: None

    def stage_generation_prefix_batch(
        self, records, *, checkpoint_id, chunk_sequences, attachments=None
    ):
        self.batches.append([len(record.token_ids_delta) for record in records])
        self.before_write()
        keys = super().stage_generation_prefix_batch(
            records,
            checkpoint_id=checkpoint_id,
            chunk_sequences=chunk_sequences,
            attachments=attachments,
        )
        if self.fail_after_write or (self.fail_multi_row and len(records) > 1):
            # Like TQTokenSink after a failed put: discard the batch, then raise.
            self.clear(keys)
            raise RuntimeError("injected batch transport failure after writes")
        return keys


def _batch_worker_fixture(lengths, *, batch_size=256, max_tokens=4_194_304):
    """Live calls with the given generated lengths; first chunks add the prompt."""
    sink = _BatchPrefixSink()
    worker = _worker_with_capture(sink)
    recovery = _cuts(worker, batch_size=batch_size, batch_max_tokens=max_tokens)
    inventory, states = _active_call_inventory(
        worker,
        *((f"c{i}", list(range(20, 20 + length))) for i, length in enumerate(lengths)),
        output_limit=128,
    )
    return recovery, sink, states, inventory


def _next_inventory(inventory, checkpoint_id):
    return GenerationCutInventory.build(
        checkpoint_id=checkpoint_id,
        server_name="policy_model",
        active_prefixes=inventory.active_prefixes,
    )


def _assert_rolled_back(state, generated: int) -> None:
    progress = state.snapshot()
    assert not progress.cut_in_progress
    assert progress.staged_token_count == 0
    assert not progress.staging_keys
    assert len(progress.generated_token_ids) == generated
    assert state._lifecycle_lock.acquire(blocking=False)
    state._lifecycle_lock.release()


def test_worker_batches_1000_prefixes_and_caches_receipt():
    recovery, sink, states, inventory = _batch_worker_fixture([2] * 1000)
    receipt = recovery.checkpoint_cut(inventory)

    assert [len(batch) for batch in sink.batches] == [256, 256, 256, 232]
    assert [ack.ticket_id for ack in receipt.prefixes] == [
        prefix.ticket_id for prefix in inventory.active_prefixes
    ]
    assert all(ack.prefix_token_count == 2 for ack in receipt.prefixes)
    assert not any(state.snapshot().cut_in_progress for state in states)
    assert recovery.checkpoint_cut(inventory) is receipt
    assert len(sink.batches) == 4


def test_worker_batch_token_limit_handles_ragged_and_oversized_rows():
    recovery, sink, _, inventory = _batch_worker_fixture([1, 2, 8, 1], max_tokens=5)
    recovery.checkpoint_cut(inventory)
    assert sink.batches == [[2, 3], [9], [2]]  # First chunks include the prompt.


@pytest.mark.parametrize("batch_size", [1, 256])
def test_worker_batch_consecutive_cuts_reuse_then_append(batch_size):
    recovery, sink, states, inventory = _batch_worker_fixture(
        [2, 3], batch_size=batch_size
    )
    first = recovery.checkpoint_cut(inventory)
    second = recovery.checkpoint_cut(_next_inventory(inventory, "second-cut"))
    assert [ack.staging_keys for ack in second.prefixes] == [
        ack.staging_keys for ack in first.prefixes
    ]
    assert len(sink.generation_prefix_keys) == 2
    if batch_size == 1:
        assert sink.batches == [[3], [4]]

    for state in states:
        state.record([99], [-0.2])
    third = recovery.checkpoint_cut(_next_inventory(inventory, "third-cut"))
    assert [ack.prefix_token_count for ack in third.prefixes] == [3, 4]
    assert all(len(ack.staging_keys) == 2 for ack in third.prefixes)
    assert [
        list(record.token_ids_delta)
        for _, record in sink.generation_prefix_records[-2:]
    ] == [[99], [99]]


def test_worker_batch_mixes_zero_token_and_active_calls():
    recovery, sink, _, inventory = _batch_worker_fixture([2, 0, 3])
    receipt = recovery.checkpoint_cut(inventory)
    assert [len(batch) for batch in sink.batches] == [2]
    assert [ack.disposition for ack in receipt.prefixes] == [
        "durable_prefix",
        "durable_failure",
        "durable_prefix",
    ]


def test_worker_failed_puts_fail_their_calls_and_roll_back():
    recovery, sink, states, inventory = _batch_worker_fixture([2, 3, 4])
    sink.fail_after_write = True

    receipt = recovery.checkpoint_cut(inventory)

    # The batch put fails, then each row's own put fails too.
    assert sink.batches == [[3, 4, 5], [3], [4], [5]]
    assert [ack.disposition for ack in receipt.prefixes] == ["durable_failure"] * 3
    assert set(sink.generation_prefix_keys) <= set(sink.cleared_generation_prefix_keys)
    for state, length in zip(states, [2, 3, 4], strict=True):
        _assert_rolled_back(state, length)

    sink.fail_after_write = False
    retried = recovery.checkpoint_cut(_next_inventory(inventory, "retry-cut"))
    assert [ack.prefix_token_count for ack in retried.prefixes] == [2, 3, 4]


def test_worker_batch_ack_failure_fails_only_its_call(monkeypatch):
    from nemo_gym._checkpoint import generation_cut

    recovery, sink, states, inventory = _batch_worker_fixture([2, 3, 4])
    original = generation_cut.GenerationCutPrefixAck

    def reject_second(**kwargs):
        if kwargs["model_call_id"] == "c1":
            raise ValueError("injected acknowledgement failure")
        return original(**kwargs)

    # The rejected call is still acknowledged, as a failure.
    reject_second.failure = original.failure
    monkeypatch.setattr(generation_cut, "GenerationCutPrefixAck", reject_second)
    receipt = recovery.checkpoint_cut(inventory)

    assert [ack.disposition for ack in receipt.prefixes] == [
        "durable_prefix",
        "durable_failure",
        "durable_prefix",
    ]
    _assert_rolled_back(states[1], 3)
    assert [states[i].snapshot().staged_token_count for i in (0, 2)] == [2, 4]
    # Only the rejected call's row is cleared; the others stay advertised.
    assert sink.cleared_generation_prefix_keys == [sink.generation_prefix_keys[1]]


def test_worker_batch_interruption_clears_rows_no_call_received(monkeypatch):
    from nemo_gym._checkpoint import generation_cut

    class _Interrupted(BaseException):
        pass

    # The middle ack is interrupted after the first call sealed, so the last
    # row is written but never reaches its call: only the batch's own cleanup
    # can discard it.
    recovery, sink, states, inventory = _batch_worker_fixture([2, 3, 4])
    original = generation_cut.GenerationCutPrefixAck

    def interrupt_second(**kwargs):
        if kwargs["model_call_id"] == "c1":
            raise _Interrupted
        return original(**kwargs)

    monkeypatch.setattr(generation_cut, "GenerationCutPrefixAck", interrupt_second)
    with pytest.raises(_Interrupted):
        recovery.checkpoint_cut(inventory)

    assert states[0].snapshot().staged_token_count == 2
    _assert_rolled_back(states[1], 3)
    _assert_rolled_back(states[2], 4)
    assert len(sink.generation_prefix_keys) == 3
    assert set(sink.cleared_generation_prefix_keys) == set(
        sink.generation_prefix_keys[1:]
    )


def test_worker_later_batch_failure_keeps_earlier_cuts():
    recovery, sink, states, inventory = _batch_worker_fixture([2] * 3, batch_size=2)

    def fail_second():
        if len(sink.batches) == 2:
            sink.fail_after_write = True

    sink.before_write = fail_second
    receipt = recovery.checkpoint_cut(inventory)

    assert [ack.disposition for ack in receipt.prefixes] == [
        "durable_prefix",
        "durable_prefix",
        "durable_failure",
    ]
    earlier_keys = set(sink.generation_prefix_keys[:2])
    assert earlier_keys.isdisjoint(sink.cleared_generation_prefix_keys)
    sink.fail_after_write = False
    sink.before_write = lambda: None
    for state in states:
        state.record([99], [-0.2])
    retried = recovery.checkpoint_cut(_next_inventory(inventory, "retry-cut"))
    assert [ack.prefix_token_count for ack in retried.prefixes] == [3, 3, 3]
    assert [len(ack.staging_keys) for ack in retried.prefixes] == [2, 2, 1]
    assert earlier_keys.isdisjoint(sink.cleared_generation_prefix_keys)


def test_worker_batch_call_without_output_limit_fails_alone():
    recovery, sink, states, inventory = _batch_worker_fixture([2, 3])
    # vLLM never resolved this call's output budget.
    with states[1]._lock:
        states[1]._effective_output_limit = None

    receipt = recovery.checkpoint_cut(inventory)

    assert [ack.disposition for ack in receipt.prefixes] == [
        "durable_prefix",
        "durable_failure",
    ]
    assert sink.batches == [[3]]
    _assert_rolled_back(states[1], 3)


def test_worker_batch_past_deadline_fails_calls_not_yet_written(monkeypatch):
    from nemo_rl.models.generation.prefix_recovery import recovery as recovery_module
    from nemo_rl.models.generation.prefix_recovery import write_pipeline

    recovery, sink, states, inventory = _batch_worker_fixture([2, 3, 4], batch_size=2)
    clock = {"now": 0.0}
    # The cut and the write pipeline both compare the deadline to this clock.
    fake_time = SimpleNamespace(
        monotonic=lambda: clock["now"],
        perf_counter_ns=time.perf_counter_ns,
        thread_time_ns=time.thread_time_ns,
    )
    monkeypatch.setattr(recovery_module, "time", fake_time)
    monkeypatch.setattr(write_pipeline, "time", fake_time)

    def expire_during_first_write():
        clock["now"] = 10.0

    sink.before_write = expire_during_first_write
    receipt = recovery.checkpoint_cut(inventory, deadline=5.0)

    # The batch already writing completes; the call not yet reached fails.
    receipt.validate_for(inventory)
    assert sink.batches == [[3, 4]]  # First chunks include the prompt.
    assert [ack.disposition for ack in receipt.prefixes] == [
        "durable_prefix",
        "durable_prefix",
        "durable_failure",
    ]
    _assert_rolled_back(states[2], 4)


def test_worker_batch_past_deadline_rolls_back_pending_calls(monkeypatch):
    from nemo_rl.models.generation.prefix_recovery import recovery as recovery_module

    recovery, sink, states, inventory = _batch_worker_fixture([2, 3, 4], batch_size=3)
    # The progress read and every freeze see the deadline ahead; it passes
    # before their batch is written.
    readings = iter([0.0] * 4)
    monkeypatch.setattr(
        recovery_module,
        "time",
        SimpleNamespace(monotonic=lambda: next(readings, 10.0)),
    )

    receipt = recovery.checkpoint_cut(inventory, deadline=5.0)

    receipt.validate_for(inventory)
    assert not sink.batches
    assert [ack.disposition for ack in receipt.prefixes] == ["durable_failure"] * 3
    for state, length in zip(states, [2, 3, 4], strict=True):
        _assert_rolled_back(state, length)


def test_worker_batch_observation_continues_while_lifecycle_waits():
    recovery, sink, states, inventory = _batch_worker_fixture([2, 3])
    state = states[0]
    write_started = threading.Event()
    release_write = threading.Event()
    lifecycle_done = threading.Event()

    def block_write():
        write_started.set()
        assert release_write.wait(5)

    sink.before_write = block_write
    with ThreadPoolExecutor(max_workers=2) as executor:
        cut = executor.submit(recovery.checkpoint_cut, inventory)
        assert write_started.wait(5)

        def terminal_operation():
            with state.lifecycle():
                lifecycle_done.set()

        terminal = executor.submit(terminal_operation)
        try:
            assert not lifecycle_done.wait(0.05)
            state.record([99], [-0.2])
        finally:
            release_write.set()
        receipt = cut.result(timeout=5)
        terminal.result(timeout=5)

    assert receipt.prefixes[0].prefix_token_count == 2
    progress = state.snapshot()
    assert progress.generated_token_ids[progress.staged_token_count :] == [99]
    assert progress.generated_token_ids[: progress.staged_token_count] == [20, 21]


@pytest.mark.vllm
def test_concurrent_restores_through_resolve_restored_call_share_one_read():
    """Native and Dynamo serving both restore through ``resolve_restored_call``;
    restores arriving together there must share one TQ read."""
    # Both dependency markers select the combined vLLM + Gym lane.
    pytest.importorskip("vllm")
    from nemo_rl.models.generation.vllm.prompt_and_capture import (
        resolve_restored_call,
    )

    sink = _MemorySink()
    worker = _worker_with_capture(sink)
    worker._rollout_weight_version = 7
    calls = [(f"c{index}", [12 + index, 13 + index]) for index in range(4)]
    inventory, _ = _active_call_inventory(worker, *calls)
    acks = _cuts(worker).checkpoint_cut(inventory).prefixes
    records = dict(
        zip(
            sink.generation_prefix_keys,
            [record for _, record in sink.generation_prefix_records],
            strict=True,
        )
    )
    resumed = _resumed_worker(sink, records=records)
    requests = [
        _resumed_request(
            ack, {"rollout_id": f"r{index}", "model_call_id": call_id, "mode": "text"}
        )
        for index, ((call_id, _), ack) in enumerate(zip(calls, acks, strict=True))
    ]
    admissions = [resumed._capture_admission(request) for request in requests]

    async def restore_four():
        try:
            return await asyncio.gather(
                *(
                    resolve_restored_call(resumed, request, admission, [])
                    for request, admission in zip(requests, admissions, strict=True)
                )
            )
        finally:
            await resumed._prefix_recovery.aclose()

    results = asyncio.run(restore_four())

    # Every call resumed; none fell back to regenerating.
    assert all(restored is not None for _, restored in results)
    # One multi-key read served all four restores.
    assert [sorted(keys) for keys in resumed._staging_source.calls] == [sorted(records)]


def test_one_row_restore_reads_run_in_parallel_without_the_batcher():
    sink = _MemorySink()
    cut_key, cut_record, request = _restorable_cut(sink)
    worker = _resumed_worker(sink, records={cut_key: cut_record})
    admission = worker._capture_admission(request)
    recovery = _cuts(worker, read_max_rows=1)
    fetch_rows = recovery._fetch_rows
    # Each read waits for all four, so this passes only if they run at once.
    together = threading.Barrier(4, timeout=5)
    calls = []

    def fetch_together(keys):
        calls.append(keys)
        together.wait()
        return fetch_rows(keys)

    recovery._fetch_rows = fetch_together

    async def restore_four():
        try:
            return await asyncio.gather(
                *(recovery.resolve_restore(admission, []) for _ in range(4))
            )
        finally:
            await recovery.aclose()

    results = asyncio.run(restore_four())

    assert recovery._reader is None
    assert calls == [[cut_key]] * 4
    for served, resolved in results:
        assert served is admission
        assert resolved.snapshot.digest == cut_record.digest
