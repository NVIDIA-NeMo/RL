# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source rewrites and unsupported replay must be distinguished before splice."""

import pytest

pytest.importorskip("nemo_gym", reason="requires the paired Gym checkout")

from nemo_gym.token_id_capture.replay import replay_context, summarize_replay
from nemo_gym.token_id_capture.staging.records import (
    CaptureAdmission,
    GenerationCutContinuation,
)
from pydantic import ValidationError

from nemo_rl.models.generation.capture_context import (
    decide_capture_input,
    rewrites_history,
)

pytestmark = pytest.mark.nemo_gym

HISTORY = [
    {"role": "user", "content": "original question"},
    {"role": "assistant", "content": "<think>private work</think>answer"},
]
OBSERVATION = {"role": "user", "content": "next observation"}


def candidate(items=None, **overrides):
    values = dict(
        capture_key="attempt",
        model_call_id="next",
        mode="candidate",
        requires_empty_tool_content_equivalence=False,
        parent_call_id="previous",
        prev_len=3,
        required_prefix_token_ids=[10, 11, 2],
        parent_chain_hash="a" * 64,
        candidate_replay=summarize_replay(
            replay_context(HISTORY, render_digest="b" * 64)
        ),
        request_replay=replay_context(
            HISTORY + [OBSERVATION] if items is None else items, render_digest="b" * 64
        ),
    )
    values.update(overrides)
    return CaptureAdmission(**values)


SUBAGENT_TASK = [
    {"role": "system", "content": "subagent instructions"},
    {"role": "user", "content": "delegated task"},
]


@pytest.mark.parametrize(
    "items,root_reason,expected",
    [
        # Rewritten history: assistant output that matches no captured call.
        (HISTORY + [OBSERVATION], "no_prefix_match", True),
        (HISTORY + [OBSERVATION], "non_user_suffix", True),
        (HISTORY + [OBSERVATION], "ambiguous_candidate", True),
        # A subagent's first call and the rollout's first call are kept.
        (SUBAGENT_TASK, "no_prefix_match", False),
        (HISTORY + [OBSERVATION], "first_call", False),
        (HISTORY + [OBSERVATION], None, False),
    ],
)
def test_rewritten_history_is_a_later_root_with_assistant_output(
    items, root_reason, expected
):
    admission = CaptureAdmission(
        capture_key="a",
        model_call_id="b",
        mode="text",
        request_replay=replay_context(items, render_digest="b" * 64),
        root_reason=root_reason,
    )
    assert rewrites_history(admission) is expected
    assert decide_capture_input(admission, messages=items).rewritten_history is expected


def test_candidates_and_plain_admissions_do_not_rewrite_history():
    assert not rewrites_history(None)
    assert not rewrites_history(candidate())
    assert not rewrites_history(
        CaptureAdmission(capture_key="a", model_call_id="c", mode="text")
    )


def test_compatible_request_preserves_prefix_and_links_delta_capture():
    decision = decide_capture_input(candidate(), messages=HISTORY + [OBSERVATION])
    assert decision.storage is decision.serving
    assert decision.storage.mode == "token_in"
    assert decision.storage.prev_len == 3
    assert decision.serving.parent_call_id == "previous"
    assert decision.serving.required_prefix_token_ids == [10, 11, 2]
    assert decision.verify_retained_media
    assert not decision.rewritten_history


def test_an_unproven_response_boundary_roots_a_new_segment():
    decision = decide_capture_input(
        candidate(), messages=HISTORY + [OBSERVATION, HISTORY[-1]]
    )
    assert decision.storage.mode == "text"
    assert decision.serving is None


CUT = GenerationCutContinuation(
    source_capture_key="attempt-before-restore",
    source_model_call_id="next-before-restore",
    staging_keys=("active/checkpoint-1/0",),
    prefix_token_count=4,
    prefix_digest="c" * 64,
    effective_output_limit=128,
)


@pytest.mark.parametrize(
    ("messages", "mode"),
    [
        (HISTORY + [OBSERVATION], "token_in"),
        # An unproven response boundary roots a new segment.
        (HISTORY + [OBSERVATION, HISTORY[-1]], "text"),
    ],
)
def test_a_restored_cut_reaches_the_served_admission(messages, mode):
    decision = decide_capture_input(candidate(generation_cut=CUT), messages=messages)

    assert decision.storage.mode == mode
    # The worker resumes the call only from the admission it serves.
    assert decision.serving is decision.storage
    assert decision.storage.generation_cut == CUT


def test_a_restored_cut_on_a_text_root_is_served():
    # Forest training's first call: a text root that Gym replays from its
    # source history, where long cuts usually land.
    admission = CaptureAdmission(
        capture_key="attempt",
        model_call_id="first",
        mode="text",
        request_replay=replay_context(HISTORY, render_digest="b" * 64),
        generation_cut=CUT,
    )
    decision = decide_capture_input(admission, messages=HISTORY)

    assert decision.storage.mode == "text"
    assert decision.serving is decision.storage
    assert decision.storage.generation_cut == CUT


def test_ordinary_admission_is_unchanged():
    admission = CaptureAdmission(capture_key="a", model_call_id="c", mode="text")
    decision = decide_capture_input(admission, messages=[])
    assert decision.storage is admission
    assert decision.serving is admission
    assert not decision.verify_retained_media


def test_previous_array_format_and_unknown_normalization_fail_closed():
    with pytest.raises(ValidationError):
        candidate(candidate_replay=replay_context(HISTORY).model_dump())
    summary = summarize_replay(replay_context(HISTORY)).model_dump()
    summary["normalization_version"] = 2
    with pytest.raises(ValidationError):
        candidate(candidate_replay=summary)


def tool_history(content=None):
    return [
        HISTORY[0],
        {
            "role": "assistant",
            "content": content,
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "check", "arguments": '{"x":1}'},
                }
            ],
        },
    ]


@pytest.mark.parametrize("before,after", [(None, ""), ("", None)])
@pytest.mark.parametrize("qualified", [False, True])
def test_empty_tool_content_needs_renderer_proof(before, after, qualified):
    items = tool_history(after) + [OBSERVATION]
    admission = candidate(
        items,
        requires_empty_tool_content_equivalence=True,
        candidate_replay=summarize_replay(
            replay_context(tool_history(before), render_digest="b" * 64)
        ),
    )
    decision = decide_capture_input(
        admission, messages=items, allow_empty_tool_content=qualified
    )
    assert decision.storage.mode == ("token_in" if qualified else "text")
    if qualified:
        assert decision.serving.required_prefix_token_ids == [10, 11, 2]
        assert decision.storage.parent_call_id == "previous"


@pytest.mark.parametrize("proof", [None, "false", 0])
def test_missing_or_nonboolean_source_proof_fails_closed(proof):
    with pytest.raises(ValidationError):
        candidate(requires_empty_tool_content_equivalence=proof)


def test_candidate_requires_parent_and_root_cannot_carry_candidate_proof():
    with pytest.raises(ValidationError):
        candidate(
            parent_call_id=None,
            prev_len=0,
            required_prefix_token_ids=[],
            parent_chain_hash=None,
        )
    with pytest.raises(ValidationError):
        CaptureAdmission(
            capture_key="a",
            model_call_id="b",
            mode="text",
            requires_empty_tool_content_equivalence=False,
        )


def test_managed_root_preserves_media_verification_without_serving_prefix():
    admission = CaptureAdmission(
        capture_key="a",
        model_call_id="b",
        mode="text",
        request_replay=replay_context(HISTORY, render_digest="b" * 64),
    )
    decision = decide_capture_input(admission, messages=HISTORY)
    assert decision.serving is None
    assert decision.storage.mode == "text"
    assert decision.storage.parent_call_id is None
    assert decision.verify_retained_media
    with pytest.raises(ValueError, match="Missing current"):
        decide_capture_input(
            admission.model_copy(update={"request_replay": replay_context(HISTORY)}),
            messages=HISTORY,
        )


def test_exact_source_match_does_not_require_renderer_equivalence():
    items = tool_history(None) + [OBSERVATION]
    admission = candidate(
        items,
        candidate_replay=summarize_replay(
            replay_context(tool_history(None), render_digest="b" * 64)
        ),
    )
    assert (
        decide_capture_input(
            admission, messages=items, allow_empty_tool_content=False
        ).storage.mode
        == "token_in"
    )


@pytest.mark.parametrize("root_cause", ["source", "options", "boundary"])
def test_paired_root_append_root_append_keeps_exact_tokens(
    monkeypatch, tmp_path, root_cause
):
    from responses_api_models.vllm_model.tests import test_framework_context as gym

    from nemo_rl.data_plane.tq_token_sink import TQTokenSink, TQTokenSource
    from tests.unit.experience.test_logical_owner_finalization import (
        PublicationDataPlane,
    )

    plane = PublicationDataPlane()
    source = TQTokenSource(plane, staging_partition="staged")
    fetches = []
    decisions = []

    def fetch(keys):
        fetches.append(list(keys))
        return source.fetch_prefix_chains(keys).expanded

    def decide(admission, *, messages):
        if root_cause == "boundary" and len(decisions) == 2:
            messages = messages + [
                {"role": "assistant", "content": "conversion moved the cut"}
            ]
        result = decide_capture_input(admission, messages=messages)
        decisions.append(result)
        return result

    harness = gym.make_capture_harness(
        monkeypatch,
        tmp_path,
        sink=TQTokenSink(plane, staging_partition="staged"),
        fetch_prefix=fetch,
        root_prompt=[10, 11],
        decide_input=decide,
    )
    items = [{"role": "user", "content": "task"}]
    for turn in range(4):
        if turn == 2:
            if root_cause == "source":
                items = [{"role": "user", "content": "summary"}]
            elif root_cause == "options":
                harness.model.config.model = "changed-model"
        response = gym.assert_clean(harness.post("attempt", items))
        items += response["output"] + [{"role": "user", "content": "next"}]
    manifest = harness.manifest("attempt")
    records = manifest.records
    assert not manifest.failures and not manifest.pending_call_ids
    assert [r.parent_call_id for r in records] == [
        None,
        records[0].model_call_id,
        None,
        records[2].model_call_id,
    ]
    assert [r.prev_len for r in records] == [0, 3, 0, 3]
    assert [r.cum_len for r in records] == [3, 6, 3, 6]
    assert all(r.replay and r.replay.render_digest for r in records)
    # Direct roots and worker downgrades never fetch a discarded parent prefix.
    assert fetches == [[records[0].staging_key], [records[2].staging_key]]
    assert all(d.verify_retained_media for d in decisions)
    assert source.fetch_prefix_chains(
        [r.staging_key for r in records[:2]]
    ).expanded == [
        10,
        11,
        1001,
        20,
        21,
        1002,
    ]
    assert source.fetch_prefix_chains(
        [r.staging_key for r in records[2:]]
    ).expanded == [
        10,
        11,
        1003,
        40,
        41,
        1004,
    ]
    assert harness.worker_calls[2][0].mode == (
        "candidate" if root_cause == "boundary" else "text"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "root_reason,expected",
    [(None, False), ("first_call", False), ("no_prefix_match", True)],
)
async def test_worker_managed_root_clears_untrusted_prefix_and_keeps_media_check(
    monkeypatch,
    root_reason,
    expected,
):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from nemo_rl.models.generation.vllm.vllm_worker_async import (
        VllmAsyncGenerationWorkerImpl,
    )
    from tests.unit.models.generation.test_vllm_chat_template_wiring import (
        _build_server,
        _OnlineRenderer,
    )

    renderer = _build_server(monkeypatch, {})[0][0]
    renderer.renderer = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=2))
    renderer.model_config = SimpleNamespace(max_model_len=4096)
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl, "token_capture", object(), raising=False
    )
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl, "_capture_media", True, raising=False
    )
    capture_media = MagicMock(return_value=None)
    begin = MagicMock()
    fetch = MagicMock(side_effect=AssertionError("root must not fetch a prefix"))
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl, "_capture_request_media", capture_media
    )
    monkeypatch.setattr(VllmAsyncGenerationWorkerImpl, "_begin_request_capture", begin)
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl, "_resolve_admission_prefix", fetch
    )
    prompt = {"prompt_token_ids": [10, 11]}

    async def render(self, **kwargs):
        assert kwargs["skip_mm_cache"]
        return HISTORY, [prompt]

    monkeypatch.setattr(_OnlineRenderer, "preprocess_chat", render, raising=False)
    admission = CaptureAdmission(
        capture_key="a",
        model_call_id="b",
        mode="text",
        request_replay=replay_context(HISTORY, render_digest="b" * 64),
        root_reason=root_reason,
    )
    request = SimpleNamespace(
        ng_capture=admission.model_dump(), required_prefix_token_ids=[999]
    )
    result = await renderer.preprocess_chat(request, HISTORY, None, "string", {})
    assert request.required_prefix_token_ids is None
    assert result[1][0] is prompt
    fetch.assert_not_called()
    capture_media.assert_called_once()
    assert capture_media.call_args.kwargs["verify_retained_media"] is True
    assert capture_media.call_args.kwargs["admission"].mode == "text"
    begin.assert_called_once()
    assert begin.call_args.args[1] == [10, 11]
    assert begin.call_args.kwargs["rewritten_history"] is expected


@pytest.mark.parametrize("stable", [False, True])
@pytest.mark.parametrize("cut", [None, CUT])
def test_system_suffix_requires_rendered_prefix_proof(
    stable: bool, cut: GenerationCutContinuation | None
) -> None:
    messages = HISTORY + [{"role": "system", "content": "remaining budget: 100"}]
    decision = decide_capture_input(
        candidate(messages, generation_cut=cut),
        messages=messages,
        rendered_prefix_is_stable=stable,
    )
    assert decision.storage.mode == ("token_in" if stable else "text")
    assert decision.rewritten_history is not stable
    assert decision.storage.generation_cut == cut
    assert (decision.serving is not None) == (stable or cut is not None)
    if stable:
        assert decision.storage.parent_call_id == "previous"
    else:
        assert decision.storage.parent_call_id is None


def test_system_suffix_without_worker_proof_roots_safely() -> None:
    messages = HISTORY + [{"role": "system", "content": "remaining budget: 100"}]
    decision = decide_capture_input(candidate(messages), messages=messages)
    assert decision.storage.mode == "text"
    assert decision.serving is None
