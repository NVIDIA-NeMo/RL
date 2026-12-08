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

"""Unit tests for SDPO teacher-input construction helpers.

Focuses on the env-feedback teacher path added for the LCBv6 recipe — in
particular the helper that extracts the environment's textual feedback from
a rollout message log.
"""

from __future__ import annotations

import torch
from sdpo.algorithms.sdpo import (
    _aggregate_loss_metrics,
    _extract_environment_output,
    align_teacher_topk,
    build_sdpo_teacher_data,
    compute_teacher_targets,
    project_student_topk_to_teacher,
)


def test_extract_environment_output_picks_last_env_message():
    msg_log = [
        {"role": "user", "content": "solve this"},
        {"role": "assistant", "content": "```python\nprint(0)\n```"},
        {"role": "environment", "content": "Test 1/3 wrong answer\nEXPECTED: 42"},
    ]
    assert _extract_environment_output(msg_log) == (
        "Test 1/3 wrong answer\nEXPECTED: 42"
    )


def test_extract_environment_output_returns_none_when_missing():
    msg_log = [
        {"role": "user", "content": "solve this"},
        {"role": "assistant", "content": "```python\nprint(0)\n```"},
    ]
    assert _extract_environment_output(msg_log) is None


def test_extract_environment_output_returns_none_when_env_empty():
    msg_log = [
        {"role": "user", "content": "solve this"},
        {"role": "assistant", "content": "..."},
        {"role": "environment", "content": ""},
    ]
    assert _extract_environment_output(msg_log) is None


def test_extract_environment_output_picks_most_recent_env_turn():
    msg_log = [
        {"role": "user", "content": "solve this"},
        {"role": "assistant", "content": "v1"},
        {"role": "environment", "content": "first error"},
        {"role": "assistant", "content": "v2"},
        {"role": "environment", "content": "second error"},
    ]
    assert _extract_environment_output(msg_log) == "second error"


class _StubTokenizer:
    """Minimal tokenizer for build_sdpo_teacher_data unit tests.

    `apply_chat_template` returns deterministic token ids derived from the
    concatenated message contents; it also captures the last rendered
    teacher messages so tests can assert which template was used.
    """

    pad_token_id = 0

    def __init__(self) -> None:
        self.last_rendered: list[dict[str, str]] | None = None

    def apply_chat_template(
        self,
        messages,
        tokenize=True,
        add_generation_prompt=False,
        return_tensors=None,
        return_dict=False,
        truncation=False,
        max_length=None,
        padding=False,
    ):
        self.last_rendered = [dict(m) for m in messages]
        text = "\n".join(m.get("content", "") for m in messages)
        ids = torch.tensor([ord(c) % 50000 + 1 for c in text], dtype=torch.long)
        if max_length is not None and truncation:
            ids = ids[:max_length]
        if return_dict:
            return {"input_ids": ids.unsqueeze(0)}
        return ids.unsqueeze(0)


def _make_msg_log(prompt: str, response: str, env_feedback: str | None = None):
    response_tokens = torch.tensor(
        [ord(c) % 50000 + 1 for c in response], dtype=torch.long
    )
    user_tokens = torch.tensor([ord(c) % 50000 + 1 for c in prompt], dtype=torch.long)
    log = [
        {"role": "user", "content": prompt, "token_ids": user_tokens},
        {"role": "assistant", "content": response, "token_ids": response_tokens},
    ]
    if env_feedback is not None:
        env_tokens = torch.tensor(
            [ord(c) % 50000 + 1 for c in env_feedback], dtype=torch.long
        )
        log.append(
            {"role": "environment", "content": env_feedback, "token_ids": env_tokens}
        )
    return log


def test_combined_mode_signals_both_successes_and_failures():
    """Paper Table 2: combined mode distills on every rollout in a group.

    Group of 4: 2 successes + 2 failures. With at least one peer success,
    all 4 should get a teacher signal.
    """
    msg_logs = [
        _make_msg_log("solve this", "good code 1"),  # success
        _make_msg_log("solve this", "wrong code 1", env_feedback="wrong answer: X"),
        _make_msg_log("solve this", "good code 2"),  # success
        _make_msg_log("solve this", "wrong code 2", env_feedback="runtime error: Y"),
    ]
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0])

    tokenizer = _StubTokenizer()
    _, sdpo_mask = build_sdpo_teacher_data(
        message_logs=msg_logs,
        rewards=rewards,
        num_generations=4,
        tokenizer=tokenizer,
        success_reward_threshold=1.0,
        feedback_source="combined",
    )

    assert sdpo_mask.tolist() == [True, True, True, True]


def test_combined_mode_failed_sample_renders_peer_and_env():
    """Failed sample with a peer success and env feedback uses combined template."""
    msg_logs = [
        _make_msg_log("solve this", "PEER_GOOD"),  # success peer
        _make_msg_log("solve this", "BAD", env_feedback="ENV_ERROR_DETAIL"),  # failed
    ]
    rewards = torch.tensor([1.0, 0.0])

    tokenizer = _StubTokenizer()
    build_sdpo_teacher_data(
        message_logs=msg_logs,
        rewards=rewards,
        num_generations=2,
        tokenizer=tokenizer,
        success_reward_threshold=1.0,
        feedback_source="combined",
    )
    # The last call rendered the teacher for sample index 1 (the failed one).
    rendered = tokenizer.last_rendered[0]["content"]
    assert "PEER_GOOD" in rendered
    assert "ENV_ERROR_DETAIL" in rendered
    assert "Correct solution" in rendered
    assert "unsuccessful earlier attempt" in rendered


def test_combined_mode_falls_back_to_env_only_when_no_peer():
    """No successful peer + env feedback present -> falls back to env-only."""
    msg_logs = [
        _make_msg_log("solve this", "BAD1", env_feedback="ERR1"),
        _make_msg_log("solve this", "BAD2", env_feedback="ERR2"),
    ]
    rewards = torch.tensor([0.0, 0.0])

    tokenizer = _StubTokenizer()
    _, sdpo_mask = build_sdpo_teacher_data(
        message_logs=msg_logs,
        rewards=rewards,
        num_generations=2,
        tokenizer=tokenizer,
        success_reward_threshold=1.0,
        feedback_source="combined",
    )

    # Both failed samples should still get an env-only teacher signal.
    assert sdpo_mask.tolist() == [True, True]
    rendered = tokenizer.last_rendered[0]["content"]
    assert "ERR2" in rendered
    assert "Correct solution" not in rendered  # no peer demo available


def test_only_success_in_group_gets_no_teacher_by_default():
    """A rollout is not shown its own response (reference dont_reprompt_on_self_success)."""
    msg_logs = [
        _make_msg_log("solve this", "ONLY_GOOD"),
        _make_msg_log("solve this", "BAD", env_feedback="ERR"),
    ]
    rewards = torch.tensor([1.0, 0.0])

    _, sdpo_mask = build_sdpo_teacher_data(
        message_logs=msg_logs,
        rewards=rewards,
        num_generations=2,
        tokenizer=_StubTokenizer(),
        success_reward_threshold=1.0,
        feedback_source="combined",
    )
    assert sdpo_mask.tolist() == [False, True]

    _, sdpo_mask = build_sdpo_teacher_data(
        message_logs=msg_logs,
        rewards=rewards,
        num_generations=2,
        tokenizer=_StubTokenizer(),
        success_reward_threshold=1.0,
        feedback_source="combined",
        dont_reprompt_on_self_success=False,
    )
    assert sdpo_mask.tolist() == [True, True]


def test_success_gets_another_rollouts_response_as_demo():
    msg_logs = [
        _make_msg_log("solve this", "GOOD_A"),
        _make_msg_log("solve this", "GOOD_B"),
    ]
    rewards = torch.tensor([1.0, 1.0])

    tokenizer = _StubTokenizer()
    build_sdpo_teacher_data(
        message_logs=msg_logs,
        rewards=rewards,
        num_generations=2,
        tokenizer=tokenizer,
        success_reward_threshold=1.0,
        feedback_source="peer_rollout",
    )
    # The last rendered teacher is for sample 1: it sees sample 0's response.
    rendered = tokenizer.last_rendered[0]["content"]
    assert "GOOD_A" in rendered
    assert "GOOD_B" not in rendered


def test_env_feedback_only_without_solution():
    """Failed rollout with a successful peer: solution alone, no env output."""
    msg_logs = [
        _make_msg_log("solve this", "PEER_GOOD"),
        _make_msg_log("solve this", "BAD", env_feedback="ENV_ERROR_DETAIL"),
    ]
    rewards = torch.tensor([1.0, 0.0])

    tokenizer = _StubTokenizer()
    build_sdpo_teacher_data(
        message_logs=msg_logs,
        rewards=rewards,
        num_generations=2,
        tokenizer=tokenizer,
        success_reward_threshold=1.0,
        feedback_source="combined",
        env_feedback_only_without_solution=True,
    )
    rendered = tokenizer.last_rendered[0]["content"]
    assert "PEER_GOOD" in rendered
    assert "ENV_ERROR_DETAIL" not in rendered

    # No solution in the group: the env output is still used.
    tokenizer = _StubTokenizer()
    _, sdpo_mask = build_sdpo_teacher_data(
        message_logs=[
            _make_msg_log("solve this", "BAD1", env_feedback="ERR1"),
            _make_msg_log("solve this", "BAD2", env_feedback="ERR2"),
        ],
        rewards=torch.tensor([0.0, 0.0]),
        num_generations=2,
        tokenizer=tokenizer,
        success_reward_threshold=1.0,
        feedback_source="combined",
        env_feedback_only_without_solution=True,
    )
    assert sdpo_mask.tolist() == [True, True]
    assert "ERR2" in tokenizer.last_rendered[0]["content"]


def test_env_feedback_mode_skips_successes():
    """Regression: env_feedback mode only signals on failures."""
    msg_logs = [
        _make_msg_log("solve this", "GOOD"),  # success
        _make_msg_log("solve this", "BAD", env_feedback="ERR"),  # failure
    ]
    rewards = torch.tensor([1.0, 0.0])

    tokenizer = _StubTokenizer()
    _, sdpo_mask = build_sdpo_teacher_data(
        message_logs=msg_logs,
        rewards=rewards,
        num_generations=2,
        tokenizer=tokenizer,
        success_reward_threshold=1.0,
        feedback_source="env_feedback",
    )
    assert sdpo_mask.tolist() == [False, True]


# ── align_teacher_topk: off-by-one regression ────────────────────────────────


class _ChatMLStubTokenizer:
    """Stub with a ChatML-like text template, for pre-rendered prompt tests.

    One character is one token, so decoding the teacher prompt is trivial.
    """

    pad_token_id = 0
    _SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"

    def __init__(self) -> None:
        self.chat_template_calls = 0

    def render(self, messages) -> str:
        out = ""
        for m in messages:
            out += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        return out + "<|im_start|>assistant\n"

    def apply_chat_template(
        self,
        messages,
        tokenize=True,
        add_generation_prompt=False,
        return_tensors=None,
        return_dict=False,
        truncation=False,
        max_length=None,
        padding=False,
    ):
        self.chat_template_calls += 1
        text = self.render(messages)
        if not tokenize:
            return text
        ids = torch.tensor([ord(c) for c in text], dtype=torch.long)
        if max_length is not None and truncation:
            ids = ids[:max_length]
        return {"input_ids": ids.unsqueeze(0)} if return_dict else ids.unsqueeze(0)

    def __call__(
        self,
        text,
        return_tensors=None,
        add_special_tokens=True,
        truncation=False,
        max_length=None,
    ):
        ids = torch.tensor([ord(c) for c in text], dtype=torch.long)
        if max_length is not None and truncation:
            ids = ids[:max_length]
        return {"input_ids": ids.unsqueeze(0)}


def _teacher_prompt_text(teacher_data, row: int) -> str:
    # prompt tokens precede the response tokens (token_mask == 1)
    ids = teacher_data["input_ids"][row]
    first_resp = int((teacher_data["token_mask"][row] == 1).nonzero()[0].item())
    return "".join(chr(int(t)) for t in ids[:first_resp])


def test_pre_rendered_prompt_is_not_chat_templated_twice():
    # math_hf_data_processor stores the rendered chat template (system prompt
    # and generation prompt included) as the user turn's content.
    tok = _ChatMLStubTokenizer()
    rendered = tok.render(
        [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "What is 2+2?"},
        ]
    )
    logs = [
        _make_msg_log(rendered, "five"),
        _make_msg_log(rendered, "four"),
    ]
    rewards = torch.tensor([0.0, 1.0])

    teacher_data, sdpo_mask = build_sdpo_teacher_data(
        message_logs=logs,
        rewards=rewards,
        num_generations=2,
        tokenizer=tok,
        success_reward_threshold=1.0,
        reprompt_template="{prompt}\n\nCorrect solution:\n\n{solution}",
    )

    # The failed rollout gets the peer's solution; the only success gets no
    # teacher (it is not shown its own response).
    assert sdpo_mask.tolist() == [True, False]
    expected = (
        "<|im_start|>system\nbe brief<|im_end|>\n"
        "<|im_start|>user\nWhat is 2+2?\n\nCorrect solution:\n\nfour<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    assert _teacher_prompt_text(teacher_data, 0) == expected
    # exactly one user turn and one assistant header: no nested chat markers
    assert expected.count("<|im_start|>user") == 1
    assert expected.count("<|im_start|>assistant") == 1


def test_raw_prompt_still_goes_through_chat_template():
    # livecodebench_processor stores the raw problem text as content.
    tok = _ChatMLStubTokenizer()
    logs = [
        _make_msg_log("What is 2+2?", "five"),
        _make_msg_log("What is 2+2?", "four"),
    ]
    teacher_data, sdpo_mask = build_sdpo_teacher_data(
        message_logs=logs,
        rewards=torch.tensor([0.0, 1.0]),
        num_generations=2,
        tokenizer=tok,
        success_reward_threshold=1.0,
        reprompt_template="{prompt}\n\nCorrect solution:\n\n{solution}",
    )
    assert sdpo_mask.tolist() == [True, False]
    assert _teacher_prompt_text(teacher_data, 0) == (
        "<|im_start|>user\nWhat is 2+2?\n\nCorrect solution:\n\nfour<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def test_pre_rendered_prompt_requires_template_to_start_with_prompt():
    import pytest

    tok = _ChatMLStubTokenizer()
    rendered = tok.render([{"role": "user", "content": "What is 2+2?"}])
    logs = [_make_msg_log(rendered, "five"), _make_msg_log(rendered, "four")]
    with pytest.raises(ValueError, match="already chat-templated"):
        build_sdpo_teacher_data(
            message_logs=logs,
            rewards=torch.tensor([0.0, 1.0]),
            num_generations=2,
            tokenizer=tok,
            success_reward_threshold=1.0,
            reprompt_template="Solution: {solution}\n\n{prompt}",
        )


def test_align_teacher_topk_writes_at_predicting_logit_positions():
    """Teacher signal must land at the logit positions whose predictions are
    response tokens — NOT at the response token positions themselves.

    Causal LM: logits at position p predict token at p+1. So the prediction of
    the j-th response token (at position resp_start+j) is produced by logits
    at position resp_start+j-1. The loss masks via ``token_mask[:, 1:]`` which
    activates positions [resp_start-1, resp_end-2]; teacher signal must align
    there.

    Sequences:
        student_token_mask: [0, 0, 0, 1, 1, 1, 0]    response @ [3,4,5]
        teacher_token_mask: [0, 0, 0, 0, 0, 1, 1, 1, 0]   response @ [5,6,7]
    Expected:
        aligned_logits[2] = teacher_topk_logits[4]   (predicts response[0])
        aligned_logits[3] = teacher_topk_logits[5]   (predicts response[1])
        aligned_logits[4] = teacher_topk_logits[6]   (predicts response[2])
        aligned_logits[5] = 0   (would predict past response — wasted)
    """
    K = 4
    student_seq_len = 7
    teacher_seq_len = 9

    teacher_topk_logits = (
        torch.arange(teacher_seq_len * K, dtype=torch.float32).reshape(
            1, teacher_seq_len, K
        )
        + 1.0
    )  # non-zero, distinguishable per position
    teacher_topk_indices = teacher_topk_logits.long()

    student_token_mask = torch.tensor([[0, 0, 0, 1, 1, 1, 0]], dtype=torch.long)
    teacher_token_mask = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 0]], dtype=torch.long)

    aligned_logits, aligned_indices = align_teacher_topk(
        teacher_topk_logits=teacher_topk_logits,
        teacher_topk_indices=teacher_topk_indices,
        teacher_token_mask=teacher_token_mask,
        student_seq_len=student_seq_len,
        student_token_mask=student_token_mask,
    )

    # Pre-response positions (last prompt token): teacher signal lands here.
    assert torch.equal(aligned_logits[0, 2], teacher_topk_logits[0, 4]), (
        "First response token's prediction (student pos 2) must align to "
        "teacher's last-prompt logits (teacher pos 4)"
    )
    assert torch.equal(aligned_logits[0, 3], teacher_topk_logits[0, 5])
    assert torch.equal(aligned_logits[0, 4], teacher_topk_logits[0, 6])

    # Position 5 in student is the last response token — its prediction (of
    # what comes AFTER response) is not used in the loss (masked out by
    # shifted_mask), so we don't write there.
    assert torch.all(aligned_logits[0, 5] == 0), (
        "Last response token position should not be filled (predicts past response)"
    )
    # Prompt positions before the prediction position also stay zero.
    assert torch.all(aligned_logits[0, 0] == 0)
    assert torch.all(aligned_logits[0, 1] == 0)
    # Indices should match the same alignment.
    assert torch.equal(aligned_indices[0, 2], teacher_topk_indices[0, 4])
    assert torch.equal(aligned_indices[0, 3], teacher_topk_indices[0, 5])
    assert torch.equal(aligned_indices[0, 4], teacher_topk_indices[0, 6])


def test_align_teacher_topk_first_response_token_signal_nonzero():
    """Regression for the original bug: aligned_logits at the FIRST response
    token's prediction position must NOT be zero.

    This is the position the loss includes via shifted_mask=1 but the previous
    implementation left as zero (because it wrote at student_resp_pos rather
    than student_resp_pos - 1)."""
    K = 4
    student_seq_len = 6
    teacher_seq_len = 8

    teacher_topk_logits = torch.randn(1, teacher_seq_len, K)
    teacher_topk_indices = torch.randint(0, 100, (1, teacher_seq_len, K))

    student_token_mask = torch.tensor([[0, 0, 1, 1, 1, 0]], dtype=torch.long)
    teacher_token_mask = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 0]], dtype=torch.long)

    aligned_logits, _ = align_teacher_topk(
        teacher_topk_logits=teacher_topk_logits,
        teacher_topk_indices=teacher_topk_indices,
        teacher_token_mask=teacher_token_mask,
        student_seq_len=student_seq_len,
        student_token_mask=student_token_mask,
    )

    # student_resp_pos[0] = 2; predicting position is 2-1 = 1.
    # Before fix: aligned_logits[0, 1] = 0 (BUG).
    # After fix:  aligned_logits[0, 1] = teacher_topk_logits[0, 3] (≠ 0 in general).
    assert not torch.all(aligned_logits[0, 1] == 0), (
        "First response token's prediction position must be filled with teacher signal"
    )


# ── project_student_topk_to_teacher: student-selected indices (paper §2.2) ───


def test_project_student_topk_writes_at_teacher_prediction_positions():
    """Student top-k indices must land at the TEACHER logit positions whose
    predictions are the paired response tokens — the exact inverse of
    align_teacher_topk's mapping.

    Sequences (same as the align test):
        student_token_mask: [0, 0, 0, 1, 1, 1, 0]          response @ [3,4,5]
        teacher_token_mask: [0, 0, 0, 0, 0, 1, 1, 1, 0]    response @ [5,6,7]
    Expected:
        gather[4] = student_topk_indices[2]   (both predict response[0])
        gather[5] = student_topk_indices[3]   (both predict response[1])
        gather[6] = student_topk_indices[4]   (both predict response[2])
        everything else = 0
    """
    K = 4
    student_seq_len = 7

    student_topk_indices = (
        torch.arange(student_seq_len * K, dtype=torch.long).reshape(
            1, student_seq_len, K
        )
        + 1
    )  # non-zero, distinguishable per position

    student_token_mask = torch.tensor([[0, 0, 0, 1, 1, 1, 0]], dtype=torch.long)
    teacher_token_mask = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 0]], dtype=torch.long)

    gather = project_student_topk_to_teacher(
        student_topk_indices=student_topk_indices,
        student_token_mask=student_token_mask,
        teacher_token_mask=teacher_token_mask,
    )

    assert gather.shape == (1, teacher_token_mask.shape[1], K)
    assert torch.equal(gather[0, 4], student_topk_indices[0, 2])
    assert torch.equal(gather[0, 5], student_topk_indices[0, 3])
    assert torch.equal(gather[0, 6], student_topk_indices[0, 4])
    filled = torch.tensor([4, 5, 6])
    unfilled = torch.tensor(
        [p for p in range(gather.shape[1]) if p not in filled.tolist()]
    )
    assert torch.all(gather[0, unfilled] == 0), (
        "Non-response-prediction teacher positions must stay index 0"
    )


def test_project_student_topk_roundtrips_through_align():
    """The invariant the loss depends on: after the teacher forward is gathered
    at the projected indices and align_teacher_topk maps the result back to
    student positions, the aligned indices at every loss-active position equal
    the student's own top-k indices there."""
    K = 3
    student_seq_len = 7
    teacher_seq_len = 9

    student_topk_indices = torch.randint(1, 5000, (1, student_seq_len, K))
    student_token_mask = torch.tensor([[0, 0, 0, 1, 1, 1, 0]], dtype=torch.long)
    teacher_token_mask = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 0]], dtype=torch.long)

    gather = project_student_topk_to_teacher(
        student_topk_indices=student_topk_indices,
        student_token_mask=student_token_mask,
        teacher_token_mask=teacher_token_mask,
    )

    # The gather-mode teacher forward returns the gather indices unchanged as
    # its "topk_indices"; feed them straight back through the alignment step.
    _, aligned_indices = align_teacher_topk(
        teacher_topk_logits=torch.zeros(1, teacher_seq_len, K),
        teacher_topk_indices=gather,
        teacher_token_mask=teacher_token_mask,
        student_seq_len=student_seq_len,
        student_token_mask=student_token_mask,
    )

    # Loss-active positions are the response-prediction positions [2, 3, 4].
    for pos in (2, 3, 4):
        assert torch.equal(aligned_indices[0, pos], student_topk_indices[0, pos]), (
            f"Aligned indices at student prediction position {pos} must equal "
            "the student's top-k indices there"
        )


def test_project_student_topk_handles_no_demo_sample():
    """A sample with no response tokens in either frame yields all-zero gather
    indices (the sample is excluded from the loss by sdpo_mask anyway)."""
    K = 2
    student_topk_indices = torch.randint(1, 100, (1, 4, K))
    student_token_mask = torch.zeros(1, 4, dtype=torch.long)
    teacher_token_mask = torch.zeros(1, 6, dtype=torch.long)

    gather = project_student_topk_to_teacher(
        student_topk_indices=student_topk_indices,
        student_token_mask=student_token_mask,
        teacher_token_mask=teacher_token_mask,
    )
    assert torch.all(gather == 0)


def test_project_student_topk_truncates_to_shorter_response():
    """When the teacher response was truncated shorter than the student's
    (max_reprompt_len), only the overlapping prefix is projected."""
    K = 2
    # Student: response @ [2, 3, 4]; teacher: response @ [3, 4] (one shorter).
    student_topk_indices = torch.randint(1, 100, (1, 6, K))
    student_token_mask = torch.tensor([[0, 0, 1, 1, 1, 0]], dtype=torch.long)
    teacher_token_mask = torch.tensor([[0, 0, 0, 1, 1, 0]], dtype=torch.long)

    gather = project_student_topk_to_teacher(
        student_topk_indices=student_topk_indices,
        student_token_mask=student_token_mask,
        teacher_token_mask=teacher_token_mask,
    )

    # n = 2 pairs: teacher pred pos [2, 3] <- student pred pos [1, 2].
    assert torch.equal(gather[0, 2], student_topk_indices[0, 1])
    assert torch.equal(gather[0, 3], student_topk_indices[0, 2])
    assert torch.all(gather[0, [0, 1, 4, 5]] == 0)


def test_teacher_longer_than_max_total_sequence_length_gets_no_signal():
    # The teacher prompt adds the solution, so prompt + response can exceed the
    # policy's max sequence length even when the student rollout fits.
    tok = _ChatMLStubTokenizer()
    logs = [
        _make_msg_log("What is 2+2?", "five"),
        _make_msg_log("What is 2+2?", "four"),
    ]
    student_len = len(logs[0][0]["token_ids"]) + len(logs[0][1]["token_ids"])
    kwargs = dict(
        message_logs=logs,
        rewards=torch.tensor([0.0, 1.0]),
        num_generations=2,
        tokenizer=tok,
        success_reward_threshold=1.0,
        reprompt_template="{prompt}\n\nCorrect solution:\n\n{solution}",
        # Give the successful rollout a teacher too, so both lengths are checked.
        dont_reprompt_on_self_success=False,
    )

    teacher_data, sdpo_mask = build_sdpo_teacher_data(
        **kwargs, max_total_sequence_length=student_len
    )
    assert sdpo_mask.tolist() == [False, False]
    assert teacher_data["teacher_too_long"].tolist() == [True, True]
    # No teacher: the sequence is the student's own rollout, so it still fits.
    assert int(teacher_data["input_lengths"][0]) == student_len

    teacher_data, sdpo_mask = build_sdpo_teacher_data(
        **kwargs, max_total_sequence_length=10_000
    )
    assert sdpo_mask.tolist() == [True, True]
    assert teacher_data["teacher_too_long"].tolist() == [False, False]


def test_aggregate_loss_metrics_divides_token_averages():
    # Two global batches (num_global_batches=2), each the sum of 8 microbatch
    # metrics already divided by 2: a per-token ratio of 1.0 over 100 tokens
    # per microbatch, and a loss share summing to 0.3 per global batch.
    mb = {
        "sdpo/rollout_is_ratio_mean/num": [8 * 100 * 1.0 / 2] * 2,
        "sdpo/rollout_is_ratio_mean/den": [8 * 100 / 2] * 2,
        "hybrid/loss_sdpo": [0.3 / 2] * 2,
        "loss": [0.3 / 2] * 2,  # handled by the caller, not here
    }
    out = _aggregate_loss_metrics(mb)
    assert out["sdpo/rollout_is_ratio_mean"] == 1.0
    assert abs(out["hybrid/loss_sdpo"] - 0.3) < 1e-12
    assert "loss" not in out and "sdpo/rollout_is_ratio_mean/den" not in out


# ── compute_teacher_targets: which forwards run, and what they are given ─────


class _RecordingPolicy:
    """Policy stub with fixed student, teacher and reference logits."""

    def __init__(self, student_logits, teacher_logits, reference_logits):
        self.student_logits = student_logits
        self.teacher_logits = teacher_logits
        self.reference_logits = reference_logits
        self.calls = []

    def get_topk_logits(self, data, k, timer=None):
        is_student = data["input_ids"].shape[1] == self.student_logits.shape[1]
        self.calls.append("student_topk" if is_student else "teacher_topk")
        logits = self.student_logits if is_student else self.teacher_logits
        values, indices = torch.topk(logits, k, dim=-1)
        return {"topk_logits": values, "topk_indices": indices}

    def _at_indices(self, name, logits, indices, return_logsumexp):
        self.calls.append((name, return_logsumexp))
        out = {"logits": torch.gather(logits, -1, indices)}
        if return_logsumexp:
            out["logsumexp"] = torch.logsumexp(logits, dim=-1)
        return out

    def get_logits_at_indices(self, data, indices, timer=None, return_logsumexp=False):
        return self._at_indices(
            "teacher_at_indices", self.teacher_logits, indices, return_logsumexp
        )

    def get_reference_policy_logits_at_indices(
        self, data, indices, timer=None, return_logsumexp=False
    ):
        return self._at_indices(
            "reference_at_indices", self.reference_logits, indices, return_logsumexp
        )


def _teacher_target_fixture():
    """One sample: student response at [3, 4, 5], teacher response at [5, 6, 7]."""
    from nemo_rl.distributed.batched_data_dict import BatchedDataDict

    torch.manual_seed(0)
    V = 12
    student_mask = torch.tensor([[0, 0, 0, 1, 1, 1, 0]])
    teacher_mask = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 0]])
    train_data = BatchedDataDict(
        {
            "input_ids": torch.zeros(1, 7, dtype=torch.long),
            "input_lengths": torch.tensor([7]),
            "token_mask": student_mask,
        }
    )
    teacher_data = BatchedDataDict(
        {
            "input_ids": torch.zeros(1, 9, dtype=torch.long),
            "input_lengths": torch.tensor([9]),
            "token_mask": teacher_mask,
        }
    )
    policy = _RecordingPolicy(
        student_logits=torch.randn(1, 7, V),
        teacher_logits=torch.randn(1, 9, V),
        reference_logits=torch.randn(1, 9, V),
    )
    return policy, train_data, teacher_data


def _targets(policy, train_data, teacher_data, **overrides):
    from nemo_rl.utils.timer import Timer

    kwargs = {
        "topk_source": "student",
        "topk_logits_k": 3,
        "tail_buckets": True,
        "teacher_regularization": "none",
        "teacher_mix_coef": 0.01,
        "timer": Timer(),
    }
    kwargs.update(overrides)
    return compute_teacher_targets(policy, train_data, teacher_data, **kwargs)


def test_teacher_targets_are_teacher_logprobs_at_the_students_topk():
    policy, train_data, teacher_data = _teacher_target_fixture()

    values, indices = _targets(policy, train_data, teacher_data)

    assert policy.calls == ["student_topk", ("teacher_at_indices", True)]
    assert "logit_indices" not in teacher_data
    # Student logit position 2 predicts the first response token; the teacher
    # predicts it at its position 4.
    student_topk = torch.topk(policy.student_logits, 3, dim=-1).indices
    assert torch.equal(indices[0, 2], student_topk[0, 2])
    teacher_logprobs = torch.log_softmax(policy.teacher_logits, dim=-1)
    assert torch.allclose(
        values[0, 2], teacher_logprobs[0, 4, student_topk[0, 2]], atol=1e-6
    )


def test_trust_region_blends_the_reference_at_the_same_ids():
    policy, train_data, teacher_data = _teacher_target_fixture()

    values, indices = _targets(
        policy,
        train_data,
        teacher_data,
        teacher_regularization="trust_region",
        teacher_mix_coef=0.25,
    )

    assert policy.calls == [
        "student_topk",
        ("teacher_at_indices", True),
        ("reference_at_indices", True),
    ]
    ids = indices[0, 2]
    teacher = torch.log_softmax(policy.teacher_logits, dim=-1)[0, 4, ids]
    reference = torch.log_softmax(policy.reference_logits, dim=-1)[0, 4, ids]
    assert torch.allclose(values[0, 2], 0.75 * reference + 0.25 * teacher, atol=1e-6)


def test_legacy_tail_uses_raw_logits_without_logsumexp():
    policy, train_data, teacher_data = _teacher_target_fixture()

    values, indices = _targets(policy, train_data, teacher_data, tail_buckets=False)

    assert policy.calls == ["student_topk", ("teacher_at_indices", False)]
    assert torch.equal(values[0, 2], policy.teacher_logits[0, 4, indices[0, 2]])


def test_teacher_selected_ids_need_a_second_forward_only_for_tail_buckets():
    policy, train_data, teacher_data = _teacher_target_fixture()
    _targets(
        policy, train_data, teacher_data, topk_source="teacher", tail_buckets=False
    )
    assert policy.calls == ["teacher_topk"]

    policy, train_data, teacher_data = _teacher_target_fixture()
    values, indices = _targets(policy, train_data, teacher_data, topk_source="teacher")
    assert policy.calls == ["teacher_topk", ("teacher_at_indices", True)]
    teacher_topk = torch.topk(policy.teacher_logits, 3, dim=-1)
    assert torch.equal(indices[0, 2], teacher_topk.indices[0, 4])
    teacher_logprobs = torch.log_softmax(policy.teacher_logits, dim=-1)
    assert torch.allclose(
        values[0, 2], teacher_logprobs[0, 4, teacher_topk.indices[0, 4]], atol=1e-6
    )
