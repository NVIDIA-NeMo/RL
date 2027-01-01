# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
"""Tests for the shared on-policy prefix splice used by the vLLM/TRT-LLM OpenAI servers."""

import pytest

from nemo_rl.models.generation.openai_server_utils import (
    PrefixSplice,
    ThinkTagIds,
    replace_prefix_tokens,
    splice_prefix_tokens,
    thinking_marker_ids,
)


def test_replace_prefix_tokens_empty_model_prefix_returns_template():
    """Turn 1 has no prior model output; the full template is returned unchanged."""

    class _T:
        eos_token_id = 2

    tokenizer = _T()
    model_prefix_token_ids = []
    template_prefix_token_ids = [9, 2]
    template_token_ids = [9, 2, 33, 44]
    result = replace_prefix_tokens(
        tokenizer=tokenizer,
        model_prefix_token_ids=model_prefix_token_ids,
        template_prefix_token_ids=template_prefix_token_ids,
        template_token_ids=template_token_ids,
        eos_token_id=tokenizer.eos_token_id,
    )
    assert result == template_token_ids


def test_replace_prefix_tokens_missing_eos_in_template_prefix_raises():
    """A template prefix with no EOS has no valid splice boundary and must raise."""

    class _T:
        eos_token_id = 2

        def decode(self, *args, **kwargs):
            pass

    tokenizer = _T()
    model_prefix_token_ids = [7, 2]
    template_prefix_token_ids = [9, 9, 9]
    template_token_ids = [9, 9, 9, 2, 10]
    with pytest.raises(AssertionError):
        replace_prefix_tokens(
            tokenizer=tokenizer,
            model_prefix_token_ids=model_prefix_token_ids,
            template_prefix_token_ids=template_prefix_token_ids,
            template_token_ids=template_token_ids,
            eos_token_id=tokenizer.eos_token_id,
        )


def test_replace_prefix_tokens_without_tokenizer_uses_explicit_eos():
    """Callers that only hold token ids (the Megatron prompt preparer) pass eos_token_id."""
    result = replace_prefix_tokens(
        tokenizer=None,
        model_prefix_token_ids=[100, 2],
        template_prefix_token_ids=[9, 2],
        template_token_ids=[9, 2, 77, 88],
        eos_token_id=2,
    )
    assert result == [100, 2, 77, 88]


@pytest.mark.parametrize(
    ("model_prefix", "template_prefix", "template", "eos_token_id", "expected"),
    [
        pytest.param(
            [100, 2],
            [9, 2],
            [9, 2, 77, 88],
            2,
            PrefixSplice(
                token_ids=[100, 2, 77, 88], model_cut_end=1, template_cut_start=1
            ),
            id="single-eos-id",
        ),
        pytest.param(
            [100, 2],
            [9, 2],
            [9, 2, 77, 88],
            [2, 11],
            PrefixSplice(
                token_ids=[100, 2, 77, 88], model_cut_end=1, template_cut_start=1
            ),
            id="eos-set",
        ),
        pytest.param(
            [100, 11],
            [9, 2],
            [9, 2, 77, 88],
            [2, 11],
            PrefixSplice(
                token_ids=[100, 11, 77, 88], model_cut_end=1, template_cut_start=1
            ),
            id="eos-set-other-member",
        ),
        # A template prefix whose turns end on different EOS ids counts all of them.
        pytest.param(
            [5, 11, 6, 2],
            [5, 11, 7, 2],
            [5, 11, 7, 2, 77],
            [2, 11],
            PrefixSplice(
                token_ids=[5, 11, 6, 2, 77], model_cut_end=3, template_cut_start=3
            ),
            id="eos-set-counts-every-member",
        ),
        # A prefix cut by max_tokens has no EOS to keep; the template's boundary is used.
        pytest.param(
            [100, 101],
            [9, 2],
            [9, 2, 77],
            [2, 11],
            PrefixSplice(
                token_ids=[100, 101, 2, 77], model_cut_end=2, template_cut_start=1
            ),
            id="no-trailing-eos",
        ),
    ],
)
def test_splice_prefix_tokens_without_tokenizer_honors_explicit_eos_ids(
    model_prefix, template_prefix, template, eos_token_id, expected
):
    result = splice_prefix_tokens(
        tokenizer=None,
        model_prefix_token_ids=model_prefix,
        template_prefix_token_ids=template_prefix,
        template_token_ids=template,
        eos_token_id=eos_token_id,
    )
    assert result == expected
    assert result.token_ids[: len(model_prefix)] == model_prefix


def test_replace_prefix_tokens_without_tokenizer_reports_missing_eos_without_decoding():
    """The failure message must not require a tokenizer to decode."""
    with pytest.raises(AssertionError, match="EOS token #1 not found"):
        replace_prefix_tokens(
            tokenizer=None,
            model_prefix_token_ids=[100, 2],
            template_prefix_token_ids=[9, 2],
            template_token_ids=[9, 77],
            eos_token_id=2,
        )


def test_replace_prefix_tokens_uses_last_eos_in_template_prefix():
    """When the prefix contains multiple EOS tokens, the splice cuts at the last one."""

    class _T:
        eos_token_id = 2

    tokenizer = _T()
    model_prefix_token_ids = [100, 2]
    template_prefix_token_ids = [9, 2, 9, 2]
    template_token_ids = [9, 2, 9, 2, 77, 88]
    result = replace_prefix_tokens(
        tokenizer=tokenizer,
        model_prefix_token_ids=model_prefix_token_ids,
        template_prefix_token_ids=template_prefix_token_ids,
        template_token_ids=template_token_ids,
        eos_token_id=tokenizer.eos_token_id,
    )
    assert result == [100, 2, 77, 88]


def test_replace_prefix_tokens_qwen3_think_shift_picks_assistant_eos_not_user_eos():
    """Non-strict-prefix: Qwen3 strips <think> from history when the last message is a
    user turn, so the template's prefix region is shorter and a later user-turn EOS
    lands within the first len(template_prefix) positions. The count-based algorithm
    must cut at the assistant EOS and preserve the intervening user turn.
    """

    class _T:
        eos_token_id = 2

        def decode(self, ids, **kwargs):
            return " ".join(str(i) for i in ids)

    tokenizer = _T()
    model_prefix_token_ids = [11, 12, 99, 99, 99, 55, 2]
    template_prefix_token_ids = [11, 12, 88, 88, 88, 56, 2]
    template_token_ids = [11, 12, 56, 2, 70, 71, 2, 40, 41]

    result = replace_prefix_tokens(
        tokenizer=tokenizer,
        model_prefix_token_ids=model_prefix_token_ids,
        template_prefix_token_ids=template_prefix_token_ids,
        template_token_ids=template_token_ids,
        eos_token_id=tokenizer.eos_token_id,
    )

    assert result == [11, 12, 99, 99, 99, 55, 2, 70, 71, 2, 40, 41]
    assert 70 in result and 71 in result


@pytest.mark.parametrize(
    ("sampled", "rendered", "expected"),
    [
        ([71, 80], [71, 88, 72], [72, 99]),
        # Qwen3 history separates the closing tag from the turn end.
        ([71, 80], [71, 88, 72, 198, 198], [99]),
        ([71, 80, 72], [71, 88, 72], [99]),
        ([71, 80, 72, 99], [71, 88, 72], []),
        ([71, 80, 72, 83], [71, 88, 72, 83], [99]),
        ([71, 80], [71, 88], [99]),
        ([71, 80, 99, 70, 83], [71, 88, 72], [99]),
        ([71, 80, 99, 70, 71, 83], [71, 88, 99, 70, 71, 88, 72], [72, 99]),
    ],
)
def test_thinking_boundary(
    sampled: list[int], rendered: list[int], expected: list[int]
) -> None:
    class Tokenizer:
        def get_added_vocab(self) -> dict[str, int]:
            return {"<|im_start|>": 70, "<think>": 71, "</think>": 72, "<|im_end|>": 99}

    prefix = [70, 42, *sampled]
    history = [70, 42, *rendered, 99]
    suffix = [70, 84, 99, 70, 42, 71]
    splice = splice_prefix_tokens(
        tokenizer=None,
        thinking_markers=thinking_marker_ids(Tokenizer()),
        model_prefix_token_ids=prefix,
        template_prefix_token_ids=history,
        template_token_ids=history + suffix,
        eos_token_id={99, 100},
    )
    assert splice.token_ids == prefix + expected + suffix
    assert splice.model_cut_end - splice.template_cut_start == len(
        splice.token_ids
    ) - len(history + suffix)


@pytest.mark.parametrize("with_tokenizer", [False, True])
def test_no_marker_inference_from_ids_alone(with_tokenizer: bool) -> None:
    class Tokenizer:
        def get_added_vocab(self) -> dict[str, int]:
            return {"<|im_start|>": 10, "<think>": 12, "</think>": 13, "<|im_end|>": 11}

    splice = splice_prefix_tokens(
        tokenizer=Tokenizer() if with_tokenizer else None,
        model_prefix_token_ids=[10, 12, 80],
        template_prefix_token_ids=[10, 12, 80, 13, 11],
        template_token_ids=[10, 12, 80, 13, 11, 10],
        eos_token_id=11,
    )
    assert splice.token_ids == [10, 12, 80, 11, 10]


@pytest.mark.parametrize("separator", [[], [198], [198, 198]])
@pytest.mark.parametrize("history_end", [[72, 99], [99], [72, 100]])
def test_local_and_remote_splices_agree_at_last_history_stop(
    separator: list[int], history_end: list[int]
) -> None:
    class Tokenizer:
        def get_added_vocab(self) -> dict[str, int]:
            return {"<|im_start|>": 70, "<think>": 71, "</think>": 72, "<|im_end|>": 99}

    tokenizer = Tokenizer()
    prefix = [70, 42, 71, 80]
    template = [70, 42, 71, 88, 72, 99, *separator, 70, 83, 99]
    history = [70, 42, 71, 88, *history_end, *separator]

    def splice(local: bool) -> PrefixSplice:
        return splice_prefix_tokens(
            tokenizer=tokenizer if local else None,
            thinking_markers=thinking_marker_ids(tokenizer),
            model_prefix_token_ids=prefix,
            template_prefix_token_ids=history,
            template_token_ids=template,
            eos_token_id={99, 100},
        )

    cut = 4 if history_end == [72, 99] else 5
    assert (
        splice(True) == splice(False) == PrefixSplice(prefix + template[cut:], 4, cut)
    )


def test_thinking_close_uses_backend_stop_without_chatml_tokens() -> None:
    class Tokenizer:
        def get_added_vocab(self) -> dict[str, int]:
            return {"<think>": 71, "</think>": 72}

    ids = thinking_marker_ids(Tokenizer())
    assert ids == ThinkTagIds(open=71, close=72, turn_end=None)
    splice = splice_prefix_tokens(
        tokenizer=None,
        thinking_markers=ids,
        model_prefix_token_ids=[71, 80],
        template_prefix_token_ids=[71, 88, 72, 100],
        template_token_ids=[71, 88, 72, 100, 83],
        eos_token_id={99, 100},
    )
    assert splice.token_ids == [71, 80, 72, 100, 83]


def test_thinking_close_must_be_present_in_full_render() -> None:
    # Only the history render keeps </think>. Copying token 88 from the full
    # render would append ordinary content to the sampled prefix.
    prefix = [70, 42, 71, 80]
    suffix = [70, 83, 99, 70, 42, 71]
    splice = splice_prefix_tokens(
        tokenizer=None,
        thinking_markers=ThinkTagIds(open=71, close=72, turn_end=99),
        model_prefix_token_ids=prefix,
        template_prefix_token_ids=[70, 42, 71, 88, 72, 99],
        template_token_ids=[70, 42, 88, 99, *suffix],
        eos_token_id=99,
    )
    assert splice == PrefixSplice(prefix + [99] + suffix, len(prefix), 3)


class _NoAddedVocab:
    def get_added_vocab(self) -> dict[str, int]:
        raise NotImplementedError


class _NoThinkingTokens:
    def get_added_vocab(self) -> dict[str, int]:
        return {"<|im_start|>": 10, "<|im_end|>": 11}


@pytest.mark.parametrize(
    "tokenizer",
    [
        pytest.param(_NoAddedVocab(), id="not-implemented"),
        pytest.param(_NoThinkingTokens(), id="no-thinking-tokens"),
        pytest.param(object(), id="no-get-added-vocab"),
    ],
)
def test_tokenizer_without_thinking_markers(tokenizer: object) -> None:
    assert thinking_marker_ids(tokenizer) is None
