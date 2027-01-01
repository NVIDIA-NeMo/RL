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

import contextlib
import math
import random
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.generation.interfaces import (
    ROUTED_EXPERTS_FALLBACK_DTYPE,
    get_num_routed_experts,
    resolve_routed_experts_dtype,
)
from nemo_rl.models.generation.openai_server_utils import (
    PrefixSplice,
    ThinkTagIds,
    splice_prefix_tokens,
)
from nemo_rl.models.generation.vllm import utils as vllm_utils
from nemo_rl.models.generation.vllm.utils import (
    R3_MISSING_ROUTE_SENTINEL,
    _as_routed_experts_tensor,
    aggregate_spec_decode_counters,
    attach_routed_experts_to_chat_response_choices,
    attach_sampler_topk_logprobs_to_chat_response_choices,
    attach_token_information_to_chat_response_choices,
    check_sampling_param,
    compute_engine_step_metrics,
    compute_spec_decode_metrics,
    encode_counter_key,
    extract_generation_logprobs,
    format_prompt_for_vllm_generation,
    model_dump_chat_response_with_dynamic_message_fields,
    pad_and_align_routed_expert_indices,
    remap_multimodal_placeholders,
)
from nemo_rl.utils.routed_experts_codec import decode_routed_experts


def _decoded_routes(payload: str) -> list:
    return decode_routed_experts(payload, dtype=torch.int32).tolist()


def _mk_inputs(batch_size: int = 2, seq_len: int = 5):
    input_ids = torch.arange(batch_size * seq_len).view(batch_size, seq_len)
    # make second example shorter
    input_lengths = torch.tensor([seq_len, seq_len - 2])
    return input_ids, input_lengths


def test_vllm_utils_regular_llm_path():
    input_ids, input_lengths = _mk_inputs()
    data = BatchedDataDict(
        {
            "input_ids": input_ids,
            "input_lengths": input_lengths,
        }
    )
    prompts = format_prompt_for_vllm_generation(data)
    assert isinstance(prompts, list) and len(prompts) == 2
    # first has full length
    assert prompts[0]["prompt_token_ids"] == input_ids[0].tolist()
    # second trimmed by input_lengths
    assert prompts[1]["prompt_token_ids"] == input_ids[1, : input_lengths[1]].tolist()


def test_vllm_utils_vlm_with_images_and_text():
    # Batch with two samples
    # both have content; first has one image, second has two images
    input_ids, input_lengths = _mk_inputs()
    data = BatchedDataDict(
        {
            "input_ids": input_ids,
            "input_lengths": input_lengths,
            "vllm_content": ["<s>user: hi</s>", "<s>user: hello</s>"],
            "vllm_multi_modal_data": [
                {"image": "img1"},
                {"image": ["img2a", "img2b"]},
            ],
        }
    )

    prompts = format_prompt_for_vllm_generation(data)
    assert len(prompts) == 2
    assert prompts[0]["prompt"] == "<s>user: hi</s>"
    assert prompts[0]["multi_modal_data"]["image"] == "img1"
    assert prompts[1]["prompt"] == "<s>user: hello</s>"
    assert prompts[1]["multi_modal_data"]["image"] == ["img2a", "img2b"]


def test_vllm_utils_forwards_unknown_modality_keys():
    """NeMo-RL forwards keys; the served vLLM model validates supported modalities."""
    embedding = torch.ones(1, 2, 3)
    data = BatchedDataDict(
        {
            "input_ids": torch.tensor([[1, 2]]),
            "input_lengths": torch.tensor([2]),
            "vllm_multi_modal_data": [{"image": "img", "conditioning": embedding}],
        }
    )

    prompts = format_prompt_for_vllm_generation(data)

    multi_modal_data = prompts[0]["multi_modal_data"]
    assert prompts[0]["prompt_token_ids"] == [1, 2]
    assert multi_modal_data["image"] == "img"
    assert multi_modal_data["conditioning"] is embedding


@pytest.mark.parametrize("empty_value", [None, [], ()])
@pytest.mark.parametrize("content", [None, "formatted prompt"])
def test_vllm_utils_omits_empty_modality_values(
    empty_value: None | list | tuple, content: str | None
) -> None:
    audio = (torch.ones(4), 16000)
    rows = [{"image": empty_value}, {"image": empty_value, "audio": audio}]
    input_ids, input_lengths = _mk_inputs()
    data = BatchedDataDict(
        {
            "input_ids": input_ids,
            "input_lengths": input_lengths,
            "vllm_content": [content, content],
            "vllm_multi_modal_data": rows,
        }
    )

    prompts = format_prompt_for_vllm_generation(data)

    assert prompts[0] == {"prompt_token_ids": input_ids[0].tolist()}
    assert set(prompts[1]["multi_modal_data"]) == {"audio"}
    assert prompts[1]["multi_modal_data"]["audio"] is audio
    assert rows[1]["image"] is empty_value


def test_vllm_utils_vlm_with_audio_and_video_intent_path():
    """IntentTrain/IntentBench rollouts must surface both modalities to vLLM.

    Asserts ``multi_modal_data`` contains both ``video`` and ``audio`` for the
    same prompt. This is the regression bar for AC-3 of the audio+video intent
    recipe; if either key is dropped at this site, vLLM rolls out a text-only /
    single-modality prompt and the smoke run silently degrades.
    """
    input_ids, input_lengths = _mk_inputs()
    data = BatchedDataDict(
        {
            "input_ids": input_ids,
            "input_lengths": input_lengths,
            "vllm_content": ["<s>user: q1</s>", "<s>user: q2</s>"],
            "vllm_multi_modal_data": [
                {"video": "frames-1", "audio": ("audio-1", 16000)},
                {"video": "frames-2", "audio": ("audio-2", 16000)},
            ],
            "task_name": ["intent-train", "intent-bench"],
        }
    )

    prompts = format_prompt_for_vllm_generation(data)
    assert len(prompts) == 2
    for i, prompt in enumerate(prompts):
        assert "multi_modal_data" in prompt, (
            f"prompt {i} missing multi_modal_data: keys={list(prompt)}"
        )
        mm = prompt["multi_modal_data"]
        assert "video" in mm, f"prompt {i} dropped video: keys={list(mm)}"
        assert "audio" in mm, f"prompt {i} dropped audio: keys={list(mm)}"
    # The independent-streams path explicitly does not set
    # mm_processor_kwargs={"use_audio_in_video": True} (Round 1 BitLesson
    # BL-20260428-omni-use-audio-in-video). If a future change re-introduces
    # that flag this assertion will need to be updated together with vLLM
    # acceptance evidence.
    for prompt in prompts:
        assert "mm_processor_kwargs" not in prompt


def test_vllm_utils_vlm_with_video_only():
    """Video-only path (no audio, no images) produces multi_modal_data with video key only."""
    input_ids, input_lengths = _mk_inputs()
    data = BatchedDataDict(
        {
            "input_ids": input_ids,
            "input_lengths": input_lengths,
            "vllm_content": ["<s>user: q1</s>", "<s>user: q2</s>"],
            "vllm_multi_modal_data": [
                {"video": "frames-1"},
                {"video": "frames-2"},
            ],
        }
    )

    prompts = format_prompt_for_vllm_generation(data)
    assert len(prompts) == 2
    for i, prompt in enumerate(prompts):
        assert "multi_modal_data" in prompt, f"prompt {i} missing multi_modal_data"
        mm = prompt["multi_modal_data"]
        assert "video" in mm, f"prompt {i} missing video key"
        assert "audio" not in mm, f"prompt {i} should not have audio key"
        assert "image" not in mm, f"prompt {i} should not have image key"


def test_vllm_utils_vlm_with_empty_media_fallback_to_tokens():
    """Empty per-sample media should fall back to prompt_token_ids."""
    input_ids, input_lengths = _mk_inputs()
    data = BatchedDataDict(
        {
            "input_ids": input_ids,
            "input_lengths": input_lengths,
            "vllm_content": ["a", "b"],
            "vllm_multi_modal_data": [{}, {}],
        }
    )
    prompts = format_prompt_for_vllm_generation(data)
    assert all("prompt_token_ids" in p for p in prompts)


def test_vllm_utils_vlm_with_missing_images_fallback_to_tokens():
    input_ids, input_lengths = _mk_inputs()
    # images None triggers fallback
    data_none = BatchedDataDict(
        {
            "input_ids": input_ids,
            "input_lengths": input_lengths,
            "vllm_content": ["a", "b"],
            "vllm_multi_modal_data": None,
        }
    )
    prompts = format_prompt_for_vllm_generation(data_none)
    assert all("prompt_token_ids" in p for p in prompts)

    # images empty per sample also triggers fallback
    data_empty = BatchedDataDict(
        {
            "input_ids": input_ids,
            "input_lengths": input_lengths,
            "vllm_content": ["a", "b"],
            "vllm_multi_modal_data": [{}, {}],
        }
    )
    prompts = format_prompt_for_vllm_generation(data_empty)
    assert all("prompt_token_ids" in p for p in prompts)


def test_vllm_utils_vlm_with_none_content_uses_updated_tokens_and_media():
    input_ids, input_lengths = _mk_inputs()
    data = BatchedDataDict(
        {
            "input_ids": input_ids,
            "input_lengths": input_lengths,
            "vllm_content": [None, None],
            "vllm_multi_modal_data": [{"image": "img"}, {"image": "img"}],
        }
    )
    prompts_all = format_prompt_for_vllm_generation(data)
    assert len(prompts_all) == 2
    assert all("prompt_token_ids" in p for p in prompts_all)
    assert [p["multi_modal_data"]["image"] for p in prompts_all] == ["img", "img"]
    assert (
        prompts_all[1]["prompt_token_ids"] == input_ids[1, : input_lengths[1]].tolist()
    )

    # single-sample API
    p0 = format_prompt_for_vllm_generation(data, sample_idx=0)
    p1 = format_prompt_for_vllm_generation(data, sample_idx=1)
    assert isinstance(p0, dict) and isinstance(p1, dict)
    assert "prompt_token_ids" in p0 and "prompt_token_ids" in p1
    assert p0["multi_modal_data"]["image"] == "img"
    assert p1["multi_modal_data"]["image"] == "img"


def test_normalize_routed_experts_full_sequence_alignment():
    class Output:
        pass

    request_output = Output()
    completion_output = Output()
    completion_output.routed_experts = torch.arange(5 * 3 * 2).reshape(5, 3, 2)

    routed_experts = pad_and_align_routed_expert_indices(
        request_output,
        completion_output,
        valid_length=6,
        padded_length=8,
        device=torch.device("cpu"),
    )

    assert routed_experts.shape == (8, 3, 2)
    assert routed_experts.dtype == ROUTED_EXPERTS_FALLBACK_DTYPE
    assert torch.equal(
        routed_experts[:5],
        completion_output.routed_experts.to(ROUTED_EXPERTS_FALLBACK_DTYPE),
    )
    # The final token (position 5) and batch padding have no route.
    assert routed_experts[5:].eq(R3_MISSING_ROUTE_SENTINEL).all()


def test_normalize_routed_experts_concatenates_prompt_and_decode():
    class Output:
        pass

    request_output = Output()
    completion_output = Output()
    request_output.prompt_routed_experts = torch.ones(
        2, 1, 2, dtype=ROUTED_EXPERTS_FALLBACK_DTYPE
    )
    completion_output.routed_experts = 2 * torch.ones(
        3, 1, 2, dtype=ROUTED_EXPERTS_FALLBACK_DTYPE
    )

    routed_experts = pad_and_align_routed_expert_indices(
        request_output,
        completion_output,
        valid_length=5,
        padded_length=5,
        device=torch.device("cpu"),
    )

    assert torch.equal(routed_experts[:2], request_output.prompt_routed_experts)
    assert torch.equal(routed_experts[2:4], completion_output.routed_experts[:2])
    assert routed_experts[4].eq(R3_MISSING_ROUTE_SENTINEL).all()


def test_normalize_routed_experts_uses_missing_route_sentinel_for_last_token():
    class Output:
        pass

    request_output = Output()
    completion_output = Output()
    completion_output.routed_experts = torch.tensor(
        [
            [[4, 5, 6], [7, 8, 9]],
            [[1, 2, 3], [10, 11, 12]],
        ],
        dtype=ROUTED_EXPERTS_FALLBACK_DTYPE,
    )

    routed_experts = pad_and_align_routed_expert_indices(
        request_output,
        completion_output,
        valid_length=3,
        padded_length=5,
        device=torch.device("cpu"),
    )

    assert torch.equal(routed_experts[:2], completion_output.routed_experts)
    assert routed_experts[2:].eq(R3_MISSING_ROUTE_SENTINEL).all()


def test_normalize_routed_experts_final_token_is_sentinel_even_if_vllm_returns_route():
    class Output:
        pass

    request_output = Output()
    completion_output = Output()
    completion_output.routed_experts = torch.tensor(
        [
            [[4, 5, 6], [7, 8, 9]],
            [[1, 2, 3], [10, 11, 12]],
            [[0, 0, 0], [0, 0, 0]],
        ],
        dtype=ROUTED_EXPERTS_FALLBACK_DTYPE,
    )

    routed_experts = pad_and_align_routed_expert_indices(
        request_output,
        completion_output,
        valid_length=3,
        padded_length=3,
        device=torch.device("cpu"),
    )

    assert torch.equal(routed_experts[:2], completion_output.routed_experts[:2])
    assert routed_experts[2].eq(R3_MISSING_ROUTE_SENTINEL).all()


def test_normalize_routed_experts_strict_mode_marks_missing_routes_for_fallback():
    class Output:
        pass

    request_output = Output()
    request_output.num_cached_tokens = 4
    completion_output = Output()
    completion_output.routed_experts = torch.ones(
        2, 1, 2, dtype=ROUTED_EXPERTS_FALLBACK_DTYPE
    )

    routed_experts, stats = pad_and_align_routed_expert_indices(
        request_output,
        completion_output,
        valid_length=6,
        padded_length=6,
        device=torch.device("cpu"),
        require_complete_routed_experts=True,
        return_stats=True,
    )

    assert stats == {
        "actual_routes": 2,
        "expected_routes": 5,
        "missing_routes": 3,
        "surplus_routes": 0,
    }
    assert torch.equal(routed_experts[:2], completion_output.routed_experts)
    assert torch.equal(
        routed_experts[2:5],
        torch.full(
            (3, 1, 2), R3_MISSING_ROUTE_SENTINEL, dtype=ROUTED_EXPERTS_FALLBACK_DTYPE
        ),
    )
    assert routed_experts[5].eq(R3_MISSING_ROUTE_SENTINEL).all()


def test_normalize_routed_experts_can_reject_missing_routes_when_fallback_disabled():
    class Output:
        pass

    request_output = Output()
    request_output.num_cached_tokens = 4
    completion_output = Output()
    completion_output.routed_experts = torch.ones(
        2, 1, 2, dtype=ROUTED_EXPERTS_FALLBACK_DTYPE
    )

    with pytest.raises(ValueError, match="incomplete routed_experts"):
        pad_and_align_routed_expert_indices(
            request_output,
            completion_output,
            valid_length=6,
            padded_length=6,
            device=torch.device("cpu"),
            require_complete_routed_experts=True,
            allow_missing_routed_experts_fallback=False,
        )


def test_normalize_routed_experts_strict_mode_rejects_surplus_routes():
    class Output:
        pass

    request_output = Output()
    request_output.num_cached_tokens = 0
    completion_output = Output()
    completion_output.routed_experts = torch.ones(
        4, 1, 2, dtype=ROUTED_EXPERTS_FALLBACK_DTYPE
    )

    with pytest.raises(ValueError, match="too many routed_experts routes"):
        pad_and_align_routed_expert_indices(
            request_output,
            completion_output,
            valid_length=3,
            padded_length=3,
            device=torch.device("cpu"),
            require_complete_routed_experts=True,
        )


@pytest.mark.parametrize("encode_for_wire", [False, True])
def test_attach_routed_experts_to_chat_response_choices_reassociates_by_choice_index(
    monkeypatch, encode_for_wire
):
    if not encode_for_wire:

        def reject_codec(*args, **kwargs):
            pytest.fail("worker-owned capture must retain native route tensors")

        monkeypatch.setattr(
            "nemo_rl.models.generation.vllm.utils.encode_routed_experts", reject_codec
        )
    final_res = SimpleNamespace(
        prompt_token_ids=[101, 102, 103],
        prompt_routed_experts=torch.tensor(
            [[[10]], [[11]]], dtype=ROUTED_EXPERTS_FALLBACK_DTYPE
        ),
        outputs=[
            SimpleNamespace(
                index=1,
                token_ids=[201, 202],
                routed_experts=torch.tensor(
                    [[[31]], [[32]]], dtype=ROUTED_EXPERTS_FALLBACK_DTYPE
                ),
            ),
            SimpleNamespace(
                index=0,
                token_ids=[200],
                routed_experts=torch.tensor(
                    [[[30]]], dtype=ROUTED_EXPERTS_FALLBACK_DTYPE
                ),
            ),
        ],
    )
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(index=0, message=SimpleNamespace()),
            SimpleNamespace(index=1, message=SimpleNamespace()),
        ]
    )

    attach_routed_experts_to_chat_response_choices(
        response,
        final_res,
        device=torch.device("cpu"),
        encode_for_wire=encode_for_wire,
    )

    def route_values(choice):
        routes = choice.message.routed_experts
        if encode_for_wire:
            assert isinstance(routes, str)
            return _decoded_routes(routes)
        assert isinstance(routes, torch.Tensor)
        assert routes.device.type == "cpu"
        assert routes.dtype == ROUTED_EXPERTS_FALLBACK_DTYPE
        return routes.tolist()

    assert route_values(response.choices[0]) == [
        [[10]],
        [[11]],
        [[30]],
        [[R3_MISSING_ROUTE_SENTINEL]],
    ]
    assert route_values(response.choices[1]) == [
        [[10]],
        [[11]],
        [[31]],
        [[32]],
        [[R3_MISSING_ROUTE_SENTINEL]],
    ]


def test_attach_routed_experts_to_chat_response_choices_requires_routed_experts():
    final_res = SimpleNamespace(
        prompt_token_ids=[101, 102],
        outputs=[SimpleNamespace(index=0, token_ids=[200])],
    )
    response = SimpleNamespace(
        choices=[SimpleNamespace(index=0, message=SimpleNamespace())]
    )

    with pytest.raises(RuntimeError, match="did not include routed_experts"):
        attach_routed_experts_to_chat_response_choices(
            response,
            final_res,
            device=torch.device("cpu"),
        )


def test_attach_routed_experts_to_chat_response_choices_warns_on_missing_routes():
    final_res = SimpleNamespace(
        prompt_token_ids=[101, 102, 103],
        outputs=[
            SimpleNamespace(
                index=0,
                token_ids=[200, 201],
                routed_experts=torch.tensor(
                    [[[10]], [[11]]], dtype=ROUTED_EXPERTS_FALLBACK_DTYPE
                ),
            )
        ],
    )
    response = SimpleNamespace(
        choices=[SimpleNamespace(index=0, message=SimpleNamespace())]
    )
    logger = MagicMock()

    attach_routed_experts_to_chat_response_choices(
        response,
        final_res,
        device=torch.device("cpu"),
        logger=logger,
    )

    logger.warning.assert_called_once_with(
        "R3 router replay fallback: vLLM returned incomplete "
        "routed_experts for chat choice_idx=%d, "
        "missing_token_routes=%d, actual_routes=%d, "
        "expected_routes=%d. Megatron will use its own router "
        "for those missing token routes.",
        0,
        2,
        2,
        4,
    )
    assert _decoded_routes(response.choices[0].message.routed_experts) == [
        [[10]],
        [[11]],
        [[R3_MISSING_ROUTE_SENTINEL]],
        [[R3_MISSING_ROUTE_SENTINEL]],
        [[R3_MISSING_ROUTE_SENTINEL]],
    ]


def test_attach_routed_experts_to_chat_response_choices_raises_for_unmatched_choice():
    final_res = SimpleNamespace(
        prompt_token_ids=[101, 102],
        outputs=[
            SimpleNamespace(
                index=1,
                token_ids=[200],
                routed_experts=torch.tensor(
                    [[[10]], [[11]]], dtype=ROUTED_EXPERTS_FALLBACK_DTYPE
                ),
            )
        ],
    )
    response = SimpleNamespace(
        choices=[SimpleNamespace(index=0, message=SimpleNamespace())]
    )

    with pytest.raises(RuntimeError, match=r"missing_choice_indices=\[0\]"):
        attach_routed_experts_to_chat_response_choices(
            response,
            final_res,
            device=torch.device("cpu"),
        )


def test_attach_token_information_to_chat_response_choices():
    final_res = SimpleNamespace(
        prompt_token_ids=[101, 102, 103],
        outputs=[
            SimpleNamespace(index=1, token_ids=[], logprobs=None),
            SimpleNamespace(
                index=0,
                token_ids=[201, 202],
                logprobs=[
                    {201: SimpleNamespace(logprob=-0.1)},
                    {202: SimpleNamespace(logprob=-10000.0)},
                ],
            ),
        ],
    )
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                index=0,
                message=SimpleNamespace(),
                logprobs=SimpleNamespace(
                    content=[
                        SimpleNamespace(token="decoded token", logprob=-10.0),
                        SimpleNamespace(token="format is ignored", logprob=-20.0),
                    ]
                ),
            ),
            SimpleNamespace(
                index=1,
                message=SimpleNamespace(),
                logprobs=SimpleNamespace(content=None),
            ),
        ],
        model_dump=lambda: {
            "choices": [
                {"message": {"role": "assistant", "content": "first"}},
                {"message": {"role": "assistant", "content": "second"}},
            ]
        },
    )

    attach_token_information_to_chat_response_choices(response, final_res)
    response_dict = model_dump_chat_response_with_dynamic_message_fields(response)

    assert response_dict["choices"][0]["message"]["prompt_token_ids"] == [
        101,
        102,
        103,
    ]
    assert response_dict["choices"][0]["message"]["generation_token_ids"] == [201, 202]
    assert response_dict["choices"][0]["message"]["generation_log_probs"] == [
        -0.1,
        -9999.0,
    ]
    assert response_dict["choices"][1]["message"]["prompt_token_ids"] == [
        101,
        102,
        103,
    ]
    assert response_dict["choices"][1]["message"]["generation_token_ids"] == []
    assert response_dict["choices"][1]["message"]["generation_log_probs"] == []


def _ranked(*entries):
    """One position's engine log-probs as vLLM reports them: sampled token first."""
    return {
        token_id: SimpleNamespace(logprob=logprob, rank=rank)
        for token_id, logprob, rank in entries
    }


def test_attach_sampler_topk_logprobs_to_chat_response_choices():
    final_res = SimpleNamespace(
        outputs=[
            SimpleNamespace(
                index=0,
                token_ids=[7, 9, 5],
                logprobs=[
                    # Sampled token inside the top-2: exactly k entries; finite logprobs are retained.
                    _ranked((7, -0.2, 1), (8, -10000.0, 2)),
                    # Sampled token outside the top-2: k + 1 entries, ranks pick the head.
                    _ranked((9, -3.0, 7), (1, -0.7, 1), (2, -0.9, 2)),
                    # A tie at the boundary still yields exactly k entries.
                    _ranked((5, -1.2, 2), (3, -0.8, 1), (4, -1.2, 2)),
                ],
            ),
            SimpleNamespace(index=1, token_ids=[], logprobs=[]),
        ]
    )
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(index=0, message=SimpleNamespace()),
            SimpleNamespace(index=1, message=SimpleNamespace()),
        ],
        model_dump=lambda: {"choices": [{"message": {}}, {"message": {}}]},
    )

    attach_sampler_topk_logprobs_to_chat_response_choices(response, final_res, top_k=2)
    response_dict = model_dump_chat_response_with_dynamic_message_fields(response)

    ids = response_dict["choices"][0]["message"]["sampler_topk_token_ids"]
    logprobs = response_dict["choices"][0]["message"]["sampler_topk_logprobs"]
    assert ids.dtype == torch.int32
    assert logprobs.dtype == torch.float32
    assert ids.tolist() == [[7, 8], [1, 2], [3, 5]]
    torch.testing.assert_close(
        logprobs, torch.tensor([[-0.2, -10000.0], [-0.7, -0.9], [-0.8, -1.2]])
    )
    empty = response_dict["choices"][1]["message"]
    assert tuple(empty["sampler_topk_token_ids"].shape) == (0, 2)
    assert tuple(empty["sampler_topk_logprobs"].shape) == (0, 2)


def test_attach_sampler_topk_logprobs_to_chat_response_choices_reads_flat_logprobs():
    final_res = SimpleNamespace(
        outputs=[
            SimpleNamespace(
                index=0,
                token_ids=[9],
                logprobs=SimpleNamespace(
                    start_indices=[0],
                    end_indices=[3],
                    token_ids=[9, 1, 2],
                    logprobs=[-3.0, -0.3, -1.8],
                ),
            ),
            SimpleNamespace(
                index=1,
                token_ids=[],
                logprobs=SimpleNamespace(
                    start_indices=[], end_indices=[], token_ids=[], logprobs=[]
                ),
            ),
        ]
    )
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(index=0, message=SimpleNamespace()),
            SimpleNamespace(index=1, message=SimpleNamespace()),
        ]
    )

    attach_sampler_topk_logprobs_to_chat_response_choices(response, final_res, top_k=2)

    message = response.choices[0].message
    assert message.sampler_topk_token_ids.tolist() == [[1, 2]]
    torch.testing.assert_close(
        message.sampler_topk_logprobs, torch.tensor([[-0.3, -1.8]])
    )
    empty = response.choices[1].message
    assert tuple(empty.sampler_topk_token_ids.shape) == (0, 2)
    assert tuple(empty.sampler_topk_logprobs.shape) == (0, 2)


def test_attach_sampler_topk_logprobs_to_chat_response_choices_requires_k_entries():
    final_res = SimpleNamespace(
        outputs=[
            SimpleNamespace(index=0, token_ids=[7], logprobs=[_ranked((7, -0.2, 1))])
        ]
    )
    response = SimpleNamespace(
        choices=[SimpleNamespace(index=0, message=SimpleNamespace())]
    )

    with pytest.raises(RuntimeError, match="fewer than top_k"):
        attach_sampler_topk_logprobs_to_chat_response_choices(
            response, final_res, top_k=2
        )


@pytest.mark.parametrize(
    ("token_ids", "logprobs", "error_match"),
    [
        (
            [201, 202],
            [{201: SimpleNamespace(logprob=-0.1)}],
            "mismatched generation token IDs and log probabilities",
        ),
        (
            [201],
            [{999: SimpleNamespace(logprob=-0.1)}],
            "did not include the selected token",
        ),
    ],
)
def test_attach_token_information_to_chat_response_choices_rejects_invalid_logprobs(
    token_ids, logprobs, error_match
):
    final_res = SimpleNamespace(
        prompt_token_ids=[101, 102, 103],
        outputs=[SimpleNamespace(index=0, token_ids=token_ids, logprobs=logprobs)],
    )
    response = SimpleNamespace(
        choices=[SimpleNamespace(index=0, message=SimpleNamespace())]
    )

    with pytest.raises(RuntimeError, match=error_match):
        attach_token_information_to_chat_response_choices(response, final_res)


@pytest.mark.parametrize(
    ("prompt_token_ids", "outputs", "choice_indices", "error_match"),
    [
        (None, [], [], "did not include prompt_token_ids"),
        (
            [101],
            [
                SimpleNamespace(index=0, token_ids=[], logprobs=[]),
                SimpleNamespace(index=0, token_ids=[], logprobs=[]),
            ],
            [0],
            "duplicate generation output indices",
        ),
        (
            [101],
            [SimpleNamespace(index=0, token_ids=[], logprobs=[])],
            [0, 0],
            "duplicate response choice indices",
        ),
        (
            [101],
            [SimpleNamespace(index=1, token_ids=[], logprobs=[])],
            [0],
            "could not be matched to generation outputs",
        ),
        (
            [101],
            [SimpleNamespace(index=0, logprobs=[])],
            [0],
            "did not include token_ids",
        ),
        (
            [101],
            [SimpleNamespace(index=0, token_ids=[201], logprobs=None)],
            [0],
            "did not include logprobs",
        ),
    ],
)
def test_attach_token_information_to_chat_response_choices_rejects_invalid_structure(
    prompt_token_ids, outputs, choice_indices, error_match
):
    final_res = SimpleNamespace(
        prompt_token_ids=prompt_token_ids,
        outputs=outputs,
    )
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(index=choice_index, message=SimpleNamespace())
            for choice_index in choice_indices
        ]
    )

    with pytest.raises(RuntimeError, match=error_match):
        attach_token_information_to_chat_response_choices(response, final_res)


def _position(token_id: int, logprob: float) -> dict:
    return {token_id: SimpleNamespace(logprob=logprob)}


def test_extract_generation_logprobs_reads_only_the_positions_asked_for():
    # A live container may already hold a later step; it is left unread.
    logprobs = [_position(12, -0.1), _position(13, -0.2), _position(14, -0.3)]

    assert extract_generation_logprobs([12, 13], logprobs, start=0) == [-0.1, -0.2]
    assert extract_generation_logprobs([13], logprobs, start=1) == [-0.2]
    assert extract_generation_logprobs([], None, start=3) == []


@pytest.mark.parametrize(
    ("token_ids", "logprobs", "error_match"),
    [
        ([12], None, "did not include logprobs"),
        ([12, 13], [_position(12, -0.1)], "token_count=2, logprob_count=1"),
        ([12], [_position(99, -0.1)], "did not include the selected token"),
    ],
)
def test_extract_generation_logprobs_rejects_inconsistent_outputs(
    token_ids, logprobs, error_match
):
    with pytest.raises(RuntimeError, match=error_match):
        extract_generation_logprobs(token_ids, logprobs, start=0)


class _FlatLogprobs:
    """vLLM ``FlatLogprobs``' arrays; per-position indexing must not be used."""

    def __init__(self, positions: list[list[tuple[int, float]]]) -> None:
        self.start_indices: list[int] = []
        self.end_indices: list[int] = []
        self.token_ids: list[int] = []
        self.logprobs: list[float] = []
        for candidates in positions:
            self.start_indices.append(len(self.token_ids))
            for token_id, logprob in candidates:
                self.token_ids.append(token_id)
                self.logprobs.append(logprob)
            self.end_indices.append(len(self.token_ids))

    def __len__(self) -> int:
        return len(self.start_indices)

    def __getitem__(self, position: int):
        raise AssertionError("flat logprobs must be read through their arrays")


def test_extract_generation_logprobs_reads_flat_arrays_without_mappings():
    # vLLM's layout: the sampled token first, then the top-k, which may
    # repeat the sampled token with the same log probability.
    logprobs = _FlatLogprobs(
        [
            [(12, -0.1), (7, -2.0)],
            [(13, -0.2), (5, -1.0), (13, -0.2)],
            [(14, -1e9)],
            [(15, -0.4)],
        ]
    )

    assert extract_generation_logprobs([12, 13, 14], logprobs, start=0) == [
        -0.1,
        -0.2,
        vllm_utils.VLLM_LOGPROB_FLOOR,
    ]
    assert extract_generation_logprobs([15], logprobs, start=3) == [-0.4]


@pytest.mark.parametrize(
    ("token_ids", "error_match"),
    [
        ([12, 13], "token_count=2, logprob_count=1"),
        ([99], "did not include the selected token first"),
        # Present only among the top-k: not the layout this read relies on.
        ([7], "did not include the selected token first"),
    ],
)
def test_extract_generation_logprobs_rejects_inconsistent_flat_arrays(
    token_ids, error_match
):
    logprobs = _FlatLogprobs([[(12, -0.1), (7, -2.0)]])
    # A position whose end index is not yet appended is not published.
    logprobs.start_indices.append(len(logprobs.token_ids))

    with pytest.raises(RuntimeError, match=error_match):
        extract_generation_logprobs(token_ids, logprobs, start=0)


@pytest.mark.vllm
def test_flat_logprob_read_matches_vllm_mappings():
    """Both of vLLM's containers, filled the way its sampler fills them."""
    from vllm.logprobs import FlatLogprobs, append_logprobs_for_next_position

    generator = random.Random(0)
    flat, mappings = FlatLogprobs(), []
    sampled = []
    for _ in range(64):
        top_k = generator.sample(range(1000), 4)
        values = {token_id: -generator.random() * 5 for token_id in top_k}
        # The sampler writes the sampled token first; it is often also top-k.
        token_id = generator.choice([*top_k, generator.randrange(1000, 2000)])
        values.setdefault(token_id, -generator.random() * 5)
        row = [token_id, *top_k]
        for container in (flat, mappings):
            append_logprobs_for_next_position(
                container,
                row,
                [values[candidate] for candidate in row],
                [None] * len(row),
                rank=1,
                num_logprobs=len(top_k),
            )
        sampled.append(token_id)

    # The read must take the column path, not index positions into mappings.
    assert vllm_utils._flat_logprob_arrays(flat) is not None
    expected = extract_generation_logprobs(sampled[10:], mappings, start=10)
    assert extract_generation_logprobs(sampled[10:], flat, start=10) == expected
    assert expected == [
        max(mappings[position][token_id].logprob, vllm_utils.VLLM_LOGPROB_FLOOR)
        for position, token_id in enumerate(sampled[10:], 10)
    ]


@pytest.mark.parametrize("encode_for_wire", [False, True])
def test_model_dump_chat_response_with_dynamic_message_fields_preserves_all_fields(
    encode_for_wire,
):
    final_res = SimpleNamespace(
        prompt_token_ids=[101, 102],
        prompt_routed_experts=torch.tensor(
            [[[10]]], dtype=ROUTED_EXPERTS_FALLBACK_DTYPE
        ),
        outputs=[
            SimpleNamespace(
                index=0,
                token_ids=[201],
                logprobs=[{201: SimpleNamespace(logprob=-0.1)}],
                routed_experts=torch.tensor(
                    [[[20]]], dtype=ROUTED_EXPERTS_FALLBACK_DTYPE
                ),
            )
        ],
    )

    class Response:
        choices = [
            SimpleNamespace(
                index=0,
                message=SimpleNamespace(),
            )
        ]

        def model_dump(self):
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "hello",
                        }
                    }
                ]
            }

    response = Response()
    attach_token_information_to_chat_response_choices(response, final_res)
    attach_routed_experts_to_chat_response_choices(
        response,
        final_res,
        device=torch.device("cpu"),
        encode_for_wire=encode_for_wire,
    )
    response_dict = model_dump_chat_response_with_dynamic_message_fields(response)

    message = response_dict["choices"][0]["message"]
    assert message["routed_experts"] is response.choices[0].message.routed_experts
    assert message["prompt_token_ids"] == [101, 102]
    assert message["generation_token_ids"] == [201]
    assert message["generation_log_probs"] == [-0.1]


@pytest.mark.vllm
def test_vllm_speculative_decoding_patch_removed():
    # The speculative decoding patch was fixed upstream in vLLM >= 0.14.0:
    # https://github.com/vllm-project/vllm/pull/30319
    # Verify the patch function has been removed from the codebase.
    import importlib

    vllm_worker = importlib.import_module("nemo_rl.models.generation.vllm.vllm_worker")
    assert not hasattr(vllm_worker, "_patch_vllm_speculative_decoding_post_step"), (
        "_patch_vllm_speculative_decoding_post_step still exists in vllm_worker.py "
        "but vLLM >= 0.14.0 includes the upstream fix. Please remove it."
    )


def test_aggregate_spec_decode_counters():
    """Test aggregation of speculative decoding counters from multiple workers."""
    worker_metrics = [
        {
            "vllm:spec_decode_num_drafts": 100.0,
            "vllm:spec_decode_num_draft_tokens": 300.0,
            "vllm:spec_decode_num_accepted_tokens": 240.0,
            "other_metric": 999.0,  # Should be ignored
        },
        {
            "vllm:spec_decode_num_drafts": 150.0,
            "vllm:spec_decode_num_draft_tokens": 450.0,
            "vllm:spec_decode_num_accepted_tokens": 360.0,
        },
    ]

    counters = aggregate_spec_decode_counters(worker_metrics)

    assert counters["vllm:spec_decode_num_drafts"] == 250.0
    assert counters["vllm:spec_decode_num_draft_tokens"] == 750.0
    assert counters["vllm:spec_decode_num_accepted_tokens"] == 600.0
    assert "other_metric" not in counters


def _spec_token_counts(
    *, drafted: int, verified: int | None, accepted: int
) -> dict[str, float | list[float]]:
    counters: dict[str, float | list[float]] = {
        "vllm:spec_decode_num_draft_tokens": drafted,
        "vllm:spec_decode_num_accepted_tokens": accepted,
    }
    if verified is not None:
        counters["vllm:spec_decode_num_verified_tokens"] = verified
    return counters


def test_spec_decode_verification_rates_use_token_deltas_across_workers() -> None:
    start = aggregate_spec_decode_counters(
        [_spec_token_counts(drafted=5, verified=5, accepted=2)] * 2
    )
    end = aggregate_spec_decode_counters(
        [
            _spec_token_counts(drafted=13, verified=9, accepted=4),
            _spec_token_counts(drafted=7, verified=7, accepted=4),
        ]
    )

    metrics = compute_spec_decode_metrics(start, end)

    assert metrics["vllm/spec_num_verified_tokens"] == 6
    assert metrics["vllm/spec_verification_rate"] == pytest.approx(6 / 10)
    assert metrics["vllm/spec_acceptance_rate_given_verified"] == pytest.approx(4 / 6)
    assert metrics["vllm/spec_acceptance_rate"] == pytest.approx(4 / 10)


def test_spec_decode_all_tokens_verified() -> None:
    end = aggregate_spec_decode_counters(
        [_spec_token_counts(drafted=5, verified=5, accepted=2)]
    )
    metrics = compute_spec_decode_metrics({}, end)

    assert metrics["vllm/spec_verification_rate"] == 1
    assert (
        metrics["vllm/spec_acceptance_rate_given_verified"]
        == metrics["vllm/spec_acceptance_rate"]
    )


@pytest.mark.parametrize("drafted", [0, 5])
def test_spec_decode_zero_verified_tokens(drafted: int) -> None:
    end = aggregate_spec_decode_counters(
        [_spec_token_counts(drafted=drafted, verified=0, accepted=0)]
    )

    metrics = compute_spec_decode_metrics({}, end)

    assert metrics["vllm/spec_num_verified_tokens"] == 0
    assert "vllm/spec_acceptance_rate_given_verified" not in metrics
    if drafted:
        assert metrics["vllm/spec_verification_rate"] == 0
    else:
        assert "vllm/spec_verification_rate" not in metrics


@pytest.mark.parametrize(
    "verified",
    [None, 4, 6, 11],
    ids=["missing", "reset", "below_accepted", "above_drafted"],
)
def test_spec_decode_omits_incomplete_or_inconsistent_verification(
    verified: int | None,
) -> None:
    start = aggregate_spec_decode_counters(
        [_spec_token_counts(drafted=10, verified=5, accepted=2)]
    )
    end = aggregate_spec_decode_counters(
        [_spec_token_counts(drafted=15, verified=verified, accepted=4)]
    )

    metrics = compute_spec_decode_metrics(start, end)

    assert metrics["vllm/spec_acceptance_rate"] == pytest.approx(2 / 5)
    assert "vllm/spec_num_verified_tokens" not in metrics
    assert "vllm/spec_verification_rate" not in metrics
    assert "vllm/spec_acceptance_rate_given_verified" not in metrics


def test_spec_decode_omits_verification_with_partial_worker_coverage() -> None:
    partial = aggregate_spec_decode_counters(
        [
            _spec_token_counts(drafted=5, verified=None, accepted=1),
            _spec_token_counts(drafted=5, verified=4, accepted=1),
        ]
    )
    complete = aggregate_spec_decode_counters(
        [_spec_token_counts(drafted=12, verified=6, accepted=3)] * 2
    )

    assert "vllm/spec_num_verified_tokens" not in compute_spec_decode_metrics(
        {}, partial
    )
    assert "vllm/spec_num_verified_tokens" not in compute_spec_decode_metrics(
        partial, complete
    )


def test_compute_spec_decode_metrics():
    """Test computation of speculative decoding metrics from counter snapshots."""
    start_counters = {
        "vllm:spec_decode_num_drafts": 100.0,
        "vllm:spec_decode_num_draft_tokens": 300.0,
        "vllm:spec_decode_num_accepted_tokens": 200.0,
    }
    end_counters = {
        "vllm:spec_decode_num_drafts": 200.0,
        "vllm:spec_decode_num_draft_tokens": 600.0,
        "vllm:spec_decode_num_accepted_tokens": 440.0,
    }

    metrics = compute_spec_decode_metrics(start_counters, end_counters)

    # Delta values
    assert metrics["vllm/spec_num_drafts"] == 100.0
    assert metrics["vllm/spec_num_draft_tokens"] == 300.0
    assert metrics["vllm/spec_num_accepted_tokens"] == 240.0

    # Derived metrics
    # acceptance_length = 1 + (accepted / drafts) = 1 + (240 / 100) = 3.4
    assert math.isclose(metrics["vllm/spec_acceptance_length"], 3.4, rel_tol=1e-6)
    # acceptance_rate = accepted / draft_tokens = 240 / 300 = 0.8
    assert math.isclose(metrics["vllm/spec_acceptance_rate"], 0.8, rel_tol=1e-6)


def _engine_snapshot(
    prompt_tokens: float,
    generation_tokens: float,
    prompt_sum: float,
    prompt_count: float,
    gen_sum: float,
    gen_count: float,
    finished: dict[str, float],
) -> dict[str, float]:
    """Build a counter snapshot in the shape the worker reports."""
    snapshot: dict[str, float] = {
        "vllm:prompt_tokens": prompt_tokens,
        "vllm:generation_tokens": generation_tokens,
        encode_counter_key("vllm:request_prompt_tokens", "sum"): prompt_sum,
        encode_counter_key("vllm:request_prompt_tokens", "count"): prompt_count,
        encode_counter_key("vllm:request_generation_tokens", "sum"): gen_sum,
        encode_counter_key("vllm:request_generation_tokens", "count"): gen_count,
    }
    for reason, value in finished.items():
        snapshot[
            encode_counter_key("vllm:request_success", f"finished_reason={reason}")
        ] = value
    return snapshot


def test_engine_step_metrics_reports_token_length_and_outcome_deltas():
    start = _engine_snapshot(
        1000.0, 500.0, 1000.0, 10.0, 500.0, 10.0, {"stop": 8.0, "abort": 2.0}
    )
    # Over the step: 400 prompt tokens across 4 requests (mean 100), 600
    # generated across 4 (mean 150), 3 finished normally and 1 was aborted.
    end = _engine_snapshot(
        1400.0, 1100.0, 1400.0, 14.0, 1100.0, 14.0, {"stop": 11.0, "abort": 3.0}
    )

    metrics = compute_engine_step_metrics(start, end)

    assert metrics["vllm/prompt_tokens"] == 400.0
    assert metrics["vllm/generation_tokens"] == 600.0
    assert math.isclose(metrics["vllm/prompt_length_mean"], 100.0)
    assert math.isclose(metrics["vllm/generation_length_mean"], 150.0)
    assert metrics["vllm/generations_ok"] == 3.0
    assert metrics["vllm/generations_failed"] == 1.0


def test_engine_step_metrics_reports_prefix_cache_and_preemption_deltas():
    start = {
        "vllm:prefix_cache_queries": 1000.0,
        "vllm:prefix_cache_hits": 400.0,
        "vllm:num_preemptions": 2.0,
    }
    end = {
        "vllm:prefix_cache_queries": 1800.0,
        "vllm:prefix_cache_hits": 1000.0,
        "vllm:num_preemptions": 5.0,
    }

    metrics = compute_engine_step_metrics(start, end)

    assert metrics["vllm/prefix_cache_queries"] == 800.0
    assert metrics["vllm/prefix_cache_hits"] == 600.0
    assert math.isclose(metrics["vllm/prefix_cache_hit_rate"], 0.75)
    assert metrics["vllm/preemptions"] == 3.0


def test_prefix_cache_hit_rate_is_omitted_without_queries():
    """A step that queried no tokens has no hit rate, not a 0% one."""
    snapshot = {"vllm:prefix_cache_queries": 50.0, "vllm:prefix_cache_hits": 20.0}

    metrics = compute_engine_step_metrics(snapshot, snapshot)

    assert metrics["vllm/prefix_cache_queries"] == 0.0
    assert "vllm/prefix_cache_hit_rate" not in metrics


def test_prefix_cache_hit_rate_is_omitted_when_a_restart_skews_the_pair():
    """One worker restarting while another grows can leave hits above queries."""
    start = {"vllm:prefix_cache_queries": 1000.0, "vllm:prefix_cache_hits": 100.0}
    end = {"vllm:prefix_cache_queries": 1500.0, "vllm:prefix_cache_hits": 1400.0}

    metrics = compute_engine_step_metrics(start, end)

    assert "vllm/prefix_cache_hit_rate" not in metrics


def test_prefix_cache_and_preemption_counters_survive_worker_aggregation():
    """The new series must pass the kept-names filter, or they never reach compute."""

    def worker(queries: float, hits: float, preemptions: float) -> dict[str, float]:
        return {
            "vllm:prefix_cache_queries": queries,
            "vllm:prefix_cache_hits": hits,
            "vllm:num_preemptions": preemptions,
            # Close siblings vLLM also ships; they must not be summed in.
            "vllm:external_prefix_cache_queries": 9999.0,
            "vllm:external_prefix_cache_hits": 9999.0,
        }

    start = aggregate_spec_decode_counters([worker(500.0, 200.0, 1.0)] * 2)
    end = aggregate_spec_decode_counters(
        [worker(900.0, 500.0, 2.0), worker(900.0, 500.0, 3.0)]
    )

    metrics = compute_engine_step_metrics(start, end)

    assert metrics["vllm/prefix_cache_queries"] == 800.0
    assert metrics["vllm/prefix_cache_hits"] == 600.0
    assert math.isclose(metrics["vllm/prefix_cache_hit_rate"], 0.75)
    assert metrics["vllm/preemptions"] == 3.0
    assert "vllm:external_prefix_cache_queries" not in end


def test_length_is_truncation_aware_not_a_failure():
    """``length`` means max_tokens was reached, which is routine in RL.

    Counting it as a failure would report most of a well-behaved run as failed.
    """
    start = _engine_snapshot(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, {"length": 0.0})
    end = _engine_snapshot(10.0, 10.0, 10.0, 1.0, 10.0, 1.0, {"length": 5.0})

    metrics = compute_engine_step_metrics(start, end)

    assert metrics["vllm/generations_ok"] == 5.0
    assert metrics["vllm/generations_failed"] == 0.0


def test_an_unknown_finish_reason_counts_as_failed_not_dropped():
    """``ok + failed`` must stay equal to the engine's own total.

    vLLM has grown finish reasons before, so a reason this code has never heard
    of has to land somewhere rather than vanish from both counters.
    """
    start = _engine_snapshot(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, {})
    end = _engine_snapshot(
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, {"stop": 4.0, "some_future_reason": 6.0}
    )

    metrics = compute_engine_step_metrics(start, end)

    assert metrics["vllm/generations_ok"] == 4.0
    assert metrics["vllm/generations_failed"] == 6.0
    assert metrics["vllm/generations_ok"] + metrics["vllm/generations_failed"] == 10.0


def test_a_step_that_served_no_request_omits_the_means():
    """A zero-count histogram is "no data", not a zero-length sequence."""
    snapshot = _engine_snapshot(5.0, 5.0, 100.0, 2.0, 100.0, 2.0, {"stop": 1.0})

    metrics = compute_engine_step_metrics(snapshot, snapshot)

    assert "vllm/prompt_length_mean" not in metrics
    assert "vllm/generation_length_mean" not in metrics


def test_a_renamed_series_is_omitted_rather_than_reported_as_zero():
    """vLLM renames these across releases; a gap beats a plausible-looking 0."""
    metrics = compute_engine_step_metrics({}, {})

    assert metrics == {}


@pytest.mark.vllm
def test_engine_metric_names_match_vllm():
    """The series names are copies of vLLM's, so they can go stale silently.

    A renamed series is omitted rather than reported as zero, which is the
    right runtime behaviour but leaves no error to notice -- the dashboard just
    loses a line. Checking the copies against vLLM's own declarations turns
    that into a test failure at the version bump that causes it.
    """
    pytest.importorskip("vllm")

    import inspect

    from vllm.v1.engine import FINISH_REASON_STRINGS
    from vllm.v1.metrics.loggers import PrometheusStatLogger

    from nemo_rl.models.generation.vllm.metric_names import (
        FINISHED_REASON_LABEL,
        GENERATION_LENGTH_HISTOGRAMS,
        GENERATION_TOKEN_COUNTERS,
        OK_FINISH_REASONS,
        PREEMPTION_COUNTERS,
        PREFIX_CACHE_HIT_COUNTERS,
        PREFIX_CACHE_QUERY_COUNTERS,
        PROMPT_LENGTH_HISTOGRAMS,
        PROMPT_TOKEN_COUNTERS,
        REQUEST_SUCCESS_COUNTERS,
    )

    # vLLM declares each of these as a literal ``name=`` on the collector, so
    # the names it registers are readable straight off the source. Reading the
    # registry instead would mean standing up an engine.
    declared = inspect.getsource(PrometheusStatLogger)
    expected = (
        *PROMPT_TOKEN_COUNTERS,
        *GENERATION_TOKEN_COUNTERS,
        *PROMPT_LENGTH_HISTOGRAMS,
        *GENERATION_LENGTH_HISTOGRAMS,
        *REQUEST_SUCCESS_COUNTERS,
        *PREFIX_CACHE_QUERY_COUNTERS,
        *PREFIX_CACHE_HIT_COUNTERS,
        *PREEMPTION_COUNTERS,
    )
    missing = [name for name in expected if f'name="{name}"' not in declared]

    assert not missing, (
        f"vLLM no longer declares {missing}; these step metrics will silently "
        "stop being reported. Update nemo_rl/models/generation/vllm/metric_names.py."
    )
    assert f'"{FINISHED_REASON_LABEL}"' in declared
    # Copied from vLLM too. A reason that stops existing would be counted as
    # failed forever, which is the same silent-drift failure as a renamed series.
    assert OK_FINISH_REASONS <= set(FINISH_REASON_STRINGS)


def test_a_counter_that_went_backwards_is_omitted_rather_than_negative():
    """These totals are summed over workers, so a drop means an engine restarted.

    restart_shard replaces a worker's engine and its counters start from zero,
    so the step's true count is unknown -- reporting end minus start would put
    a negative token count on the dashboard.
    """
    start = _engine_snapshot(
        1000.0, 500.0, 1000.0, 10.0, 500.0, 10.0, {"stop": 8.0, "abort": 2.0}
    )
    # One of two workers restarted, so the fleet totals are below where they
    # were, except generation_tokens which still grew overall.
    end = _engine_snapshot(
        400.0, 900.0, 400.0, 4.0, 900.0, 12.0, {"stop": 3.0, "abort": 1.0}
    )

    metrics = compute_engine_step_metrics(start, end)

    assert "vllm/prompt_tokens" not in metrics
    assert "vllm/generations_ok" not in metrics
    assert "vllm/generations_failed" not in metrics
    # The series that did grow is still reported.
    assert metrics["vllm/generation_tokens"] == 400.0


def test_engine_counters_survive_worker_aggregation():
    """The engine series must not be dropped by the spec-decode filter.

    They were: one substring check discarded every non-spec-decode series, so
    the tokens and outcomes crossed the wire on every step and were thrown away.
    """
    counters = aggregate_spec_decode_counters(
        [
            {"vllm:prompt_tokens": 100.0, "vllm:num_requests_running": 3.0},
            {"vllm:prompt_tokens": 50.0},
        ]
    )

    assert counters["vllm:prompt_tokens"] == 150.0
    # Still filtered: forwarding the whole ~40-series snapshot would put
    # unbounded, version-dependent cardinality on the step metrics.
    assert "vllm:num_requests_running" not in counters


def test_near_miss_sibling_series_are_not_swept_in():
    """The kept names are matched exactly, not as prefixes.

    vLLM really ships ``vllm:prompt_tokens_by_source`` and
    ``vllm:prompt_tokens_cached`` alongside ``vllm:prompt_tokens``. A prefix
    test would forward both on every step for nothing, and the ``_by_source``
    one is labelled, so it would arrive collapsed and meaningless.
    """
    counters = aggregate_spec_decode_counters(
        [
            {
                "vllm:prompt_tokens": 100.0,
                "vllm:prompt_tokens_by_source": 60.0,
                "vllm:prompt_tokens_cached": 40.0,
            }
        ]
    )

    assert set(counters) == {"vllm:prompt_tokens"}


def test_resolve_routed_experts_dtype_boundaries():
    assert resolve_routed_experts_dtype(None) == ROUTED_EXPERTS_FALLBACK_DTYPE
    assert resolve_routed_experts_dtype(8) == torch.int8
    assert resolve_routed_experts_dtype(128) == torch.int8
    assert resolve_routed_experts_dtype(129) == torch.int16
    assert resolve_routed_experts_dtype(256) == torch.int16
    assert resolve_routed_experts_dtype(32768) == torch.int16
    assert resolve_routed_experts_dtype(32769) == torch.int32


def test_get_num_routed_experts_across_config_conventions():
    qwen_moe = SimpleNamespace(num_experts=128)
    deepseek = SimpleNamespace(n_routed_experts=256)
    mixtral = SimpleNamespace(num_local_experts=8)
    dense = SimpleNamespace()
    vlm = SimpleNamespace(text_config=SimpleNamespace(num_experts=128))

    assert get_num_routed_experts(qwen_moe) == 128
    assert get_num_routed_experts(deepseek) == 256
    assert get_num_routed_experts(mixtral) == 8
    assert get_num_routed_experts(dense) is None
    assert get_num_routed_experts(vlm) == 128


def test_pad_and_align_uses_resolved_dtype():
    class Output:
        pass

    request_output = Output()
    completion_output = Output()
    completion_output.routed_experts = torch.arange(5 * 3 * 2).reshape(5, 3, 2) % 128

    routed_experts = pad_and_align_routed_expert_indices(
        request_output,
        completion_output,
        valid_length=6,
        padded_length=8,
        device=torch.device("cpu"),
        routed_experts_dtype=torch.int8,
    )

    assert routed_experts.dtype == torch.int8
    assert torch.equal(
        routed_experts[:5], completion_output.routed_experts.to(torch.int8)
    )


def test_pad_and_align_rejects_expert_ids_overflowing_dtype(monkeypatch):
    monkeypatch.setattr(vllm_utils, "G_ROUTED_EXPERTS_RANGE_CHECKED", False)

    class Output:
        pass

    request_output = Output()
    completion_output = Output()
    completion_output.routed_experts = torch.full((2, 1, 2), 200)

    with pytest.raises(ValueError, match="exceeds the resolved carry dtype"):
        pad_and_align_routed_expert_indices(
            request_output,
            completion_output,
            valid_length=3,
            padded_length=3,
            device=torch.device("cpu"),
            routed_experts_dtype=torch.int8,
        )


def _generation_stub(counters):
    """Enough of a ``VllmGeneration`` to call ``get_step_metrics`` unbound.

    Constructing the real class needs a Ray cluster and a loaded engine, and
    none of that is what this exercises.
    """
    return SimpleNamespace(
        _step_metrics_snapshot=counters,
        _get_raw_spec_counters=lambda: counters,
    )


def test_step_metrics_survive_an_unreadable_engine_snapshot():
    """A metrics failure must cost the metrics, not the run.

    All four callers do ``metrics.update(policy_generation.get_step_metrics())``
    with no guard, so anything raising in here ends training. The inputs are
    vLLM's Prometheus series, whose names and shapes move between releases.
    """
    from nemo_rl.models.generation.vllm.vllm_generation import VllmGeneration

    stub = _generation_stub({"vllm:num_preemptions_total": 1.0})
    stub._get_raw_spec_counters = MagicMock(side_effect=RuntimeError("reader gone"))

    assert VllmGeneration.get_step_metrics(stub) == {}
    # Reset even on failure, so the next step's snapshot is not seen as a double.
    assert stub._step_metrics_snapshot is None


def test_step_metrics_are_returned_when_the_snapshot_reads_cleanly():
    from nemo_rl.models.generation.vllm.vllm_generation import VllmGeneration

    stub = _generation_stub({})
    metrics = VllmGeneration.get_step_metrics(stub)

    assert isinstance(metrics, dict)
    assert stub._step_metrics_snapshot is None


def test_step_metrics_reuse_the_end_snapshot_without_gaps():
    from nemo_rl.models.generation.vllm.vllm_generation import VllmGeneration

    stub = _generation_stub({"vllm:generation_tokens": 10.0})
    stub._get_raw_spec_counters = MagicMock(
        side_effect=[
            {"vllm:generation_tokens": 30.0},
            {"vllm:generation_tokens": 65.0},
        ]
    )

    first = VllmGeneration.get_step_metrics(stub, keep_snapshot=True)
    second = VllmGeneration.get_step_metrics(stub, keep_snapshot=True)

    assert first["vllm/generation_tokens"] == 20.0
    assert second["vllm/generation_tokens"] == 35.0
    assert stub._get_raw_spec_counters.call_count == 2
    assert stub._step_metrics_snapshot == {"vllm:generation_tokens": 65.0}


def test_continuous_step_metrics_recover_after_a_failed_read():
    from nemo_rl.models.generation.vllm.vllm_generation import VllmGeneration

    stub = _generation_stub({"vllm:generation_tokens": 10.0})
    stub._get_raw_spec_counters = MagicMock(
        side_effect=[
            RuntimeError("reader gone"),
            {"vllm:generation_tokens": 30.0},
            {"vllm:generation_tokens": 65.0},
        ]
    )

    assert VllmGeneration.get_step_metrics(stub, keep_snapshot=True) == {}
    assert stub._step_metrics_snapshot is None
    assert VllmGeneration.get_step_metrics(stub, keep_snapshot=True) == {}
    assert stub._step_metrics_snapshot == {"vllm:generation_tokens": 30.0}
    metrics = VllmGeneration.get_step_metrics(stub, keep_snapshot=True)
    assert metrics["vllm/generation_tokens"] == 35.0


@dataclass(frozen=True)
class _PlaceholderRange:
    offset: int
    length: int
    is_embed: object | None = None


def test_remap_multimodal_placeholders_handles_accumulated_per_item_shift():
    embed_mask = object()
    media_tokens = [19, 18, 18, 20]
    template_token_ids = [1, *media_tokens, 13, 2, *media_tokens, 13, 3, 21, 21, 22]
    final_token_ids = [1, *media_tokens, 2, *media_tokens, 3, 21, 21, 22]
    placeholders = {
        # Deliberately list modalities in the opposite order from prompt order.
        "audio": [_PlaceholderRange(offset=13, length=3)],
        "image": [
            _PlaceholderRange(offset=1, length=4),
            _PlaceholderRange(offset=7, length=4, is_embed=embed_mask),
        ],
    }

    result = remap_multimodal_placeholders(
        template_token_ids=template_token_ids,
        final_token_ids=final_token_ids,
        mm_placeholders=placeholders,
    )

    assert [item.offset for item in result["image"]] == [1, 6]
    assert result["image"][1].is_embed is embed_mask
    assert result["audio"] == [_PlaceholderRange(offset=11, length=3)]


def test_remap_multimodal_placeholders_reuses_a_span_shared_by_two_modalities():
    """Coincident ranges must both land on the one span they describe.

    vLLM's Qwen2.5-Omni use_audio_in_video path derives the audio range from
    its paired video range, reusing start_idx and tokens and differing only in
    is_embed -- so the two ranges are identical. Consuming the span for the
    first would leave the second unfindable.
    """
    media_tokens = [19, 18, 18]
    template_token_ids = [1, 2, *media_tokens, 9]
    final_token_ids = [1, *media_tokens, 9]
    embed_mask = object()

    result = remap_multimodal_placeholders(
        template_token_ids=template_token_ids,
        final_token_ids=final_token_ids,
        mm_placeholders={
            "video": [_PlaceholderRange(offset=2, length=3)],
            "audio": [_PlaceholderRange(offset=2, length=3, is_embed=embed_mask)],
        },
    )

    assert [item.offset for item in result["video"]] == [1]
    assert [item.offset for item in result["audio"]] == [1]
    assert result["audio"][0].is_embed is embed_mask


def test_remap_multimodal_placeholders_without_media_returns_empty():
    """The shortcut also covers a changed prompt that carries no media."""
    assert (
        remap_multimodal_placeholders(
            template_token_ids=[1, 2, 3],
            final_token_ids=[9, 9, 1, 2, 3],
            mm_placeholders={},
        )
        == {}
    )


def test_remap_multimodal_placeholders_fails_closed_when_span_is_missing():
    with pytest.raises(ValueError, match="Could not locate image placeholder range 0"):
        remap_multimodal_placeholders(
            template_token_ids=[1, 18, 18, 2],
            final_token_ids=[1, 2],
            mm_placeholders={"image": [_PlaceholderRange(offset=1, length=2)]},
        )


def test_remap_multimodal_placeholders_noop_returns_detached_containers():
    """The unchanged-prompt shortcut must still hand back its own lists.

    Returning the caller's lists aliases them into engine_prompt, so a later
    in-place edit of one silently rewrites the other.
    """
    original = _PlaceholderRange(offset=1, length=2)
    placeholders = {"image": [original]}

    result = remap_multimodal_placeholders(
        template_token_ids=[1, 18, 18, 2],
        final_token_ids=[1, 18, 18, 2],
        mm_placeholders=placeholders,
    )

    assert result == placeholders
    assert result["image"] is not placeholders["image"]
    assert result["image"][0] is original


@pytest.mark.parametrize(
    "offset,length",
    [(-1, 2), (1, 0), (2, 3)],
    ids=["negative-offset", "zero-length", "runs-past-template"],
)
def test_remap_multimodal_placeholders_rejects_out_of_range_input(offset, length):
    """A range vLLM never could have produced is a bug, not something to remap.

    Without the guard, ``template_token_ids[offset : offset + length]`` slices
    silently short (or wraps for a negative offset) and the span is then
    matched -- and moved -- against the wrong tokens.
    """
    with pytest.raises(ValueError, match="Invalid image placeholder range 0"):
        remap_multimodal_placeholders(
            template_token_ids=[1, 18, 18, 2],
            final_token_ids=[1, 18, 18],
            mm_placeholders={"image": [{"offset": offset, "length": length}]},
        )


def test_remap_multimodal_placeholders_rejects_unsupported_range_type():
    """Only mappings and dataclasses can be rebuilt with a new offset."""

    class _OpaqueRange:
        offset = 1
        length = 2

    with pytest.raises(TypeError, match="got _OpaqueRange"):
        remap_multimodal_placeholders(
            template_token_ids=[1, 18, 18, 2],
            final_token_ids=[9, 1, 18, 18, 2],
            mm_placeholders={"image": [_OpaqueRange()]},
        )


def test_remap_multimodal_placeholders_uses_splice_for_exact_suffix_shift():
    """With the splice known, suffix spans move arithmetically.

    The exact prefix [11, 12, 13, 2] replaces the template history
    [11, 1001, 2]; the suffix (including the image run) is copied verbatim and
    shifts by model_cut_end - template_cut_start = 3 - 2 = +1. A search would
    find the same span here, but the arithmetic remap also disambiguates
    identical pad runs that happen to appear earlier in the final prompt.
    """
    template_token_ids = [11, 1001, 2, 21, 18, 18, 18, 22]
    final_token_ids = [11, 12, 13, 2, 21, 18, 18, 18, 22]
    splice = PrefixSplice(final_token_ids, model_cut_end=3, template_cut_start=2)

    result = remap_multimodal_placeholders(
        template_token_ids=template_token_ids,
        final_token_ids=final_token_ids,
        mm_placeholders={"image": [_PlaceholderRange(offset=4, length=3)]},
        splice=splice,
    )

    assert [item.offset for item in result["image"]] == [5]


def test_remap_multimodal_placeholders_locates_prefix_media_inside_exact_prefix():
    """Spans before the cut are searched only inside the exact model prefix."""
    media = [18, 18]
    # history: <image run> then an assistant answer retokenized by the template
    template_token_ids = [1, *media, 1001, 2, 5, *media, 6]
    # exact prefix keeps the run and the model's own answer tokens
    final_token_ids = [1, *media, 12, 13, 2, 5, *media, 6]
    splice = PrefixSplice(final_token_ids, model_cut_end=6, template_cut_start=5)

    result = remap_multimodal_placeholders(
        template_token_ids=template_token_ids,
        final_token_ids=final_token_ids,
        mm_placeholders={
            "image": [
                _PlaceholderRange(offset=1, length=2),
                _PlaceholderRange(offset=6, length=2),
            ]
        },
        splice=splice,
    )

    assert [item.offset for item in result["image"]] == [1, 7]


@pytest.mark.parametrize("prefix_shift", [0, 3])
@pytest.mark.parametrize(
    "history,spans",
    [
        ([1, 7, 8, 9, 9, 9, 10, 7, 8, 9, 9, 9, 10, 7, 2], [(1, 7), (7, 7)]),
        ([1, 18, 18, 18, 18, 18, 18, 11, 2], [(1, 3), (4, 3)]),
    ],
    ids=["shared-delimiter", "adjacent-pad-runs"],
)
def test_remap_multimodal_placeholders_keeps_adjacent_prefix_ranges(
    history, spans, prefix_shift
):
    """Preserve actual overlaps without introducing overlaps in bare pad runs."""
    final_tokens = [*([99] * prefix_shift), *history, 31, 32, 2, 5, 6]
    result = remap_multimodal_placeholders(
        template_token_ids=[*history, 1001, 2, 5, 6],
        final_token_ids=final_tokens,
        mm_placeholders={
            "image": [_PlaceholderRange(offset=o, length=n) for o, n in spans]
        },
        splice=PrefixSplice(
            final_tokens,
            model_cut_end=prefix_shift + len(history) + 2,
            template_cut_start=len(history) + 1,
        ),
    )

    assert [item.offset for item in result["image"]] == [
        offset + prefix_shift for offset, _ in spans
    ]


def test_remap_multimodal_placeholders_rejects_span_crossing_splice_boundary():
    template_token_ids = [1, 18, 18, 2, 3]
    final_token_ids = [1, 9, 18, 18, 2, 3]
    splice = PrefixSplice(final_token_ids, model_cut_end=3, template_cut_start=2)

    with pytest.raises(ValueError, match="crosses the prefix splice boundary"):
        remap_multimodal_placeholders(
            template_token_ids=template_token_ids,
            final_token_ids=final_token_ids,
            mm_placeholders={"image": [_PlaceholderRange(offset=1, length=2)]},
            splice=splice,
        )


def test_remap_multimodal_placeholders_fails_closed_on_suffix_token_mismatch():
    """An arithmetic shift that lands on different tokens is a bug, not a hit."""
    template_token_ids = [1, 2, 18, 18, 3]
    final_token_ids = [1, 7, 7, 2, 18, 18, 3]
    # Deliberately wrong splice coordinates: claims a +1 shift when it is +2.
    splice = PrefixSplice(final_token_ids, model_cut_end=2, template_cut_start=1)

    with pytest.raises(ValueError, match="does not match the final prompt"):
        remap_multimodal_placeholders(
            template_token_ids=template_token_ids,
            final_token_ids=final_token_ids,
            mm_placeholders={"image": [_PlaceholderRange(offset=2, length=2)]},
            splice=splice,
        )


@pytest.mark.vllm
def test_remap_multimodal_placeholders_rebuilds_real_vllm_placeholder_range():
    """Guard the stand-in above against vLLM's actual PlaceholderRange.

    ``dataclasses.replace`` is what moves a dataclass range, and it breaks if
    vLLM ever adds an ``init=False`` field or ``__slots__``; is_embed is a real
    tensor there, and it must survive the move untouched.
    """
    from vllm.multimodal.inputs import PlaceholderRange

    is_embed = torch.tensor([True, False, True])
    result = remap_multimodal_placeholders(
        template_token_ids=[1, 18, 18, 18, 2],
        final_token_ids=[9, 9, 1, 18, 18, 18, 2],
        mm_placeholders={
            "image": [PlaceholderRange(offset=1, length=3, is_embed=is_embed)]
        },
    )

    moved = result["image"][0]
    assert isinstance(moved, PlaceholderRange)
    assert (moved.offset, moved.length) == (3, 3)
    assert moved.is_embed is is_embed


@pytest.mark.parametrize(
    ("temperature", "top_p", "top_k", "error"),
    [
        (1.0, 1.0, None, None),  # train profile
        (0.0, 0.9, -1, None),  # validation profile
        (0.7, 1.0, None, "matches neither"),
        (1.0, None, None, "top_p must be set explicitly"),
        (1.0, 1.0, 5, "must be unset or match the configured top_k \\(20\\)"),
        (1.0, 1.0, 20, None),  # the train profile pins top_k=20
        (0.0, 0.9, 20, "must be unset or match the configured top_k \\(-1\\)"),
    ],
)
def test_check_sampling_param(temperature, top_p, top_k, error) -> None:
    generation_config = {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 20,
        "val_temperature": 0.0,
        "val_top_p": 0.9,
        "val_top_k": None,
    }
    with (
        contextlib.nullcontext()
        if error is None
        else pytest.raises(ValueError, match=error)
    ):
        check_sampling_param(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            generation_config=generation_config,
        )


class TestRoutedExpertsTensorDtype:
    """The narrow-unsigned crash the carry-dtype conversion has to survive.

    vLLM can hand back expert ids as ``uint16``. ``Tensor.max()`` is not implemented
    for that dtype, so the range check widens before reducing. The dtype in these
    tests is load-bearing: ``uint8`` and every signed type implement ``max()``, so a
    test written with one of those passes against the unwidened code and pins nothing.
    """

    @pytest.fixture(autouse=True)
    def _rearm_range_check(self):
        """The range check runs once per process; re-arm it around every test."""
        previous = vllm_utils.G_ROUTED_EXPERTS_RANGE_CHECKED
        vllm_utils.G_ROUTED_EXPERTS_RANGE_CHECKED = False
        yield
        vllm_utils.G_ROUTED_EXPERTS_RANGE_CHECKED = previous

    def test_uint16_ids_convert_without_a_narrow_dtype_reduction(self):
        """The regression: max() on uint16 raises NotImplementedError("max_all")."""
        value = torch.tensor([1, 2, 3], dtype=torch.uint16)

        out = _as_routed_experts_tensor(
            value, device=torch.device("cpu"), dtype=torch.int32
        )

        assert out.dtype == torch.int32
        assert out.tolist() == [1, 2, 3]

    def test_the_dtype_this_guards_really_cannot_be_reduced_directly(self):
        """Pins the premise, so the test above cannot quietly stop testing anything.

        If a future torch implements max_all for uint16 this fails, which is the
        signal to drop the widening rather than keep carrying it untested.
        """
        with pytest.raises(NotImplementedError, match="max_all"):
            torch.tensor([1], dtype=torch.uint16).max()

    def test_an_out_of_range_uint16_id_is_rejected_rather_than_wrapped(self):
        """The widening must not cost the overflow check it exists to serve."""
        # Above int8's max of 127, so the guard fires. 200 also wraps to -56 in
        # int8, which is the silent corruption the check exists to prevent.
        value = torch.tensor([200], dtype=torch.uint16)

        with pytest.raises(ValueError, match="exceeds the resolved carry dtype"):
            _as_routed_experts_tensor(
                value, device=torch.device("cpu"), dtype=torch.int8
            )


def test_cutoff_close_keeps_image_after_template_separator():
    history = [70, 42, 71, 88, 72, 99, 198]
    template = history + [70, 18, 18, 99]
    splice = splice_prefix_tokens(
        tokenizer=None,
        thinking_markers=ThinkTagIds(open=71, close=72, turn_end=99),
        model_prefix_token_ids=[70, 42, 71, 80, 81],
        template_prefix_token_ids=history,
        template_token_ids=template,
        eos_token_id=99,
    )
    result = remap_multimodal_placeholders(
        template_token_ids=template,
        final_token_ids=splice.token_ids,
        mm_placeholders={"image": [_PlaceholderRange(offset=8, length=2)]},
        splice=splice,
    )
    assert result["image"][0].offset == 9
    assert splice.token_ids[9:11] == [18, 18]
