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

import asyncio
import gc
import itertools
import json
import tempfile
from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import ray
import torch
from PIL import Image
from transformers import AutoTokenizer

import nemo_rl.experience.rollouts as rollouts_mod
from nemo_rl.algorithms.async_utils.replay_buffer import DataPlaneCheckpointBarrier
from nemo_rl.data.collate_fn import rl_collate_fn
from nemo_rl.data.datasets.response_datasets import NemoGymDataset
from nemo_rl.data.interfaces import DatumSpec
from nemo_rl.data.llm_message_utils import batched_message_log_to_flat_message
from nemo_rl.data.multimodal_utils import (
    PackedTensor,
    attach_image_model_inputs_to_message,
    attach_processor_media_token_validity_mask,
    image_to_data_url,
)
from nemo_rl.data.processors import nemo_gym_data_processor
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.virtual_cluster import RayVirtualCluster
from nemo_rl.environments.games.sliding_puzzle import (
    SlidingPuzzleConfig,
    SlidingPuzzleEnv,
    SlidingPuzzleGameLogic,
    SlidingPuzzleMetadata,
)
from nemo_rl.environments.gym_checkpoint_adapter import GymCheckpointInstance
from nemo_rl.environments.interfaces import EnvironmentReturn
from nemo_rl.environments.nemo_gym import NemoGymShardSet
from nemo_rl.environments.nemo_gym_multi_harness import MultiHarnessRoutes
from nemo_rl.experience.dynamic_sampling import mask_sample_flagged
from nemo_rl.experience.interfaces import (
    NEMO_GYM_GROUP_ATTEMPT_KEY,
    NEMO_GYM_GROUP_ID_KEY,
    NEMO_GYM_MODEL_SAMPLING_KEY,
    NEMO_GYM_ROLLOUT_INDEX_KEY,
    NEMO_GYM_SKIP_TOKEN_CAPTURE_KEY,
    NEMO_GYM_TASK_INDEX_KEY,
)
from nemo_rl.experience.metric_utils import calculate_single_metric, pct
from nemo_rl.experience.rollout_manager import (
    AsyncNemoGymRolloutImpl,
    RolloutTimeouts,
)
from nemo_rl.experience.rollout_recovery import RecoveryGranularity
from nemo_rl.experience.rollouts import (
    _add_multimodal_generation_payload,
    _reattach_original_multimodal_payloads,
    async_generate_response_for_sample_turn,
    generate_responses_async,
    nemo_gym_rollout_hit_max_tokens,
    run_async_multi_turn_rollout,
    run_async_multi_turn_rollout_groups,
    run_async_nemo_gym_rollout,
    run_multi_turn_rollout,
    run_nemo_gym_rollout_sync,
    run_sample_multi_turn_rollout,
)
from nemo_rl.models.generation import configure_generation_config
from nemo_rl.models.generation.vllm import VllmConfig, VllmGeneration

# These are all fixtures
from tests.unit.environments.test_nemo_gym import (
    cluster,  # noqa: F401
    nemo_gym,  # noqa: F401
    nemo_gym_sanity_test_data,  # noqa: F401
    nemo_gym_tokenizer,  # noqa: F401
    nemo_gym_vllm_generation,  # noqa: F401
)

# Import the test environment definitions
from tests.unit.test_envs import (
    MultiStepCalcMetadata,
    MultiStepCalculatorEnv,
    _MultiStepCalculatorLogic,
)


def _initial_gym_image_batch() -> BatchedDataDict:
    image_url = image_to_data_url(Image.new("RGB", (2, 3), color="red"))
    return BatchedDataDict(
        {
            "message_log": [[{"role": "user", "content": ""}]],
            "extra_env_info": [
                {
                    "responses_create_params": {
                        "input": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "input_image", "image_url": image_url}
                                ],
                            }
                        ]
                    }
                }
            ],
        }
    )


@pytest.mark.parametrize("materialized", [False, True], ids=["flat", "materialized"])
def test_attach_initial_nemo_gym_image_payloads_attaches_once(
    monkeypatch, materialized
):
    batch = _initial_gym_image_batch()
    if materialized:
        batch["extra_env_info"][0] = {
            "task_id": {"taskset": "vision:train", "task_id": "image-1"},
            "task_input": batch["extra_env_info"][0],
        }
    attached = PackedTensor(torch.ones(1, 3, 2, 3), dim_to_pack=0)

    class _Processor:
        image_processor = object()

    processor = _Processor()
    calls = []

    def fake_attach(message, *, images, processor, pad_dynamic_image_shapes=False):
        calls.append((message, images, processor, pad_dynamic_image_shapes))
        message["pixel_values"] = attached

    monkeypatch.setattr(
        rollouts_mod, "attach_image_model_inputs_to_message", fake_attach
    )

    rollouts_mod.attach_initial_nemo_gym_image_payloads(batch, processor, env_config={})
    rollouts_mod.attach_initial_nemo_gym_image_payloads(batch, processor, env_config={})

    assert len(calls) == 1
    assert calls[0][0] is batch["message_log"][0][0]
    assert calls[0][1][0].size == (2, 3)
    assert calls[0][2] is processor
    assert calls[0][3] is False
    assert batch["message_log"][0][0]["pixel_values"] is attached


def test_attach_initial_nemo_gym_image_payloads_requires_processor():
    batch = _initial_gym_image_batch()

    with pytest.raises(
        ValueError,
        match="requires the multimodal processor",
    ):
        rollouts_mod.attach_initial_nemo_gym_image_payloads(batch, None, env_config={})


def test_attach_initial_nemo_gym_image_payloads_requires_a_user_message():
    """An image-bearing prompt with no user turn must fail loudly, not silently."""
    batch = _initial_gym_image_batch()
    batch["message_log"] = [[{"role": "assistant", "content": "no user turn"}]]

    class _Processor:
        image_processor = object()

    with pytest.raises(
        ValueError,
        match="no user message to attach to",
    ):
        rollouts_mod.attach_initial_nemo_gym_image_payloads(
            batch, _Processor(), env_config={}
        )


def test_attach_image_model_inputs_keeps_rollout_tokens_and_packs_media():
    """Media arrives as PackedTensor; rollout token_ids stay authoritative."""

    class _ImageProcessor:
        model_input_names = ["pixel_values"]

    class _TextTokenizer:
        model_input_names = ["input_ids"]

        def convert_tokens_to_ids(self, token):
            assert token == "<image>"
            return 8

    class _Processor:
        image_token = "<image>"
        image_processor = _ImageProcessor()
        tokenizer = _TextTokenizer()
        model_input_names = ["input_ids", "pixel_values"]

        def __call__(self, *, text, images, return_tensors):
            assert text == "<image>" * len(images)
            assert return_tensors == "pt"
            red_values = [image.getpixel((0, 0))[0] for image in images]
            return {
                "input_ids": torch.tensor([[101, 102]]),
                "pixel_values": torch.tensor(red_values, dtype=torch.float32).view(
                    -1, 1
                ),
            }

    rollout_tokens = torch.tensor([7, 8, 9])
    message = {"role": "user", "content": "", "token_ids": rollout_tokens}
    images = [Image.new("RGB", (2, 3), color="red")]

    attach_image_model_inputs_to_message(message, images=images, processor=_Processor())

    packed = message["pixel_values"]
    assert isinstance(packed, PackedTensor)
    torch.testing.assert_close(packed.as_tensor(), torch.tensor([[255.0]]))
    # The processor's own input_ids are deliberately dropped so the rollout's
    # token_ids remain authoritative.
    assert message["token_ids"] is rollout_tokens
    assert "input_ids" not in message
    torch.testing.assert_close(
        message["media_token_validity_mask"], torch.tensor([False, True, False])
    )


def test_attach_image_model_inputs_is_a_noop_without_images_or_processor():
    message = {"role": "user", "content": "", "token_ids": torch.tensor([1])}

    attach_image_model_inputs_to_message(message, images=[], processor=object())
    attach_image_model_inputs_to_message(
        message, images=[Image.new("RGB", (2, 3))], processor=None
    )

    assert set(message) == {"role", "content", "token_ids"}


def test_reattach_preserves_rollout_matched_media_marker():
    """Media the Gym actor attached rollout-matched must not be overwritten.

    Provenance is the explicit marker, not key presence: an unmarked
    placeholder value is still replaced (see the neighboring test), while a
    marked turn keeps its actor-attached tensors and the marker is consumed.
    """
    from nemo_rl.data.multimodal_utils import ROLLOUT_MATCHED_MEDIA_KEY

    static_image = PackedTensor(torch.tensor([[1.0]]), dim_to_pack=0)
    rollout_matched = PackedTensor(torch.tensor([[9.0]]), dim_to_pack=0)
    original_logs = [
        [
            {"role": "user", "content": "first", "pixel_values": static_image},
        ]
    ]
    results = [
        {
            "_initial_multimodal_data_omitted": True,
            "input_message_log": [
                {"role": "user", "content": "first"},
            ],
            "message_log": [
                {
                    "role": "user",
                    "content": "first",
                    "pixel_values": rollout_matched,
                    ROLLOUT_MATCHED_MEDIA_KEY: True,
                },
            ],
        }
    ]

    _reattach_original_multimodal_payloads(results, original_logs)

    marked_user = results[0]["message_log"][0]
    assert marked_user["pixel_values"] is rollout_matched
    assert ROLLOUT_MATCHED_MEDIA_KEY not in marked_user
    # The unmarked representation is still restored from the static source.
    assert results[0]["input_message_log"][0]["pixel_values"] is static_image


def test_processor_media_mask_rejects_unknown_token_fallback():
    tokenizer = SimpleNamespace(
        unk_token_id=0,
        convert_tokens_to_ids=lambda _token: 0,
    )
    processor = SimpleNamespace(image_token="<image>", tokenizer=tokenizer)
    message = {
        "role": "user",
        "content": "",
        "token_ids": torch.tensor([0, 7]),
    }

    attach_processor_media_token_validity_mask(message, processor)

    assert "media_token_validity_mask" not in message


def test_reattach_original_multimodal_payloads_is_media_only_and_turn_aligned():
    first_image = PackedTensor(torch.tensor([[1.0]]), dim_to_pack=0)
    second_image = PackedTensor(torch.tensor([[2.0]]), dim_to_pack=0)
    first_media_mask = torch.tensor([False, True])
    original_logs = [
        [
            {
                "role": "user",
                "content": "first",
                "token_ids": torch.tensor([1, 7]),
                "pixel_values": first_image,
                "media_token_validity_mask": first_media_mask,
                "request_metadata": {"must_not": "reattach"},
            },
            {"role": "assistant", "content": "answer"},
            {
                "role": "user",
                "content": "second",
                "pixel_values": second_image,
                "vllm_multi_modal_data": {"video": "video.mp4"},
            },
        ]
    ]
    results = [
        {
            "_initial_multimodal_data_omitted": True,
            "input_message_log": [
                {
                    "role": "user",
                    "content": "first",
                    "token_ids": torch.tensor([7, 2, 7]),
                },
                {"role": "user", "content": "second", "token_ids": torch.tensor([3])},
            ],
            "message_log": [
                {"role": "system", "content": "system"},
                {
                    "role": "user",
                    "content": "first",
                    "token_ids": torch.tensor([7, 2, 7]),
                    "pixel_values": "remote placeholder",
                },
                {
                    "role": "assistant",
                    "content": "answer",
                    "token_ids": torch.tensor([7]),
                    "generation_logprobs": torch.tensor([0.1]),
                },
                {"role": "user", "content": "second", "token_ids": torch.tensor([3])},
            ],
        }
    ]

    _reattach_original_multimodal_payloads(results, original_logs)

    for log_key in ("input_message_log", "message_log"):
        user_messages = [
            message for message in results[0][log_key] if message["role"] == "user"
        ]
        assert user_messages[0]["pixel_values"] is first_image
        torch.testing.assert_close(
            user_messages[0]["media_token_validity_mask"],
            torch.tensor([True, False, True]),
        )
        assert user_messages[0]["media_token_validity_mask"] is not first_media_mask
        assert user_messages[1]["pixel_values"] is second_image
        assert user_messages[1]["vllm_multi_modal_data"] == {"video": "video.mp4"}
        assert "request_metadata" not in user_messages[0]
    generated_assistant = results[0]["message_log"][2]
    assert generated_assistant["role"] == "assistant"
    assert "media_token_validity_mask" not in generated_assistant


@pytest.mark.parametrize("has_target_mask", [True, False])
def test_reattach_keeps_target_mask_when_source_is_untokenized(has_target_mask):
    """Deduplicated generic Gym prompts carry an empty mask on empty token_ids."""
    image = PackedTensor(torch.tensor([[1.0]]), dim_to_pack=0)
    target_mask = torch.tensor([False, True, False])
    target = {"role": "user", "content": "", "token_ids": torch.tensor([7, 8, 9])}
    if has_target_mask:
        target["media_token_validity_mask"] = target_mask
    source = {
        "role": "user",
        "content": "",
        "token_ids": torch.tensor([], dtype=torch.long),
        "media_token_validity_mask": torch.tensor([], dtype=torch.bool),
        "pixel_values": image,
    }
    results = [{"_initial_multimodal_data_omitted": True, "message_log": [target]}]

    _reattach_original_multimodal_payloads(results, [[source]])

    assert target["pixel_values"] is image
    if has_target_mask:
        assert target["media_token_validity_mask"] is target_mask
    else:
        # Left to the GRPO fallback, which derives the mask from attached media.
        assert "media_token_validity_mask" not in target


@pytest.mark.parametrize("omission_marker", [False, None])
def test_reattach_keeps_authoritative_changed_gym_media(omission_marker):
    original_media = PackedTensor(torch.tensor([[1.0]]), dim_to_pack=0)
    effective_media = PackedTensor(torch.tensor([[2.0]]), dim_to_pack=0)
    result = {
        "message_log": [
            {
                "role": "user",
                "content": "",
                "pixel_values": effective_media,
            }
        ],
    }
    if omission_marker is not None:
        result["_initial_multimodal_data_omitted"] = omission_marker
    results = [result]
    original_logs = [
        [
            {
                "role": "user",
                "content": "",
                "pixel_values": original_media,
            }
        ]
    ]

    _reattach_original_multimodal_payloads(results, original_logs)

    assert results[0]["message_log"][0]["pixel_values"] is effective_media
    assert "_initial_multimodal_data_omitted" not in results[0]


def test_nemo_gym_initial_media_stays_compact_through_replay_and_policy_flatten():
    generations = 16
    initial_media = PackedTensor(torch.ones(1, 3, 2, 2), dim_to_pack=0)
    prompt_batch = BatchedDataDict(
        {
            "message_log": [
                [
                    {
                        "role": "user",
                        "content": "",
                        "token_ids": torch.tensor([], dtype=torch.long),
                        "pixel_values": initial_media,
                    }
                ]
            ]
        }
    )
    repeated = prompt_batch.repeat_interleave(generations, share_immutable_media=True)
    results = [
        {
            "_initial_multimodal_data_omitted": True,
            "input_message_log": [
                {
                    "role": "user",
                    "content": "",
                    "token_ids": torch.tensor([1]),
                }
            ],
            "message_log": [
                {
                    "role": "user",
                    "content": "",
                    "token_ids": torch.tensor([1]),
                },
                {
                    "role": "assistant",
                    "content": "",
                    "token_ids": torch.tensor([2]),
                },
            ],
        }
        for _ in range(generations)
    ]

    _reattach_original_multimodal_payloads(results, repeated["message_log"])
    replay_batch = BatchedDataDict(
        {"message_log": [result["message_log"] for result in results]}
    )
    flat, _ = batched_message_log_to_flat_message(replay_batch["message_log"])
    media = flat["pixel_values"]

    assert media.deduplication_enabled
    assert len(media) == generations
    assert sum(media.logical_segment_counts_by_row()) == generations
    assert len(media.tensors) == 1
    assert media.as_tensor().shape == (generations, 3, 2, 2)


def test_dedup_generation_sends_only_vllm_ready_media():
    class _Generation:
        cfg = {"backend": "vllm"}

    pixel_values = PackedTensor(torch.tensor([[1.0]]), dim_to_pack=0)
    flat_messages = BatchedDataDict(
        {
            "token_ids": torch.tensor([[1, 2]]),
            "pixel_values": pixel_values,
        }
    )
    active_batch = BatchedDataDict(
        {
            "vllm_content": ["<image> describe"],
            "vllm_multi_modal_data": [{"image": torch.ones(1, 2)}],
        }
    )
    compact_generation_input = BatchedDataDict()

    _add_multimodal_generation_payload(
        compact_generation_input,
        flat_messages,
        active_batch,
        _Generation(),
        deduplicate_multimodal_data=True,
    )

    assert "pixel_values" not in compact_generation_input
    assert compact_generation_input["vllm_content"] == ["<image> describe"]
    assert (
        compact_generation_input["vllm_multi_modal_data"]
        is active_batch["vllm_multi_modal_data"]
    )

    later_turn_batch = BatchedDataDict(
        {
            "vllm_content": [None],
            "vllm_multi_modal_data": active_batch["vllm_multi_modal_data"],
        }
    )
    later_turn_generation_input = BatchedDataDict()
    _add_multimodal_generation_payload(
        later_turn_generation_input,
        flat_messages,
        later_turn_batch,
        _Generation(),
        deduplicate_multimodal_data=True,
    )
    assert "pixel_values" not in later_turn_generation_input
    assert later_turn_generation_input["vllm_content"] == [None]
    assert (
        later_turn_generation_input["vllm_multi_modal_data"]
        is active_batch["vllm_multi_modal_data"]
    )

    legacy_generation_input = BatchedDataDict()
    _add_multimodal_generation_payload(
        legacy_generation_input,
        flat_messages,
        active_batch,
        _Generation(),
        deduplicate_multimodal_data=False,
    )
    assert legacy_generation_input["pixel_values"] is pixel_values


def test_dedup_generation_keeps_policy_media_for_unconsumed_metadata():
    class _Generation:
        cfg = {"backend": "vllm"}

    input_features = PackedTensor(torch.tensor([[1.0]]), dim_to_pack=0)
    flat_messages = BatchedDataDict(
        {
            "token_ids": torch.tensor([[1, 2]]),
            "input_features": input_features,
        }
    )
    active_batch = BatchedDataDict(
        {
            "vllm_content": [[{"type": "audio", "audio": "/tmp/unconsumed-audio.wav"}]],
            "vllm_audio_paths": [["/tmp/unconsumed-audio.wav"]],
        }
    )
    generation_input = BatchedDataDict()

    _add_multimodal_generation_payload(
        generation_input,
        flat_messages,
        active_batch,
        _Generation(),
        deduplicate_multimodal_data=True,
    )

    assert generation_input["input_features"] is input_features
    assert generation_input["vllm_content"] is active_batch["vllm_content"]
    assert "vllm_audio_paths" not in generation_input


MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


class TestCalculateSingleMetric:
    """Unit tests for calculate_single_metric function."""

    def test_single_value_returns_nan_for_stddev(self):
        """Test that stddev returns nan when given a single value (GitHub issue #1411)."""
        import math

        result = calculate_single_metric([42.0], batch_size=1, key_name="test")

        assert result["test/mean"] == 42.0
        assert result["test/max"] == 42.0
        assert result["test/min"] == 42.0
        assert result["test/median"] == 42.0
        assert result["test/histogram"] == [42.0]
        assert math.isnan(result["test/stddev"]), (
            "stddev should be nan for single value"
        )

    def test_multiple_values_computes_stddev(self):
        """Test that stddev is computed correctly for multiple values."""
        result = calculate_single_metric([1.0, 2.0, 3.0], batch_size=3, key_name="test")

        assert result["test/mean"] == 2.0
        assert result["test/max"] == 3.0
        assert result["test/min"] == 1.0
        assert result["test/median"] == 2.0
        assert abs(result["test/stddev"] - 1.0) < 1e-9  # stdev of [1,2,3] is 1.0
        assert result["test/histogram"] == [1.0, 2.0, 3.0]

    def test_two_identical_values_returns_zero_stddev(self):
        """Test that stddev is 0 when all values are identical."""
        result = calculate_single_metric([5.0, 5.0], batch_size=2, key_name="test")

        assert result["test/stddev"] == 0.0


class TestPct:
    """Unit tests for pct percentile helper."""

    def test_empty_returns_zero(self):
        """Test that an empty input short-circuits to 0.0."""
        assert pct([], 95) == 0.0

    def test_returns_float_for_int_input(self):
        """Test that integer input is coerced to float on return."""
        result = pct([3, 1, 2], 50)
        assert isinstance(result, float)
        assert result == 2.0

    def test_sorts_unsorted_input(self):
        """Test that pct sorts before indexing."""
        assert pct([5, 1, 3], 95) == 5.0

    def test_p95_small_list_clamps_to_max(self):
        """Test that p95 on a 5-element list clamps to the last index."""
        assert pct([1, 2, 3, 4, 5], 95) == 5.0

    def test_p99_clamps_to_last_index(self):
        """Test that p99 on a 5-element list clamps to the last index."""
        assert pct([1, 2, 3, 4, 5], 99) == 5.0

    def test_single_value(self):
        """Test that a single-element input returns that element."""
        assert pct([42], 95) == 42.0

    def test_median_like_p50(self):
        """Test that p50 lands on the upper-mid element (int truncation, no interpolation)."""
        assert pct([10, 20, 30, 40], 50) == 30.0


class _DummyTokenizer:
    pad_token_id = 0

    def __call__(self, text, return_tensors=True, add_special_tokens=False):
        class _Tokens:
            input_ids = torch.tensor([[7]], dtype=torch.int64)

        return _Tokens()

    def batch_decode(self, generated_ids, skip_special_tokens=True):
        return ["ok" for _ in generated_ids]


class _DummySGLangGeneration:
    def __init__(self, use_async_rollouts=False):
        self.sglang_cfg = {
            "backend": "sglang",
            "use_async_rollouts": use_async_rollouts,
        }

    async def generate_async(self, data, greedy=False):
        yield (
            0,
            BatchedDataDict(
                {
                    "output_ids": torch.tensor([[1, 2]]),
                    "logprobs": torch.zeros((1, 2), dtype=torch.float32),
                    "generation_lengths": torch.tensor([1], dtype=torch.long),
                    "unpadded_sequence_lengths": torch.tensor([2], dtype=torch.long),
                    "truncated": torch.tensor([False], dtype=torch.bool),
                }
            ),
        )


class _CapturingAsyncVllmGeneration:
    cfg = {"backend": "vllm", "vllm_cfg": {"async_engine": True}}

    def __init__(self):
        self.generation_input = None

    async def generate_async(self, data, greedy=False):
        self.generation_input = data
        input_length = int(data["input_lengths"][0])
        output_ids = torch.cat(
            (data["input_ids"][0, :input_length], torch.tensor([9]))
        ).unsqueeze(0)
        yield (
            0,
            BatchedDataDict(
                {
                    "output_ids": output_ids,
                    "logprobs": torch.zeros_like(output_ids, dtype=torch.float32),
                    "generation_lengths": torch.tensor([1], dtype=torch.long),
                    "unpadded_sequence_lengths": torch.tensor(
                        [input_length + 1], dtype=torch.long
                    ),
                    "truncated": torch.tensor([False], dtype=torch.bool),
                }
            ),
        )


class _CapturingSyncVllmGeneration:
    cfg = {"backend": "vllm"}

    def __init__(self):
        self.calls = []

    def generate(self, data, greedy=False):
        self.calls.append(
            {
                "input_ids": data["input_ids"].clone(),
                "input_lengths": data["input_lengths"].clone(),
                "vllm_content": list(data.get("vllm_content", [])),
                "vllm_multi_modal_data": data.get("vllm_multi_modal_data"),
                "has_policy_media": "pixel_values" in data,
                "max_new_tokens_for_sample": data.get("max_new_tokens_for_sample"),
            }
        )
        input_lengths = data["input_lengths"].to(dtype=torch.long)
        output_ids = torch.zeros(
            (len(input_lengths), int(input_lengths.max().item()) + 1),
            dtype=torch.long,
        )
        for row, input_length in enumerate(input_lengths.tolist()):
            output_ids[row, :input_length] = data["input_ids"][row, :input_length]
            output_ids[row, input_length] = 9
        return BatchedDataDict(
            {
                "output_ids": output_ids,
                "logprobs": torch.zeros_like(output_ids, dtype=torch.float32),
                "generation_lengths": torch.ones(len(input_lengths), dtype=torch.long),
                "unpadded_sequence_lengths": input_lengths + 1,
                "truncated": torch.zeros(len(input_lengths), dtype=torch.bool),
            }
        )


@pytest.mark.parametrize("deduplicate_multimodal_data", [False, True])
def test_sync_vlm_multiturn_drops_stale_vllm_content(
    monkeypatch, deduplicate_multimodal_data
):
    generation = _CapturingSyncVllmGeneration()
    image = torch.ones(3, 2, 2)
    policy_media = PackedTensor(torch.ones(1, 3, 2, 2), dim_to_pack=0)
    reward_calls = []

    def fake_rewards(batch, task_to_env):
        reward_calls.append(None)
        return EnvironmentReturn(
            observations=[{"role": "user", "content": "next"}],
            metadata=[None],
            next_stop_strings=[None],
            rewards=torch.tensor([0.0]),
            terminateds=torch.tensor([len(reward_calls) >= 2]),
            answers=[None],
        )

    monkeypatch.setattr(
        "nemo_rl.experience.rollouts.calculate_rewards",
        fake_rewards,
    )

    run_multi_turn_rollout(
        policy_generation=generation,
        input_batch=BatchedDataDict(
            {
                "message_log": [
                    [
                        {
                            "role": "user",
                            "content": "",
                            "token_ids": torch.tensor([1]),
                            "pixel_values": policy_media,
                        }
                    ]
                ],
                "extra_env_info": [None],
                "task_name": ["vlm"],
                "stop_strings": [None],
                "idx": [0],
                "vllm_content": ["<image> initial prompt"],
                "vllm_multi_modal_data": [{"image": image}],
            }
        ),
        tokenizer=_DummyTokenizer(),
        task_to_env={},
        max_seq_len=32,
        max_rollout_turns=2,
        deduplicate_multimodal_data=deduplicate_multimodal_data,
    )

    assert len(generation.calls) == 2
    assert generation.calls[0]["vllm_content"] == ["<image> initial prompt"]
    assert generation.calls[1]["vllm_content"] == [None]
    assert generation.calls[0]["vllm_multi_modal_data"][0]["image"] is image
    assert generation.calls[1]["vllm_multi_modal_data"][0]["image"] is image
    assert generation.calls[0]["input_ids"][0, :1].tolist() == [1]
    assert generation.calls[1]["input_ids"][0, :3].tolist() == [1, 9, 7]
    # Deduplication sends only the vLLM-ready media; flag-off also sends the
    # policy-ready representation. Without this the two legs are identical.
    assert [call["has_policy_media"] for call in generation.calls] == [
        not deduplicate_multimodal_data
    ] * 2


def test_async_vlm_generation_receives_exact_compact_vllm_media_payload():
    generation = _CapturingAsyncVllmGeneration()
    policy_media = PackedTensor(torch.ones(1, 3, 2, 2), dim_to_pack=0)
    image = torch.ones(3, 2, 2)
    audio = torch.ones(16)
    video = torch.ones(2, 3, 2, 2)
    message_log = [
        {
            "role": "user",
            "content": "",
            "token_ids": torch.tensor([1]),
            "pixel_values": policy_media,
        }
    ]

    asyncio.run(
        async_generate_response_for_sample_turn(
            generation,
            message_log,
            None,
            _DummyTokenizer(),
            max_seq_len=32,
            sample_multimodal_data={
                "vllm_content": "<image><audio><video>",
                "vllm_multi_modal_data": {
                    "image": image,
                    "audio": (audio, 16_000),
                    "video": video,
                },
            },
            deduplicate_multimodal_data=True,
        )
    )

    generation_input = generation.generation_input
    assert generation_input is not None
    assert "pixel_values" not in generation_input
    assert generation_input["vllm_content"] == ["<image><audio><video>"]
    assert generation_input["vllm_multi_modal_data"][0]["image"] is image
    assert generation_input["vllm_multi_modal_data"][0]["audio"][0] is audio
    assert generation_input["vllm_multi_modal_data"][0]["video"] is video


def test_async_vlm_generation_uses_policy_media_without_vllm_payload():
    generation = _CapturingAsyncVllmGeneration()
    policy_media = PackedTensor(torch.ones(1, 3, 2, 2), dim_to_pack=0)
    message_log = [
        {
            "role": "user",
            "content": "",
            "token_ids": torch.tensor([1]),
            "pixel_values": policy_media,
        }
    ]

    asyncio.run(
        async_generate_response_for_sample_turn(
            generation,
            message_log,
            None,
            _DummyTokenizer(),
            max_seq_len=32,
            deduplicate_multimodal_data=True,
        )
    )

    generation_input = generation.generation_input
    assert generation_input is not None
    assert torch.equal(
        generation_input["pixel_values"].as_tensor(), policy_media.as_tensor()
    )


@pytest.mark.parametrize("deduplicate_multimodal_data", [False, True])
def test_async_vlm_multiturn_drops_stale_vllm_content(
    monkeypatch, deduplicate_multimodal_data
):
    calls = []
    image = torch.ones(3, 2, 2)
    policy_media = PackedTensor(torch.ones(1, 3, 2, 2), dim_to_pack=0)

    async def fake_generate(
        policy_generation,
        sample_message_log,
        sample_stop_strings,
        tokenizer,
        max_seq_len,
        greedy=False,
        *,
        sample_multimodal_data=None,
        deduplicate_multimodal_data=False,
        sample_extra_env_info=None,
    ):
        calls.append(
            {
                "message_log": deepcopy(sample_message_log),
                "multimodal": dict(sample_multimodal_data or {}),
                "dedup": deduplicate_multimodal_data,
            }
        )
        updated = deepcopy(sample_message_log)
        updated.append(
            {
                "role": "assistant",
                "content": "ok",
                "token_ids": torch.tensor([9]),
                "generation_logprobs": torch.tensor([0.0]),
            }
        )
        input_length = sum(len(message["token_ids"]) for message in sample_message_log)
        return updated, torch.tensor([9]), torch.tensor(input_length), {}

    async def fake_rewards(batch, task_to_env):
        terminated = len(calls) >= 2
        return EnvironmentReturn(
            observations=[{"role": "user", "content": "next"}],
            metadata=[None],
            next_stop_strings=[None],
            rewards=torch.tensor([0.0]),
            terminateds=torch.tensor([terminated]),
            answers=[None],
        )

    monkeypatch.setattr(
        "nemo_rl.experience.rollouts.async_generate_response_for_sample_turn",
        fake_generate,
    )
    monkeypatch.setattr(
        "nemo_rl.experience.rollouts.calculate_rewards_async",
        fake_rewards,
    )

    asyncio.run(
        run_sample_multi_turn_rollout(
            sample_idx=0,
            initial_sample_state={
                "message_log": [
                    {
                        "role": "user",
                        "content": "",
                        "token_ids": torch.tensor([1]),
                        "pixel_values": policy_media,
                    }
                ],
                "extra_env_info": None,
                "task_name": "vlm",
                "vllm_content": "<image> initial prompt",
                "vllm_multi_modal_data": {"image": image},
            },
            policy_generation=object(),
            tokenizer=_DummyTokenizer(),
            task_to_env={},
            max_seq_len=32,
            max_rollout_turns=2,
            deduplicate_multimodal_data=deduplicate_multimodal_data,
        )
    )

    assert len(calls) == 2
    assert calls[0]["multimodal"]["vllm_content"] == "<image> initial prompt"
    assert calls[1]["multimodal"]["vllm_content"] is None
    assert calls[0]["multimodal"]["vllm_multi_modal_data"]["image"] is image
    assert calls[1]["multimodal"]["vllm_multi_modal_data"]["image"] is image
    assert [message["token_ids"].tolist() for message in calls[1]["message_log"]] == [
        [1],
        [9],
        [7],
    ]
    # Without this the two parametrized legs assert exactly the same thing.
    assert [call["dedup"] for call in calls] == [deduplicate_multimodal_data] * 2


class _EnvAnsweringOnceAllStepsArePending:
    """An environment whose steps return only once ``expected`` of them are pending together."""

    def __init__(self, expected: int) -> None:
        self.expected = expected
        self.pending: list[asyncio.Future] = []
        self.step = SimpleNamespace(remote=self._step)

    def _step(self, messages, env_info):
        future = asyncio.get_running_loop().create_future()
        self.pending.append(future)
        if len(self.pending) == self.expected:
            for pending in self.pending:
                pending.set_result(
                    EnvironmentReturn(
                        observations=[{"role": "environment", "content": "done"}],
                        metadata=[None],
                        next_stop_strings=[None],
                        rewards=torch.tensor([1.0]),
                        terminateds=torch.tensor([True]),
                        answers=[None],
                    )
                )
        return future


def test_async_rollout_awaits_more_environment_steps_than_executor_threads(
    monkeypatch,
):
    """Every sample's environment step is in flight together, not at most 32 of them.

    The default executor of an event loop has at most 32 threads, so environment steps run
    through ``asyncio.to_thread`` would never have more than 32 pending, and this
    environment would never answer.
    """
    num_samples = 64

    async def fake_generate(policy_generation, sample_message_log, *args, **kwargs):
        updated = deepcopy(sample_message_log)
        updated.append(
            {
                "role": "assistant",
                "content": "ok",
                "token_ids": torch.tensor([9]),
                "generation_logprobs": torch.tensor([0.0]),
            }
        )
        return updated, torch.tensor([9]), torch.tensor(1), {}

    monkeypatch.setattr(
        "nemo_rl.experience.rollouts.async_generate_response_for_sample_turn",
        fake_generate,
    )
    env = _EnvAnsweringOnceAllStepsArePending(expected=num_samples)

    async def roll_out_all():
        return await asyncio.wait_for(
            asyncio.gather(
                *(
                    run_sample_multi_turn_rollout(
                        sample_idx=i,
                        initial_sample_state={
                            "message_log": [
                                {
                                    "role": "user",
                                    "content": "",
                                    "token_ids": torch.tensor([1]),
                                }
                            ],
                            "extra_env_info": None,
                            "task_name": "test",
                        },
                        policy_generation=object(),
                        tokenizer=_DummyTokenizer(),
                        task_to_env={"test": env},
                        max_seq_len=32,
                        max_rollout_turns=1,
                    )
                    for i in range(num_samples)
                )
            ),
            timeout=60.0,
        )

    results = asyncio.run(roll_out_all())

    assert len(env.pending) == num_samples
    assert [float(state["total_reward"]) for state, _ in results] == [1.0] * num_samples


def _run_capped_async_rollout(monkeypatch, generation):
    async def fake_rewards(batch, task_to_env):
        return EnvironmentReturn(
            observations=[{"role": "user", "content": "done"}],
            metadata=[{"max_new_tokens_for_sample": 4}],
            next_stop_strings=[None],
            rewards=torch.tensor([0.0]),
            terminateds=torch.tensor([True]),
            answers=[None],
        )

    monkeypatch.setattr(
        "nemo_rl.experience.rollouts.calculate_rewards_async", fake_rewards
    )
    run_async_multi_turn_rollout(
        policy_generation=generation,
        input_batch=BatchedDataDict(
            {
                "message_log": [
                    [{"role": "user", "content": "", "token_ids": torch.tensor([1])}]
                ],
                "extra_env_info": [{"max_new_tokens_for_sample": 4}],
                "task_name": ["capped"],
                "stop_strings": [None],
                "idx": [0],
            }
        ),
        tokenizer=_DummyTokenizer(),
        task_to_env={},
        max_seq_len=32,
        max_rollout_turns=1,
    )


def test_async_rollout_forwards_output_caps_to_vllm(monkeypatch):
    generation = _CapturingAsyncVllmGeneration()
    _run_capped_async_rollout(monkeypatch, generation)
    assert generation.generation_input["max_new_tokens_for_sample"] == [4]


def test_sync_rollout_forwards_output_caps_to_vllm(monkeypatch):
    generation = _CapturingSyncVllmGeneration()
    monkeypatch.setattr(
        "nemo_rl.experience.rollouts.calculate_rewards",
        lambda batch, task_to_env: EnvironmentReturn(
            observations=[{"role": "user", "content": "done"}] * 2,
            metadata=[None, None],
            next_stop_strings=[None, None],
            rewards=torch.zeros(2),
            terminateds=torch.tensor([True, True]),
            answers=[None, None],
        ),
    )
    run_multi_turn_rollout(
        policy_generation=generation,
        input_batch=BatchedDataDict(
            {
                "message_log": [
                    [{"role": "user", "content": "", "token_ids": torch.tensor([1])}]
                    for _ in range(2)
                ],
                "extra_env_info": [{"max_new_tokens_for_sample": 4}, {}],
                "task_name": ["capped", "uncapped"],
                "stop_strings": [None, None],
                "idx": [0, 1],
            }
        ),
        tokenizer=_DummyTokenizer(),
        task_to_env={},
        max_seq_len=32,
        max_rollout_turns=1,
    )
    assert [call["max_new_tokens_for_sample"] for call in generation.calls] == [
        [4, None]
    ]


def test_async_rollout_rejects_output_caps_on_non_vllm_backends(monkeypatch):
    generation = _CapturingAsyncVllmGeneration()
    generation.cfg = {"backend": "megatron"}
    with pytest.raises(ValueError, match="only supported by the vLLM"):
        _run_capped_async_rollout(monkeypatch, generation)
    assert generation.generation_input is None


@pytest.mark.parametrize(
    ("max_rollout_turns", "terminate_after_turn", "truncate_turn", "expected_events"),
    [
        # The last allowed turn reports before its reward is computed.
        (1, None, None, ["generate", "generation_done", "reward"]),
        (
            2,
            None,
            None,
            ["generate", "reward", "generate", "generation_done", "reward"],
        ),
        # So does a truncated response, which ends the rollout after its reward.
        (3, None, 1, ["generate", "generation_done", "reward"]),
        # A turn that may be followed by another reports only once the
        # environment has ended the episode.
        (2, 1, None, ["generate", "reward", "generation_done"]),
    ],
)
def test_sample_rollout_reports_generation_done_only_after_its_last_generation(
    monkeypatch, max_rollout_turns, terminate_after_turn, truncate_turn, expected_events
):
    """A refit that waits for this signal must never cut off a later generation."""
    events = []

    async def fake_generate(policy_generation, sample_message_log, *args, **kwargs):
        events.append("generate")
        updated = deepcopy(sample_message_log)
        updated.append(
            {
                "role": "assistant",
                "content": "ok",
                "token_ids": torch.tensor([9]),
                "generation_logprobs": torch.tensor([0.0]),
            }
        )
        input_length = sum(len(message["token_ids"]) for message in sample_message_log)
        truncated = events.count("generate") == truncate_turn
        return (
            updated,
            torch.tensor([9]),
            torch.tensor(input_length),
            {"_response_truncated": [truncated]},
        )

    async def fake_rewards(batch, task_to_env):
        events.append("reward")
        turns = events.count("generate")
        return EnvironmentReturn(
            observations=[{"role": "user", "content": "next"}],
            metadata=[None],
            next_stop_strings=[None],
            rewards=torch.tensor([1.0]),
            terminateds=torch.tensor([turns == terminate_after_turn]),
            answers=[None],
        )

    monkeypatch.setattr(
        "nemo_rl.experience.rollouts.async_generate_response_for_sample_turn",
        fake_generate,
    )
    monkeypatch.setattr(
        "nemo_rl.experience.rollouts.calculate_rewards_async", fake_rewards
    )

    asyncio.run(
        run_sample_multi_turn_rollout(
            sample_idx=0,
            initial_sample_state={
                "message_log": [
                    {"role": "user", "content": "", "token_ids": torch.tensor([1])}
                ],
                "extra_env_info": None,
                "task_name": "test",
            },
            policy_generation=object(),
            tokenizer=_DummyTokenizer(),
            task_to_env={},
            max_seq_len=32,
            max_rollout_turns=max_rollout_turns,
            on_generation_done=lambda: events.append("generation_done"),
        )
    )

    assert events == expected_events


def test_sample_rollout_times_its_environment_steps_but_not_its_generation(
    monkeypatch,
):
    """``env_step_seconds`` covers the waits on the environment and nothing else."""

    async def slow_generate(policy_generation, sample_message_log, *args, **kwargs):
        await asyncio.sleep(0.3)
        updated = deepcopy(sample_message_log)
        updated.append(
            {
                "role": "assistant",
                "content": "ok",
                "token_ids": torch.tensor([9]),
                "generation_logprobs": torch.tensor([0.0]),
            }
        )
        input_length = sum(len(message["token_ids"]) for message in sample_message_log)
        return updated, torch.tensor([9]), torch.tensor(input_length), {}

    async def slow_rewards(batch, task_to_env):
        await asyncio.sleep(0.05)
        return EnvironmentReturn(
            observations=[{"role": "user", "content": "next"}],
            metadata=[None],
            next_stop_strings=[None],
            rewards=torch.tensor([1.0]),
            terminateds=torch.tensor([False]),
            answers=[None],
        )

    monkeypatch.setattr(
        "nemo_rl.experience.rollouts.async_generate_response_for_sample_turn",
        slow_generate,
    )
    monkeypatch.setattr(
        "nemo_rl.experience.rollouts.calculate_rewards_async", slow_rewards
    )

    _, metrics = asyncio.run(
        run_sample_multi_turn_rollout(
            sample_idx=0,
            initial_sample_state={
                "message_log": [
                    {"role": "user", "content": "", "token_ids": torch.tensor([1])}
                ],
                "extra_env_info": None,
                "task_name": "test",
            },
            policy_generation=object(),
            tokenizer=_DummyTokenizer(),
            task_to_env={},
            max_seq_len=64,
            max_rollout_turns=2,
        )
    )

    assert 0.1 <= metrics["env_step_seconds"] < 0.3


def test_generate_responses_async_requires_sglang_opt_in():
    generation_input_data = BatchedDataDict(
        {
            "input_ids": torch.tensor([[1]]),
            "input_lengths": torch.tensor([1], dtype=torch.long),
        }
    )
    batch = BatchedDataDict({"message_log": [[]]})

    with pytest.raises(AssertionError, match="use_async_rollouts"):
        asyncio.run(
            generate_responses_async(
                _DummySGLangGeneration(use_async_rollouts=False),
                generation_input_data,
                batch,
                _DummyTokenizer(),
                input_lengths=generation_input_data["input_lengths"],
            )
        )


def test_generate_responses_async_allows_sglang_opt_in():
    generation_input_data = BatchedDataDict(
        {
            "input_ids": torch.tensor([[1]]),
            "input_lengths": torch.tensor([1], dtype=torch.long),
        }
    )
    batch = BatchedDataDict({"message_log": [[]]})

    updated_batch, generated_ids, gen_metrics = asyncio.run(
        generate_responses_async(
            _DummySGLangGeneration(use_async_rollouts=True),
            generation_input_data,
            batch,
            _DummyTokenizer(),
            input_lengths=generation_input_data["input_lengths"],
        )
    )

    assert updated_batch["message_log"][0][-1]["content"] == "ok"
    assert generated_ids[0].tolist() == [2]
    assert gen_metrics["total_generated_tokens"] == 1


@pytest.fixture(scope="function")
def rollout_tokenizer():
    """Loads the tokenizer for the tests."""
    print(f"Loading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(
        f"Tokenizer loaded. Pad token: {tokenizer.pad_token} (ID: {tokenizer.pad_token_id}), EOS token: {tokenizer.eos_token} (ID: {tokenizer.eos_token_id})"
    )
    return tokenizer


# Separate fixture for cluster setup and teardown
@pytest.fixture(scope="function")
def rollout_cluster():
    cluster_instance = None
    cluster_name = f"test-rollout-cluster-{id(cluster_instance)}"  # Unique name
    print(f"\nCreating virtual cluster '{cluster_name}'...")
    try:
        # Use 1 GPU for simplicity
        cluster_instance = RayVirtualCluster(
            name=cluster_name,
            bundle_ct_per_node_list=[2],
            use_gpus=True,
            num_gpus_per_node=2,
            max_colocated_worker_groups=2,  # Allow policy and env
        )
        yield cluster_instance
    finally:
        print(f"\nCleaning up cluster '{cluster_name}'...")
        if cluster_instance:
            cluster_instance.shutdown()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"Cluster '{cluster_name}' cleanup finished.")


# Fixture for the multi-step calculator environment actor
@pytest.fixture(scope="function")
def multi_step_calculator_environment(rollout_cluster):
    env_actor = None
    print("Creating MultiStepCalculatorEnv actor...")
    try:
        env_actor = MultiStepCalculatorEnv.remote()
        task_to_env = {"multi_step_calculator_game": env_actor}
        yield task_to_env, env_actor
    finally:
        print("Cleaning up multi_step_calculator_environment...")
        if env_actor:
            ray.kill(env_actor)
        print("multi_step_calculator_environment cleanup finished.")


# Fixture for the multi-step calculator initial batch data
@pytest.fixture(scope="function")
def initial_multi_step_calculator_batch(rollout_tokenizer):
    print("Creating initial multi-step calculator test batch...")

    problems = [
        {"problem": "(5 + 3) * 2", "answer": 16.0},
        {"problem": "(1 * 9) + 2", "answer": 11.0},
    ]
    batch_size = len(problems)
    max_steps = 5  # Allow a few steps

    batch_message_logs = []
    batch_extra_env_info = []
    batch_loss_multipliers = []
    batch_indices = []
    batch_task_names = []

    for i, p_info in enumerate(problems):
        problem_text = p_info["problem"]
        expected_answer = p_info["answer"]

        # tool_instructions = tool_instructions_template.format(problem=problem_text)
        tool_instructions = (
            "You have a calculator tool. To use it, respond with:\n"
            "'[operand1, operand2, operation_name]<call: calculator>'\n"
            "The valid 'operation_name' values are exactly: 'sum', 'diff', 'prod', 'div'.\n"
            "Example: [5, 3, sum]<call: calculator>\n"
            "You will receive the result of your calculation as <result>...</result>\n"
            "Use this result to make the next calculation if needed.\n"
            "IMPORTANT: Only perform one calculation step (one tool call) before waiting for a result and making a new tool call.\n"
            "IMPORTANT: Do not perform any other calculations or operations aside from the tool call and result. Doing so will result in failure.\n"
            "To give the final answer, just output the number. numbers inside of <result> don't count, so output just the final number yourself outside of this.\n"
            "Example full output: [2, 4, sum]<call: calculator>\n<result>6.0</result>\n[6, 6, diff]<call: calculator>\n<result>0.0</result> 0\n(note how you have to output the final 0 outside of the tags)"
            "------\n"
            f"Solve: {problem_text}"
        )

        # Apply chat template to the initial prompt
        initial_prompt_content = rollout_tokenizer.apply_chat_template(
            [{"role": "user", "content": tool_instructions}],
            tokenize=False,
            add_system_prompt=False,
            add_generation_prompt=True,
            add_special_tokens=False,
        )
        tokenized_prompt = rollout_tokenizer(
            initial_prompt_content, return_tensors="pt", add_special_tokens=False
        )["input_ids"][0]
        message_log = [
            {
                "role": "user",
                "content": initial_prompt_content,
                "token_ids": tokenized_prompt,
            }
        ]
        metadata = MultiStepCalcMetadata(
            problem=problem_text,
            expected_final_answer=expected_answer,
            max_steps=max_steps,
            current_step=0,
        )

        batch_message_logs.append(message_log)
        batch_extra_env_info.append(metadata)
        batch_loss_multipliers.append(1.0)
        batch_indices.append(i)
        batch_task_names.append("multi_step_calculator_game")

    initial_batch_dict = {
        "message_log": batch_message_logs,
        "extra_env_info": batch_extra_env_info,
        "loss_multiplier": batch_loss_multipliers,
        "idx": batch_indices,
        "task_name": batch_task_names,
        "stop_strings": [["<call: calculator>"]] * batch_size,
    }
    return BatchedDataDict(initial_batch_dict)


base_vllm_test_config: VllmConfig = {
    "backend": "vllm",
    "model_name": MODEL_NAME,
    "tokenizer_name": None,
    "dtype": "bfloat16",
    "gpu_memory_utilization": 0.6,
    "max_new_tokens": 50,  # Increased for tool call format
    "temperature": 0.01,  # Near-greedy
    "top_p": 1.0,
    "top_k": None,
    "val_temperature": 0.01,
    "val_top_p": 1.0,
    "val_top_k": None,
    "stop_token_ids": None,
    "stop_strings": None,
    "vllm_cfg": {
        "async_engine": False,
        "precision": "bfloat16",
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "expert_parallel_size": 1,
        "max_model_len": 2048,
        "disable_log_stats": True,
        "disable_log_requests": True,
        "gpu_memory_utilization": 0.6,
        "enforce_eager": "False",
    },
    "colocated": {
        "enabled": True,
        "resources": {
            "gpus_per_node": None,
            "num_nodes": None,
        },
    },
}


@pytest.fixture(scope="function")
def multi_step_setup_vllm_sync(
    rollout_cluster,
    rollout_tokenizer,
    multi_step_calculator_environment,
    initial_multi_step_calculator_batch,
):
    """Sets up components for multi-step calculator tests using VllmGeneration with sync engine."""
    vllm_generation = None
    task_to_env, _ = multi_step_calculator_environment
    is_eval = True
    print("Creating VllmGeneration with sync engine for Multi-Step Calculator Test...")
    try:
        vllm_config = deepcopy(base_vllm_test_config)
        vllm_config["tokenizer_name"] = rollout_tokenizer.name_or_path
        if "gpt2" in rollout_tokenizer.name_or_path.lower():
            vllm_config["model_name"] = "gpt2"
        vllm_config = configure_generation_config(
            vllm_config, rollout_tokenizer, is_eval=is_eval
        )
        vllm_generation = VllmGeneration(rollout_cluster, vllm_config)
        vllm_generation.finish_generation()
        yield (
            vllm_generation,
            rollout_tokenizer,
            task_to_env,
            initial_multi_step_calculator_batch,
            rollout_cluster,
        )
    finally:
        print("Cleaning up VllmGeneration (sync engine, Multi-Step Calc Test)...")
        if vllm_generation:
            vllm_generation.shutdown()
        # Force garbage collection to help release resources
        import gc

        gc.collect()
        torch.cuda.empty_cache()
        print("VllmGeneration cleanup finished (sync engine, Multi-Step Calc Test).")


@pytest.fixture(scope="function")
def multi_step_setup_vllm_async(
    rollout_cluster,
    rollout_tokenizer,
    multi_step_calculator_environment,
    initial_multi_step_calculator_batch,
):
    """Sets up components for multi-step calculator tests using VllmGeneration with async engine."""
    vllm_generation = None
    task_to_env, _ = multi_step_calculator_environment
    is_eval = True
    print("Creating VllmGeneration with async engine for Multi-Step Calculator Test...")
    try:
        vllm_config = deepcopy(base_vllm_test_config)
        vllm_config["vllm_cfg"]["async_engine"] = True
        vllm_config["tokenizer_name"] = rollout_tokenizer.name_or_path
        if "gpt2" in rollout_tokenizer.name_or_path.lower():
            vllm_config["model_name"] = "gpt2"
        vllm_config = configure_generation_config(
            vllm_config, rollout_tokenizer, is_eval=is_eval
        )
        vllm_generation = VllmGeneration(rollout_cluster, vllm_config)
        vllm_generation.finish_generation()
        yield (
            vllm_generation,
            rollout_tokenizer,
            task_to_env,
            initial_multi_step_calculator_batch,
            rollout_cluster,
        )
    finally:
        print("Cleaning up VllmGeneration (async engine, Multi-Step Calc Test)...")
        if vllm_generation:
            vllm_generation.shutdown()
        # Force garbage collection to help release resources
        import gc

        gc.collect()
        torch.cuda.empty_cache()
        print("VllmGeneration cleanup finished (async engine, Multi-Step Calc Test).")


@pytest.mark.vllm
def test_run_multi_step_calculator_vllm_sync(multi_step_setup_vllm_sync):
    """Tests multi-step calculator rollout with VllmGeneration using sync generation and sync rollout."""
    vllm_generation, rollout_tokenizer, task_to_env, initial_batch, rollout_cluster = (
        multi_step_setup_vllm_sync
    )
    max_rollout_turns = initial_batch["extra_env_info"][0]["max_steps"] + 1
    max_seq_len = 1024

    print("\nRunning sync rollout with sync generation engine (VLLM)...")
    vllm_generation.prepare_for_generation()

    final_batch, rollout_metrics = run_multi_turn_rollout(
        policy_generation=vllm_generation,
        input_batch=initial_batch,
        tokenizer=rollout_tokenizer,
        task_to_env=task_to_env,
        max_seq_len=max_seq_len,
        max_rollout_turns=max_rollout_turns,
    )

    vllm_generation.finish_generation()
    print("Sync rollout with sync generation engine complete (VLLM).")

    # --- Assertions ---
    assert isinstance(final_batch, BatchedDataDict)
    assert "message_log" in final_batch
    assert "total_reward" in final_batch
    assert len(final_batch["message_log"]) == len(initial_batch["message_log"])

    for i in range(len(final_batch["message_log"])):
        sample_log = final_batch["message_log"][i]
        expected_final_answer = initial_batch["extra_env_info"][i][
            "expected_final_answer"
        ]
        problem_text = initial_batch["extra_env_info"][i]["problem"]

        print(f"\n--- Verifying Sync Sample {i} (Problem: {problem_text}) ---")
        print(f"Expected Answer: {expected_final_answer}")

        tool_call_count = 0
        final_answer_msg = None
        for msg_idx, msg in enumerate(sample_log):
            print(f"  {msg_idx}: Role={msg['role']}, Content='{msg['content']}'")
            if msg["role"] == "assistant":
                if msg["content"].strip().endswith("<call: calculator>"):
                    tool_call_count += 1
                else:
                    final_answer_msg = msg["content"].strip()

        assert tool_call_count >= 1, f"Sync Sample {i}: Expected at least one tool call"
        print(
            f"✓ Sample {i}: Successfully made {tool_call_count} tool call(s) using sync rollout"
        )

        # Always require a valid final answer
        assert final_answer_msg is not None and final_answer_msg.strip(), (
            f"Sync Sample {i}: Expected a final answer message from assistant"
        )

        # Always require the final answer to be parseable and correct
        final_answer_logic = _MultiStepCalculatorLogic()
        extracted_final_answer = final_answer_logic._is_final_answer(final_answer_msg)
        assert extracted_final_answer is not None, (
            f"Sync Sample {i}: Could not parse final answer from: {final_answer_msg}"
        )
        assert abs(extracted_final_answer - expected_final_answer) < 1e-6, (
            f"Sync Sample {i}: Final answer incorrect. Expected {expected_final_answer}, Got {extracted_final_answer}"
        )

        # Check total reward (should be 1.0 if correct)
        assert final_batch["total_reward"][i] == 1.0, (
            f"Sync Sample {i}: Expected total reward 1.0 for correct answer, "
            f"got {final_batch['total_reward'][i]}"
        )
        print(f"✓ Sample {i}: Correct answer {extracted_final_answer}")
        print(f"--- Sync Sample {i}: Rollout verification PASSED ---")

    print("\nSync Multi-Step Calculator VLLM Test assertions passed for all samples.")


@pytest.mark.vllm
def test_run_multi_step_calculator_vllm_async(multi_step_setup_vllm_async):
    """Tests multi-step calculator rollout with VllmGeneration using async generation and async rollout."""
    vllm_generation, rollout_tokenizer, task_to_env, initial_batch, rollout_cluster = (
        multi_step_setup_vllm_async
    )
    max_rollout_turns = initial_batch["extra_env_info"][0]["max_steps"] + 1
    max_seq_len = 1024

    print("\nRunning async rollout with async generation engine (VLLM)...")
    vllm_generation.prepare_for_generation()

    final_batch, rollout_metrics = run_async_multi_turn_rollout(
        policy_generation=vllm_generation,
        input_batch=initial_batch,
        tokenizer=rollout_tokenizer,
        task_to_env=task_to_env,
        max_seq_len=max_seq_len,
        max_rollout_turns=max_rollout_turns,
    )

    vllm_generation.finish_generation()
    print("Async rollout with async generation engine complete (VLLM).")

    # --- Assertions ---
    assert isinstance(final_batch, BatchedDataDict)
    assert "message_log" in final_batch
    assert "total_reward" in final_batch
    assert len(final_batch["message_log"]) == len(initial_batch["message_log"])

    for i in range(len(final_batch["message_log"])):
        sample_log = final_batch["message_log"][i]
        expected_final_answer = initial_batch["extra_env_info"][i][
            "expected_final_answer"
        ]
        problem_text = initial_batch["extra_env_info"][i]["problem"]

        print(f"\n--- Verifying Async Sample {i} (Problem: {problem_text}) ---")
        print(f"Expected Answer: {expected_final_answer}")

        tool_call_count = 0
        final_answer_msg = None
        for msg_idx, msg in enumerate(sample_log):
            print(f"  {msg_idx}: Role={msg['role']}, Content='{msg['content']}'")
            if msg["role"] == "assistant":
                if msg["content"].strip().endswith("<call: calculator>"):
                    tool_call_count += 1
                else:
                    final_answer_msg = msg["content"].strip()

        assert tool_call_count >= 1, (
            f"Async Sample {i}: Expected at least one tool call"
        )
        print(
            f"✓ Sample {i}: Successfully made {tool_call_count} tool call(s) using async rollout"
        )

        # Always require a valid final answer
        assert final_answer_msg is not None and final_answer_msg.strip(), (
            f"Async Sample {i}: Expected a final answer message from assistant"
        )

        # Always require the final answer to be parseable and correct
        final_answer_logic = _MultiStepCalculatorLogic()
        extracted_final_answer = final_answer_logic._is_final_answer(final_answer_msg)
        assert extracted_final_answer is not None, (
            f"Async Sample {i}: Could not parse final answer from: {final_answer_msg}"
        )
        assert abs(extracted_final_answer - expected_final_answer) < 1e-6, (
            f"Async Sample {i}: Final answer incorrect. Expected {expected_final_answer}, Got {extracted_final_answer}"
        )

        # Check total reward (should be 1.0 if correct)
        assert final_batch["total_reward"][i] == 1.0, (
            f"Async Sample {i}: Expected total reward 1.0 for correct answer, "
            f"got {final_batch['total_reward'][i]}"
        )
        print(f"✓ Sample {i}: Correct answer {extracted_final_answer}")
        print(f"--- Async Sample {i}: Rollout verification PASSED ---")

    print("\nAsync Multi-Step Calculator VLLM Test assertions passed for all samples.")


@pytest.mark.vllm
def test_max_seqlen_respected_sync(multi_step_setup_vllm_sync):
    """Tests multi-step calculator rollout with VllmGeneration (sync)."""
    vllm_generation, rollout_tokenizer, task_to_env, initial_batch, rollout_cluster = (
        multi_step_setup_vllm_sync
    )
    max_rollout_turns = initial_batch["extra_env_info"][0]["max_steps"] + 1
    max_seq_len = 290

    print("\nRunning multi-step calculator rollout (VLLM sync)...")
    vllm_generation.prepare_for_generation()
    final_batch, rollout_metrics = run_multi_turn_rollout(
        policy_generation=vllm_generation,
        input_batch=initial_batch,
        tokenizer=rollout_tokenizer,
        task_to_env=task_to_env,
        max_seq_len=max_seq_len,
        max_rollout_turns=max_rollout_turns,
    )
    vllm_generation.finish_generation()
    print("Multi-step calculator rollout complete (VLLM sync).")

    # --- Assertions ---
    assert isinstance(final_batch, BatchedDataDict)
    assert "message_log" in final_batch
    assert "total_reward" in final_batch
    assert len(final_batch["message_log"]) == len(initial_batch["message_log"])
    flattened_message_log, _ = batched_message_log_to_flat_message(
        final_batch["message_log"]
    )
    # Check that the sequence length is respected by flattening the message log and checking the length
    assert len(flattened_message_log["token_ids"][0]) == max_seq_len, (
        f"Sequence length {len(flattened_message_log['token_ids'][0])} is not equal to max_seq_len {max_seq_len}"
    )


@pytest.mark.vllm
def test_max_seqlen_respected_async(multi_step_setup_vllm_async):
    """Tests multi-step calculator rollout with VllmGeneration (async)."""
    vllm_generation, rollout_tokenizer, task_to_env, initial_batch, rollout_cluster = (
        multi_step_setup_vllm_async
    )
    max_rollout_turns = initial_batch["extra_env_info"][0]["max_steps"] + 1
    max_seq_len = 290

    print("\nRunning multi-step calculator rollout (VLLM async)...")
    vllm_generation.prepare_for_generation()
    final_batch, rollout_metrics = run_async_multi_turn_rollout(
        policy_generation=vllm_generation,
        input_batch=initial_batch,
        tokenizer=rollout_tokenizer,
        task_to_env=task_to_env,
        max_seq_len=max_seq_len,
        max_rollout_turns=max_rollout_turns,
    )
    vllm_generation.finish_generation()
    print("Multi-step calculator rollout complete (VLLM async).")

    # --- Assertions ---
    assert isinstance(final_batch, BatchedDataDict)
    assert "message_log" in final_batch
    assert "total_reward" in final_batch
    assert len(final_batch["message_log"]) == len(initial_batch["message_log"])
    flattened_message_log, _ = batched_message_log_to_flat_message(
        final_batch["message_log"]
    )
    # Check that the sequence length is respected by flattening the message log and checking the length
    assert len(flattened_message_log["token_ids"][0]) == max_seq_len, (
        f"Sequence length {len(flattened_message_log['token_ids'][0])} is not equal to max_seq_len {max_seq_len}"
    )


# --- Fixture for Sliding Puzzle Environment ---
@pytest.fixture(scope="function")
def sliding_puzzle_environment(rollout_cluster):
    env_actor = None
    print("Creating SlidingPuzzleEnv actor...")
    try:
        # Pass game config if needed, e.g., {"game_config": {"size": 3}}
        env_actor = SlidingPuzzleEnv.remote()
        task_to_env = {"sliding_puzzle_game": env_actor}
        yield task_to_env, env_actor
    finally:
        print("Cleaning up sliding_puzzle_environment...")
        if env_actor:
            env_actor.shutdown.remote()
            ray.kill(env_actor)
        print("sliding_puzzle_environment cleanup finished.")


# --- Fixture for Sliding Puzzle Initial Batch ---
@pytest.fixture(scope="function")
def initial_sliding_puzzle_batch(rollout_tokenizer):
    print("Creating initial sliding puzzle test batch...")
    batch_size = 1
    game_config: SlidingPuzzleConfig = {
        "size": 2,
        "shuffle_moves": 1,
    }
    max_moves = 10  # Set a limit for the test

    # Generate initial game state
    initial_game_state = SlidingPuzzleGameLogic.generate(game_config)
    initial_render = SlidingPuzzleGameLogic.render(initial_game_state)
    welcome_message = SlidingPuzzleGameLogic.init(initial_game_state)

    prompt_instructions = (
        f"{welcome_message}\n\n"
        f"Current Board State:\n{initial_render}\n\n"
        f"Reach the goal state where numbers are ordered 1 through {game_config['size'] ** 2 - 1} "
        f"with the empty space (0) at the bottom right.\n"
        f"Valid actions: 'up', 'down', 'left', 'right'\n"
        f"After thinking, output your chosen action on a new line starting with '<action></action>' like this:\n<action>your_action</action>"
        f"\nIf you just want to see the board, output <action>view</action>"
        f"\nThink carefully step-by-step before acting. If you get a 'cannot slide' error, try something different\n"
    )

    batch_message_logs = []
    batch_extra_env_info = []
    batch_loss_multipliers = []
    batch_indices = []
    batch_task_names = []

    for i in range(batch_size):
        # Apply chat template to the initial prompt
        initial_prompt_content = rollout_tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_instructions}],
            tokenize=False,
            add_system_prompt=True,  # Include system prompt for Qwen
            add_generation_prompt=True,
            add_special_tokens=False,
        ).strip()
        tokenized_prompt = rollout_tokenizer(
            initial_prompt_content, return_tensors="pt", add_special_tokens=False
        )["input_ids"][0]
        message_log = [
            {
                "role": "user",
                "content": initial_prompt_content,
                "token_ids": tokenized_prompt,
            }
        ]

        metadata = SlidingPuzzleMetadata(
            game_state=initial_game_state, num_moves=0, max_moves=max_moves
        )

        batch_message_logs.append(message_log)
        batch_extra_env_info.append(metadata)
        batch_loss_multipliers.append(1.0)
        batch_indices.append(i)
        batch_task_names.append("sliding_puzzle_game")

    initial_batch_dict = {
        "message_log": batch_message_logs,
        "extra_env_info": batch_extra_env_info,
        "loss_multiplier": batch_loss_multipliers,
        "idx": batch_indices,
        "task_name": batch_task_names,
        # One list of stop strings per sample, as the dataset's datums carry.
        "stop_strings": [["</action>"] for _ in batch_message_logs],
    }
    return BatchedDataDict(initial_batch_dict)


@pytest.fixture(scope="function")
def sliding_puzzle_setup_vllm(
    rollout_cluster,
    rollout_tokenizer,
    sliding_puzzle_environment,
    initial_sliding_puzzle_batch,
):
    """Sets up components for sliding puzzle tests using VllmGeneration."""
    vllm_generation = None
    task_to_env, _ = sliding_puzzle_environment
    is_eval = True
    print("Creating VllmGeneration for Sliding Puzzle Test...")
    try:
        vllm_config = deepcopy(base_vllm_test_config)
        # Qwen model name is already in base config
        vllm_config["tokenizer_name"] = rollout_tokenizer.name_or_path
        vllm_config = configure_generation_config(
            vllm_config, rollout_tokenizer, is_eval=is_eval
        )
        # Ensure max_new_tokens is sufficient
        vllm_config["max_new_tokens"] = 500
        vllm_generation = VllmGeneration(rollout_cluster, vllm_config)
        vllm_generation.finish_generation()
        yield (
            vllm_generation,
            rollout_tokenizer,
            task_to_env,
            initial_sliding_puzzle_batch,
            rollout_cluster,
        )
    finally:
        print("Cleaning up VllmGeneration (Sliding Puzzle Test)...")
        if vllm_generation:
            vllm_generation.shutdown()
        print("VllmGeneration cleanup finished (Sliding Puzzle Test).")


@pytest.mark.vllm
def test_run_sliding_puzzle_vllm(sliding_puzzle_setup_vllm):
    """Tests sliding puzzle rollout with VllmGeneration."""
    vllm_generation, rollout_tokenizer, task_to_env, initial_batch, rollout_cluster = (
        sliding_puzzle_setup_vllm
    )
    max_moves = initial_batch["extra_env_info"][0]["max_moves"]
    max_rollout_turns = max_moves + 1
    max_seq_len = 2048

    print("\nRunning sliding puzzle rollout (VLLM)...")
    vllm_generation.prepare_for_generation()
    final_batch, rollout_metrics = run_multi_turn_rollout(
        policy_generation=vllm_generation,
        input_batch=initial_batch,
        tokenizer=rollout_tokenizer,
        task_to_env=task_to_env,
        max_rollout_turns=max_rollout_turns,
        max_seq_len=max_seq_len,
        greedy=True,
    )
    print(rollout_metrics)
    vllm_generation.finish_generation()
    print("Sliding puzzle rollout complete (VLLM).")

    # --- Assertions ---
    assert isinstance(final_batch, BatchedDataDict)
    assert "message_log" in final_batch
    assert "total_reward" in final_batch
    assert len(final_batch["message_log"]) == len(initial_batch["message_log"])

    sample_log = final_batch["message_log"][0]
    print(f"Final Total Reward: {final_batch['total_reward'][0].item()}")

    # Count the number of <action> tags and environment messages
    action_tag_count = 0
    environment_message_count = 0

    for msg in sample_log:
        if msg["role"] == "assistant" and "<action>" in msg["content"]:
            action_tag_count += 1
        elif msg["role"] == "environment":
            environment_message_count += 1

    print(f"Found {action_tag_count} messages with <action> tags")
    print(f"Found {environment_message_count} environment messages")

    # Assert that we have multiple action tags and environment messages
    assert action_tag_count > 3, "Expected at least one message with <action> tag"
    assert environment_message_count > 3, "Expected at least one environment message"

    print("\nSliding Puzzle VLLM Test assertions passed.")


def test_run_async_nemo_gym_rollout_warns_when_max_seq_len_exceeds_engine():
    class _FakePolicyGeneration:
        cfg = {"vllm_cfg": {"max_model_len": 100}}

    # stop_strings is truthy so the function hits the next assert and exits
    # right after emitting the warning — keeps this test free of any rollout work.
    async def _consume_rollout():
        async for _ in run_async_nemo_gym_rollout(
            policy_generation=_FakePolicyGeneration(),
            input_batch={"extra_env_info": []},
            tokenizer=None,
            task_to_env={},
            generation_config={"stop_strings": "x", "max_new_tokens": 50},
            num_generations=1,
            log_full_result_tables=False,
            max_seq_len=200,
            max_rollout_turns=None,
        ):
            pass

    with pytest.warns(UserWarning, match="greater than the"):
        with pytest.raises(AssertionError, match="Stop strings"):
            asyncio.run(_consume_rollout())


def test_native_rollout_groups_stream_without_waiting_for_the_batch(monkeypatch):
    """A prompt group is yielded once its own samples finish, while another still runs."""
    release_group_0 = asyncio.Event()
    generation_done = []

    async def fake_sample_rollout(
        sample_idx, initial_sample_state, on_generation_done, **kwargs
    ):
        on_generation_done()
        if sample_idx < 2:
            await release_group_0.wait()
        final_state = {
            "message_log": initial_sample_state["message_log"],
            "extra_env_info": initial_sample_state["extra_env_info"],
            "task_name": initial_sample_state["task_name"],
            "total_reward": torch.tensor(float(sample_idx)),
            "idx": initial_sample_state["idx"],
        }
        return final_state, {
            "turn_count": 1,
            "total_tokens": 1,
            "assistant_tokens": 1,
            "env_tokens": 0,
            "terminated": True,
            "truncated": False,
            "max_turns_reached": False,
            "total_reward": float(sample_idx),
            "turn_gen_tokens": [1],
            "turn_input_tokens": [1],
            "turn_total_tokens": [1],
            "max_gen_tokens_per_turn": 1,
            "env_step_seconds": 0.0,
            "per_worker_token_counts": {},
        }

    monkeypatch.setattr(
        rollouts_mod, "run_sample_multi_turn_rollout", fake_sample_rollout
    )
    input_batch = BatchedDataDict(
        {
            "message_log": [
                [{"role": "user", "content": f"prompt-{i}"}] for i in range(4)
            ],
            "extra_env_info": [{"sample": i} for i in range(4)],
            "task_name": ["test"] * 4,
            "idx": [100, 101, 102, 103],
            "loss_multiplier": torch.arange(4),
        }
    )

    async def collect():
        groups = run_async_multi_turn_rollout_groups(
            policy_generation=None,
            input_batch=input_batch,
            tokenizer=None,
            task_to_env={},
            max_seq_len=128,
            num_generations=2,
            on_sample_generation_done=lambda: generation_done.append(True),
        )
        first = await asyncio.wait_for(anext(groups), timeout=5.0)
        release_group_0.set()
        return [first] + [group async for group in groups]

    groups = asyncio.run(collect())

    assert generation_done == [True] * 4
    assert [group.group_index for group in groups] == [1, 0]
    for group in groups:
        start = 2 * group.group_index
        assert group.final_batch["idx"] == [100 + start, 101 + start]
        assert torch.equal(
            group.final_batch["total_reward"],
            torch.tensor([float(start), float(start + 1)]),
        )
        assert torch.equal(
            group.final_batch["loss_multiplier"], torch.arange(start, start + 2)
        )


def test_native_rollout_groups_match_whole_batch(monkeypatch):
    """One native batch can be split without changing data or metric semantics."""

    captured_calls = []

    async def fake_sample_rollout(sample_idx, initial_sample_state, **kwargs):
        captured_calls.append((sample_idx, initial_sample_state, kwargs))
        final_state = {
            "message_log": initial_sample_state["message_log"]
            + [{"role": "assistant", "content": f"answer-{sample_idx}"}],
            "extra_env_info": initial_sample_state["extra_env_info"],
            "task_name": initial_sample_state["task_name"],
            "total_reward": torch.tensor(float(sample_idx - 1)),
            "idx": initial_sample_state["idx"],
            "reward/correctness": torch.tensor(float(sample_idx)),
            "reward/style": torch.tensor(float(sample_idx * 2)),
        }
        sample_metrics = {
            "turn_count": sample_idx + 1,
            "total_tokens": sample_idx + 10,
            "assistant_tokens": sample_idx + 2,
            "env_tokens": 8,
            "terminated": sample_idx % 2 == 0,
            "truncated": sample_idx == 3,
            "max_turns_reached": sample_idx == 3,
            "total_reward": float(sample_idx - 1),
            "turn_gen_tokens": [sample_idx + 2],
            "turn_input_tokens": [sample_idx + 10],
            "turn_total_tokens": [sample_idx + 12],
            "max_gen_tokens_per_turn": sample_idx + 2,
            "env_step_seconds": float(sample_idx),
            "per_worker_token_counts": {f"worker-{sample_idx % 2}": sample_idx + 1},
        }
        return final_state, sample_metrics

    monkeypatch.setattr(
        rollouts_mod, "run_sample_multi_turn_rollout", fake_sample_rollout
    )
    input_batch = BatchedDataDict(
        {
            "message_log": [
                [{"role": "user", "content": f"prompt-{i}"}] for i in range(4)
            ],
            "extra_env_info": [{"sample": i} for i in range(4)],
            "task_name": ["test"] * 4,
            "idx": [100, 101, 102, 103],
            "loss_multiplier": torch.arange(4),
            "vllm_content": [f"native-{i}" for i in range(4)],
            "vllm_multi_modal_data": [{"custom": torch.tensor([i])} for i in range(4)],
        }
    )
    rollout_kwargs = {
        "policy_generation": None,
        "input_batch": input_batch,
        "tokenizer": None,
        "task_to_env": {},
        "max_seq_len": 128,
        "max_rollout_turns": 2,
        "deduplicate_multimodal_data": True,
    }

    whole_batch, whole_metrics = run_async_multi_turn_rollout(**rollout_kwargs)

    async def collect_groups():
        return [
            group
            async for group in run_async_multi_turn_rollout_groups(
                **rollout_kwargs, num_generations=2
            )
        ]

    groups = asyncio.run(collect_groups())

    assert len(captured_calls) == 8
    for sample_idx, sample_state, kwargs in captured_calls:
        assert kwargs["deduplicate_multimodal_data"] is True
        assert sample_state["vllm_content"] == f"native-{sample_idx}"
        assert sample_state["vllm_multi_modal_data"]["custom"].item() == sample_idx

    assert [group.group_index for group in groups] == [0, 1]
    assert [group.final_batch.size for group in groups] == [2, 2]
    assert [group.task_index for group in groups] == [None, None]
    for key in (
        "total_reward",
        "reward/correctness",
        "reward/style",
        "loss_multiplier",
    ):
        assert torch.equal(
            torch.cat([group.final_batch[key] for group in groups]), whole_batch[key]
        )
    assert [idx for group in groups for idx in group.final_batch["idx"]] == whole_batch[
        "idx"
    ]

    group_metrics = [group.rollout_metrics for group in groups]
    assert (
        sum(metrics["total_turns"] for metrics in group_metrics)
        == whole_metrics["total_turns"]
    )
    for key in (
        "avg_turns_per_sample",
        "natural_termination_rate",
        "truncation_rate",
        "max_turns_reached_rate",
        "mean_total_tokens_per_sample",
        "mean_gen_tokens_per_sample",
        "mean_env_tokens_per_sample",
        "mean_env_step_seconds_per_sample",
        "mean_total_reward",
    ):
        assert (
            sum(metrics[key] for metrics in group_metrics) / len(groups)
            == (whole_metrics[key])
        )
    for key in (
        "histogram/gen_tokens_length",
        "histogram/input_tokens_length",
        "histogram/total_tokens_length",
    ):
        assert [value for metrics in group_metrics for value in metrics[key]] == (
            whole_metrics[key]
        )
    combined_worker_counts = {}
    for metrics in group_metrics:
        for worker, count in metrics["per_worker_token_counts"].items():
            combined_worker_counts[worker] = (
                combined_worker_counts.get(worker, 0) + count
            )
    assert combined_worker_counts == whole_metrics["per_worker_token_counts"]
    assert (
        min(metrics["min_total_reward"] for metrics in group_metrics)
        == (whole_metrics["min_total_reward"])
    )
    assert (
        max(metrics["max_total_reward"] for metrics in group_metrics)
        == (whole_metrics["max_total_reward"])
    )
    assert (
        max(metrics["max_turns_per_sample"] for metrics in group_metrics)
        == (whole_metrics["max_turns_per_sample"])
    )
    assert (
        max(metrics["max_gen_tokens_per_sample"] for metrics in group_metrics)
        == (whole_metrics["max_gen_tokens_per_sample"])
    )
    assert (
        max(metrics["max_env_step_seconds_per_sample"] for metrics in group_metrics)
        == (whole_metrics["max_env_step_seconds_per_sample"])
    )


@pytest.mark.parametrize("skip_token_capture", [False, True])
def test_run_async_nemo_gym_rollout_streams_complete_prompt_groups(
    monkeypatch, skip_token_capture
):
    """Prompt groups are yielded in completion order using async iteration."""

    clock = {"now": 0.0}
    payload_calls = []

    class _FakeTimerContext:
        def __init__(self, timer, label):
            self.timer = timer
            self.label = label

        def __enter__(self):
            self.timer.start(self.label)

        def __exit__(self, exc_type, exc_value, traceback):
            self.timer.stop(self.label)

    class _FakeTimer:
        def __init__(self):
            self.start_times = {}
            self.elapsed = {}

        def start(self, label):
            self.start_times[label] = clock["now"]

        def stop(self, label):
            elapsed = clock["now"] - self.start_times.pop(label)
            self.elapsed.setdefault(label, []).append(elapsed)
            return elapsed

        def time(self, label):
            return _FakeTimerContext(self, label)

        def get_timing_metrics(self, reduction_op="mean"):
            assert reduction_op == "sum"
            return {label: sum(values) for label, values in self.elapsed.items()}

    class _ReadyRef:
        def __init__(self, value):
            self.value = value

        def __await__(self):
            async def _resolve():
                return self.value

            return _resolve().__await__()

    class _AsyncOnlyStream:
        def __init__(self, values):
            self.values = iter(values)

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                value = next(self.values)
            except StopIteration as error:
                raise StopAsyncIteration from error
            clock["now"] += 1.0
            return value

    class _RunRolloutsRemote:
        def options(self, *, num_returns):
            assert num_returns == "streaming"
            return self

        def remote(
            self,
            rows,
            timer_prefix,
            deduplicate_multimodal_data,
        ):
            del rows, timer_prefix
            assert deduplicate_multimodal_data is True
            # Both groups complete out of order internally and group 1 completes first.
            completion_order = [3, 1, 2, 0]
            values = []
            for position, rowidx in enumerate(completion_order):
                result = {
                    "rowidx": rowidx,
                    "_initial_multimodal_data_omitted": True,
                    "input_message_log": [{"role": "user", "token_ids": [rowidx]}],
                    "message_log": [
                        {"role": "user", "token_ids": [rowidx]},
                        {
                            "role": "user",
                            "token_ids": [rowidx],
                        },
                        {
                            "role": "assistant",
                            "token_ids": [rowidx],
                            "generation_logprobs": [0.0],
                        },
                    ],
                }
                timing = {"timing/remote": 1.0} if position == 3 else None
                values.append(_ReadyRef((rowidx, {"name": "agent"}, result, timing)))
            return _AsyncOnlyStream(values)

    class _PolicyGeneration:
        cfg = {"vllm_cfg": {"max_model_len": 128}}

    rows = []
    for task_index in (10, 10, 11, 11):
        rows.append(
            {
                "task_source": "workplace_assistant",
                "responses_create_params": {},
                "_ng_task_index": task_index,
                "agent_ref": {"name": "agent"},
            }
        )
    original_media = [
        PackedTensor(torch.tensor([[float(index)]]), dim_to_pack=0)
        for index in range(4)
    ]
    video_payloads = [
        PackedTensor([torch.tensor([rowidx])], dim_to_pack=0) for rowidx in range(4)
    ]
    input_batch = BatchedDataDict(
        {
            "extra_env_info": rows,
            "message_log": [
                [
                    {
                        "role": "user",
                        "content": "prompt",
                        "pixel_values": original_media[index],
                        "video": video_payloads[index],
                    }
                ]
                for index in range(4)
            ],
            "loss_multiplier": torch.ones(4),
        }
    )
    captured_groups = []
    captured_video_payloads = {}

    def _postprocess_group(**kwargs):
        assert kwargs["log_full_result_tables"] is False
        assert kwargs["policy_failure_kinds"] == frozenset({"agent_timeout"})
        assert all(
            row["agent_ref"] == {"name": "agent"} for row in kwargs["nemo_gym_rows"]
        )
        task_index = int(kwargs["nemo_gym_rows"][0]["_ng_task_index"])
        for result, original_log in zip(
            kwargs["results"], kwargs["input_batch"]["message_log"]
        ):
            for log_key in ("input_message_log", "message_log"):
                restored_user = next(
                    message for message in result[log_key] if message["role"] == "user"
                )
                assert restored_user["pixel_values"] is original_log[0]["pixel_values"]
                assert restored_user["video"] is original_log[0]["video"]
            captured_video_payloads[result["rowidx"]] = result["message_log"][0][
                "video"
            ]
            assert "_initial_multimodal_data_omitted" not in result
        captured_groups.append(
            (task_index, [result["rowidx"] for result in kwargs["results"]])
        )
        return rollouts_mod.NemoGymRolloutResult(
            input_ids=torch.empty(0),
            final_batch=kwargs["input_batch"],
            rollout_metrics={},
            task_index=task_index,
        )

    monkeypatch.setattr(
        rollouts_mod, "_postprocess_single_nemo_gym_group", _postprocess_group
    )
    monkeypatch.setattr(rollouts_mod, "Timer", _FakeTimer)
    monkeypatch.setattr(
        rollouts_mod,
        "collect_multimodal_payload_metrics",
        lambda payload, boundary, enabled: (
            payload_calls.append((payload, boundary, enabled)) or {}
        ),
    )
    monkeypatch.setattr(
        rollouts_mod, "print_multimodal_payload_metrics", lambda metrics: None
    )

    async def _collect():
        results = []
        async for result in run_async_nemo_gym_rollout(
            policy_generation=_PolicyGeneration(),
            input_batch=input_batch,
            tokenizer=None,
            task_to_env={
                "nemo_gym": type(
                    "_Environment",
                    (),
                    {"run_rollouts": _RunRolloutsRemote()},
                )()
            },
            generation_config={
                "stop_strings": [],
                "stop_token_ids": [],
                "top_k": None,
                "temperature": 1.0,
                "top_p": 1.0,
                "val_temperature": 1.0,
                "val_top_p": 1.0,
                "val_top_k": None,
                "max_new_tokens": 32,
            },
            num_generations=2,
            log_full_result_tables=False,
            policy_failure_kinds=frozenset({"agent_timeout"}),
            deduplicate_multimodal_data=True,
            debug_payload_metrics=True,
            skip_token_capture=skip_token_capture,
        ):
            results.append(result)
            if len(results) == 1:
                # Simulate work done by the consumer before requesting another group.
                clock["now"] += 100.0
        return results

    rollout_results = asyncio.run(_collect())

    assert [result.task_index for result in rollout_results] == [11, 10]
    assert captured_groups == [(11, [2, 3]), (10, [0, 1])]
    assert len(payload_calls) == 5
    ray_arguments, boundary, enabled = payload_calls[0]
    assert boundary == "nemo_gym_request"
    assert enabled is True
    assert ray_arguments[0] is rows
    # The rows that reach the actor carry the mark only when the caller skips capture.
    assert [row.get(NEMO_GYM_SKIP_TOKEN_CAPTURE_KEY) for row in rows] == (
        [True] * 4 if skip_token_capture else [None] * 4
    )
    # (rows, timer_prefix, deduplicate_multimodal_data) -- the tokenizer is no longer
    # among the arguments crossing to the actor, which is the point of set_tokenizer.
    assert ray_arguments[2:] == (True,)
    for expected_rowidx, (payload, boundary, enabled) in zip(
        (3, 1, 2, 0), payload_calls[1:]
    ):
        assert boundary == "nemo_gym_return"
        assert enabled is True
        assert payload[0] == expected_rowidx
        assert payload[1] == {"name": "agent"}
        assert payload[2]["rowidx"] == expected_rowidx
    assert all(
        captured_video_payloads[rowidx] is video_payloads[rowidx] for rowidx in range(4)
    )
    assert rollout_results[-1].rollout_metrics["timing/remote"] == 1.0
    assert rollout_results[-1].rollout_metrics["timing/rollout/run_rollouts"] == 4.0
    assert rollout_results[-1].rollout_metrics["timing/rollout/total"] == 4.0


@pytest.mark.parametrize("materialized", [False, True])
def test_nemo_gym_stream_accumulator_validates_rows_and_completion(materialized):
    rows = [
        {"task_source": "workplace_assistant"},
        {"task_source": "workplace_assistant"},
    ]
    if materialized:
        rows = [
            {
                "task_id": {"taskset": "workplace:train", "task_id": "first"},
                "task_input": {},
            }
            for _ in rows
        ]
    accumulator = rollouts_mod._NemoGymStreamAccumulator(
        rows=rows,
        num_generations=2,
        allow_mixed_agents=False,
    )

    resolved_agent_ref = {
        "type": "responses_api_agents",
        "name": "workplace_assistant_simple_agent",
    }
    if materialized:
        resolved_agent_ref = None
    assert accumulator.add(0, {"row": 0}, resolved_agent_ref=resolved_agent_ref) is None
    with pytest.raises(ValueError, match="duplicate row index 0"):
        accumulator.add(0, {"row": 0}, resolved_agent_ref=resolved_agent_ref)
    with pytest.raises(RuntimeError, match=r"missing row indices \[1\]"):
        accumulator.finish()

    completed = accumulator.add(1, {"row": 1}, resolved_agent_ref=resolved_agent_ref)
    assert completed is not None
    assert [row["agent_ref"] for row in completed.rows] == [
        resolved_agent_ref,
        resolved_agent_ref,
    ]

    with pytest.raises(ValueError, match="outside the expected range"):
        rollouts_mod._NemoGymStreamAccumulator(
            rows=rows,
            num_generations=2,
            allow_mixed_agents=False,
        ).add(2, {"row": 2}, resolved_agent_ref=resolved_agent_ref)


@pytest.mark.parametrize("materialized", [False, True])
def test_nemo_gym_stream_accumulator_rejects_mixed_agent_group(materialized):
    rows = [{"task_source": "task"}, {"task_source": "task"}]
    references = [{"name": "agent-a"}, {"name": "agent-b"}]
    if materialized:
        rows = [
            {"task_id": {"taskset": name, "task_id": "first"}, "task_input": {}}
            for name in ("taskset-a", "taskset-b")
        ]
        references = [None, None]
    accumulator = rollouts_mod._NemoGymStreamAccumulator(
        rows=rows,
        num_generations=2,
        allow_mixed_agents=False,
    )

    assert accumulator.add(0, {"row": 0}, resolved_agent_ref=references[0]) is None
    with pytest.raises(ValueError, match="one NeMo-Gym attribution key"):
        accumulator.add(1, {"row": 1}, resolved_agent_ref=references[1])


def test_group_reward_diagnostics_reports_ties_and_skips_incomplete_scores():
    results = [
        {
            "full_result": {
                "reward": reward,
                "reward_score_raw": raw_score,
                "reward_overall_score_raw": reward if index < 2 else None,
            }
        }
        for index, (reward, raw_score) in enumerate(
            ((1.0, 2.0), (1.0, 2.0), (2.0, 4.0))
        )
    ]

    metrics = rollouts_mod._group_reward_diagnostics(results)
    assert metrics["zero_advantage_group_pct"] == 0.0
    assert metrics["total_reward/std_in_group"] == pytest.approx(1 / 3**0.5)
    assert metrics["reward_score_raw/std_in_group"] == pytest.approx(2 / 3**0.5)
    assert metrics["reward_score_raw/pairwise_tie_pct"] == pytest.approx(100 / 3)
    assert not any(key.startswith("reward_overall_score_raw/") for key in metrics)


def test_sync_group_reward_diagnostics_preserve_prompt_boundaries():
    results = [
        {
            "full_result": {
                "reward": reward,
                "reward_score_raw": reward,
                "reward_overall_score_raw": reward,
            }
        }
        for reward in (1.0, 1.0, 2.0, 2.0)
    ]
    metrics = rollouts_mod._group_reward_diagnostics(results, group_size=2)
    assert metrics["zero_advantage_group_pct"] == 100.0
    assert metrics["total_reward/std_in_group/mean"] == 0.0
    assert metrics["reward_score_raw/all_equal_in_group_pct"] == 100.0
    assert metrics["reward_score_raw/pairwise_tie_pct"] == 100.0


@pytest.mark.parametrize("log_full_result_tables", [False, True])
@pytest.mark.parametrize("length_penalty_enabled", [False, True])
@pytest.mark.parametrize(
    "token_counts, counts_valid",
    [
        ((1, 1), True),
        (None, False),
        ((None, 1), False),
        ((1, None), False),
        (("invalid", 1), False),
        ((True, 1), False),
        ((-1, 1), False),
    ],
)
def test_postprocess_nemo_gym_group_returns_task_index(
    log_full_result_tables, length_penalty_enabled, token_counts, counts_valid
):
    rows = [
        {"agent_ref": {"name": "agent"}, "_ng_task_index": 42},
        {"agent_ref": {"name": "agent"}, "_ng_task_index": 42},
    ]
    results = []
    rewards = (1.0, 1.0) if length_penalty_enabled else (1.0, 2.0)
    for result_index, reward in enumerate(rewards):
        input_message = {
            "role": "user",
            "content": "prompt",
            "token_ids": torch.tensor([1]),
        }
        results.append(
            {
                "input_message_log": [input_message],
                "message_log": [
                    input_message,
                    {
                        "role": "assistant",
                        "content": "answer",
                        "token_ids": torch.tensor([2]),
                        "generation_logprobs": torch.tensor([-0.1]),
                    },
                ],
                "reasoning_token_count": result_index,
                "response_token_count": 1,
                "token_extraction_valid": True,
                "full_result": {
                    "reward": reward,
                    "reward_score_raw": reward,
                    "reward_rubric_aggregate_valid": reward
                    if result_index == 0
                    else None,
                    "reward_overall_score_raw": reward,
                    "reward_overall_score": reward + 0.1,
                    "reward_length_adjustment": 0.1,
                    "genrm_parse_failure_rate_per_group": 0.0,
                    "genrm_rubric_parse_failure_rate_per_group": 0.5,
                    "response": {
                        "output": [
                            {
                                "type": "message",
                                "content": [
                                    {"text": "a" if result_index == 0 else "aaa"}
                                ],
                            }
                        ]
                    },
                },
            }
        )

    # Keep the first row's measured zero; vary only the second row's diagnostics.
    for key in ("reasoning_token_count", "response_token_count"):
        results[1].pop(key)
    if token_counts is not None:
        results[1]["reasoning_token_count"], results[1]["response_token_count"] = (
            token_counts
        )

    rollout_result = rollouts_mod._postprocess_single_nemo_gym_group(
        nemo_gym_rows=rows,
        results=results,
        timer=rollouts_mod.Timer(),
        timer_prefix="timing/rollout",
        policy_generation=type(
            "_PolicyGeneration",
            (),
            {"cfg": {"vllm_cfg": {"max_model_len": 128}}},
        )(),
        input_batch=BatchedDataDict({"loss_multiplier": torch.ones(2)}),
        tokenizer=type("_Tokenizer", (), {"pad_token_id": 0})(),
        log_full_result_tables=log_full_result_tables,
        length_penalty_config={
            "default": {
                "group_total_length_penalty_coeff": 0.1,
                "length_type": "chars",
            }
        }
        if length_penalty_enabled
        else None,
    )

    assert rollout_result.task_index == 42
    expected_rewards = [1.05, 0.95] if length_penalty_enabled else [1.0, 2.0]
    assert rollout_result.final_batch["total_reward"].tolist() == pytest.approx(
        expected_rewards
    )
    assert rollout_result.rollout_metrics["total_reward/std_in_group"] == pytest.approx(
        0.1 / 2**0.5 if length_penalty_enabled else 1 / 2**0.5
    )
    assert rollout_result.rollout_metrics["reward_score_raw/mean"] == sum(rewards) / 2
    assert rollout_result.rollout_metrics["reward_rubric_aggregate_valid/mean"] == 1.0
    assert "reward_rubric_mean_clean/mean" not in rollout_result.rollout_metrics
    assert "genrm_api_error_rate_per_group/mean" not in rollout_result.rollout_metrics
    assert rollout_result.rollout_metrics["zero_advantage_group_pct"] == 0.0
    assert rollout_result.rollout_metrics["reasoning_tokens_per_sample/mean"] == (
        0.5 if counts_valid else 0.0
    )
    assert rollout_result.rollout_metrics["response_tokens_per_sample/mean"] == 1.0
    assert rollout_result.rollout_metrics[
        "reasoning_response_token_extraction_failure_rate"
    ] == (0.0 if counts_valid else 0.5)
    assert (
        rollout_result.rollout_metrics["reward_overall_score_raw/mean"]
        == sum(rewards) / 2
    )
    assert rollout_result.rollout_metrics["reward_length_adjustment/mean"] == 0.1
    assert (
        "agent/full_result" in rollout_result.rollout_metrics
    ) is log_full_result_tables
    assert rollout_result.rollout_metrics["agent/truncation_rate"] == 0.0


@pytest.mark.parametrize("log_full_result_tables", [False, True])
@pytest.mark.parametrize(
    "row_format", ["flat", "materialized_flat_metadata", "materialized_task_data"]
)
def test_postprocess_nemo_gym_group_reads_profile_metadata_from_task_rows(
    log_full_result_tables: bool, row_format: str
) -> None:
    rows = []
    for _ in range(2):
        task_input = {
            "responses_create_params": {
                "input": [{"role": "user", "content": "prompt"}]
            }
        }
        profile_metadata = {
            "profiled_rewards": [1.0, 1.0],
            "profiled_output_lengths": [2, 2],
            "profile_band": {"total": {"a": 2, "b": 6, "f": 0.5}},
        }
        if row_format == "materialized_task_data":
            task_input["task_data"] = profile_metadata
        else:
            task_input.update(profile_metadata)
        row = {"agent_ref": {"name": "agent"}, "_ng_task_index": 42}
        if row_format == "flat":
            row.update(task_input)
        else:
            del row["agent_ref"]
            row["task_id"] = {"taskset": "math:train", "task_id": "first"}
            row["task_input"] = task_input
        rows.append(row)
    results = []
    for reward in (1.0, 0.0):
        input_message = {
            "role": "user",
            "content": "prompt",
            "token_ids": torch.tensor([1]),
        }
        results.append(
            {
                "input_message_log": [input_message],
                "message_log": [
                    input_message,
                    {
                        "role": "assistant",
                        "content": "answer",
                        "token_ids": torch.tensor([2]),
                        "generation_logprobs": torch.tensor([-0.1]),
                    },
                ],
                "full_result": {
                    "reward": reward,
                    "response": {
                        "output": [{"type": "message", "content": [{"text": "answer"}]}]
                    },
                },
            }
        )

    rollout_result = rollouts_mod._postprocess_single_nemo_gym_group(
        nemo_gym_rows=rows,
        results=results,
        timer=rollouts_mod.Timer(),
        timer_prefix="timing/rollout",
        policy_generation=type(
            "_PolicyGeneration",
            (),
            {"cfg": {"vllm_cfg": {"max_model_len": 128}}},
        )(),
        input_batch=BatchedDataDict({"loss_multiplier": torch.ones(2)}),
        tokenizer=type("_Tokenizer", (), {"pad_token_id": 0})(),
        log_full_result_tables=log_full_result_tables,
        length_penalty_config={
            "default": {
                "length_type": "chars",
                "profiled_length_penalty": 0.2,
                "profile_band_total": True,
            }
        },
    )

    assert rollout_result.task_index == 42
    # The profiled budget subtracts 0.2, then the band halves the remaining reward.
    assert rollout_result.final_batch["total_reward"].tolist() == pytest.approx(
        [0.4, 0.0]
    )
    assert rollout_result.final_batch["env_reward"].tolist() == [1.0, 0.0]
    attribution_key = "agent" if row_format == "flat" else "math:train"
    expected_agent_ref = {"name": "agent"} if row_format == "flat" else None
    assert rollout_result.final_batch["agent_ref"] == [expected_agent_ref] * 2
    assert rollout_result.final_batch["attribution_key"] == [attribution_key] * 2
    assert (
        f"{attribution_key}/full_result" in rollout_result.rollout_metrics
    ) is log_full_result_tables
    assert rollout_result.rollout_metrics[f"{attribution_key}/truncation_rate"] == 0.0
    assert rollout_result.rollout_metrics[f"{attribution_key}/reward/mean"] == 0.2


def test_postprocess_nemo_gym_group_names_mixed_taskset_metrics_by_harness():
    rows = [
        {
            "task_id": {"taskset": "swe", "task_id": "1"},
            "task_input": {"responses_create_params": {"input": []}},
        }
        for _ in range(4)
    ]
    results = []
    for index, harness in enumerate(
        ["opencode_agent", "opencode_agent", "pi_agent", "pi_agent"]
    ):
        input_message = {
            "role": "user",
            "content": "prompt",
            "token_ids": torch.tensor([1]),
        }
        results.append(
            {
                "input_message_log": [input_message],
                "message_log": [
                    input_message,
                    {
                        "role": "assistant",
                        "content": "answer",
                        "token_ids": torch.tensor([2]),
                        "generation_logprobs": torch.tensor([-0.1]),
                    },
                ],
                "full_result": {"reward": float(index), "_ng_harness": harness},
            }
        )

    rollout_result = rollouts_mod._postprocess_single_nemo_gym_group(
        nemo_gym_rows=rows,
        results=results,
        timer=rollouts_mod.Timer(),
        timer_prefix="timing/rollout",
        policy_generation=type(
            "_PolicyGeneration",
            (),
            {"cfg": {"vllm_cfg": {"max_model_len": 128}}},
        )(),
        input_batch=BatchedDataDict({"loss_multiplier": torch.ones(4)}),
        tokenizer=type("_Tokenizer", (), {"pad_token_id": 0})(),
        log_full_result_tables=False,
        group_size=2,
        multi_harness=MultiHarnessRoutes(
            candidates=(
                (
                    "swe",
                    (
                        ("hermes_agent", "swe_hermes", 1.0),
                        ("opencode_agent", "swe_opencode", 1.0),
                        ("pi_agent", "swe_pi", 1.0),
                    ),
                ),
            )
        ),
    )

    metrics = rollout_result.rollout_metrics
    assert metrics["swe/opencode_agent/reward/mean"] == pytest.approx(0.5)
    assert metrics["swe/pi_agent/reward/mean"] == pytest.approx(2.5)
    assert "swe/reward/mean" not in metrics
    # Groups per harness; a configured harness that ran none counts 0.
    assert metrics["swe/opencode_agent/num_groups"] == 1
    assert metrics["swe/pi_agent/num_groups"] == 1
    assert metrics["swe/hermes_agent/num_groups"] == 0
    # Taskset-keyed settings and attribution keep the taskset name.
    assert rollout_result.final_batch["attribution_key"] == ["swe"] * 4


def test_postprocess_nemo_gym_group_reports_per_agent_live_metrics():
    agent_names = ["agent-a", "agent-a", "agent-b", "agent-b"]
    is_truncated = [True, False, True, True]
    rows = [{"agent_ref": {"name": name}} for name in agent_names]
    results = []
    for index, truncated in enumerate(is_truncated):
        input_message = {
            "role": "user",
            "content": "prompt",
            "token_ids": torch.tensor([1]),
        }
        assistant_token_count = 2 if truncated else 1
        results.append(
            {
                "input_message_log": [input_message],
                "message_log": [
                    input_message,
                    {
                        "role": "assistant",
                        "content": "answer",
                        "token_ids": torch.tensor([2] * assistant_token_count),
                        "generation_logprobs": torch.tensor(
                            [-0.1] * assistant_token_count
                        ),
                    },
                ],
                "reasoning_token_count": 0,
                "response_token_count": assistant_token_count,
                "token_extraction_valid": True,
                "full_result": {
                    "reward": float(index),
                    "optional_score": float(index) if index % 2 else None,
                },
            }
        )

    rollout_result = rollouts_mod._postprocess_single_nemo_gym_group(
        nemo_gym_rows=rows,
        results=results,
        timer=rollouts_mod.Timer(),
        timer_prefix="timing/rollout",
        policy_generation=type(
            "_PolicyGeneration",
            (),
            {"cfg": {"vllm_cfg": {"max_model_len": 3}}},
        )(),
        input_batch=BatchedDataDict({"loss_multiplier": torch.ones(4)}),
        tokenizer=type("_Tokenizer", (), {"pad_token_id": 0})(),
        log_full_result_tables=False,
    )

    metrics = rollout_result.rollout_metrics
    assert metrics["truncation_rate"] == pytest.approx(0.75)
    assert metrics["agent-a/truncation_rate"] == pytest.approx(0.5)
    assert metrics["agent-b/truncation_rate"] == pytest.approx(1.0)
    assert metrics["agent-a/total_tokens_per_sample/mean"] == pytest.approx(2.5)
    assert metrics["agent-a/total_tokens_per_sample/histogram"] == [3, 2]
    assert metrics["agent-a/gen_tokens_per_sample/mean"] == pytest.approx(1.5)
    assert metrics["agent-a/gen_tokens_per_sample/histogram"] == [2, 1]
    assert metrics["agent-b/total_tokens_per_sample/mean"] == pytest.approx(3.0)
    assert metrics["agent-b/total_tokens_per_sample/histogram"] == [3, 3]
    assert metrics["agent-b/gen_tokens_per_sample/mean"] == pytest.approx(2.0)
    assert metrics["agent-b/gen_tokens_per_sample/histogram"] == [2, 2]
    assert metrics["agent-a/optional_score/mean"] == 0.5
    assert metrics["agent-b/optional_score/mean"] == 1.5
    assert rollout_result.final_batch["truncated"].tolist() == is_truncated


def _incomplete_response(reason):
    return {
        "response": {
            "status": "incomplete",
            "incomplete_details": {"reason": reason},
            "output": [],
        }
    }


def test_nemo_gym_rollout_hit_max_tokens_token_budget():
    assert nemo_gym_rollout_hit_max_tokens(
        {}, total_tokens=128, max_total_tokens_per_sample=128
    )
    assert nemo_gym_rollout_hit_max_tokens(
        {}, total_tokens=130, max_total_tokens_per_sample=128
    )
    assert not nemo_gym_rollout_hit_max_tokens(
        {}, total_tokens=127, max_total_tokens_per_sample=128
    )
    assert nemo_gym_rollout_hit_max_tokens(
        None, total_tokens=128, max_total_tokens_per_sample=128
    )
    assert not nemo_gym_rollout_hit_max_tokens(
        None, total_tokens=10, max_total_tokens_per_sample=128
    )


@pytest.mark.parametrize("reason", ["max_output_tokens", "length", "max_tokens"])
def test_nemo_gym_rollout_hit_max_tokens_length_incomplete_response(reason):
    # A context overflow comes back as an empty length-cut completion, so the
    # chain stops well short of the token limit.
    assert nemo_gym_rollout_hit_max_tokens(
        _incomplete_response(reason), total_tokens=10, max_total_tokens_per_sample=128
    )


def test_nemo_gym_rollout_hit_max_tokens_per_turn_cap_counts_as_truncated():
    # A final turn stopped by its per-turn max_output_tokens cap reports the
    # same reason as a context overflow, but with generated output. The final
    # generation was length-cut, so it deliberately counts as truncated even
    # though the context (10 of 128 tokens) was not exhausted.
    full_result = _incomplete_response("max_output_tokens")
    full_result["response"]["output"] = [
        {"type": "message", "role": "assistant", "content": "partial answer"}
    ]
    assert nemo_gym_rollout_hit_max_tokens(
        full_result, total_tokens=10, max_total_tokens_per_sample=128
    )


@pytest.mark.parametrize(
    "full_result",
    [
        pytest.param(_incomplete_response("content_filter"), id="content_filter"),
        # An agent can end a rollout as incomplete without a length cut (e.g. an
        # empty or reasoning-only turn); that is not truncation.
        pytest.param(
            {"response": {"status": "incomplete", "incomplete_details": None}},
            id="incomplete_without_details",
        ),
        pytest.param(
            {"response": {"status": "completed", "incomplete_details": None}},
            id="completed",
        ),
        pytest.param({"response": "not-a-dict"}, id="malformed_response"),
        pytest.param({"reward": 0.0}, id="no_response"),
    ],
)
def test_nemo_gym_rollout_hit_max_tokens_other_endings(full_result):
    assert not nemo_gym_rollout_hit_max_tokens(
        full_result, total_tokens=10, max_total_tokens_per_sample=128
    )


def test_postprocess_nemo_gym_group_marks_context_overflow_truncated():
    rows = [{"agent_ref": {"name": "agent"}}, {"agent_ref": {"name": "agent"}}]
    results = []
    for response in (
        _incomplete_response("max_output_tokens")["response"],
        {"status": "completed", "incomplete_details": None, "output": []},
    ):
        input_message = {
            "role": "user",
            "content": "prompt",
            "token_ids": torch.tensor([1, 2]),
        }
        results.append(
            {
                "input_message_log": [input_message],
                "message_log": [
                    input_message,
                    {
                        "role": "assistant",
                        "content": "answer",
                        "token_ids": torch.tensor([3, 4, 5]),
                        "generation_logprobs": torch.tensor([-0.1, -0.1, -0.1]),
                    },
                ],
                "full_result": {"reward": 0.0, "response": response},
            }
        )

    rollout_result = rollouts_mod._postprocess_single_nemo_gym_group(
        nemo_gym_rows=rows,
        results=results,
        timer=rollouts_mod.Timer(),
        timer_prefix="timing/rollout",
        policy_generation=type(
            "_PolicyGeneration",
            (),
            {"cfg": {"vllm_cfg": {"max_model_len": 128}}},
        )(),
        input_batch=BatchedDataDict({"loss_multiplier": torch.ones(2)}),
        tokenizer=type("_Tokenizer", (), {"pad_token_id": 0})(),
        log_full_result_tables=False,
    )

    # Both rollouts are 5 tokens, far below the limit: only the length-cut one
    # counts as truncated.
    assert rollout_result.final_batch["truncated"].tolist() == [True, False]
    assert rollout_result.rollout_metrics["truncation_rate"] == 0.5
    assert rollout_result.rollout_metrics["natural_termination_rate"] == 0.5


def test_run_nemo_gym_rollout_sync_separates_collection_and_identity_groups(
    monkeypatch,
):
    input_batch = BatchedDataDict({"loss_multiplier": torch.ones(4)})
    expected = rollouts_mod.NemoGymRolloutResult(
        input_ids=torch.empty(0),
        final_batch=input_batch,
        rollout_metrics={"metric": 1.0},
        task_index=None,
    )

    async def fake_stream(**kwargs):
        assert kwargs["num_generations"] == input_batch.size
        assert kwargs["identity_num_generations"] == 2
        assert kwargs["routing_group_size"] == 2
        assert kwargs["returns_entire_batch"] is True
        assert kwargs["log_full_result_tables"] is False
        assert kwargs["deduplicate_multimodal_data"] is True
        assert kwargs["debug_payload_metrics"] is True
        assert kwargs["policy_failure_kinds"] == frozenset({"agent_timeout"})
        assert kwargs["skip_token_capture"] is True
        yield expected

    monkeypatch.setattr(rollouts_mod, "run_async_nemo_gym_rollout", fake_stream)

    actual = run_nemo_gym_rollout_sync(
        policy_generation=None,
        input_batch=input_batch,
        tokenizer=None,
        task_to_env={},
        generation_config={},
        log_full_result_tables=False,
        num_generations_per_prompt=2,
        policy_failure_kinds=frozenset({"agent_timeout"}),
        deduplicate_multimodal_data=True,
        debug_payload_metrics=True,
        skip_token_capture=True,
    )

    assert actual is expected


@pytest.mark.parametrize(
    ("row_count", "identity_num_generations", "error"),
    [
        (2, 0, "identity_num_generations must be greater than zero"),
        (
            3,
            2,
            "NeMo-Gym rollout batch size must be divisible by identity_num_generations",
        ),
    ],
)
def test_run_async_nemo_gym_rollout_validates_identity_group_size(
    row_count,
    identity_num_generations,
    error,
):
    input_batch = BatchedDataDict(
        {"extra_env_info": [{"responses_create_params": {}} for _ in range(row_count)]}
    )

    async def collect():
        return [
            result
            async for result in run_async_nemo_gym_rollout(
                policy_generation=SimpleNamespace(
                    cfg={"max_total_sequence_length": 128}
                ),
                input_batch=input_batch,
                tokenizer=None,
                task_to_env={},
                generation_config={
                    "max_new_tokens": 16,
                    "stop_strings": [],
                    "stop_token_ids": [],
                },
                num_generations=row_count,
                identity_num_generations=identity_num_generations,
                log_full_result_tables=False,
                sampling_params=SimpleNamespace(top_k=0),
            )
        ]

    with pytest.raises(ValueError, match=error):
        asyncio.run(collect())


def test_run_nemo_gym_rollout_sync_requires_explicit_prompt_group_size():
    with pytest.raises(TypeError, match="num_generations_per_prompt"):
        run_nemo_gym_rollout_sync(
            policy_generation=None,
            input_batch=BatchedDataDict({"loss_multiplier": torch.ones(1)}),
            tokenizer=None,
            task_to_env={},
            generation_config={},
            log_full_result_tables=False,
        )


def test_rollout_manager_consumes_stream_and_restores_input_order():
    class _ReadyRef:
        def __init__(self, value):
            self.value = value

        def __await__(self):
            async def _resolve():
                return self.value

            return _resolve().__await__()

    class _Stream:
        def __init__(self):
            self.values = iter(
                [
                    _ReadyRef(
                        (
                            1,
                            {"name": "agent"},
                            {
                                "value": "second",
                                "input_message_log": [
                                    {"role": "user", "token_ids": [1]}
                                ],
                                "reasoning_token_count": 4,
                                "response_token_count": 5,
                                "token_extraction_valid": True,
                                "full_result": {
                                    "reward": 2.0,
                                    "reward_score_raw": 2.0,
                                    "reward_rubric_aggregate_valid": None,
                                },
                            },
                            None,
                        )
                    ),
                    _ReadyRef(
                        (
                            0,
                            {"name": "agent"},
                            {
                                "value": "first",
                                "input_message_log": [
                                    {"role": "user", "token_ids": [1]}
                                ],
                                "reasoning_token_count": 2,
                                "response_token_count": 3,
                                "token_extraction_valid": True,
                                "full_result": {
                                    "reward": 1.0,
                                    "reward_score_raw": 1.0,
                                    "reward_rubric_aggregate_valid": 1.0,
                                },
                            },
                            {"remote_time": 2.0},
                        )
                    ),
                ]
            )

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self.values)
            except StopIteration as error:
                raise StopAsyncIteration from error

    class _RunRolloutsRemote:
        def options(self, *, num_returns):
            assert num_returns == "streaming"
            return self

        def remote(self, inputs, timer_prefix, per_prompt=False):
            del inputs, timer_prefix, per_prompt
            return _Stream()

    manager = object.__new__(AsyncNemoGymRolloutImpl)
    manager._dispatch_admission_gate = DataPlaneCheckpointBarrier()
    manager._num_generations_per_prompt = 2
    # These tests cover stream ordering/dedup, not deadlines or re-dispatch.
    manager._timeouts = RolloutTimeouts()
    manager._deadline_registry = None
    manager._max_gym_row_attempts = 1
    manager._task_to_env = {
        "nemo_gym": type("_Environment", (), {"run_rollouts": _RunRolloutsRemote()})()
    }
    manager._tokenizer = None
    manager._effort_config = None
    manager._length_penalty_config = None
    manager._mask_sample_rules = ()
    manager._results_to_completions = lambda results, **_: (
        [result["value"] for result in results],
        {},
        ({}, 0),
    )
    manager._compute_reward_penalty_metrics = lambda counts, num_results: {}
    manager._compute_rollout_metrics = lambda completions, agent, **_kwargs: {
        "completion_count": len(completions),
        "agent": agent,
    }

    completions, prompt_message_log, metrics = asyncio.run(
        manager._run_rollouts(
            inputs=[
                {
                    "_rowidx": 0,
                    "task_source": "workplace_assistant",
                    "agent_ref": {"name": "agent"},
                },
                {
                    "_rowidx": 1,
                    "task_source": "workplace_assistant",
                    "agent_ref": {"name": "agent"},
                },
            ],
            timer=rollouts_mod.Timer(),
            timer_prefix="timing/test",
        )
    )

    assert completions == ["first", "second"]
    assert prompt_message_log[0]["role"] == "user"
    torch.testing.assert_close(prompt_message_log[0]["token_ids"], torch.tensor([1]))
    assert metrics["completion_count"] == 2
    assert metrics["agent"] == "agent"
    assert metrics["remote_time"] == 2.0
    assert metrics["timing/test/routing/group_share/nemo_gym"] == 1
    assert metrics["reward_score_raw/mean"] == pytest.approx(1.5)
    assert metrics["reward_rubric_aggregate_valid/mean"] == pytest.approx(1.0)
    assert metrics["reasoning_tokens_per_sample/mean"] == pytest.approx(3.0)
    assert metrics["response_tokens_per_sample/mean"] == pytest.approx(4.0)
    assert metrics["reasoning_response_token_extraction_failure_rate"] == 0.0
    assert metrics["zero_advantage_group_pct"] == 0.0


def test_nemo_gym_rollout_record_persists_runtime_resolved_agent_ref():
    manager = object.__new__(AsyncNemoGymRolloutImpl)
    manager.set_next_nemo_gym_task_index(0)
    manager._dispatch_admission_gate = None
    manager._num_generations_per_prompt = 2
    manager._generation_config = {
        "temperature": 1.0,
        "top_p": 1.0,
        "max_new_tokens": 32,
    }

    resolved_agent_ref = {
        "type": "responses_api_agents",
        "name": "workplace_assistant_simple_agent",
    }

    async def _run_rollouts(
        inputs,
        timer,
        timer_prefix,
        *,
        on_completion=None,
        recovery_granularity=RecoveryGranularity.SIBLING,
        gym_instance_id=None,
        dispatch_recorder=None,
    ):
        del timer, timer_prefix, on_completion, recovery_granularity, gym_instance_id
        del dispatch_recorder
        for row in inputs:
            row["agent_ref"] = resolved_agent_ref
        receipt_completion = SimpleNamespace(env_extras={"ng_receipt": {}})
        return [receipt_completion, receipt_completion], [], {}

    manager._run_rollouts = _run_rollouts
    input_sample = {
        "idx": 4,
        "message_log": [],
        "extra_env_info": {
            "task_source": "workplace_assistant",
            "responses_create_params": {},
        },
    }

    record = asyncio.run(manager.run_rollout(input_sample))

    assert "agent_ref" not in input_sample["extra_env_info"]
    assert record.extra_env_info["task_source"] == "workplace_assistant"
    assert record.extra_env_info["agent_ref"] == resolved_agent_ref


def test_rollout_manager_rejects_duplicate_stream_rows():
    class _ReadyRef:
        def __init__(self, value):
            self.value = value

        def __await__(self):
            async def _resolve():
                return self.value

            return _resolve().__await__()

    class _DuplicateStream:
        def __init__(self):
            self.values = iter(
                [
                    _ReadyRef(
                        (
                            0,
                            {"name": "agent"},
                            {"value": "first", "full_result": {"reward": 1.0}},
                            None,
                        )
                    ),
                    _ReadyRef((0, {"name": "agent"}, {"value": "duplicate"}, None)),
                ]
            )

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self.values)
            except StopIteration as error:
                raise StopAsyncIteration from error

    class _RunRolloutsRemote:
        def options(self, *, num_returns):
            assert num_returns == "streaming"
            return self

        def remote(self, inputs, timer_prefix, per_prompt=False):
            del inputs, timer_prefix, per_prompt
            return _DuplicateStream()

    manager = object.__new__(AsyncNemoGymRolloutImpl)
    manager._dispatch_admission_gate = None
    manager._num_generations_per_prompt = 2
    # These tests cover stream ordering/dedup, not deadlines or re-dispatch.
    manager._timeouts = RolloutTimeouts()
    manager._deadline_registry = None
    manager._max_gym_row_attempts = 1
    manager._task_to_env = {
        "nemo_gym": type("_Environment", (), {"run_rollouts": _RunRolloutsRemote()})()
    }
    manager._tokenizer = None
    manager._effort_config = None
    manager._length_penalty_config = None

    with pytest.raises(ValueError, match="duplicate row index 0"):
        asyncio.run(
            manager._run_rollouts(
                inputs=[
                    {"_rowidx": 0, "agent_ref": {"name": "agent"}},
                    {"_rowidx": 1, "agent_ref": {"name": "agent"}},
                ],
                timer=rollouts_mod.Timer(),
                timer_prefix="timing/test",
            )
        )


def test_prepare_nemo_gym_rows_stamps_distinct_legacy_prompt_groups():
    rows = [{"responses_create_params": {}} for _ in range(4)]

    rollouts_mod._prepare_nemo_gym_rows(
        rows,
        generation_config={"max_new_tokens": 64},
        sampling_params=SimpleNamespace(temperature=0.7, top_p=0.9),
        num_generations=2,
    )

    assert rows[0][NEMO_GYM_GROUP_ID_KEY] == rows[1][NEMO_GYM_GROUP_ID_KEY]
    assert rows[2][NEMO_GYM_GROUP_ID_KEY] == rows[3][NEMO_GYM_GROUP_ID_KEY]
    assert rows[0][NEMO_GYM_GROUP_ID_KEY] != rows[2][NEMO_GYM_GROUP_ID_KEY]
    assert [row[NEMO_GYM_GROUP_ATTEMPT_KEY] for row in rows] == [0, 0, 0, 0]
    assert [row[NEMO_GYM_ROLLOUT_INDEX_KEY] for row in rows] == [0, 1, 0, 1]
    assert [row["_rowidx"] for row in rows] == [0, 1, 2, 3]


def test_prepare_nemo_gym_rows_stamps_one_task_index_per_prompt_group():
    first_call = [{"responses_create_params": {}} for _ in range(4)]
    second_call = [{"responses_create_params": {}} for _ in range(2)]
    for rows in (first_call, second_call):
        rollouts_mod._prepare_nemo_gym_rows(
            rows,
            generation_config={"max_new_tokens": 64},
            sampling_params=SimpleNamespace(temperature=0.7, top_p=0.9),
            num_generations=2,
        )

    # Gym builds a flat row's task from its task index: a prompt group shares one index, and no index repeats
    # across groups or calls within a process.
    indices = [row[NEMO_GYM_TASK_INDEX_KEY] for row in first_call + second_call]
    assert (
        indices[0] == indices[1]
        and indices[2] == indices[3]
        and indices[4] == indices[5]
    )
    assert len({indices[0], indices[2], indices[4]}) == 3
    # The counter restarts with each process, so these rows also name their episodes by prompt group.
    for row in first_call + second_call:
        assert row["_ng_rollout_id"] == (
            f"{row[NEMO_GYM_GROUP_ID_KEY]}-g{row[NEMO_GYM_ROLLOUT_INDEX_KEY]}"
            f"-t{row[NEMO_GYM_GROUP_ATTEMPT_KEY]}"
        )


def test_prepare_nemo_gym_rows_names_episodes_apart_after_a_restart(monkeypatch):
    names = []
    for _ in range(2):
        # A new process, or validation counting apart from the async collector, starts the counter again.
        monkeypatch.setattr(
            rollouts_mod, "_unstamped_nemo_gym_task_indices", itertools.count()
        )
        rows = [{"responses_create_params": {}} for _ in range(2)]
        rollouts_mod._prepare_nemo_gym_rows(
            rows,
            generation_config={"max_new_tokens": 64},
            sampling_params=SimpleNamespace(temperature=0.7, top_p=0.9),
            num_generations=2,
        )
        assert [row[NEMO_GYM_TASK_INDEX_KEY] for row in rows] == [0, 0]
        names.extend(row["_ng_rollout_id"] for row in rows)

    assert len(set(names)) == 4


def test_prepare_nemo_gym_rows_leaves_materialized_rows_without_a_task_index():
    # Materialized rows carry their own task ID; the NeMo-Gym actor names their
    # synchronous episodes by prompt group, which a task index would override.
    row = {
        "task_id": {"taskset": "workplace:train", "task_id": "17"},
        "task_input": {"responses_create_params": {}},
    }
    rows = [deepcopy(row), deepcopy(row)]
    rollouts_mod._prepare_nemo_gym_rows(
        rows,
        generation_config={"max_new_tokens": 64},
        sampling_params=SimpleNamespace(temperature=0.7, top_p=0.9),
        num_generations=2,
    )
    assert all(NEMO_GYM_TASK_INDEX_KEY not in row for row in rows)
    assert all("_ng_rollout_id" not in row for row in rows)


def test_prepare_nemo_gym_rows_keeps_a_stamped_task_index():
    rows = [
        {"responses_create_params": {}, NEMO_GYM_TASK_INDEX_KEY: 7},
        {"responses_create_params": {}},
    ]
    rollouts_mod._prepare_nemo_gym_rows(
        rows,
        generation_config={"max_new_tokens": 64},
        sampling_params=SimpleNamespace(temperature=0.7, top_p=0.9),
        num_generations=2,
    )
    assert [row[NEMO_GYM_TASK_INDEX_KEY] for row in rows] == [7, 7]
    # The async collector's run-wide index already names the episodes.
    assert all("_ng_rollout_id" not in row for row in rows)

    mixed = [
        {"responses_create_params": {}, NEMO_GYM_TASK_INDEX_KEY: task_index}
        for task_index in (7, 8)
    ]
    with pytest.raises(ValueError, match="inconsistent or negative"):
        rollouts_mod._prepare_nemo_gym_rows(
            mixed,
            generation_config={"max_new_tokens": 64},
            sampling_params=SimpleNamespace(temperature=0.7, top_p=0.9),
            num_generations=2,
        )


def test_nemo_gym_group_task_index_checks_each_prompt_group():
    rows = [{NEMO_GYM_TASK_INDEX_KEY: task_index} for task_index in (3, 3, 9, 9)]

    # A synchronous batch of two prompt groups is valid but carries no single task index.
    assert rollouts_mod._nemo_gym_group_task_index(rows, group_size=2) is None
    assert rollouts_mod._nemo_gym_group_task_index(rows[:2], group_size=2) == 3
    assert rollouts_mod._nemo_gym_group_task_index(rows[:2], group_size=None) == 3
    assert rollouts_mod._nemo_gym_group_task_index([{}, {}], group_size=2) is None
    with pytest.raises(ValueError, match="one _ng_task_index per prompt group"):
        rollouts_mod._nemo_gym_group_task_index(rows, group_size=4)


def test_prepare_nemo_gym_rows_marks_rows_rl_does_not_train_on():
    rows = [{"responses_create_params": {}} for _ in range(2)]

    rollouts_mod._prepare_nemo_gym_rows(
        rows,
        generation_config={"max_new_tokens": 64},
        sampling_params=SimpleNamespace(temperature=0.7, top_p=0.9),
        num_generations=1,
        skip_token_capture=True,
    )

    assert [row[NEMO_GYM_SKIP_TOKEN_CAPTURE_KEY] for row in rows] == [True, True]


def test_prepare_nemo_gym_rows_clears_a_mark_from_rows_rl_trains_on():
    # A row reused from validation, or a dataset row carrying the key, does not skip capture in training.
    rows = [{"responses_create_params": {}, NEMO_GYM_SKIP_TOKEN_CAPTURE_KEY: True}]

    rollouts_mod._prepare_nemo_gym_rows(
        rows,
        generation_config={"max_new_tokens": 64},
        sampling_params=SimpleNamespace(temperature=0.7, top_p=0.9),
        num_generations=1,
    )

    assert NEMO_GYM_SKIP_TOKEN_CAPTURE_KEY not in rows[0]


def test_prepare_nemo_gym_rows_stamps_sampling_beside_mixed_materialized_and_flat_inputs():
    materialized_row = {
        "task_id": {"taskset": "workplace:train", "task_id": "17"},
        "task_input": {
            "responses_create_params": {
                "input": [{"role": "user", "content": "Check my meetings."}],
                "max_output_tokens": 128,
                "metadata": {"extra_body": '{"seed": 8}'},
            },
            "task_data": {"state": ["meeting-1"]},
        },
    }
    rows = [
        {"agent_ref": {"name": "flat_row_agent"}, "responses_create_params": {}},
        materialized_row,
    ]
    rollouts_mod._prepare_nemo_gym_rows(
        rows,
        generation_config={"max_new_tokens": 64},
        sampling_params=SimpleNamespace(temperature=0.7, top_p=0.9),
        num_generations=1,
    )

    assert materialized_row["task_id"] == {
        "taskset": "workplace:train",
        "task_id": "17",
    }
    assert materialized_row["task_input"]["task_data"] == {"state": ["meeting-1"]}
    assert "responses_create_params" not in materialized_row
    # The task is left as the dataset wrote it; Gym caps each call at the smaller
    # of its own limit (128 here) and max_new_tokens.
    assert materialized_row["task_input"]["responses_create_params"] == {
        "input": [{"role": "user", "content": "Check my meetings."}],
        "max_output_tokens": 128,
        "metadata": {"extra_body": '{"seed": 8}'},
    }
    assert rows[0]["responses_create_params"] == {}
    for row in rows:
        assert row[NEMO_GYM_MODEL_SAMPLING_KEY] == {
            "temperature": 0.7,
            "top_p": 0.9,
            "max_output_tokens": 64,
        }
    assert [row["_rowidx"] for row in rows] == [0, 1]
    assert rows[0][NEMO_GYM_GROUP_ID_KEY] != rows[1][NEMO_GYM_GROUP_ID_KEY]


def test_run_nemo_gym_rollout_sync_stamps_a_task_without_responses_create_params(
    monkeypatch,
):
    """Rows carry the sampling profile the caller passes, whatever the task holds.

    Validation passes val_* as sampling_params while generation_config keeps the
    train values, and a task may carry no responses_create_params.
    """
    rows = [
        {"agent_ref": {"name": "agent"}, "responses_create_params": {}},
        # A multi-turn Harbor task has no top-level responses_create_params.
        {
            "task_id": {"taskset": "harbor:validation", "task_id": "7"},
            "task_input": {"task_data": {"repo": "demo"}},
        },
    ]

    class _StopAfterStamping(Exception):
        pass

    def stop_after_stamping(_environment):
        raise _StopAfterStamping

    monkeypatch.setattr(rollouts_mod, "as_nemo_gym_shard_set", stop_after_stamping)
    with pytest.raises(_StopAfterStamping):
        run_nemo_gym_rollout_sync(
            policy_generation=SimpleNamespace(cfg={"max_total_sequence_length": 128}),
            input_batch=BatchedDataDict({"extra_env_info": rows}),
            tokenizer=None,
            task_to_env={"nemo_gym": object()},
            generation_config={
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": None,
                "max_new_tokens": 16,
                "stop_strings": [],
                "stop_token_ids": [],
            },
            log_full_result_tables=False,
            num_generations_per_prompt=1,
            sampling_params=SimpleNamespace(temperature=0.6, top_p=0.95, top_k=None),
        )

    assert rows[0]["responses_create_params"] == {}
    assert rows[1]["task_input"] == {"task_data": {"repo": "demo"}}
    for row in rows:
        assert row[NEMO_GYM_MODEL_SAMPLING_KEY] == {
            "temperature": 0.6,
            "top_p": 0.95,
            "max_output_tokens": 16,
        }


def test_rollout_manager_rotates_replicas_and_reports_group_share():
    first, second = object(), object()
    selected = []
    manager = object.__new__(AsyncNemoGymRolloutImpl)
    manager._dispatch_admission_gate = None
    manager._timeouts = RolloutTimeouts()
    manager._max_gym_row_attempts = 1
    manager._deadline_registry = None
    manager._num_generations_per_prompt = 1
    manager._task_to_env = {
        "nemo_gym": NemoGymShardSet(
            handles={"tools": [first, second]},
            route_to_shard={"agent": "tools"},
        )
    }
    manager._tokenizer = None
    manager._effort_config = None
    manager._length_penalty_config = None
    manager._stats = None

    async def fake_stream_rows(
        environment,
        pending,
        results,
        shaping_by_rowidx,
        total_rows,
        timer_prefix,
        *,
        on_completion,
        dispatch_recorder=None,
        admission_closed_rows=None,
        recovery_granularity=None,
    ):
        del (
            total_rows,
            timer_prefix,
            on_completion,
            dispatch_recorder,
            admission_closed_rows,
            recovery_granularity,
        )
        selected.append(environment)
        for row in pending:
            rowidx = row["_rowidx"]
            results[rowidx] = {
                "input_message_log": [{"token_ids": [1]}],
                "full_result": {"reward": 0.0},
            }
            shaping_by_rowidx[rowidx] = SimpleNamespace(
                length_rewards_low=[],
                rewards_low=[],
                low_lengths=[],
                high_lengths=[],
            )

    manager._stream_rows = fake_stream_rows
    manager._mask_sample_rules = ()
    manager._results_to_completions = lambda _results, **_: (
        [object()],
        {},
        ({}, 0),
    )
    manager._compute_rollout_metrics = lambda *_args, **_kwargs: {}
    manager._compute_reward_penalty_metrics = lambda *_args: {}

    async def run_group():
        return await manager._run_rollouts(
            inputs=[{"_rowidx": 0, "agent_ref": {"name": "agent"}}],
            timer=rollouts_mod.Timer(),
            timer_prefix="timing/test",
        )

    metrics = [asyncio.run(run_group())[2] for _ in range(3)]

    assert selected == [first, second, first]
    per_group_metrics = {key: [group[key] for group in metrics] for key in metrics[0]}
    from nemo_rl.algorithms.grpo import aggregate_rollout_metrics

    aggregated = aggregate_rollout_metrics(per_group_metrics)
    assert aggregated["timing/test/routing/group_share/tools/0"] == pytest.approx(2 / 3)
    assert aggregated["timing/test/routing/group_share/tools/1"] == pytest.approx(1 / 3)


def test_rollout_manager_attributes_awaited_stream_failure_to_instance():
    class _FailedRef:
        def __await__(self):
            async def _resolve():
                raise RuntimeError("actor died")

            return _resolve().__await__()

    class _FailedStream:
        def __init__(self):
            self._sent = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._sent:
                raise StopAsyncIteration
            self._sent = True
            return _FailedRef()

    class _RunRolloutsRemote:
        def options(self, *, num_returns):
            assert num_returns == "streaming"
            return self

        def remote(self, inputs, timer_prefix, per_prompt=False):
            del inputs, timer_prefix, per_prompt
            return _FailedStream()

    manager = object.__new__(AsyncNemoGymRolloutImpl)
    manager._dispatch_admission_gate = None
    manager._timeouts = RolloutTimeouts()
    manager._max_gym_row_attempts = 1
    manager._deadline_registry = None
    manager._num_generations_per_prompt = 1
    manager._task_to_env = {
        "nemo_gym": type("_Environment", (), {"run_rollouts": _RunRolloutsRemote()})()
    }
    manager._tokenizer = None

    with pytest.raises(RuntimeError, match="actor died") as exc_info:
        asyncio.run(
            manager._run_rollouts(
                inputs=[{"_rowidx": 0, "agent_ref": {"name": "agent"}}],
                timer=rollouts_mod.Timer(),
                timer_prefix="timing/test",
            )
        )
    assert exc_info.value.__notes__ == [
        "NeMo-Gym instance 'nemo_gym' failed during rollout collection"
    ]


@pytest.mark.nemo_gym
def test_run_async_nemo_gym_rollout(
    nemo_gym,  # noqa: F811
    nemo_gym_vllm_generation,  # noqa: F811
    nemo_gym_sanity_test_data,  # noqa: F811
    nemo_gym_tokenizer,  # noqa: F811
):
    # only keep the input part of the data for the test
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        for data in nemo_gym_sanity_test_data["input"]:
            f.write(json.dumps(data) + "\n")
        data_path = f.name

    # load the dataset and convert to compatible format for Nemo RL
    nemo_gym_sanity_test_data = NemoGymDataset(data_path)
    nemo_rl_compatible_examples: list[DatumSpec] = [
        nemo_gym_data_processor(
            nemo_gym_sanity_test_data.dataset[idx], None, None, None, idx
        )
        for idx in range(len(nemo_gym_sanity_test_data.dataset))
    ]

    input_batch: BatchedDataDict[DatumSpec] = rl_collate_fn(nemo_rl_compatible_examples)
    rows = input_batch["extra_env_info"]
    assert len(rows) >= 2, "test expects the fixture to provide at least two rows"

    max_new_tokens = nemo_gym_vllm_generation.cfg["max_new_tokens"]
    # Row 0: per-agent limit looser than the configured cap; Gym's model server clamps each call to max_new_tokens.
    # Row 1: no per-agent limit; the call gets max_new_tokens.
    rows[0]["responses_create_params"]["max_output_tokens"] = max_new_tokens + 1
    assert "max_output_tokens" not in rows[1]["responses_create_params"]

    actual_result = run_nemo_gym_rollout_sync(
        policy_generation=nemo_gym_vllm_generation,
        input_batch=input_batch,
        tokenizer=nemo_gym_tokenizer,
        task_to_env={"nemo_gym": nemo_gym},
        max_seq_len=nemo_gym_vllm_generation.cfg["vllm_cfg"]["max_model_len"],
        generation_config=nemo_gym_vllm_generation.cfg,
        log_full_result_tables=True,
        num_generations_per_prompt=1,
        max_rollout_turns=None,
        debug_payload_metrics=True,
    )
    for row in rows:
        # Gym's model server applies min(row's own limit, max_new_tokens) per call.
        assert row[NEMO_GYM_MODEL_SAMPLING_KEY]["max_output_tokens"] == max_new_tokens
    actual_result = asdict(actual_result)
    actual_result["final_batch"] = actual_result["final_batch"].get_dict()

    expected_result = {
        "final_batch": {
            "agent_ref": [
                {
                    "name": "example_multi_step_simple_agent",
                    "type": "responses_api_agents",
                },
                {
                    "name": "example_multi_step_simple_agent",
                    "type": "responses_api_agents",
                },
            ],
            "attribution_key": [
                "example_multi_step_simple_agent",
                "example_multi_step_simple_agent",
            ],
            "length": torch.tensor([3080, 3048]),
            "loss_multiplier": torch.tensor([1.0, 1.0]),
            "mask_sample": torch.tensor([False, False]),
            "total_reward": torch.tensor([0.0, 0.0]),
            "truncated": torch.tensor([False, False]),
        },
        "rollout_metrics": {
            # core metrics
            "timing/rollout/total": 0.0,
            "timing/rollout/run_rollouts": 0.0,
            "timing/rollout/await_results": 0.0,
            "timing/rollout/postprocess_results": 0.0,
            "timing/rollout/postprocess_results_pct": 0.0,
            "timing/rollout/prepare_for_metrics_calculation": 0.0,
            "timing/rollout/aggregate_metrics": 0.0,
            "timing/rollout/per_agent_misc_metrics": 0.0,
            "mean_gen_tokens_per_sample": None,
            "turns_per_sample/mean": 2.0,
            "turns_per_sample/max": 2,
            "turns_per_sample/min": 2,
            "turns_per_sample/median": 2.0,
            "turns_per_sample/stddev": 0.0,
            "turns_per_sample/histogram": None,
            "turns_per_sample/p95": None,
            "turns_per_sample/p99": None,
            "total_tokens_per_sample/mean": 3843.0,
            "total_tokens_per_sample/max": 3848,
            "total_tokens_per_sample/min": 3838,
            "total_tokens_per_sample/median": 3843.0,
            "total_tokens_per_sample/stddev": 7.0710678118654755,
            "total_tokens_per_sample/histogram": None,
            "gen_tokens_per_sample/mean": 732.5,
            "gen_tokens_per_sample/max": 748,
            "gen_tokens_per_sample/min": 717,
            "gen_tokens_per_sample/median": 732.5,
            "gen_tokens_per_sample/stddev": 21.920310216782973,
            "gen_tokens_per_sample/histogram": None,
            "max_gen_tokens_per_turn/mean": None,
            "max_gen_tokens_per_turn/max": None,
            "max_gen_tokens_per_turn/min": None,
            "max_gen_tokens_per_turn/median": None,
            "max_gen_tokens_per_turn/stddev": None,
            "max_gen_tokens_per_turn/histogram": None,
            "max_gen_tokens_per_turn/p95": None,
            "total_reward/mean": 0.0,
            "total_reward/max": 0.0,
            "total_reward/min": 0.0,
            "total_reward/median": 0.0,
            "total_reward/stddev": 0.0,
            "total_reward/histogram": None,
            "natural_termination_rate": None,
            "truncation_rate": None,
            "zero_advantage_group_pct": 100.0,
            "reasoning_response_token_extraction_failure_rate": 1.0,
            # per agent metrics
            "example_multi_step_simple_agent/full_result": None,
            "example_multi_step_simple_agent/accuracy/histogram": None,
            "example_multi_step_simple_agent/accuracy/max": 0.0,
            "example_multi_step_simple_agent/accuracy/mean": 0.0,
            "example_multi_step_simple_agent/accuracy/median": 0.0,
            "example_multi_step_simple_agent/accuracy/min": 0.0,
            "example_multi_step_simple_agent/accuracy/stddev": 0.0,
            # Gym declares mask_sample on every verify response (Gym #2611), so it
            # surfaces through the per-agent metric pass like any other scalar field.
            "example_multi_step_simple_agent/mask_sample/histogram": None,
            "example_multi_step_simple_agent/mask_sample/max": 0.0,
            "example_multi_step_simple_agent/mask_sample/mean": 0.0,
            "example_multi_step_simple_agent/mask_sample/median": 0.0,
            "example_multi_step_simple_agent/mask_sample/min": 0.0,
            "example_multi_step_simple_agent/mask_sample/stddev": 0.0,
            "example_multi_step_simple_agent/noncontiguous_truncated/histogram": None,
            "example_multi_step_simple_agent/noncontiguous_truncated/max": 0.0,
            "example_multi_step_simple_agent/noncontiguous_truncated/mean": 0.0,
            "example_multi_step_simple_agent/noncontiguous_truncated/median": 0.0,
            "example_multi_step_simple_agent/noncontiguous_truncated/min": 0.0,
            "example_multi_step_simple_agent/noncontiguous_truncated/stddev": 0.0,
            "example_multi_step_simple_agent/order_instruction_following_failure/histogram": None,
            "example_multi_step_simple_agent/order_instruction_following_failure/max": 0.0,
            "example_multi_step_simple_agent/order_instruction_following_failure/mean": 0.0,
            "example_multi_step_simple_agent/order_instruction_following_failure/median": 0.0,
            "example_multi_step_simple_agent/order_instruction_following_failure/min": 0.0,
            "example_multi_step_simple_agent/order_instruction_following_failure/stddev": 0.0,
            "example_multi_step_simple_agent/original_term_minefield_hit/histogram": None,
            "example_multi_step_simple_agent/original_term_minefield_hit/max": 0.0,
            "example_multi_step_simple_agent/original_term_minefield_hit/mean": 0.0,
            "example_multi_step_simple_agent/original_term_minefield_hit/median": 0.0,
            "example_multi_step_simple_agent/original_term_minefield_hit/min": 0.0,
            "example_multi_step_simple_agent/original_term_minefield_hit/stddev": 0.0,
            "example_multi_step_simple_agent/reward/histogram": None,
            "example_multi_step_simple_agent/reward/max": 0.0,
            "example_multi_step_simple_agent/reward/mean": 0.0,
            "example_multi_step_simple_agent/reward/median": 0.0,
            "example_multi_step_simple_agent/reward/min": 0.0,
            "example_multi_step_simple_agent/reward/stddev": 0.0,
            # Two prompts of one generation each, so two groups ran on this agent.
            "example_multi_step_simple_agent/num_groups": 2,
            "example_multi_step_simple_agent/truncation_rate": 0.0,
            "example_multi_step_simple_agent/total_tokens_per_sample/mean": None,
            "example_multi_step_simple_agent/total_tokens_per_sample/max": None,
            "example_multi_step_simple_agent/total_tokens_per_sample/min": None,
            "example_multi_step_simple_agent/total_tokens_per_sample/median": None,
            "example_multi_step_simple_agent/total_tokens_per_sample/stddev": None,
            "example_multi_step_simple_agent/total_tokens_per_sample/histogram": None,
            "example_multi_step_simple_agent/gen_tokens_per_sample/mean": None,
            "example_multi_step_simple_agent/gen_tokens_per_sample/max": None,
            "example_multi_step_simple_agent/gen_tokens_per_sample/min": None,
            "example_multi_step_simple_agent/gen_tokens_per_sample/median": None,
            "example_multi_step_simple_agent/gen_tokens_per_sample/stddev": None,
            "example_multi_step_simple_agent/gen_tokens_per_sample/histogram": None,
            "example_multi_step_simple_agent/set_overlap/histogram": None,
            "example_multi_step_simple_agent/set_overlap/max": 0.0,
            "example_multi_step_simple_agent/set_overlap/mean": 0.0,
            "example_multi_step_simple_agent/set_overlap/median": 0.0,
            "example_multi_step_simple_agent/set_overlap/min": 0.0,
            "example_multi_step_simple_agent/set_overlap/stddev": 0.0,
        },
    }

    def _standardize(d: dict) -> dict:
        final_batch = d["final_batch"].copy()
        final_batch.pop("message_log", None)
        final_batch["total_reward"] = final_batch["total_reward"].tolist()
        final_batch["loss_multiplier"] = final_batch["loss_multiplier"].tolist()
        final_batch["length"] = final_batch["length"].tolist()
        # truncated depends on exact generation output which is not reproducible,
        # so just verify each value is a bool rather than checking exact values
        if "truncated" in final_batch:
            assert all(
                isinstance(v, (bool, int)) for v in final_batch["truncated"].tolist()
            )
            final_batch.pop("truncated")
        if "mask_sample" in final_batch:
            assert all(
                isinstance(v, (bool, int)) for v in final_batch["mask_sample"].tolist()
            )
            final_batch.pop("mask_sample")

        for key in d["rollout_metrics"]:
            # We remove these fields from comparison since we cannot guarantee exact generation reproducibility
            d["rollout_metrics"][key] = None

        return {
            "final_batch": final_batch,
            "rollout_metrics": d["rollout_metrics"],
        }

    assert _standardize(expected_result) == _standardize(actual_result)

    """
    If the result here does not match, please check the following:
    1. In nemo_rl/experience/rollouts.py::run_async_nemo_gym_rollout, the sampling params are passed appropriately
    2. In nemo_rl/models/generation/vllm/vllm_worker_async.py::VllmAsyncGenerationWorker::_setup_vllm_server::create_chat_completion, the sampling params (like top_k) are set as appropriate
    """


def test_reattach_preserves_marker_across_aliased_message_log_views():
    """Production shape: ``input_message_log`` is a slice of ``message_log``.

    Both views reference the same message dictionary; consuming the
    rollout-matched marker while processing one view must not leave the other
    view free to overwrite the repaired media with the static payload.
    """
    from nemo_rl.data.multimodal_utils import ROLLOUT_MATCHED_MEDIA_KEY

    static_image = PackedTensor(torch.tensor([[1.0]]), dim_to_pack=0)
    rollout_matched = PackedTensor(torch.tensor([[9.0]]), dim_to_pack=0)
    original_logs = [
        [{"role": "user", "content": "first", "pixel_values": static_image}]
    ]
    shared_message = {
        "role": "user",
        "content": "first",
        "pixel_values": rollout_matched,
        ROLLOUT_MATCHED_MEDIA_KEY: True,
    }
    message_log = [shared_message]
    results = [
        {
            "_initial_multimodal_data_omitted": True,
            "input_message_log": message_log[:1],
            "message_log": message_log,
        }
    ]

    _reattach_original_multimodal_payloads(results, original_logs)

    assert results[0]["input_message_log"][0] is shared_message
    assert shared_message["pixel_values"] is rollout_matched
    assert ROLLOUT_MATCHED_MEDIA_KEY not in shared_message


def test_mask_sample_flags_read_either_form_of_the_flag():
    extras = [
        {"mask_sample": True},
        {"instance_config": {"mask_sample": True}},
        {"mask_sample": False, "instance_config": {"mask_sample": True}},
        {"mask_sample": False, "instance_config": {}},
        {},
        None,
    ]
    expected = [True, True, True, False, False, False]
    assert rollouts_mod._mask_sample_flags(extras).tolist() == expected
    assert [mask_sample_flagged(extra) for extra in extras] == expected


@pytest.mark.nemo_gym
def test_restored_turn_is_dispatched_to_its_checkpoint_owner():
    """A restored turn continues only on the replica that holds its Gym state."""
    first, second = object(), object()
    selected = []
    impl = object.__new__(AsyncNemoGymRolloutImpl)
    impl._dispatch_admission_gate = None
    impl._timeouts = RolloutTimeouts()
    impl._max_gym_row_attempts = 1
    impl._deadline_registry = None
    impl._num_generations_per_prompt = 1
    impl._task_to_env = {
        "nemo_gym": NemoGymShardSet(
            handles={"tools": [first, second]}, route_to_shard={"agent": "tools"}
        )
    }
    impl._tokenizer = None
    impl._effort_config = None
    impl._length_penalty_config = None
    impl._mask_sample_rules = ()

    async def fake_stream_rows(environment, pending, results, shaping, *_a, **_k):
        selected.append(environment)
        for row in pending:
            results[row["_rowidx"]] = {
                "input_message_log": [{"token_ids": [1]}],
                "full_result": {"reward": 0.0},
            }
            shaping[row["_rowidx"]] = SimpleNamespace(
                length_rewards_low=[], rewards_low=[], low_lengths=[], high_lengths=[]
            )

    impl._stream_rows = fake_stream_rows
    impl._results_to_completions = lambda _results, **_: ([object()], {}, ({}, 0))
    impl._compute_rollout_metrics = lambda *_args, **_kwargs: {}
    impl._compute_reward_penalty_metrics = lambda *_args: {}
    owner = GymCheckpointInstance("tools", 1).instance_id

    for _ in range(3):
        asyncio.run(
            impl._run_rollouts(
                inputs=[{"_rowidx": 0, "agent_ref": {"name": "agent"}}],
                timer=rollouts_mod.Timer(),
                timer_prefix="timing/test",
                gym_instance_id=owner,
            )
        )

    assert selected == [second, second, second]


def test_infra_failure_flags_keep_only_policy_caused_masks():
    """An env-masked sample is an infrastructure failure unless its top-level
    ``failure_kind`` is a listed policy kind; a mask with no kind is one too
    (OSWorld masks evaluator errors without a kind). Unmasked samples never
    are, whatever kind they name."""
    flags = rollouts_mod.infra_failure_flags(
        [
            {"mask_sample": False, "failure_kind": "judge_failed"},
            {"mask_sample": True},
            {"mask_sample": True, "failure_kind": "verifier_error"},
            {"mask_sample": True, "failure_kind": "agent_timeout"},
            {"instance_config": {"mask_sample": True}, "failure_kind": "judge_failed"},
            {"mask_sample": True, "failure_kind": "critpt:response_incomplete"},
            {},
            None,
        ],
        frozenset({"agent_timeout", "critpt:response_incomplete"}),
    )
    assert flags.tolist() == [False, True, True, False, True, False, False, False]


@pytest.mark.parametrize(
    "policy_failure_kinds, mask_env_flagged_samples, expected_weights",
    [
        # grpo.masked_reward_policy=exclude_infra: only the infrastructure
        # failure loses its dataset weight; the policy-caused mask keeps it.
        (frozenset({"agent_timeout"}), True, [1.0, 1.0, 0.0, 1.0]),
        # include/exclude pass None: weights untouched.
        (None, True, [1.0, 1.0, 1.0, 1.0]),
        # env.should_mask_flagged_samples=false: nothing is masked, so
        # nothing is an infrastructure failure either.
        (frozenset({"agent_timeout"}), False, [1.0, 1.0, 1.0, 1.0]),
    ],
)
def test_postprocess_nemo_gym_group_zeroes_infra_failure_weights(
    policy_failure_kinds, mask_env_flagged_samples, expected_weights
):
    rows = [{"agent_ref": {"name": "agent"}} for _ in range(4)]
    full_results = [
        {"reward": 1.0},
        {"reward": 0.0},
        # OSWorld evaluator error: masked, no failure_kind.
        {"reward": 0.0, "mask_sample": True},
        {"reward": 0.0, "mask_sample": True, "failure_kind": "agent_timeout"},
    ]
    results = []
    for full_result in full_results:
        input_message = {
            "role": "user",
            "content": "prompt",
            "token_ids": torch.tensor([1, 2]),
        }
        results.append(
            {
                "input_message_log": [input_message],
                "message_log": [
                    input_message,
                    {
                        "role": "assistant",
                        "content": "answer",
                        "token_ids": torch.tensor([3, 4]),
                        "generation_logprobs": torch.tensor([-0.1, -0.1]),
                    },
                ],
                "full_result": {
                    **full_result,
                    "response": {"status": "completed", "output": []},
                },
            }
        )
    dataset_weights = torch.ones(4)

    rollout_result = rollouts_mod._postprocess_single_nemo_gym_group(
        nemo_gym_rows=rows,
        results=results,
        timer=rollouts_mod.Timer(),
        timer_prefix="timing/rollout",
        policy_generation=type(
            "_PolicyGeneration",
            (),
            {"cfg": {"vllm_cfg": {"max_model_len": 128}}},
        )(),
        input_batch=BatchedDataDict({"loss_multiplier": dataset_weights}),
        tokenizer=type("_Tokenizer", (), {"pad_token_id": 0})(),
        log_full_result_tables=False,
        mask_env_flagged_samples=mask_env_flagged_samples,
        policy_failure_kinds=policy_failure_kinds,
    )

    final_batch = rollout_result.final_batch
    assert final_batch["loss_multiplier"].tolist() == expected_weights
    # The input batch's dataset weights are not rewritten in place.
    assert dataset_weights.tolist() == [1.0, 1.0, 1.0, 1.0]
    if mask_env_flagged_samples:
        assert final_batch["mask_sample"].tolist() == [False, False, True, True]
    else:
        assert "mask_sample" not in final_batch
    if policy_failure_kinds is not None and mask_env_flagged_samples:
        assert rollout_result.rollout_metrics["infra_failure_sample_rate"] == 0.25
    else:
        assert "infra_failure_sample_rate" not in rollout_result.rollout_metrics
