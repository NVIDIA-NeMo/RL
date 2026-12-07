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
import inspect
import json
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import ray
import requests
import torch
from PIL import Image
from yaml import safe_load

from nemo_rl.algorithms.grpo import MasterConfig
from nemo_rl.data.interfaces import TaskDataSpec
from nemo_rl.data.multimodal_utils import (
    MULTIMODAL_CONTENT_TYPES,
    ROLLOUT_MATCHED_MEDIA_KEY,
    PackedTensor,
    attach_image_model_inputs_to_message,
    image_to_data_url,
    video_path_to_data_url,
)
from nemo_rl.data.utils import setup_response_data
from nemo_rl.distributed.ray_actor_environment_registry import (
    get_actor_python_env,
)
from nemo_rl.environments.gym_checkpoint_adapter import GymCheckpointInstance
from nemo_rl.environments.nemo_gym import (
    ExternalServiceReadinessConfig,
    GymLoopingWorkload,
    NemoGym,
    NemoGymConfig,
    _count_structured_response_tokens,
    _wait_for_external_services,
    build_reward_component_columns,
    extract_external_service_readiness,
    extract_reward_components,
    setup_nemo_gym_config,
    spinup_nemo_gym_actor,
    validate_looping_reward_safeguard,
    validate_policy_failure_kinds,
    validate_reward_components_match_scalar,
)
from nemo_rl.environments.nemo_gym_multimodal import (
    _extract_static_video_messages,
    _inject_vllm_mm_processor_kwargs,
    nemo_gym_example_to_video_datum_spec,
    normalize_media_in_examples,
)
from nemo_rl.environments.nemo_gym_request import (
    _chat_template_kwargs_for_processor,
    _deep_merge_dict,
    _metadata_extra_body,
)
from nemo_rl.environments.nemotron_utils import (
    _expand_nemotron_video_placeholders,
    _flatten_nemotron_video_frame_messages,
)
from nemo_rl.experience.interfaces import DEFAULT_POLICY_FAILURE_KINDS
from nemo_rl.experience.metric_utils import calculate_single_metric
from nemo_rl.experience.rollouts import (
    _reattach_original_multimodal_payloads,
    _reattach_static_multimodal_payloads_to_result,
    attach_static_multimodal_payload,
)
from nemo_rl.models.generation.vllm import VllmGeneration
from nemo_rl.telemetry.instrumentation import TRACE_CARRIER_KWARG

# cluster and tokenizer are fixture imports
from tests.unit.models.generation.test_vllm_generation import (
    basic_vllm_test_config,
    cluster,  # noqa: F401
)
from tests.unit.models.generation.test_vllm_generation import (
    tokenizer as nemo_gym_tokenizer,  # noqa: F401
)


class _WhitespaceTokenizer:
    def __init__(self):
        self.encoded = []

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        self.encoded.append(text)
        return text.split()


@pytest.mark.parametrize(
    ("common", "override", "accepted"),
    [
        ({"assess_looping": True}, {}, True),
        ({"assess_looping": True}, {"assess_looping": False}, False),
        ({"assess_looping": True}, {"assess_looping": None}, False),
        ({"assess_looping": False}, {"assess_looping": True}, True),
        ({}, {}, False),
    ],
)
def test_loop_zeroing_requires_assessment_on_every_effective_shard(
    common: dict, override: dict, accepted: bool
) -> None:
    env = {
        "should_use_nemo_gym": True,
        "nemo_gym": {
            "common_overrides": common,
            "shards": [
                {
                    "name": "assessed",
                    "config_paths": ["first.yaml"],
                    "overrides": {"assess_looping": True},
                },
                {
                    "name": "other",
                    "config_paths": ["second.yaml"],
                    "overrides": override,
                },
            ],
        },
    }
    if accepted:
        validate_looping_reward_safeguard(env, enabled=True)
    else:
        with pytest.raises(ValueError, match="assess_looping=true on every shard"):
            validate_looping_reward_safeguard(env, enabled=True)
    validate_looping_reward_safeguard(env, enabled=False)


@pytest.mark.nemo_gym
@pytest.mark.parametrize(
    ("workers", "groups", "cpus", "error"),
    [
        (2, 576, 8, "576 nominal in-flight responses"),
        (None, 1025, 8, "1040 nominal in-flight responses"),
        (None, 1, 3, "looping_workers=4 exceeds.*CPU budget"),
    ],
)
def test_looping_actor_rejects_an_undersized_pool_before_startup(
    workers: int | None, groups: int, cpus: int, error: str
) -> None:
    actor = object.__new__(NemoGym.__ray_metadata__.modified_class)
    actor._looping_assessor = None
    actor.cfg = {
        "assess_looping": True,
        "looping_workers": workers,
        "looping_workload": GymLoopingWorkload(
            inflight_prompt_groups=groups,
            generations_per_prompt=16,
            replicas=16,
            assessment_cpus=cpus,
        ),
    }
    with pytest.raises(ValueError, match=error):
        actor._spinup()
    assert actor._looping_assessor is None


@pytest.mark.nemo_gym
def test_looping_replica_report_merges_counts_before_checking_timeout_budget() -> None:
    actor_class = NemoGym.__ray_metadata__.modified_class
    actors = [object.__new__(actor_class) for _ in range(2)]
    for actor in actors:
        actor._looping_assessor = None
        actor.cfg = {"assess_looping": True}
    for _ in range(99):
        actors[0]._get_looping_assessor().stats.record("assessed", queue_wait_ms=2)
    actors[1]._get_looping_assessor().stats.record(
        "queue_timeout", queue_wait_ms=30_000
    )

    report = actors[0].merge_looping_assessment_stats(
        *(actor.drain_looping_assessment_stats() for actor in actors)
    )
    assert report is not None
    metrics, summary = report
    assert metrics["looping/attempted_total"] == 100
    assert metrics["looping/queue_timeout_total"] == 1
    assert metrics["looping/timeout_rate"] == pytest.approx(0.01)
    assert metrics["looping/timeout_budget_exceeded"] == 0
    assert "ok" in summary
    assert (
        actors[0].merge_looping_assessment_stats(
            *(actor.drain_looping_assessment_stats() for actor in actors)
        )
        is None
    )


def test_loop_zeroing_requires_gym() -> None:
    env = {"should_use_nemo_gym": False}
    with pytest.raises(ValueError, match="requires NeMo Gym"):
        validate_looping_reward_safeguard(env, enabled=True)
    validate_looping_reward_safeguard(env, enabled=False)


def test_count_structured_response_tokens_strips_text():
    tokenizer = _WhitespaceTokenizer()
    assert _count_structured_response_tokens(
        tokenizer, reasoning_text="  think carefully  ", answer_text="  final answer\n"
    ) == (2, 2)
    assert tokenizer.encoded == ["think carefully", "final answer"]


def test_count_structured_response_tokens_allows_one_empty_component():
    assert _count_structured_response_tokens(
        _WhitespaceTokenizer(), reasoning_text="", answer_text="answer only"
    ) == (0, 2)


def test_count_structured_response_tokens_rejects_missing_text():
    assert (
        _count_structured_response_tokens(
            _WhitespaceTokenizer(), reasoning_text="", answer_text=""
        )
        is None
    )


def test_rollout_progress_counter_is_built_after_gym_resolves_task_source(
    capsys,
) -> None:
    async def _run() -> None:
        rows = [
            {
                "_rowidx": index,
                "task_source": "test_resources_server",
                "responses_create_params": {"input": []},
            }
            for index in range(11)
        ]

        class _RolloutCollectionHelper:
            def run_examples(
                self,
                examples,
                head_server_config,
                route_failures_to_sidecar=False,
                *,
                enrich_results: bool = False,
            ):
                assert enrich_results is False
                del head_server_config, route_failures_to_sidecar
                for row in examples:
                    row["agent_ref"] = {"name": "resolved_agent"}

                async def _completed_result(row):
                    return row, {"response": {"output": []}}

                return [_completed_result(row) for row in examples]

        class _MockSelf:
            cfg = {}
            rch = _RolloutCollectionHelper()
            head_server_config = object()
            _token_capture_enabled = False
            _forest_training = False
            _tokenizer = object()
            # run_rollouts is a thin span-opening wrapper that delegates the
            # streaming to _stream_rollouts, so the mock has to supply the real
            # one for the generator below to produce anything.
            _stream_rollouts = NemoGym.__ray_metadata__.modified_class._stream_rollouts

            def _require_spinup(self):
                pass

            def _postprocess_nemo_gym_to_nemo_rl_result(
                self,
                row,
                result,
                result_tokenizer,
                *,
                include_initial_multimodal_data,
            ):
                del self, row, result, result_tokenizer, include_initial_multimodal_data
                return {"message_log": []}

        streamed = []
        async for result in NemoGym.__ray_metadata__.modified_class.run_rollouts(
            _MockSelf(), rows, "test"
        ):
            streamed.append(result)

        assert len(streamed) == len(rows)

    asyncio.run(_run())

    captured = capsys.readouterr()
    assert "1. resolved_agent: 1" in captured.err
    assert "task-source:test_resources_server" not in captured.err


def test_multimodal_content_types_cover_responses_media_aliases():
    assert {
        "input_image",
        "image",
        "image_url",
        "input_video",
        "video",
        "video_url",
        "input_audio",
        "audio",
        "audio_url",
    } <= MULTIMODAL_CONTENT_TYPES


def test_spinup_nemo_gym_rejects_truncation_with_router_replay():
    with pytest.raises(ValueError, match="not compatible with router replay"):
        spinup_nemo_gym_actor(
            {"nemo_gym": {"truncate_noncontiguous_episodes": True}},
            base_urls=["http://127.0.0.1:30000/v1"],
            model_name="test-model",
            tokenizer=object(),
            enable_router_replay=True,
            use_fastokens=False,
            turn_checkpointing_enabled=False,
        )


def _external_health_response(
    *, status: str, healthy_backends: int, total_backends: int
) -> MagicMock:
    response = MagicMock()
    response.status = 200
    response.read.return_value = json.dumps(
        {
            "status": status,
            "healthy_backends": healthy_backends,
            "total_backends": total_backends,
        }
    ).encode()
    response.__enter__.return_value = response
    return response


def test_external_service_readiness_waits_for_every_expected_backend():
    config = ExternalServiceReadinessConfig(
        services=[
            {
                "name": "GENRM",
                "url": "http://10.0.0.1:9213/health",
                "expected_backends": 2,
            }
        ],
        timeout_seconds=10,
        poll_interval_seconds=1,
        request_timeout_seconds=2,
    )

    with (
        patch(
            "nemo_rl.environments.nemo_gym.urllib.request.urlopen",
            side_effect=[
                _external_health_response(
                    status="ok", healthy_backends=1, total_backends=2
                ),
                _external_health_response(
                    status="ok", healthy_backends=2, total_backends=2
                ),
            ],
        ) as urlopen,
        patch("nemo_rl.environments.nemo_gym.sleep") as sleep,
    ):
        _wait_for_external_services(config)

    assert urlopen.call_count == 2
    sleep.assert_called_once_with(1)


def test_external_service_readiness_times_out_with_last_observation():
    config = ExternalServiceReadinessConfig(
        services=[
            {
                "name": "GENRM",
                "url": "http://10.0.0.1:9213/health",
                "expected_backends": 2,
            }
        ],
        timeout_seconds=1,
        poll_interval_seconds=1,
        request_timeout_seconds=1,
    )

    now = 0.0

    def advance(seconds: float) -> None:
        nonlocal now
        now += seconds

    # Probes return instantly and only sleep advances the clock, so the last
    # sleep ends exactly at the deadline, as it does in a real run.
    with (
        patch(
            "nemo_rl.environments.nemo_gym.urllib.request.urlopen",
            side_effect=[OSError("connection refused")],
        ),
        patch("nemo_rl.environments.nemo_gym.monotonic", side_effect=lambda: now),
        patch("nemo_rl.environments.nemo_gym.sleep", side_effect=advance),
    ):
        with pytest.raises(TimeoutError, match="GENRM: request failed"):
            _wait_for_external_services(config)


def test_external_service_readiness_is_not_forwarded_to_gym():
    nemo_gym_dict = {
        "external_service_readiness": {
            "services": [
                {
                    "name": "GENRM",
                    "url": "http://10.0.0.1:9213/health",
                    "expected_backends": 2,
                }
            ],
            "timeout_seconds": 10,
            "poll_interval_seconds": 1,
            "request_timeout_seconds": 2,
        },
        "skip_venv_if_present": True,
    }

    readiness = extract_external_service_readiness(nemo_gym_dict)

    assert readiness is not None
    assert readiness.services[0].name == "GENRM"
    assert "external_service_readiness" not in nemo_gym_dict
    assert nemo_gym_dict == {"skip_venv_if_present": True}


def test_extract_static_video_message_resolves_local_file(tmp_path):
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"test")
    example = {
        "responses_create_params": {
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Describe the clip."},
                        {
                            "type": "input_video",
                            "video_url": {"url": video_path.as_uri()},
                        },
                    ],
                }
            ]
        }
    }

    messages, resolved_path = _extract_static_video_messages(example)

    assert resolved_path == str(video_path.resolve())
    assert messages[0]["content"][0] == {
        "type": "text",
        "text": "Describe the clip.",
    }
    assert messages[0]["content"][1]["type"] == "video"


@pytest.mark.parametrize("with_timing", [False, True])
def test_extract_static_video_message_accepts_cached_frames(tmp_path, with_timing):
    frame_paths = []
    for index in range(2):
        frame_path = tmp_path / f"frame_{index:04d}.png"
        Image.new("RGB", (8, 8), color=(index, 0, 0)).save(frame_path)
        frame_paths.append(frame_path)
    example = {
        "responses_create_params": {
            "input": [
                {
                    "role": "user",
                    "content": [
                        *[
                            {
                                "type": "input_image",
                                "image_url": str(frame_path),
                                "_is_video_frame": True,
                                "_video_source": "/videos/clip.mp4",
                            }
                            for frame_path in frame_paths
                        ],
                        {"type": "input_text", "text": "Describe the clip."},
                    ],
                }
            ]
        }
    }

    if with_timing:
        for part, index in zip(
            example["responses_create_params"]["input"][0]["content"], [0, 24]
        ):
            part.update(_video_frame_index=index, _video_fps=23.976)
    expected_indices = [0, 24] if with_timing else [0, 1]
    expected_fps = 23.976 if with_timing else 1.0
    messages, resolved_path = _extract_static_video_messages(example)

    assert resolved_path is None
    assert [part["type"] for part in messages[0]["content"]] == [
        "image",
        "image",
        "text",
    ]
    assert all(
        isinstance(part["image"], Image.Image) for part in messages[0]["content"][:2]
    )
    assert all(part["_is_video_frame"] for part in messages[0]["content"][:2])
    assert [
        part["_video_frame_index"] for part in messages[0]["content"][:2]
    ] == expected_indices
    assert [part["_video_fps"] for part in messages[0]["content"][:2]] == [
        expected_fps
    ] * 2

    _, frames, frame_indices, fps = _flatten_nemotron_video_frame_messages(messages)

    assert len(frames) == 2
    assert frame_indices == expected_indices
    assert fps == expected_fps


def test_extract_static_video_message_ignores_still_image_only_row():
    example = {
        "responses_create_params": {
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_image", "image_url": "/images/still.png"},
                        {"type": "input_text", "text": "Describe the image."},
                    ],
                }
            ]
        }
    }

    assert _extract_static_video_messages(example) is None


def test_gym_local_video_path_is_inlined_as_data_url(tmp_path):
    video_path = tmp_path / "clip with spaces.mp4"
    video_path.write_bytes(b"test")
    examples = [
        {
            "responses_create_params": {
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_video",
                                "video_url": {"url": str(video_path)},
                            }
                        ],
                    }
                ]
            }
        }
    ]

    normalize_media_in_examples(examples)

    video_url = examples[0]["responses_create_params"]["input"][0]["content"][0][
        "video_url"
    ]
    assert video_url.startswith("data:video/mp4;base64,")


def test_video_path_to_data_url_rejects_unsupported_and_missing_paths(tmp_path):
    """Bad local video sources must fail loudly rather than inline garbage."""
    unsupported = tmp_path / "clip.gif"
    unsupported.write_bytes(b"test")
    with pytest.raises(ValueError, match="Unsupported video extension"):
        video_path_to_data_url(str(unsupported))

    with pytest.raises(FileNotFoundError, match="does not exist"):
        video_path_to_data_url(str(tmp_path / "missing.mp4"))


def test_video_path_to_data_url_passes_through_data_urls_and_accepts_file_scheme(
    tmp_path,
):
    already_inlined = "data:video/mp4;base64,dG95"
    assert video_path_to_data_url(already_inlined) == already_inlined

    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"toy-video")
    from_plain = video_path_to_data_url(str(video_path))
    from_scheme = video_path_to_data_url(f"file://{video_path}")
    assert from_plain.startswith("data:video/mp4;base64,")
    assert from_plain == from_scheme


def test_extract_static_video_message_rejects_multiple_videos(tmp_path):
    first = tmp_path / "first.mp4"
    second = tmp_path / "second.mp4"
    first.write_bytes(b"test")
    second.write_bytes(b"test")
    example = {
        "responses_create_params": {
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_video", "video_url": str(first)},
                        {"type": "video_url", "video_url": str(second)},
                    ],
                }
            ]
        }
    }

    with pytest.raises(ValueError, match="exactly one video"):
        _extract_static_video_messages(example)


def test_extract_static_video_message_requires_cached_frame_source(tmp_path):
    frame_path = tmp_path / "frame.png"
    Image.new("RGB", (2, 2)).save(frame_path)
    example = {
        "responses_create_params": {
            "input": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_image",
                            "image_url": str(frame_path),
                            "_is_video_frame": True,
                        }
                    ],
                }
            ]
        }
    }

    with pytest.raises(ValueError, match="exactly one video"):
        _extract_static_video_messages(example)


def test_extract_static_video_message_rejects_mixed_image_and_video(tmp_path):
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"video")
    image_path = tmp_path / "still.png"
    Image.new("RGB", (2, 2)).save(image_path)
    example = {
        "responses_create_params": {
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_video", "video_url": str(video_path)},
                        {"type": "input_image", "image_url": str(image_path)},
                    ],
                }
            ]
        }
    }

    with pytest.raises(ValueError, match="mixing still images"):
        _extract_static_video_messages(example)


def test_extract_static_video_message_rejects_audio_and_unknown_parts(tmp_path):
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"video")
    base_content = [{"type": "input_video", "video_url": str(video_path)}]

    for part, error in (
        (
            {"type": "input_audio", "audio_url": "/audio.wav"},
            "does not support audio",
        ),
        ({"type": "output_text", "text": "answer"}, "Unsupported Gym"),
    ):
        example = {
            "responses_create_params": {
                "input": [
                    {
                        "role": "user",
                        "content": [*base_content, part],
                    }
                ]
            }
        }
        with pytest.raises(ValueError, match=error):
            _extract_static_video_messages(example)


@pytest.mark.parametrize("extra_body", ["{", "[]", 3])
def test_video_metadata_rejects_invalid_extra_body(extra_body):
    example = {"responses_create_params": {"metadata": {"extra_body": extra_body}}}

    with pytest.raises((TypeError, ValueError), match="extra_body"):
        _metadata_extra_body(example)


@pytest.mark.parametrize(
    "chat_template_kwargs",
    [
        {"enable_thinking": False},
        '{"enable_thinking": false}',
    ],
)
def test_chat_template_kwargs_for_processor_accepts_mapping_or_json(
    chat_template_kwargs,
):
    example = {
        "responses_create_params": {
            "metadata": {"chat_template_kwargs": chat_template_kwargs}
        }
    }

    assert _chat_template_kwargs_for_processor(example) == {
        "chat_template_kwargs": {"enable_thinking": False},
        "enable_thinking": False,
    }


def test_chat_template_kwargs_for_processor_defaults_to_empty():
    assert _chat_template_kwargs_for_processor({}) == {}


def test_chat_template_kwargs_for_processor_rejects_invalid_json():
    example = {
        "responses_create_params": {"metadata": {"chat_template_kwargs": "not-json"}}
    }

    with pytest.raises(ValueError, match="chat_template_kwargs"):
        _chat_template_kwargs_for_processor(example)


def test_deep_merge_dict_merges_nested_values_without_mutating_inputs():
    base = {"nested": {"left": 1}, "unchanged": [1]}
    update = {"nested": {"right": 2}, "unchanged": [2]}

    merged = _deep_merge_dict(base, update)

    assert merged == {"nested": {"left": 1, "right": 2}, "unchanged": [2]}
    assert base == {"nested": {"left": 1}, "unchanged": [1]}
    assert update == {"nested": {"right": 2}, "unchanged": [2]}


def test_video_metadata_canonicalizes_mapping_extra_body_to_json_string():
    example = {
        "responses_create_params": {
            "metadata": {
                "extra_body": {"chat_template_kwargs": {"enable_thinking": True}}
            }
        }
    }

    _inject_vllm_mm_processor_kwargs(example, {"video_as_images": True})

    extra_body = example["responses_create_params"]["metadata"]["extra_body"]
    assert isinstance(extra_body, str)
    assert json.loads(extra_body) == {
        "chat_template_kwargs": {"enable_thinking": True},
        "mm_processor_kwargs": {"video_as_images": True},
    }


def test_reattach_static_multimodal_payload_to_rollout_user_message():
    payload = PackedTensor([torch.ones(2, 3)], dim_to_pack=0)
    source = [{"role": "user", "content": "", "pixel_values": payload}]
    target = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer"},
    ]

    attach_static_multimodal_payload(target, source)

    assert target[1]["pixel_values"] is payload


def test_reattach_keeps_rollout_matched_media_when_token_counts_already_match():
    """Exact-count processor media is authoritative even without budget repair."""

    class _ImageProcessor:
        model_input_names = ["pixel_values"]

    class _TextTokenizer:
        model_input_names = ["input_ids"]

    class _Processor:
        image_token = "<image>"
        image_processor = _ImageProcessor()
        tokenizer = _TextTokenizer()
        model_input_names = ["input_ids", "pixel_values", "num_tokens"]

        def __call__(self, *, text, images, return_tensors):
            assert text == "<image>"
            assert len(images) == 1
            assert return_tensors == "pt"
            return {
                "input_ids": torch.tensor([[1]]),
                "pixel_values": torch.tensor([[7.0]]),
                "num_tokens": torch.tensor([256]),
            }

    target_user = {"role": "user", "content": "question"}
    attach_image_model_inputs_to_message(
        target_user,
        images=[Image.new("RGB", (2, 2))],
        processor=_Processor(),
        expected_num_tokens_per_image=[256],
    )
    rollout_media = target_user["pixel_values"]
    assert target_user[ROLLOUT_MATCHED_MEDIA_KEY] is True

    result = {
        "input_message_log": [target_user],
        "message_log": [target_user],
    }
    static_media = PackedTensor(torch.tensor([[1.0]]), dim_to_pack=0)
    _reattach_static_multimodal_payloads_to_result(
        result,
        [{"role": "user", "content": "question", "pixel_values": static_media}],
    )

    assert target_user["pixel_values"] is rollout_media
    assert ROLLOUT_MATCHED_MEDIA_KEY not in target_user


def test_video_datum_uses_temporal_processor_contract(monkeypatch, tmp_path):
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"video")
    example = {
        "responses_create_params": {
            "input": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_video",
                            "video_url": str(video_path),
                            "_request_metadata": "keep",
                        },
                        {"type": "input_text", "text": "Describe the clip."},
                    ],
                }
            ],
            "metadata": {
                "extra_body": json.dumps(
                    {"chat_template_kwargs": {"enable_thinking": True}}
                )
            },
        }
    }

    frames = np.zeros((4, 8, 8, 3), dtype=np.uint8)
    monkeypatch.setattr(
        "nemo_rl.environments.nemo_gym_multimodal.load_video_frames_with_metadata",
        lambda *args, **kwargs: (
            frames,
            {"frames_indices": [0, 3, 6, 9], "fps": 3.0},
        ),
    )

    class _Tokenizer:
        model_input_names = ["input_ids"]

        def __call__(self, text, **kwargs):
            del text, kwargs
            return {"input_ids": [1, 2, 3]}

    class _Processor:
        model_input_names = ["input_ids", "pixel_values", "imgs_sizes"]
        tokenizer = _Tokenizer()

        def apply_chat_template(self, messages, *, tokenize, **kwargs):
            if not tokenize:
                return "<image>\nDescribe the clip."
            assert kwargs["video_flags"] == [True, True, True, True]
            assert kwargs["video_temporal_patch_size"] == 2
            assert kwargs["video_target_num_patches"] == 64
            assert kwargs["video_maintain_aspect_ratio"] is True
            assert kwargs["enable_thinking"] is True
            assert all(part.get("type") != "video" for part in messages[0]["content"])
            return {
                "input_ids": torch.tensor([[7, 18, 18, 9]]),
                "pixel_values": torch.ones(4, 3, 8, 8),
                "imgs_sizes": torch.tensor([[8, 8]] * 4),
            }

    data_config = SimpleNamespace(
        num_frames=4,
        video_sampling_style="nemotron_vl",
        video_temporal_patch_size=2,
        video_target_num_patches=64,
        video_maintain_aspect_ratio=True,
        min_generation_tokens=16,
    )
    datum = nemo_gym_example_to_video_datum_spec(
        example,
        processor=_Processor(),
        max_seq_length=128,
        idx=3,
        task_name="nemo_gym",
        data_config=data_config,
    )

    assert datum is not None
    user_message = datum["message_log"][0]
    assert user_message["num_frames"].as_tensor().tolist() == [4]
    assert user_message["num_frames"].as_tensor().dtype == torch.int32
    assert user_message["imgs_sizes"].as_tensor().dtype == torch.int32
    extra_env_info = datum["extra_env_info"]
    outbound_content = extra_env_info["responses_create_params"]["input"][0]["content"]
    assert outbound_content[0]["_request_metadata"] == "keep"
    assert outbound_content[1]["text"] == "Describe the clip."
    extra_body = json.loads(
        extra_env_info["responses_create_params"]["metadata"]["extra_body"]
    )
    assert extra_body["mm_processor_kwargs"] == {
        "video_as_images": True,
        "max_num_tiles": 1,
    }


def test_video_datum_requires_explicit_video_data_config(tmp_path):
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"video")
    example = {
        "responses_create_params": {
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_video", "video_url": str(video_path)},
                    ],
                }
            ]
        }
    }

    with pytest.raises(ValueError, match=r"data\.num_frames"):
        nemo_gym_example_to_video_datum_spec(
            example,
            processor=object(),
            max_seq_length=128,
            idx=0,
            task_name="nemo_gym",
            data_config=TaskDataSpec(task_name="nemo_gym"),
        )


def test_recipe_video_defaults_reach_nemo_gym_data_processor(monkeypatch, tmp_path):
    data_path = tmp_path / "video-gym.jsonl"
    video_part = {"type": "input_video", "video_url": "clip.mp4"}
    row = {"responses_create_params": {"input": [{"content": [video_part]}]}}
    data_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    expected_media_config = {
        "num_frames": 32,
        "video_sampling_style": "nemotron_vl",
        "video_target_num_patches": 64,
        "video_temporal_patch_size": 2,
        "video_maintain_aspect_ratio": True,
        "min_generation_tokens": 16,
    }
    data_config = {
        "max_input_seq_length": 128,
        "shuffle": False,
        "train": {
            "dataset_name": "NemoGymDataset",
            "data_path": str(data_path),
            "processor": "nemo_gym_data_processor",
        },
        "validation": None,
        "default": dict(expected_media_config),
    }
    captured = {}

    def fake_video_processor(
        example, *, processor, max_seq_length, idx, task_name, data_config
    ):
        del example, processor, max_seq_length
        captured["task_spec"] = data_config
        return {
            "message_log": [],
            "length": 0,
            "extra_env_info": {},
            "loss_multiplier": 1.0,
            "idx": idx,
            "task_name": task_name,
        }

    monkeypatch.setattr(
        "nemo_rl.environments.nemo_gym_multimodal.nemo_gym_example_to_video_datum_spec",
        fake_video_processor,
    )
    processor = SimpleNamespace(
        apply_chat_template=lambda *args: None,
        tokenizer=SimpleNamespace(bos_token_id=None),
    )

    train_dataset, _ = setup_response_data(
        processor,
        data_config,
        env_configs=None,
        is_vlm=True,
    )

    train_dataset[0]
    task_spec = captured["task_spec"]
    assert {
        name: getattr(task_spec, name) for name in expected_media_config
    } == expected_media_config


def test_video_datum_uses_cached_frames_without_decoding_video(monkeypatch, tmp_path):
    frame_paths = []
    for index in range(4):
        frame_path = tmp_path / f"frame_{index:04d}.png"
        Image.new("RGB", (16, 16), color=(index, 0, 0)).save(frame_path)
        frame_paths.append(frame_path)
    example = {
        "responses_create_params": {
            "input": [
                {
                    "role": "user",
                    "content": [
                        *[
                            {
                                "type": "input_image",
                                "image_url": str(frame_path),
                                "_is_video_frame": True,
                                "_video_source": "/videos/clip.mp4",
                            }
                            for frame_path in frame_paths
                        ],
                        {"type": "input_text", "text": "Describe the clip."},
                    ],
                }
            ],
            "metadata": {
                "extra_body": json.dumps(
                    {
                        "chat_template_kwargs": {"enable_thinking": True},
                        "mm_processor_kwargs": {
                            "max_num_tiles": 1,
                            "video_as_images": True,
                        },
                    }
                )
            },
        }
    }
    monkeypatch.setattr(
        "nemo_rl.environments.nemo_gym_multimodal._video_to_image_content",
        lambda *args, **kwargs: pytest.fail("cached frames must not decode the video"),
    )

    class _Tokenizer:
        model_input_names = ["input_ids"]

    class _Processor:
        model_input_names = ["input_ids", "pixel_values", "imgs_sizes"]
        tokenizer = _Tokenizer()

        def apply_chat_template(self, messages, *, tokenize, **kwargs):
            assert tokenize is True
            assert kwargs["video_flags"] == [True, True, True, True]
            assert kwargs["video_temporal_patch_size"] == 2
            assert kwargs["enable_thinking"] is True
            assert all(
                isinstance(part["image"], Image.Image)
                for part in messages[0]["content"][:4]
            )
            return {
                "input_ids": torch.tensor([[7, 18, 18, 9]]),
                "pixel_values": torch.ones(4, 3, 8, 8),
                "imgs_sizes": torch.tensor([[8, 8]] * 4),
            }

    datum = nemo_gym_example_to_video_datum_spec(
        example,
        processor=_Processor(),
        max_seq_length=None,
        idx=3,
        task_name="nemo_gym",
        data_config=SimpleNamespace(
            num_frames=4,
            video_sampling_style="nemotron_vl",
            video_temporal_patch_size=2,
            video_target_num_patches=64,
            video_maintain_aspect_ratio=True,
            min_generation_tokens=16,
        ),
    )

    assert datum is not None
    assert datum["message_log"][0]["num_frames"].as_tensor().tolist() == [4]
    outbound_content = datum["extra_env_info"]["responses_create_params"]["input"][0][
        "content"
    ]
    owned_metadata_keys = {
        "_is_video_frame",
        "_video_source",
        "_video_frame_index",
        "_video_fps",
    }
    assert all(
        owned_metadata_keys.isdisjoint(part)
        for part in outbound_content
        if isinstance(part, dict)
    )
    assert outbound_content[-1]["text"] == "Describe the clip."


def test_nemotron_video_datum_uses_dynamic_tubelet_inputs(monkeypatch, tmp_path):
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"video")
    example = {
        "responses_create_params": {
            "input": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_video",
                            "video_url": str(video_path),
                        },
                        {"type": "input_text", "text": "Describe the clip."},
                    ],
                }
            ],
            "metadata": {
                "extra_body": json.dumps(
                    {"chat_template_kwargs": {"enable_thinking": False}}
                )
            },
        }
    }
    frames = np.zeros((4, 8, 16, 3), dtype=np.uint8)
    monkeypatch.setattr(
        "nemo_rl.environments.nemo_gym_multimodal.load_video_frames_with_metadata",
        lambda *args, **kwargs: (
            frames,
            {"frames_indices": [0, 3, 6, 9], "fps": 3.0},
        ),
    )
    monkeypatch.setattr(
        "nemo_rl.environments.nemotron_utils.load_nemotron_video_model_config",
        lambda _model_name: SimpleNamespace(
            patch_size=16,
            downsample_ratio=0.5,
            norm_mean=[0.0, 0.0, 0.0],
            norm_std=[1.0, 1.0, 1.0],
        ),
    )

    class _Tokenizer:
        name_or_path = "nemotron-test"
        model_input_names = ["input_ids", "attention_mask"]

        def __init__(self):
            self.rendered_messages = None
            self.expanded_text = None

        def apply_chat_template(
            self, messages, *, tokenize, add_generation_prompt, **kwargs
        ):
            assert tokenize is False
            assert add_generation_prompt is True
            assert kwargs["enable_thinking"] is False
            self.rendered_messages = messages
            return messages[0]["content"] + "\nassistant"

        def __call__(self, text, **kwargs):
            assert kwargs == {
                "add_special_tokens": False,
                "return_tensors": "pt",
            }
            self.expanded_text = text
            token_count = text.count("<image>") + 4
            return {
                "input_ids": torch.arange(token_count).unsqueeze(0),
                "attention_mask": torch.ones(1, token_count, dtype=torch.long),
            }

        def convert_tokens_to_ids(self, token):
            assert token == "<image>"
            return 0

    class NemotronNanoVLV2Processor:
        image_token = "<image>"
        model_input_names = [
            "input_ids",
            "attention_mask",
            "pixel_values",
            "imgs_sizes",
        ]

        def __init__(self):
            self.tokenizer = _Tokenizer()

    processor = NemotronNanoVLV2Processor()
    datum = nemo_gym_example_to_video_datum_spec(
        example,
        processor=processor,
        max_seq_length=256,
        idx=3,
        task_name="nemo_gym",
        data_config=SimpleNamespace(
            num_frames=4,
            video_sampling_style="nemotron_vl",
            video_temporal_patch_size=2,
            video_target_num_patches=64,
            video_maintain_aspect_ratio=True,
            min_generation_tokens=16,
        ),
    )

    assert datum is not None
    assert processor.tokenizer.rendered_messages[0]["content"] == (
        "<image>\n<image>\n<image>\n<image>\nDescribe the clip."
    )
    assert processor.tokenizer.expanded_text.count("<img>") == 2
    assert processor.tokenizer.expanded_text.count("</img>") == 2
    assert processor.tokenizer.expanded_text.count("<image>") == 30
    assert processor.tokenizer.expanded_text.startswith(
        "Frame 1 sampled at 0.00 seconds and frame 2 sampled at 1.00 seconds: "
    )
    assert (
        "\nFrame 3 sampled at 2.00 seconds and frame 4 sampled at 3.00 seconds: "
        in processor.tokenizer.expanded_text
    )

    user_message = datum["message_log"][0]
    pixel_values = user_message["pixel_values"]
    assert pixel_values.as_tensor(mode="pad_to_max_shape").shape == (4, 3, 96, 160)
    assert pixel_values.as_tensor(mode="patchify").shape == (1, 240, 768)
    assert user_message["imgs_sizes"].as_tensor().tolist() == [[96, 160]] * 4
    assert user_message["num_frames"].as_tensor().tolist() == [4]
    assert (
        user_message["media_token_validity_mask"].shape
        == user_message["token_ids"].shape
    )
    assert user_message["media_token_validity_mask"].sum().item() == 1
    extra_body = json.loads(
        datum["extra_env_info"]["responses_create_params"]["metadata"]["extra_body"]
    )
    assert "mm_processor_kwargs" not in extra_body

    filtered = nemo_gym_example_to_video_datum_spec(
        example,
        processor=NemotronNanoVLV2Processor(),
        max_seq_length=4,
        idx=3,
        task_name="nemo_gym",
        data_config=SimpleNamespace(
            num_frames=4,
            video_sampling_style="nemotron_vl",
            video_temporal_patch_size=2,
            video_target_num_patches=64,
            video_maintain_aspect_ratio=True,
            min_generation_tokens=16,
        ),
    )
    filtered_message = filtered["message_log"][0]
    assert filtered["loss_multiplier"] == 0.0
    assert (
        filtered_message["media_token_validity_mask"].shape
        == filtered_message["token_ids"].shape
    )
    assert not filtered_message["media_token_validity_mask"].any()


def test_nemotron_video_timestamps_match_vllm_integer_milliseconds():
    expanded = _expand_nemotron_video_placeholders(
        "<image>\n<image>\nquestion",
        embeddings_per_tubelet=[2],
        frame_indices=[0, 30],
        fps=29.97,
        temporal_patch_size=2,
    )

    assert expanded == (
        "Frame 1 sampled at 0.00 seconds and frame 2 sampled at 0.99 seconds: "
        "<img><image><image></img>\nquestion"
    )


@pytest.mark.parametrize("with_timing", [False, True])
def test_nemotron_cached_video_uses_native_lossless_manifest(
    monkeypatch, tmp_path, with_timing
):
    frame_paths = []
    for index in range(4):
        frame_path = tmp_path / f"frame_{index:04d}.png"
        Image.new("RGB", (8, 8), color=(index, 0, 0)).save(frame_path)
        frame_paths.append(frame_path)
    example = {
        "responses_create_params": {
            "input": [
                {
                    "role": "user",
                    "content": [
                        *[
                            {
                                "type": "input_image",
                                "image_url": str(frame_path),
                                "_is_video_frame": True,
                                "_video_source": "/videos/clip.mp4",
                            }
                            for frame_path in frame_paths
                        ],
                        {"type": "input_text", "text": "Describe the clip."},
                    ],
                }
            ],
            "metadata": {
                "extra_body": json.dumps(
                    {
                        "chat_template_kwargs": {"enable_thinking": True},
                        "mm_processor_kwargs": {
                            "max_num_tiles": 1,
                            "video_as_images": True,
                        },
                    }
                )
            },
        }
    }
    if with_timing:
        for part, index in zip(
            example["responses_create_params"]["input"][0]["content"], [0, 6, 12, 18]
        ):
            part.update(_video_frame_index=index, _video_fps=23.976)
    manifest_calls = []

    def fake_manifest_builder(paths, *, frame_indices, frame_fps):
        manifest_calls.append((paths, frame_indices, frame_fps))
        return "data:video/x-nemo-rl-cached-frames;base64,dGVzdA=="

    monkeypatch.setattr(
        "nemo_rl.environments.nemo_gym_multimodal.build_cached_video_frame_data_url",
        fake_manifest_builder,
    )
    monkeypatch.setattr(
        "nemo_rl.environments.nemo_gym_multimodal.process_nemotron_video_frames",
        lambda *args, **kwargs: {
            "input_ids": torch.tensor([[7, 18, 18, 9]]),
            "pixel_values": torch.ones(4, 3, 16, 16),
            "imgs_sizes": torch.tensor([[16, 16]] * 4),
        },
    )

    class _Tokenizer:
        name_or_path = "nemotron-test"
        model_input_names = ["input_ids"]

    class NemotronNanoVLV2Processor:
        model_input_names = ["input_ids", "pixel_values", "imgs_sizes"]
        tokenizer = _Tokenizer()

    datum = nemo_gym_example_to_video_datum_spec(
        example,
        processor=NemotronNanoVLV2Processor(),
        max_seq_length=None,
        idx=3,
        task_name="nemo_gym",
        data_config=SimpleNamespace(
            num_frames=4,
            video_temporal_patch_size=2,
            video_target_num_patches=64,
            video_maintain_aspect_ratio=True,
            min_generation_tokens=16,
        ),
    )

    assert datum is not None
    assert manifest_calls == [
        (
            [str(path) for path in frame_paths],
            [0, 6, 12, 18] if with_timing else [None] * 4,
            [23.976] * 4 if with_timing else [None] * 4,
        )
    ]
    outbound = datum["extra_env_info"]["responses_create_params"]
    assert outbound["input"][0]["content"] == [
        {
            "type": "input_video",
            "video_url": {"url": "data:video/x-nemo-rl-cached-frames;base64,dGVzdA=="},
        },
        {"type": "input_text", "text": "Describe the clip."},
    ]
    extra_body = json.loads(outbound["metadata"]["extra_body"])
    assert extra_body == {"chat_template_kwargs": {"enable_thinking": True}}


def test_extract_reward_components():
    """The GDPO multi-reward bridge helper: None for single-reward, normalized dict otherwise."""
    # Single-reward result (no reward_components) -> None, so callers use scalar reward.
    assert extract_reward_components({"reward": 1.0}) is None
    assert extract_reward_components({"reward": 1.0, "reward_components": {}}) is None

    # Multi-reward result -> name->float dict (values coerced to float, keys to str).
    components = extract_reward_components(
        {
            "reward": 2.0,
            "reward_components": {"correctness": 1, "format": 0.5},
        }
    )
    assert components == {"correctness": 1.0, "format": 0.5}
    assert all(isinstance(v, float) for v in components.values())


def test_build_reward_component_columns():
    """The bridge emission helper: reward/<name> keys, 0.0-fill, deterministic order.

    Guards the producer->consumer contract end to end — the keys built here must be
    exactly what get_gdpo_reward_component_keys() selects (this is what would have caught
    the earlier reward1/reward2 vs reward/<name> mismatch).
    """
    from nemo_rl.algorithms.utils import get_gdpo_reward_component_keys

    # Keys are reward/<name>; one entry per sample; values preserved.
    cols = build_reward_component_columns(
        [
            {"correctness": 1.0, "format": 0.0},
            {"correctness": 0.0, "format": 1.0},
        ]
    )
    assert set(cols) == {"reward/correctness", "reward/format"}
    assert torch.equal(cols["reward/correctness"], torch.tensor([1.0, 0.0]))
    assert torch.equal(cols["reward/format"], torch.tensor([0.0, 1.0]))

    # Union across the batch, deterministic (sorted) order, 0.0-fill for missing
    # components (and None samples).
    cols = build_reward_component_columns([{"b": 2.0}, {"a": 1.0, "b": 3.0}, None])
    assert list(cols.keys()) == ["reward/a", "reward/b"]
    assert torch.equal(cols["reward/a"], torch.tensor([0.0, 1.0, 0.0]))
    assert torch.equal(cols["reward/b"], torch.tensor([2.0, 3.0, 0.0]))

    # The emitted keys are exactly what GDPO's consumer selects.
    assert get_gdpo_reward_component_keys(cols) == ["reward/a", "reward/b"]

    # No components anywhere -> no columns (single-reward path is untouched).
    assert build_reward_component_columns([None, None]) == {}


def test_validate_reward_components_match_scalar():
    """Multi-reward verifiers must set reward == sum(reward_components); mismatch raises."""
    # Contract satisfied: reward equals the component sum -> no error.
    validate_reward_components_match_scalar(
        [{"reward": 1.5, "reward_components": {"correctness": 1.0, "format": 0.5}}]
    )
    # Float tolerance: tiny rounding differences are accepted.
    validate_reward_components_match_scalar(
        [
            {
                "reward": 1.5000001,
                "reward_components": {"correctness": 1.0, "format": 0.5},
            }
        ]
    )
    # Single-reward results (no reward_components) are skipped entirely.
    validate_reward_components_match_scalar([{"reward": 2.0}])

    # Mismatch (scalar reward != component sum) -> ValueError naming the offending index.
    with pytest.raises(ValueError, match="result 1"):
        validate_reward_components_match_scalar(
            [
                {
                    "reward": 1.5,
                    "reward_components": {"correctness": 1.0, "format": 0.5},
                },
                {
                    "reward": 2.0,
                    "reward_components": {"correctness": 1.0, "format": 0.5},
                },
            ]
        )


@pytest.mark.nemo_gym
def test_nemo_gym_stub_module():
    from nemo_gym import config_types

    print(
        f"NeMo-Gym test successfully run! NeMo-Gym config_types module: {config_types}"
    )


@pytest.fixture(scope="function")
def nemo_gym_vllm_generation(cluster, nemo_gym_tokenizer):  # noqa: F811
    generation_config = deepcopy(basic_vllm_test_config)
    master_config = MasterConfig.model_construct(
        policy={"generation": generation_config}, data={}
    )
    setup_nemo_gym_config(master_config, nemo_gym_tokenizer)

    generation_config["vllm_cfg"]["max_model_len"] = 16_384
    # This is the tool parser for Qwen/Qwen3-0.6B. This needs to be changed for other models.
    generation_config["vllm_cfg"]["http_server_serving_chat_kwargs"] = {
        "enable_auto_tools": True,
        "tool_parser": "hermes",
    }

    vllm_generation = VllmGeneration(cluster, generation_config)

    yield vllm_generation

    vllm_generation.shutdown()


@pytest.fixture(scope="function")
def nemo_gym(nemo_gym_vllm_generation, nemo_gym_tokenizer):  # noqa: F811
    """Create a NeMo-Gym actor for testing."""

    yaml_str = r"""example_multi_step_resources_server:
  resources_servers:
    example_multi_step:
      entrypoint: app.py
      domain: instruction_following
example_multi_step_simple_agent:
  responses_api_agents:
    simple_agent:
      entrypoint: app.py
      resources_server:
        type: resources_servers
        name: example_multi_step_resources_server
      model_server:
        type: responses_api_models
        name: policy_model
example_multi_step_environment_server:
  environment_servers:
    legacy_agent:
      entrypoint: app.py
      agent_server:
        type: responses_api_agents
        name: example_multi_step_simple_agent
policy_model:
  responses_api_models:
    vllm_model:
      entrypoint: app.py
      base_url: ${policy_base_url}
      api_key: ${policy_api_key}
      model: ${policy_model_name}
      return_token_id_information: true
      uses_reasoning_parser: true
"""

    config = NemoGymConfig(
        model_name=nemo_gym_vllm_generation.cfg["model_name"],
        base_urls=nemo_gym_vllm_generation.dp_openai_server_base_urls,
        initial_global_config_dict=safe_load(yaml_str),
        truncate_noncontiguous_episodes=False,
        checkpoint_instance=GymCheckpointInstance("nemo_gym", 0),
        turn_checkpointing_enabled=False,
    )
    env = NemoGym.options(
        runtime_env={
            "py_executable": get_actor_python_env(
                "nemo_rl.environments.nemo_gym.NemoGym"
            ),
        }
    ).remote(config)

    # Blocking wait for NeMo-Gym to spin up
    ray.get(env._spinup.remote())
    # Install the tokenizer here, as spinup_nemo_gym_actor does, so the fixture
    # yields an actor that can actually run rollouts. Tests reaching the actor
    # through RolloutManager never see set_tokenizer themselves.
    ray.get(env.set_tokenizer.remote(nemo_gym_tokenizer))

    yield env
    # Clean up the actor and wait for it to be killed
    env.shutdown.remote()
    ray.kill(env)
    # Give some time for cleanup
    time.sleep(0.1)


@pytest.fixture(scope="function")
def nemo_gym_sanity_test_data():
    fpath = Path(__file__).parent / "nemo_gym_test_data/test_nemo_gym_sanity.json"
    with open(fpath) as f:
        data = json.load(f)
    return data


def _write_actual_test_data(original_input: list, actual_result: list):
    """Write actual rollout results to actual_test_nemo_gym_sanity.json.

    This makes it easy to update the expected output after a Gym commit bump:
        cp nemo_gym_test_data/actual_test_nemo_gym_sanity.json nemo_gym_test_data/test_nemo_gym_sanity.json
    """

    def _convert(obj):
        """Recursively convert torch tensors to Python lists for JSON serialization."""
        if isinstance(obj, torch.Tensor):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: _convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_convert(v) for v in obj]
        return obj

    cleaned = deepcopy(actual_result)
    for r in cleaned:
        r.pop("full_result", None)
        for msg in r.get("message_log", [])[1:]:
            if "token_ids" in msg:
                msg["token_ids"] = []
            if "generation_logprobs" in msg:
                msg["generation_logprobs"] = []

    output_path = (
        Path(__file__).parent / "nemo_gym_test_data/actual_test_nemo_gym_sanity.json"
    )
    data = _convert({"input": original_input, "expected_output": cleaned})
    with open(output_path, "w") as f:
        json.dump(data, f)
        f.write("\n")
    print(f"Wrote updated test data to {output_path}")


def test_run_rollouts_requires_an_installed_tokenizer():
    """run_rollouts reads the tokenizer off the actor, so reaching it without one fails.

    Every call site installs it via spinup, so this is unreachable in practice -- but
    silently postprocessing with no tokenizer is worse than a named error, and a future
    spinup path that forgets the call should say so here rather than deeper in.
    """
    gym_cls = NemoGym.__ray_metadata__.modified_class
    # Constructed through __init__ rather than object.__new__ so the None comes from
    # the declaration itself: an attribute set only in _spinup would leave a second
    # spinup free to wipe an installed tokenizer.
    gym = gym_cls({})
    assert gym._tokenizer is None
    gym.rh = object()  # satisfies _require_spinup

    stream = gym.run_rollouts([{"_rowidx": 0}], "")
    with pytest.raises(RuntimeError, match="set_tokenizer must be called"):
        asyncio.run(stream.__anext__())


def test_run_rollouts_takes_a_trace_carrier_without_disturbing_the_body():
    """The span wrapper must be invisible to everything except the trace.

    Ray records an actor method's signature from the *unwrapped* function and
    validates ``.remote()`` arguments against it on the caller, so the reserved
    kwarg has to be declared there or every dispatch raises ``TypeError``
    before the task is submitted. Checked here as well as in
    ``tests/unit/telemetry`` because this is the signature Ray actually reads.
    """
    gym_cls = NemoGym.__ray_metadata__.modified_class
    gym = gym_cls({})
    gym.rh = object()

    # Still a generator, or Ray would schedule it on the wrong path.
    assert inspect.isasyncgenfunction(gym_cls.run_rollouts)
    ray_visible = inspect.signature(inspect.unwrap(gym_cls.run_rollouts))
    assert TRACE_CARRIER_KWARG in ray_visible.parameters
    ray_visible.bind(gym, [{"_rowidx": 0}], "", **{TRACE_CARRIER_KWARG: {}})
    # And still callable the way an uninstrumented run calls it.
    ray_visible.bind(gym, [{"_rowidx": 0}], "")

    # Constructing the generator runs nothing, so the body's own errors still
    # surface on first advance rather than at the call.
    stream = gym.run_rollouts(
        [{"_rowidx": 0}], "", **{TRACE_CARRIER_KWARG: {"traceparent": "00-a-b-01"}}
    )
    with pytest.raises(RuntimeError, match="set_tokenizer must be called"):
        asyncio.run(stream.__anext__())


@pytest.mark.parametrize("truncate_noncontiguous_episodes", [False, True])
@pytest.mark.parametrize(
    ("token_fields", "expected_count"),
    [
        pytest.param({}, None, id="missing"),
        pytest.param(
            {
                "reasoning_text": "think carefully",
                "answer_text": "final answer",
            },
            2,
            id="genrm",
        ),
        pytest.param({"reasoning_text": None}, None, id="aegis-without-reasoning"),
        pytest.param(
            {"reasoning_text": "safety reasoning"},
            None,
            id="aegis-with-reasoning",
        ),
    ],
)
def test_nemo_gym_postprocess_uses_batch_decode(
    truncate_noncontiguous_episodes, token_fields, expected_count
):
    class _Tokenizer:
        def __init__(self):
            self.batch_decode_calls = []

        def encode(self, text, add_special_tokens=False):
            assert add_special_tokens is False
            return text.split()

        def batch_decode(self, batch):
            self.batch_decode_calls.append([list(token_ids) for token_ids in batch])
            return [" ".join(map(str, token_ids)) for token_ids in batch]

    tokenizer = _Tokenizer()
    nemo_gym_result = {
        "response": {
            "output": [
                {
                    "type": "reasoning",
                    "summary": [{"text": "think carefully"}],
                    "prompt_token_ids": [1, 2],
                    "generation_token_ids": [3],
                    "generation_log_probs": [-0.1],
                },
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "final answer"}],
                    "prompt_token_ids": [1, 2, 3, 4, 5],
                    "generation_token_ids": [6, 7],
                    "generation_log_probs": [-0.2, -0.3],
                },
            ]
        },
        "responses_create_params": {"input": []},
    }
    nemo_gym_result.update(token_fields)

    class _MockSelf:
        cfg = {"truncate_noncontiguous_episodes": truncate_noncontiguous_episodes}

    result = (
        NemoGym.__ray_metadata__.modified_class._postprocess_nemo_gym_to_nemo_rl_result(
            _MockSelf(), {}, nemo_gym_result, tokenizer
        )
    )

    assert tokenizer.batch_decode_calls == [
        [[1, 2], [1, 2, 3, 4, 5]],
        [[3], [6, 7]],
    ]
    assert result["message_log"][0]["token_ids"].tolist() == [1, 2]
    assert result["message_log"][1]["token_ids"].tolist() == [3]
    assert result["message_log"][2]["token_ids"].tolist() == [4, 5]
    assert result["message_log"][3]["token_ids"].tolist() == [6, 7]
    assert result["full_result"]["noncontiguous_truncated"] is False
    assert result["reasoning_token_count"] == expected_count
    assert result["response_token_count"] == expected_count
    assert result["token_extraction_valid"] is (expected_count is not None)
    for key, value in token_fields.items():
        if expected_count is None:
            assert result["full_result"][key] == value
        else:
            assert key not in result["full_result"]
    assert nemo_gym_result["response"]["output"][0]["prompt_str"] == "1 2"
    assert nemo_gym_result["response"]["output"][0]["generation_str"] == "3"
    assert nemo_gym_result["response"]["output"][1]["prompt_str"] == "1 2 3 4 5"
    assert nemo_gym_result["response"]["output"][1]["generation_str"] == "6 7"


def _make_noncontiguous_nemo_gym_result():
    return {
        "reward": 0.75,
        "response": {
            "output": [
                {
                    "prompt_token_ids": [1, 2],
                    "generation_token_ids": [3],
                    "generation_log_probs": [-0.1],
                },
                {
                    "prompt_token_ids": [1, 99, 3, 4],
                    "generation_token_ids": [6],
                    "generation_log_probs": [-0.2],
                },
            ]
        },
        "responses_create_params": {"input": []},
    }


class _JoinTokenizer:
    def batch_decode(self, batch):
        return [" ".join(map(str, token_ids)) for token_ids in batch]


def test_nemo_gym_postprocess_noncontiguous_asserts_when_truncation_disabled():
    class _MockSelf:
        cfg = {"truncate_noncontiguous_episodes": False}

    with pytest.raises(AssertionError, match="Non-contiguous messages found"):
        NemoGym.__ray_metadata__.modified_class._postprocess_nemo_gym_to_nemo_rl_result(
            _MockSelf(), {}, _make_noncontiguous_nemo_gym_result(), _JoinTokenizer()
        )


@pytest.mark.parametrize("divergent_prompt", [[1, 99, 3, 4], [1]])
def test_nemo_gym_postprocess_noncontiguous_truncates_when_enabled(divergent_prompt):
    class _MockSelf:
        cfg = {"truncate_noncontiguous_episodes": True}

    nemo_gym_result = _make_noncontiguous_nemo_gym_result()
    output = nemo_gym_result["response"]["output"]
    output[1]["prompt_token_ids"] = divergent_prompt
    # Even a later turn that matches the retained prefix belongs to the dropped tail.
    output.append(
        {
            "prompt_token_ids": [1, 2, 3, 4],
            "generation_token_ids": [7],
            "generation_log_probs": [-0.3],
        }
    )
    dropped_tail = deepcopy(output[1:])
    result = (
        NemoGym.__ray_metadata__.modified_class._postprocess_nemo_gym_to_nemo_rl_result(
            _MockSelf(), {}, nemo_gym_result, _JoinTokenizer()
        )
    )

    assert len(result["message_log"]) == 2
    assert result["message_log"][0]["token_ids"].tolist() == [1, 2]
    assert result["message_log"][1]["token_ids"].tolist() == [3]
    assert result["message_log"][1]["role"] == "assistant"
    torch.testing.assert_close(
        result["message_log"][1]["generation_logprobs"], torch.tensor([-0.1])
    )
    assert result["input_message_log"] == result["message_log"][:1]
    assert result["full_result"]["reward"] == 0.75
    assert result["full_result"]["noncontiguous_truncated"] is True
    assert output[0]["generation_str"] == "3"
    assert output[1:] == dropped_tail


@pytest.mark.parametrize("first_truncated", [False, True])
def test_nemo_gym_postprocess_reports_truncation_for_every_result(first_truncated):
    mock_self = SimpleNamespace(cfg={"truncate_noncontiguous_episodes": True})
    results = []
    for should_truncate in (first_truncated, not first_truncated):
        raw_result = _make_noncontiguous_nemo_gym_result()
        raw_result["noncontiguous_truncated"] = not should_truncate
        if not should_truncate:
            raw_result["response"]["output"][1]["prompt_token_ids"] = [1, 2, 3, 4]
        result = NemoGym.__ray_metadata__.modified_class._postprocess_nemo_gym_to_nemo_rl_result(
            mock_self, {}, raw_result, _JoinTokenizer()
        )
        assert result["full_result"]["noncontiguous_truncated"] is should_truncate
        results.append(result["full_result"])

    metrics = calculate_single_metric(
        [float(result["noncontiguous_truncated"]) for result in results],
        len(results),
        "agent/noncontiguous_truncated",
    )
    assert metrics["agent/noncontiguous_truncated/mean"] == 0.5


@pytest.mark.parametrize("include_initial_multimodal_data", [False, True])
def test_nemo_gym_dedup_redacts_initial_images_from_actor_return(
    include_initial_multimodal_data,
):
    data_url = image_to_data_url(Image.new("RGB", (2, 2), color="red"))
    initial_input = [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "count"},
                {"type": "input_image", "image_url": data_url},
            ],
        }
    ]
    nemo_gym_result = {
        "response": {
            "agent_input": deepcopy(initial_input),
            "seed_obs": deepcopy(initial_input),
            "output": [
                {
                    "prompt_token_ids": [1, 2],
                    "generation_token_ids": [3],
                    "generation_log_probs": [-0.1],
                }
            ],
        },
        "responses_create_params": {"input": deepcopy(initial_input)},
        "reward": 1.0,
    }

    class _Tokenizer:
        def batch_decode(self, batch):
            return ["decoded"] * len(batch)

    class _MockSelf:
        cfg = {}
        _processor = None

    result = (
        NemoGym.__ray_metadata__.modified_class._postprocess_nemo_gym_to_nemo_rl_result(
            _MockSelf(),
            {},
            nemo_gym_result,
            _Tokenizer(),
            include_initial_multimodal_data=include_initial_multimodal_data,
        )
    )

    if include_initial_multimodal_data:
        assert "_initial_multimodal_data_omitted" not in result
        assert data_url in json.dumps(result["full_result"])
    else:
        assert result["_initial_multimodal_data_omitted"] is True
        assert data_url not in json.dumps(result["full_result"])
        assert result["full_result"]["responses_create_params"]["input"][0][
            "content"
        ] == [{"type": "input_text", "text": "count"}]


def test_nemo_gym_dedup_omits_actor_initial_tensor_and_preserves_later_media():
    initial_url = image_to_data_url(Image.new("RGB", (1, 1), color=(1, 0, 0)))
    tool_url = image_to_data_url(Image.new("RGB", (1, 1), color=(2, 0, 0)))
    initial_input = [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "inspect"},
                {"type": "input_image", "image_url": initial_url},
            ],
        }
    ]
    template = {
        "response": {
            "agent_input": deepcopy(initial_input),
            "seed_obs": deepcopy(initial_input),
            "output": [
                {
                    "prompt_token_ids": [1],
                    "generation_token_ids": [2],
                    "generation_log_probs": [-0.1],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "input_image", "image_url": tool_url},
                    ],
                },
                {
                    "prompt_token_ids": [1, 2, 3],
                    "generation_token_ids": [4],
                    "generation_log_probs": [-0.2],
                },
            ],
        },
        "responses_create_params": {"input": deepcopy(initial_input)},
        "reward": 1.0,
    }

    class _Tokenizer:
        def batch_decode(self, batch):
            return ["decoded"] * len(batch)

    class _ImageProcessor:
        model_input_names = ["pixel_values"]

    class _TextTokenizer:
        model_input_names = ["input_ids"]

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
                "input_ids": torch.tensor([[1]]),
                "pixel_values": torch.tensor(red_values, dtype=torch.float32).view(
                    -1, 1
                ),
            }

    class _MockSelf:
        cfg = {}
        _processor = _Processor()

    postprocess = (
        NemoGym.__ray_metadata__.modified_class._postprocess_nemo_gym_to_nemo_rl_result
    )
    flag_off = postprocess(
        _MockSelf(),
        {},
        deepcopy(template),
        _Tokenizer(),
        include_initial_multimodal_data=True,
    )
    flag_on = postprocess(
        _MockSelf(),
        {},
        deepcopy(template),
        _Tokenizer(),
        include_initial_multimodal_data=False,
    )

    off_users = [
        message for message in flag_off["message_log"] if message["role"] == "user"
    ]
    on_users = [
        message for message in flag_on["message_log"] if message["role"] == "user"
    ]
    assert off_users[0]["pixel_values"].as_tensor().item() == 1
    assert off_users[1]["pixel_values"].as_tensor().item() == 2
    assert "pixel_values" not in on_users[0]
    assert on_users[1]["pixel_values"].as_tensor().item() == 2
    assert initial_url not in json.dumps(flag_on["full_result"])
    assert tool_url in json.dumps(flag_on["full_result"])

    original_media = PackedTensor(torch.tensor([[99.0]]), dim_to_pack=0)
    _reattach_original_multimodal_payloads(
        [flag_on],
        [[{"role": "user", "content": "", "pixel_values": original_media}]],
    )
    on_users = [
        message for message in flag_on["message_log"] if message["role"] == "user"
    ]
    assert on_users[0]["pixel_values"] is original_media
    assert on_users[1]["pixel_values"].as_tensor().item() == 2


def test_nemo_gym_dedup_keeps_initial_media_with_pre_response_tool_image(
    monkeypatch,
):
    """Rollout-budget repair must cover initial and tool images together."""
    initial_url = image_to_data_url(Image.new("RGB", (512, 512), color=(1, 0, 0)))
    tool_url = image_to_data_url(Image.new("RGB", (1024, 1024), color=(2, 0, 0)))
    initial_input = [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "inspect"},
                {"type": "input_image", "image_url": initial_url},
            ],
        }
    ]

    image_start_id, image_id, image_end_id = 10, 11, 12
    image_run = [image_start_id, *([image_id] * 256), image_end_id]
    nemo_gym_result = {
        "response": {
            "agent_input": deepcopy(initial_input),
            "seed_obs": deepcopy(initial_input),
            "output": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_image", "image_url": tool_url},
                    ],
                },
                {
                    "prompt_token_ids": [*image_run, *image_run],
                    "generation_token_ids": [20],
                    "generation_log_probs": [-0.1],
                },
            ],
        },
        "responses_create_params": {"input": deepcopy(initial_input)},
        "reward": 1.0,
    }

    class _Tokenizer:
        model_input_names = ["input_ids"]
        unk_token_id = -1

        def convert_tokens_to_ids(self, tokens):
            ids = {
                "<image>": image_id,
                "<img>": image_start_id,
                "</img>": image_end_id,
            }
            return [ids[token] for token in tokens]

        def batch_decode(self, batch):
            return ["decoded"] * len(batch)

    class _ImageProcessor:
        model_input_names = ["pixel_values"]

    class NemotronH_Super_Omni_Reasoning_V3Processor:
        image_token = "<image>"
        image_start_token = "<img>"
        image_end_token = "</img>"
        image_processor = _ImageProcessor()
        tokenizer = _Tokenizer()
        model_input_names = ["input_ids", "pixel_values"]

    def attach_repaired_images(message, *, images, expected_num_tokens_per_image, **_):
        assert expected_num_tokens_per_image == [256, 256]
        message["pixel_values"] = PackedTensor(
            torch.tensor([[image.width] for image in images], dtype=torch.float32),
            dim_to_pack=0,
        )
        message[ROLLOUT_MATCHED_MEDIA_KEY] = True

    monkeypatch.setattr(
        "nemo_rl.environments.nemo_gym.attach_image_model_inputs_to_message",
        attach_repaired_images,
    )

    class _MockSelf:
        cfg = {}
        _processor = NemotronH_Super_Omni_Reasoning_V3Processor()

    result = (
        NemoGym.__ray_metadata__.modified_class._postprocess_nemo_gym_to_nemo_rl_result(
            _MockSelf(),
            {},
            nemo_gym_result,
            _Tokenizer(),
            include_initial_multimodal_data=False,
        )
    )
    assert result.get("_initial_multimodal_data_omitted") is False
    original_media = PackedTensor(torch.tensor([[99.0]]), dim_to_pack=0)
    _reattach_original_multimodal_payloads(
        [result],
        [[{"role": "user", "content": "", "pixel_values": original_media}]],
    )

    user_message = next(
        message for message in result["message_log"] if message["role"] == "user"
    )
    assert user_message["pixel_values"].as_tensor().flatten().tolist() == [
        512.0,
        1024.0,
    ]
    assert user_message[ROLLOUT_MATCHED_MEDIA_KEY] is True


@pytest.mark.parametrize(
    ("seed_mode", "expected_pixel_values"),
    [
        ("text_only", None),
        ("initial_plus_additional", [1.0, 2.0]),
    ],
)
def test_nemo_gym_dedup_keeps_authoritative_changed_seed_media(
    seed_mode, expected_pixel_values
):
    initial_url = image_to_data_url(Image.new("RGB", (1, 1), color=(1, 0, 0)))
    additional_url = image_to_data_url(Image.new("RGB", (1, 1), color=(2, 0, 0)))
    initial_input = [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "inspect"},
                {"type": "input_image", "image_url": initial_url},
            ],
        }
    ]
    if seed_mode == "text_only":
        seed_obs = [
            {
                "role": "user",
                "content": [{"type": "input_text", "text": "text only"}],
            }
        ]
    else:
        seed_obs = deepcopy(initial_input)
        seed_obs[0]["content"].append(
            {"type": "input_image", "image_url": additional_url}
        )

    nemo_gym_result = {
        "response": {
            "agent_input": deepcopy(initial_input),
            "seed_obs": seed_obs,
            "output": [
                {
                    "prompt_token_ids": [1],
                    "generation_token_ids": [2],
                    "generation_log_probs": [-0.1],
                }
            ],
        },
        "responses_create_params": {"input": deepcopy(initial_input)},
        "reward": 1.0,
    }

    class _Tokenizer:
        def batch_decode(self, batch):
            return ["decoded"] * len(batch)

    class _ImageProcessor:
        model_input_names = ["pixel_values"]

    class _TextTokenizer:
        model_input_names = ["input_ids"]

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
                "input_ids": torch.tensor([[1]]),
                "pixel_values": torch.tensor(red_values, dtype=torch.float32).view(
                    -1, 1
                ),
            }

    class _MockSelf:
        cfg = {}
        _processor = _Processor()

    result = (
        NemoGym.__ray_metadata__.modified_class._postprocess_nemo_gym_to_nemo_rl_result(
            _MockSelf(),
            {},
            nemo_gym_result,
            _Tokenizer(),
            include_initial_multimodal_data=False,
        )
    )

    assert result["_initial_multimodal_data_omitted"] is False
    user_message = next(
        message for message in result["message_log"] if message["role"] == "user"
    )
    if expected_pixel_values is None:
        assert "pixel_values" not in user_message
    else:
        assert user_message["pixel_values"].as_tensor().flatten().tolist() == (
            expected_pixel_values
        )

    original_media = PackedTensor(torch.tensor([[99.0]]), dim_to_pack=0)
    _reattach_original_multimodal_payloads(
        [result],
        [[{"role": "user", "content": "", "pixel_values": original_media}]],
    )
    if expected_pixel_values is None:
        assert "pixel_values" not in user_message
    else:
        assert user_message["pixel_values"].as_tensor().flatten().tolist() == (
            expected_pixel_values
        )


@pytest.mark.parametrize("capture", [False, True])
def test_validation_skips_training_postprocess_without_trainable_tokens(capture):
    async def check():
        row = {
            "_rowidx": 0,
            "agent_ref": {"name": "test_agent"},
            "responses_create_params": {"input": []},
        }
        scored = {
            "reward": 1.0,
            "response": {
                "output": [{"type": "message", "content": [{"text": "scored"}]}]
            },
        }

        async def response():
            return row, scored

        gym_class = NemoGym.__ray_metadata__.modified_class
        env = SimpleNamespace(
            cfg={},
            _require_spinup=lambda: None,
            _tokenizer=object(),
            _forest_training=False,
            _token_capture_enabled=capture,
            _skipped_capture_result=gym_class._skipped_capture_result,
            rch=SimpleNamespace(run_examples=lambda **_: [response()]),
            head_server_config=object(),
        )
        results = [
            item
            async for item in gym_class._stream_rollouts(
                env, [row], "validation", skip_postprocess=True
            )
        ]
        _, _, result, _ = results[0]
        assert result["message_log"] == []
        assert result["receipt"] is None
        assert result["full_result"] == scored

    asyncio.run(check())


def test_nemo_gym_run_rollouts_normalizes_mixed_media_before_dispatch(tmp_path):
    video_path = tmp_path / "clip with spaces.mp4"
    video_path.write_bytes(b"video")
    image_path = tmp_path / "still.png"
    Image.new("RGB", (2, 2)).save(image_path)

    async def _run():
        nemo_gym_row = {
            "_rowidx": 7,
            "agent_ref": {"name": "legacy_test_agent"},
            "responses_create_params": {
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_video",
                                "video_url": str(video_path),
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": str(image_path)},
                            },
                        ],
                    }
                ]
            },
        }
        nemo_gym_result = {"response": {"output": []}}
        tokenizer = object()
        postprocess_calls = []

        class _RolloutCollectionHelper:
            def run_examples(
                self,
                examples,
                head_server_config,
                route_failures_to_sidecar=False,
                *,
                enrich_results: bool = False,
            ):
                assert enrich_results is False
                del head_server_config, route_failures_to_sidecar
                content = examples[0]["responses_create_params"]["input"][0]["content"]
                assert content[0]["video_url"].startswith("data:video/mp4;base64,")
                assert content[1]["image_url"].startswith("data:image/png;base64,")

                async def _completed_result():
                    return nemo_gym_row, nemo_gym_result

                return [_completed_result()]

        class _MockSelf:
            cfg = {}
            rch = _RolloutCollectionHelper()
            head_server_config = object()
            _token_capture_enabled = False
            # run_rollouts is a thin span-opening wrapper that delegates the
            # streaming to _stream_rollouts, so the mock has to supply the real
            # one for the generator below to produce anything.
            _stream_rollouts = NemoGym.__ray_metadata__.modified_class._stream_rollouts
            _forest_training = False

            def _require_spinup(self):
                pass

            def _postprocess_nemo_gym_to_nemo_rl_result(
                self,
                row,
                result,
                result_tokenizer,
                *,
                include_initial_multimodal_data,
            ):
                del self
                postprocess_calls.append(
                    (
                        row,
                        result,
                        result_tokenizer,
                        include_initial_multimodal_data,
                    )
                )
                return {"message_log": []}

        mock_self = _MockSelf()
        mock_self._tokenizer = tokenizer
        streamed_results = []
        async for result in NemoGym.__ray_metadata__.modified_class.run_rollouts(
            mock_self, [nemo_gym_row], "test"
        ):
            streamed_results.append(result)

        assert postprocess_calls == [
            (
                nemo_gym_row,
                nemo_gym_result,
                tokenizer,
                True,
            )
        ]
        assert streamed_results[0][0] == 7
        assert streamed_results[0][1] == nemo_gym_row["agent_ref"]
        assert streamed_results[0][2] == {
            "message_log": [],
            "attribution_key": "legacy_test_agent",
        }

    asyncio.run(_run())


@pytest.mark.parametrize("modality", ["image", "video"])
def test_nemo_gym_megatron_multimodal_response_round_trip(tmp_path, modality):
    """Round-trip normalized media and a mocked Megatron HTTP response through Gym."""

    async def _run():
        if modality == "image":
            media_path = tmp_path / "clevr.png"
            Image.new("RGB", (2, 2), color="red").save(media_path)
            media_part = {"type": "input_image", "image_url": str(media_path)}
            expected_prefix = "data:image/png;base64,"
        else:
            media_path = tmp_path / "vstat.mp4"
            media_path.write_bytes(b"toy-video")
            media_part = {"type": "input_video", "video_url": str(media_path)}
            expected_prefix = "data:video/mp4;base64,"

        row = {
            "_rowidx": 3,
            "task_source": "test_resources_server",
            "agent_ref": {"name": "mock-megatron-agent"},
            "responses_create_params": {
                "input": [
                    {
                        "role": "user",
                        "content": [
                            media_part,
                            {"type": "input_text", "text": "What is shown?"},
                        ],
                    }
                ]
            },
        }

        class _Tokenizer:
            def batch_decode(self, batches):
                return [" ".join(map(str, token_ids)) for token_ids in batches]

        class _RolloutCollectionHelper:
            def run_examples(
                self,
                examples,
                head_server_config,
                route_failures_to_sidecar=False,
                *,
                enrich_results: bool = False,
            ):
                assert enrich_results is False
                del route_failures_to_sidecar
                assert head_server_config.backend == "megatron"
                dispatched_row = examples[0]
                dispatched_part = dispatched_row["responses_create_params"]["input"][0][
                    "content"
                ][0]
                media_url = dispatched_part[f"{modality}_url"]
                assert media_url.startswith(expected_prefix)

                mocked_result = {
                    "responses_create_params": {
                        "input": deepcopy(
                            dispatched_row["responses_create_params"]["input"]
                        )
                    },
                    "response": {
                        "agent_input": deepcopy(
                            dispatched_row["responses_create_params"]["input"]
                        ),
                        "output": [
                            {
                                "type": "message",
                                "prompt_token_ids": [10, 99, 20],
                                "generation_token_ids": [71, 72],
                                "generation_log_probs": [-0.25, -0.5],
                            }
                        ],
                    },
                }

                async def _completed_result():
                    return dispatched_row, mocked_result

                return [_completed_result()]

        class _MockSelf:
            cfg = {}
            rch = _RolloutCollectionHelper()
            head_server_config = SimpleNamespace(backend="megatron")
            _tokenizer = _Tokenizer()
            _processor = None
            _token_capture_enabled = False
            _forest_training = False
            # Bind the real postprocess: the assertions below are about its
            # message_log output, not about run_rollouts' dispatch alone.
            _postprocess_nemo_gym_to_nemo_rl_result = NemoGym.__ray_metadata__.modified_class._postprocess_nemo_gym_to_nemo_rl_result
            # run_rollouts is a thin span-opening wrapper that delegates the
            # streaming to _stream_rollouts, so the mock has to supply the real
            # one for the generator below to produce anything.
            _stream_rollouts = NemoGym.__ray_metadata__.modified_class._stream_rollouts

            def _require_spinup(self):
                pass

        streamed = []
        async for item in NemoGym.__ray_metadata__.modified_class.run_rollouts(
            _MockSelf(), [row], "test"
        ):
            streamed.append(item)

        row_index, agent_ref, result, _metrics = streamed[0]
        assert row_index == 3
        assert agent_ref == row["agent_ref"]
        assert [message["role"] for message in result["message_log"]] == [
            "user",
            "assistant",
        ]
        assert result["message_log"][0]["token_ids"].tolist() == [10, 99, 20]
        assert result["message_log"][1]["token_ids"].tolist() == [71, 72]
        assert result["message_log"][1]["generation_logprobs"].tolist() == [
            -0.25,
            -0.5,
        ]
        assert result["full_result"]["response"]["output"][0]["generation_str"] == (
            "71 72"
        )

    asyncio.run(_run())


def test_nemo_gym_postprocess_no_generation_data_raises():
    """When no output item carries generation data, the postprocess should raise a
    ValueError that reports the prompt length and the response.output item types."""

    class _Tokenizer:
        def apply_chat_template(self, input_messages, tokenize=True):
            # Pretend the prompt is 1234 tokens long.
            return list(range(1234))

    nemo_gym_result = {
        "response": {
            "output": [
                {"type": "reasoning"},
                {"type": "function_call"},
            ]
        },
        "responses_create_params": {"input": [{"role": "user", "content": "hi"}]},
    }

    class _MockSelf:
        cfg = {}

    with pytest.raises(ValueError) as excinfo:
        NemoGym.__ray_metadata__.modified_class._postprocess_nemo_gym_to_nemo_rl_result(
            _MockSelf(), {}, nemo_gym_result, _Tokenizer()
        )

    msg = str(excinfo.value)
    assert "no generation data" in msg
    assert "1234 tokens" in msg
    # The error surfaces the response.output item types to help diagnose case (2).
    assert "['reasoning', 'function_call']" in msg


def test_nemo_gym_postprocess_no_generation_data_chat_template_failure():
    """If apply_chat_template itself fails while building the error message, the
    postprocess should still raise the original 'no generation data' ValueError with
    the prompt length reported as unknown rather than masking it with a new error."""

    class _Tokenizer:
        def apply_chat_template(self, input_messages, tokenize=True):
            raise RuntimeError("boom")

    nemo_gym_result = {
        "response": {"output": [{"type": "reasoning"}]},
        "responses_create_params": {"input": [{"role": "user", "content": "hi"}]},
    }

    class _MockSelf:
        cfg = {}

    with pytest.raises(ValueError) as excinfo:
        NemoGym.__ray_metadata__.modified_class._postprocess_nemo_gym_to_nemo_rl_result(
            _MockSelf(), {}, nemo_gym_result, _Tokenizer()
        )

    msg = str(excinfo.value)
    assert "no generation data" in msg
    assert "apply_chat_template failed" in msg
    assert "RuntimeError" in msg
    assert "['reasoning']" in msg


@pytest.mark.nemo_gym
def test_nemo_gym_sanity(
    nemo_gym,
    nemo_gym_sanity_test_data,
    nemo_gym_vllm_generation,
):
    """Test basic functionality of MathEnvironment step with simple messages."""

    # Save original input before mutation for writing the actual test data file
    original_input = deepcopy(nemo_gym_sanity_test_data["input"])

    # Rows carry NeMo RL's sampling values, which Gym applies to every policy call.
    generation_config = nemo_gym_vllm_generation.cfg
    examples = nemo_gym_sanity_test_data["input"]
    for idx, example in enumerate(examples):
        example["_ng_model_sampling"] = {
            "temperature": generation_config["temperature"],
            "top_p": generation_config["top_p"],
        }
        example["task_source"] = "example_multi_step_resources_server"
        example["_rowidx"] = idx

    actual_result = [None] * len(nemo_gym_sanity_test_data["input"])
    for result_ref in nemo_gym.run_rollouts.options(num_returns="streaming").remote(
        nemo_gym_sanity_test_data["input"], ""
    ):
        rowidx, _agent_ref, result, _ = ray.get(result_ref)
        actual_result[rowidx] = result
    expected_result = nemo_gym_sanity_test_data["expected_output"]

    # These are tensors originally and we swap them back to a list for comparison below
    for d in actual_result:
        for message in d["input_message_log"]:
            message["token_ids"] = message["token_ids"].tolist()
        # Right now, we don't need to swap the token ids in the message log since they pointto the same underlying dictionary as above.
        # for message in d["message_log"][:1]:
        #     message["token_ids"] = message["token_ids"].tolist()

    # Write the actual result to a file so it can be used to update the expected output.
    # To update: cp actual_test_nemo_gym_sanity.json test_nemo_gym_sanity.json
    _write_actual_test_data(original_input, actual_result)

    def _standardize_single_result(d: dict):
        d = deepcopy(d)
        d.pop("full_result", None)
        d.pop("reasoning_token_count", None)
        d.pop("response_token_count", None)
        d.pop("token_extraction_valid", None)

        # We remove these fields and message from comparison since we cannot guarantee exact generation reproducibility
        d["message_log"] = d["message_log"][:2]
        for message in d["message_log"][1:]:
            if "token_ids" in message:
                message["token_ids"] = []
            if "generation_logprobs" in message:
                message["generation_logprobs"] = []
            if "prompt_str" in message:
                message["prompt_str"] = "dummy prompt_str"
            if "generation_str" in message:
                message["generation_str"] = "dummy generation_str"
            for generation_flag in (
                "is_invalid_tool_call",
                "has_malformed_thinking",
            ):
                if generation_flag in message:
                    assert isinstance(message[generation_flag], bool)
                    message.pop(generation_flag)

        return d

    def _standardize(l: list[dict]):
        return list(map(_standardize_single_result, l))

    assert _standardize(expected_result) == _standardize(actual_result)


# Sentinel for omitting the top_logprobs field entirely, which is distinct from sending null.
_OMIT_TOP_LOGPROBS = object()


@pytest.mark.nemo_gym
def test_vllm_http_logprobs_contract(nemo_gym_vllm_generation):
    """Pin the vLLM OpenAI HTTP logprobs contract that NeMo-Gym capture depends on.

    NeMo-Gym's vllm_model sets logprobs=True and return_tokens_as_token_ids=True to extract
    per-token ids and logprobs for training (Gym omits top_logprobs on the capture path, so
    vLLM applies its default; Gym PR #1612 additionally pins top_logprobs=0, which is
    equivalent). Omitting top_logprobs (default 0), sending 0 and sending an explicit null
    must all return per-token logprobs; a request that returns none silently empties the
    captured token ids. This exercises the real HTTP path where that translation lives (the
    offline LLM API does not), so a vLLM bump that changes the contract fails here instead
    of silently freezing training.

    All three cases share the (expensive) vLLM fixture, so they run in a single test rather
    than as separate parametrized cases.
    """
    base_url = nemo_gym_vllm_generation.dp_openai_server_base_urls[0]
    gen_cfg = nemo_gym_vllm_generation.cfg

    def _chat(top_logprobs_field):
        body = {
            "model": gen_cfg["model_name"],
            "messages": [{"role": "user", "content": "Say hello."}],
            "max_tokens": 8,
            # The RL HTTP wrapper asserts these match the generation config exactly.
            "temperature": gen_cfg["temperature"],
            "top_p": gen_cfg["top_p"],
            # The fields NeMo-Gym sets to capture token ids.
            "logprobs": True,
            "return_tokens_as_token_ids": True,
        }
        if top_logprobs_field is not _OMIT_TOP_LOGPROBS:
            body["top_logprobs"] = top_logprobs_field

        # The base URL is known once the fixture is ready, but retry briefly to avoid racing
        # the very first connection to the server.
        last_exc = None
        for _ in range(30):
            try:
                return requests.post(
                    f"{base_url}/chat/completions", json=body, timeout=60
                )
            except requests.exceptions.ConnectionError as e:
                last_exc = e
                time.sleep(1)
        raise AssertionError(f"vLLM HTTP server never became reachable: {last_exc}")

    def _assert_has_token_ids(resp, label):
        resp.raise_for_status()
        content = resp.json()["choices"][0]["logprobs"]["content"]
        assert content, f"expected per-token logprobs for {label}"
        # return_tokens_as_token_ids makes each token a "token_id:<int>" string; capture
        # parses these into ints, so they must all parse.
        token_ids = [int(c["token"].removeprefix("token_id:")) for c in content]
        assert len(token_ids) == len(content)

    # Omitting top_logprobs (what Gym does on the capture path; vLLM default 0) and sending 0
    # (the equivalent explicit pin) must both yield per-token logprobs whose tokens decode to ints.
    _assert_has_token_ids(_chat(_OMIT_TOP_LOGPROBS), "omitted top_logprobs")
    _assert_has_token_ids(_chat(0), "top_logprobs=0")

    # An explicit null used to return no logprobs, which is why Gym pins top_logprobs=0.
    # vLLM 0.33 treats null like 0.
    _assert_has_token_ids(_chat(None), "top_logprobs=null")


@pytest.mark.nemo_gym
def test_spinup_hands_gym_the_policy_api_key_through_the_environment(monkeypatch):
    """Private Gym config carries an environment reference rather than the key.

    Each server resolves it in its own process; without a key a placeholder is
    sent. The head's public config masks credential strings by default; this
    test inspects the private startup config.
    """
    import os
    from unittest.mock import MagicMock

    import nemo_gym.cli as gym_cli
    import nemo_gym.rollout_collection as gym_rollout_collection
    import nemo_gym.server_utils as gym_server_utils
    from omegaconf import OmegaConf

    import nemo_rl.environments.nemo_gym as nemo_gym_mod

    started = []

    class _FakeRunHelper:
        def start(self, *, global_config_dict_parser_config):
            # Unresolved, as Gym serializes it: reading the DictConfig directly
            # would resolve the interpolation from this process's environment.
            started.append(
                OmegaConf.to_container(
                    global_config_dict_parser_config.initial_global_config_dict,
                    resolve=False,
                )
            )

    monkeypatch.setattr(gym_cli, "RunHelper", _FakeRunHelper)
    # Gym's start() caches the config it started with, and _spinup reads the
    # head-server port back from it.
    import nemo_gym.config.global_config as gym_global_config

    monkeypatch.setattr(
        gym_global_config, "get_global_config_dict", lambda *_, **__: started[-1]
    )
    monkeypatch.setattr(gym_rollout_collection, "RolloutCollectionHelper", MagicMock())
    monkeypatch.setattr(
        gym_server_utils.ServerClient, "load_from_global_config", MagicMock()
    )
    monkeypatch.setattr(nemo_gym_mod, "_get_node_ip_local", lambda: "127.0.0.1")
    monkeypatch.delenv("NEMO_RL_POLICY_API_KEY", raising=False)

    def spin_up(policy_api_key):
        cfg = {
            "initial_global_config_dict": {},
            "model_name": "policy",
            "base_urls": ["http://127.0.0.1:1/v1"],
        }
        if policy_api_key is not None:
            cfg["policy_api_key"] = policy_api_key
        NemoGym.__ray_metadata__.modified_class(cfg)._spinup()
        return started[-1]

    with_key = spin_up("per-job-key")
    assert with_key["policy_api_key"] == "${oc.env:NEMO_RL_POLICY_API_KEY}"
    assert os.environ["NEMO_RL_POLICY_API_KEY"] == "per-job-key"

    monkeypatch.delenv("NEMO_RL_POLICY_API_KEY", raising=False)
    without_key = spin_up(None)
    assert without_key["policy_api_key"] == "dummy_key"
    assert "NEMO_RL_POLICY_API_KEY" not in os.environ


def _fake_gym_run_helper(monkeypatch, gym_mod, gym_cli, gym_rollout_collection):
    """Capture the global config `_spinup` hands to Gym, without starting one."""
    from unittest.mock import MagicMock

    import nemo_gym.server_utils as gym_server_utils
    from omegaconf import OmegaConf

    started = []

    class _FakeRunHelper:
        def start(self, *, global_config_dict_parser_config):
            started.append(
                OmegaConf.to_container(
                    global_config_dict_parser_config.initial_global_config_dict,
                    resolve=False,
                )
            )

    monkeypatch.setattr(gym_cli, "RunHelper", _FakeRunHelper)
    # Gym's start() caches the config it started with, and _spinup reads the
    # head-server port back from it.
    import nemo_gym.config.global_config as gym_global_config

    monkeypatch.setattr(
        gym_global_config, "get_global_config_dict", lambda *_, **__: started[-1]
    )
    monkeypatch.setattr(gym_rollout_collection, "RolloutCollectionHelper", MagicMock())
    # _spinup resolves the rollout client up front, which would otherwise reach
    # the head server the fake RunHelper never started.
    monkeypatch.setattr(
        gym_server_utils.ServerClient, "load_from_global_config", MagicMock()
    )
    monkeypatch.setattr(gym_mod, "_get_node_ip_local", lambda: "127.0.0.1")
    return started


@pytest.mark.nemo_gym
def test_spinup_projects_a_telemetry_block_only_when_this_process_exports(monkeypatch):
    """The telemetry block is added only when this actor exports, merged with the user's."""
    import nemo_gym.cli as gym_cli
    import nemo_gym.rollout_collection as gym_rollout_collection

    import nemo_rl.environments.nemo_gym as nemo_gym_mod

    started = _fake_gym_run_helper(
        monkeypatch, nemo_gym_mod, gym_cli, gym_rollout_collection
    )
    # Read straight from the env, so the run id and the traces/metrics switches
    # reach Gym's servers even with traces off -- not read back off an SDK
    # provider that a traces-off run never installs.
    monkeypatch.setenv("NEMO_RL_OTEL_RUN_ID", "a-run")
    monkeypatch.setenv("NEMO_RL_OTEL_EXPORTER", "console")
    monkeypatch.setenv("NEMO_RL_OTEL_TRACES_ENABLED", "0")
    monkeypatch.setenv("NEMO_RL_OTEL_METRICS_ENABLED", "1")
    # Published to os.environ directly; seed it so monkeypatch restores it.
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "")

    def spin_up(handle, gym_config=None):
        monkeypatch.setattr(nemo_gym_mod, "get_telemetry_handle", lambda: handle)
        # The user's block arrives inside the Gym config dict, so go through the builder.
        cfg = nemo_gym_mod._build_gym_actor_config(
            dict(gym_config or {}),
            base_urls=["http://127.0.0.1:1/v1"],
            model_name="policy",
            enable_router_replay=False,
            use_fastokens=False,
            checkpoint_instance=GymCheckpointInstance("nemo_gym", 0),
            turn_checkpointing_enabled=False,
            generation_prefix_cuts_enabled=False,
            mask_sample_rule_fields=(),
        )
        NemoGym.__ray_metadata__.modified_class(cfg)._spinup()
        return started[-1]

    # Telemetry off, and up but not exporting: the block must not appear at all.
    assert "telemetry" not in spin_up(None)
    assert "telemetry" not in spin_up(SimpleNamespace(is_exporting=False))

    exporting = SimpleNamespace(is_exporting=True)
    # Traces off, yet run id and the switches still ride along.
    assert spin_up(exporting)["telemetry"] == {
        "enabled": True,
        "run_id": "a-run",
        "exporter": "console",
        "traces_enabled": False,
        "metrics_enabled": True,
    }

    # A user block is merged into ours, not swapped in.
    configured = spin_up(exporting, {"telemetry": {"span_groups": "default,sandbox"}})
    assert configured["telemetry"]["span_groups"] == "default,sandbox"
    assert configured["telemetry"]["enabled"] is True
    assert configured["telemetry"]["run_id"] == "a-run"
    # An explicit false opts the Gym side out without turning off RL's own.
    opted_out = spin_up(exporting, {"telemetry": {"enabled": False}})
    assert opted_out["telemetry"]["enabled"] is False


@pytest.mark.nemo_gym
def test_spinup_forwards_job_identity_to_gym_servers(monkeypatch):
    """Job-level resource attributes reach Gym's servers; per-process ones do not."""
    import os
    from types import SimpleNamespace as NS

    import nemo_gym.cli as gym_cli
    import nemo_gym.rollout_collection as gym_rollout_collection
    from nemo.lens import derive_nv_dl_run_uuid
    from nemo.lens.resources.attributes import parse_otel_resource_attributes
    from nemo.lens.semconv import NV_DL_RUN_UUID

    import nemo_rl.environments.nemo_gym as nemo_gym_mod

    started = _fake_gym_run_helper(
        monkeypatch, nemo_gym_mod, gym_cli, gym_rollout_collection
    )
    monkeypatch.setattr(
        nemo_gym_mod, "get_telemetry_handle", lambda: NS(is_exporting=True)
    )
    monkeypatch.setenv("NEMO_RL_OTEL_RUN_ID", "a-run")

    def spin_up():
        cfg = nemo_gym_mod._build_gym_actor_config(
            {},
            base_urls=["http://127.0.0.1:1/v1"],
            model_name="policy",
            enable_router_replay=False,
            use_fastokens=False,
            checkpoint_instance=GymCheckpointInstance("nemo_gym", 0),
            turn_checkpointing_enabled=False,
            generation_prefix_cuts_enabled=False,
            mask_sample_rule_fields=(),
        )
        NemoGym.__ray_metadata__.modified_class(cfg)._spinup()
        return parse_otel_resource_attributes(os.environ["OTEL_RESOURCE_ATTRIBUTES"])

    # Nothing pre-seeded: the job identity a server cannot know is forwarded.
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "")
    published = spin_up()
    assert published["nv.dl.campaign.stage"] == "RL"
    assert published[NV_DL_RUN_UUID] == derive_nv_dl_run_uuid(run_id="a-run")
    # Everything a server determines for itself stays behind.
    for per_process in (
        "service.name",
        "service.instance.id",
        "nv.dl.rank",
        "process.pid",
        "nemo.run.id",
    ):
        assert per_process not in published, per_process
    # Gym gets our run id rather than minting its own.
    assert started[-1]["telemetry"]["run_id"] == "a-run"

    # A launcher's value must win over the actor's.
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "nv.dl.campaign.stage=SFT")
    assert spin_up()["nv.dl.campaign.stage"] == "SFT"


@pytest.mark.nemo_gym
def test_sampling_names_match_gym():
    """RL copies Gym's sampling names, because their readers cannot import
    nemo_gym: the driver and vLLM-only actors set the row key, and the vLLM chat
    route also serves workers built without nemo_gym (the ModelOpt workers).
    They must not drift."""
    from nemo_gym.config import MODEL_SAMPLING_KEY_NAME
    from nemo_gym.core import MODEL_SAMPLING_HEADER, MODEL_SAMPLING_NULL

    from nemo_rl.experience.interfaces import (
        NEMO_GYM_MODEL_SAMPLING_HEADER,
        NEMO_GYM_MODEL_SAMPLING_KEY,
        NEMO_GYM_MODEL_SAMPLING_NULL,
    )

    assert (
        NEMO_GYM_MODEL_SAMPLING_KEY,
        NEMO_GYM_MODEL_SAMPLING_HEADER,
        NEMO_GYM_MODEL_SAMPLING_NULL,
    ) == (MODEL_SAMPLING_KEY_NAME, MODEL_SAMPLING_HEADER, MODEL_SAMPLING_NULL)


@pytest.mark.nemo_gym
def test_spinup_keeps_score_centering_on_the_required_policy_model(
    monkeypatch, tmp_path
):
    """Score centering pins logprobs and top_logprobs on policy_model, which the run
    also lists as required: Gym must still start that model server."""
    from unittest.mock import MagicMock

    import nemo_gym.cli as gym_cli
    import nemo_gym.rollout_collection as gym_rollout_collection
    import nemo_gym.server_utils as gym_server_utils
    from omegaconf import OmegaConf
    from responses_api_models.vllm_model.app import VLLMModel, VLLMModelConfig

    import nemo_rl.environments.nemo_gym as nemo_gym_mod

    started = []

    class _FakeRunHelper:
        def start(self, *, global_config_dict_parser_config):
            started.append(
                OmegaConf.to_container(
                    global_config_dict_parser_config.initial_global_config_dict,
                    resolve=False,
                )
            )

    monkeypatch.setattr(gym_cli, "RunHelper", _FakeRunHelper)
    # Gym's start() caches the config it started with, and _spinup reads the
    # head-server port back from it.
    import nemo_gym.config.global_config as gym_global_config

    monkeypatch.setattr(
        gym_global_config, "get_global_config_dict", lambda *_, **__: started[-1]
    )
    monkeypatch.setattr(gym_rollout_collection, "RolloutCollectionHelper", MagicMock())
    monkeypatch.setattr(
        gym_server_utils.ServerClient, "load_from_global_config", MagicMock()
    )
    monkeypatch.setattr(nemo_gym_mod, "_get_node_ip_local", lambda: "127.0.0.1")
    monkeypatch.setenv(nemo_gym_mod._TOKEN_CAPTURE_CONTROL_ENV, "unused")
    cfg = {
        "initial_global_config_dict": {},
        "model_name": "policy",
        "base_urls": ["http://127.0.0.1:1/v1"],
        "token_capture": {
            "enabled": True,
            "generation_backend": "vllm",
            "top_logprobs": 4,
            "capture_dir": str(tmp_path),
            "control_auth_token": "test-token",
            "forest": {"enabled": False},
        },
    }
    NemoGym.__ray_metadata__.modified_class(cfg)._spinup()
    config = started[-1]
    pins = config["policy_model"]["responses_api_models"]["vllm_model"][
        "sampling_overrides"
    ]
    assert pins and set(pins) <= {"logprobs", "top_logprobs"}
    VLLMModel(
        config=VLLMModelConfig(
            host="127.0.0.1",
            port=0,
            name="policy_model",
            entrypoint="app.py",
            base_url="http://unused/v1",
            api_key="gym",  # pragma: allowlist secret
            model="policy",
            return_token_id_information=False,
            uses_reasoning_parser=False,
            sampling_overrides=pins,
        ),
        server_client=MagicMock(
            spec=gym_server_utils.ServerClient, global_config_dict=config
        ),
    )


@pytest.mark.nemo_gym
def test_spinup_has_gym_apply_policy_sampling_to_the_trained_agents_calls(
    monkeypatch,
):
    """Gym puts each row's _ng_model_sampling on the trained agent's model calls,
    refuses a policy_model call without them, and keeps a judge's own sampling;
    a sampling_overrides pin on policy_model would contradict policy.generation."""
    from unittest.mock import MagicMock

    import nemo_gym.cli as gym_cli
    import nemo_gym.rollout_collection as gym_rollout_collection
    import nemo_gym.server_utils as gym_server_utils
    from omegaconf import OmegaConf

    import nemo_rl.environments.nemo_gym as nemo_gym_mod

    started = []

    class _FakeRunHelper:
        def start(self, *, global_config_dict_parser_config):
            started.append(
                OmegaConf.to_container(
                    global_config_dict_parser_config.initial_global_config_dict,
                    resolve=False,
                )
            )

    monkeypatch.setattr(gym_cli, "RunHelper", _FakeRunHelper)
    # Gym's start() caches the config it started with, and _spinup reads the
    # head-server port back from it.
    import nemo_gym.config.global_config as gym_global_config

    monkeypatch.setattr(
        gym_global_config, "get_global_config_dict", lambda *_, **__: started[-1]
    )
    monkeypatch.setattr(gym_rollout_collection, "RolloutCollectionHelper", MagicMock())
    monkeypatch.setattr(
        gym_server_utils.ServerClient, "load_from_global_config", MagicMock()
    )
    monkeypatch.setattr(nemo_gym_mod, "_get_node_ip_local", lambda: "127.0.0.1")

    def spin_up(initial_global_config_dict):
        cfg = {
            "initial_global_config_dict": initial_global_config_dict,
            "model_name": "policy",
            "base_urls": ["http://127.0.0.1:1/v1"],
        }
        NemoGym.__ray_metadata__.modified_class(cfg)._spinup()
        return started[-1]

    assert spin_up({})["model_call_sampling"] == {
        "required_model_servers": ["policy_model"]
    }
    with pytest.raises(ValueError, match="sampling_overrides"):
        spin_up(
            {
                "policy_model": {
                    "responses_api_models": {
                        "vllm_model": {"sampling_overrides": {"temperature": 1.0}}
                    }
                }
            }
        )
    # Servers that _copy policy_model serve the same trained policy, and the
    # recipe's own list is kept, so Gym refuses a lost-value call on each one.
    assert spin_up(
        {
            "policy_model_reasoning_off": {"_copy": "policy_model"},
            "model_call_sampling": {"required_model_servers": ["judge_model"]},
        }
    )["model_call_sampling"] == {
        "required_model_servers": [
            "policy_model",
            "policy_model_reasoning_off",
            "judge_model",
        ]
    }


@pytest.mark.nemo_gym
def test_validate_policy_failure_kinds_refuses_names_gym_does_not_register(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refused_failure_kinds = (
        NemoGym.__ray_metadata__.modified_class.refused_failure_kinds
    )
    handle = SimpleNamespace(
        refused_failure_kinds=SimpleNamespace(
            remote=lambda kinds: refused_failure_kinds(None, kinds)
        )
    )
    shard_set = SimpleNamespace(all_handles=[handle])
    monkeypatch.setattr("nemo_rl.environments.nemo_gym.ray.get", lambda value: value)

    validate_policy_failure_kinds(
        shard_set, [*DEFAULT_POLICY_FAILURE_KINDS, "critpt:response_incomplete"]
    )
    # A misspelled kind, and a kind only Gym's evaluation gate derives.
    for kind in ("agent_time_out", "truncated_answer"):
        with pytest.raises(ValueError, match=f"policy_failure_kinds.*{kind}"):
            validate_policy_failure_kinds(shard_set, ["agent_timeout", kind])
