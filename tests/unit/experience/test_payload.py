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

from __future__ import annotations

import asyncio
from dataclasses import replace
from unittest.mock import create_autospec

import pytest
import torch

from nemo_rl.algorithms.async_utils.replay_buffer import (
    DataPlaneCheckpointBarrier,
    PostWriteEnrichmentError,
    TQReplayBuffer,
)
from nemo_rl.data.multimodal_utils import PackedTensor
from nemo_rl.data_plane import DataPlaneClient
from nemo_rl.data_plane.codec import materialize
from nemo_rl.data_plane.schema import (
    INVALID_TOOL_CALL_MASK,
    MALFORMED_THINKING_MASK,
    SAMPLER_TOPK_FIELDS,
    SAMPLER_TOPK_LOGPROBS_FIELD,
    SAMPLER_TOPK_TOKEN_IDS_FIELD,
)
from nemo_rl.experience.interfaces import Completion, PromptGroupRecord
from nemo_rl.experience.payload import pack_payload, record_to_train_batch
from nemo_rl.models.generation.rollout_result import RolloutResult


def test_pack_payload_preserves_category_on_masked_and_valid_rows() -> None:
    _, _, tags = pack_payload(
        {
            "input_ids": torch.ones((2, 3), dtype=torch.long),
            "input_lengths": torch.tensor([3, 3]),
            "sample_mask": torch.tensor([1.0, 0.0]),
        },
        weight_version=3,
        group_id="group",
        prompt_idx=4,
        rollout_category="ifbench/v1",
    )
    assert (
        tags
        == [
            {
                "weight_version": 3,
                "prompt_idx": 4,
                "rollout_category": "ifbench/v1",
                "group_id": "group",
            }
        ]
        * 2
    )


def _routes(start: int, count: int) -> torch.Tensor:
    token_routes = torch.arange(start, start + count, dtype=torch.int16).view(
        count, 1, 1
    )
    topk_offsets = torch.arange(2, dtype=torch.int16).view(1, 1, 2)
    return (token_routes + topk_offsets).expand(count, 2, 2).contiguous()


def _fallback_routes(count: int) -> torch.Tensor:
    return torch.arange(2, dtype=torch.int16).view(1, 1, 2).expand(count, 2, 2)


def _completion(
    route_start: int,
    reward: float,
    *,
    env_token_ids: tuple[int, ...] = (30,),
    with_routes: bool = True,
    mask_sample: bool | None = None,
    truncated: bool = False,
) -> Completion:
    message_log = [
        {
            "role": "user",
            "content": "prompt",
            "token_ids": torch.tensor([10, 11]),
            "routed_experts": _routes(route_start, 2),
        },
        {
            "role": "assistant",
            "content": "answer",
            "token_ids": torch.tensor([20, 21]),
            "generation_logprobs": torch.tensor([-0.1, -0.2]),
            "routed_experts": _routes(route_start + 2, 2),
        },
        {
            "role": "user",
            "content": "environment",
            "token_ids": torch.tensor(env_token_ids),
            "routed_experts": _fallback_routes(len(env_token_ids)),
        },
    ]
    if not with_routes:
        for message in message_log:
            message.pop("routed_experts")
    env_extras = (
        None
        if mask_sample is None
        else {"instance_config": {"mask_sample": mask_sample}}
    )
    return Completion(
        message_log=message_log,
        env_extras=env_extras,
        truncated=truncated,
        reward=reward,
    )


def _record(
    completions: list[Completion], *, loss_multiplier: float = 1.0
) -> PromptGroupRecord:
    return PromptGroupRecord(
        prompt_idx=0,
        prompt=[
            {
                "role": "user",
                "content": "prompt",
                "token_ids": torch.tensor([10, 11]),
            }
        ],
        extra_env_info=None,
        metadata={"task_name": "test"},
        completions=completions,
        rollout_metrics={},
        loss_multiplier=loss_multiplier,
    )


def test_record_to_train_batch_preserves_routed_experts_in_tq_payload() -> None:
    record = _record(
        [
            _completion(route_start=10, reward=1.0),
            _completion(
                route_start=30,
                reward=2.0,
                env_token_ids=(30, 31),
            ),
        ]
    )

    train_batch = record_to_train_batch(
        record,
        pad_value_dict={"token_ids": 0, "input_ids": 0},
        include_message_violation_fields=False,
    )

    expected_routes = [
        torch.cat((_routes(10, 4), _fallback_routes(1))),
        torch.cat((_routes(30, 4), _fallback_routes(2))),
    ]
    assert train_batch["input_lengths"].tolist() == [5, 6]
    assert train_batch["routed_experts"].shape == (2, 6, 2, 2)
    assert torch.equal(
        train_batch["routed_experts"][0, :5],
        expected_routes[0],
    )
    assert torch.equal(
        train_batch["routed_experts"][1],
        expected_routes[1],
    )

    sample_ids, fields, tags = pack_payload(
        train_batch,
        weight_version=3,
        group_id="group",
        prompt_idx=17,
    )
    assert sample_ids == ["group_g0", "group_g1"]
    assert "routed_experts" in fields
    packed_routes = fields["routed_experts"]
    assert packed_routes.is_nested
    packed_rows = list(packed_routes.unbind())
    assert torch.equal(packed_rows[0], expected_routes[0])
    assert torch.equal(packed_rows[1], expected_routes[1])
    no_violations = {
        "num_invalid_tool_calls": 0,
        "num_malformed_thinking": 0,
        "num_assistant_messages": 1,
        "num_routed_experts_backfilled": 0,
    }
    assert tags == [
        {"weight_version": 3, "prompt_idx": 17, "group_id": "group", **no_violations},
        {"weight_version": 3, "prompt_idx": 17, "group_id": "group", **no_violations},
    ]


def test_record_to_train_batch_preserves_message_violation_masks() -> None:
    invalid = _completion(route_start=10, reward=1.0)
    invalid.message_log[1]["is_invalid_tool_call"] = True

    malformed = _completion(
        route_start=30,
        reward=2.0,
        env_token_ids=(30, 31),
    )
    malformed.message_log[1]["has_malformed_thinking"] = True

    train_batch = record_to_train_batch(
        _record([invalid, malformed]),
        pad_value_dict={"token_ids": 0, "input_ids": 0},
        include_message_violation_fields=True,
    )

    assert train_batch[INVALID_TOOL_CALL_MASK].dtype == torch.bool
    assert train_batch[MALFORMED_THINKING_MASK].dtype == torch.bool
    assert train_batch[INVALID_TOOL_CALL_MASK][0, :5].tolist() == [
        False,
        False,
        True,
        True,
        False,
    ]
    assert not train_batch[MALFORMED_THINKING_MASK][0, :5].any()
    assert not train_batch[INVALID_TOOL_CALL_MASK][1, :6].any()
    assert train_batch[MALFORMED_THINKING_MASK][1, :6].tolist() == [
        False,
        False,
        True,
        True,
        False,
        False,
    ]

    _, fields, tags = pack_payload(
        train_batch,
        weight_version=3,
        group_id="group",
        prompt_idx=17,
    )
    invalid_rows = list(fields[INVALID_TOOL_CALL_MASK].unbind())
    malformed_rows = list(fields[MALFORMED_THINKING_MASK].unbind())
    assert invalid_rows[0].tolist() == [False, False, True, True, False]
    assert malformed_rows[1].tolist() == [False, False, True, True, False, False]
    assert tags[0]["num_invalid_tool_calls"] == 1
    assert tags[1]["num_malformed_thinking"] == 1


def test_record_to_train_batch_preserves_clean_masks_when_enabled() -> None:
    train_batch = record_to_train_batch(
        _record([_completion(route_start=10, reward=1.0)]),
        pad_value_dict={"token_ids": 0, "input_ids": 0},
        include_message_violation_fields=True,
    )

    assert not train_batch[INVALID_TOOL_CALL_MASK].any()
    assert not train_batch[MALFORMED_THINKING_MASK].any()


def test_record_to_train_batch_omits_routed_experts_when_absent() -> None:
    completion = _completion(route_start=10, reward=1.0, with_routes=False)
    completion.message_log[1]["is_invalid_tool_call"] = True
    completion.message_log[1]["has_malformed_thinking"] = True
    record = _record([completion])

    train_batch = record_to_train_batch(
        record,
        pad_value_dict={"token_ids": 0, "input_ids": 0},
        include_message_violation_fields=False,
    )
    assert "routed_experts" not in train_batch
    assert INVALID_TOOL_CALL_MASK not in train_batch
    assert MALFORMED_THINKING_MASK not in train_batch

    _, fields, _ = pack_payload(
        train_batch,
        weight_version=3,
        group_id="group",
        prompt_idx=17,
    )
    assert "routed_experts" not in fields


def test_multimodal_packed_tensor_round_trips_through_tq_payload() -> None:
    completions = [
        _completion(route_start=10, reward=1.0, with_routes=False),
        _completion(route_start=30, reward=2.0, with_routes=False),
    ]
    media = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    completions[0].message_log[0]["pixel_values"] = PackedTensor(media, dim_to_pack=0)

    train_batch = record_to_train_batch(
        _record(completions),
        pad_value_dict={"token_ids": 0, "input_ids": 0},
        include_message_violation_fields=False,
    )
    assert isinstance(train_batch["pixel_values"], PackedTensor)

    _, fields, tags = pack_payload(
        train_batch,
        weight_version=3,
        group_id="group",
        prompt_idx=17,
    )
    assert "pixel_values" in fields
    assert tags[0]["pixel_values__row_shapes"]["shapes"] == [[2, 4]]
    assert tags[1]["pixel_values__row_shapes"]["shapes"] == []

    restored = materialize(fields, tags=tags)
    restored_media = restored["pixel_values"]
    assert isinstance(restored_media, PackedTensor)
    assert len(restored_media) == 2
    assert restored_media.logical_segment_counts_by_row() == [1, 0]
    assert torch.equal(restored_media.as_tensor(), media)


def test_emptied_media_group_writes_no_multimodal_fields() -> None:
    """Overlength media groups must match text-only groups on the wire."""
    completions = [
        _completion(route_start=10, reward=1.0, with_routes=False),
        _completion(route_start=30, reward=2.0, with_routes=False),
    ]
    template = PackedTensor(torch.ones(2, 4), dim_to_pack=0)
    for completion in completions:
        user_message = completion.message_log[0]
        user_message["pixel_values"] = PackedTensor.empty_like(template)
        user_message["media_token_validity_mask"] = torch.zeros_like(
            user_message["token_ids"], dtype=torch.bool
        )

    train_batch = record_to_train_batch(
        _record(completions),
        pad_value_dict={"token_ids": 0, "input_ids": 0},
        include_message_violation_fields=False,
    )
    _, fields, _ = pack_payload(
        train_batch, weight_version=0, group_id="group", prompt_idx=0
    )

    assert "media_token_validity_mask" not in train_batch
    assert "pixel_values" not in fields
    assert "media_token_validity_mask" not in fields


def test_per_token_multimodal_field_is_packed_with_sequence_lengths() -> None:
    train_batch = {
        "input_lengths": torch.tensor([3, 2], dtype=torch.int32),
        "input_ids": torch.tensor([[10, 11, 12], [20, 21, 0]]),
        "token_type_ids": torch.tensor([[0, 1, 1], [0, 1, 0]]),
    }

    _, fields, tags = pack_payload(
        train_batch,
        weight_version=3,
        group_id="group",
        prompt_idx=17,
    )

    assert [row.tolist() for row in fields["token_type_ids"].unbind()] == [
        [0, 1, 1],
        [0, 1],
    ]
    assert tags == [
        {"weight_version": 3, "prompt_idx": 17, "group_id": "group"},
        {"weight_version": 3, "prompt_idx": 17, "group_id": "group"},
    ]


def test_record_to_train_batch_carries_raw_masks_without_applying_them() -> None:
    record = _record(
        [
            _completion(
                route_start=10,
                reward=1.0,
                mask_sample=True,
            ),
            _completion(
                route_start=30,
                reward=2.0,
                mask_sample=False,
                truncated=True,
            ),
            _completion(route_start=50, reward=3.0),
        ]
    )

    train_batch = record_to_train_batch(
        record,
        pad_value_dict={"token_ids": 0, "input_ids": 0},
        include_message_violation_fields=False,
    )

    assert torch.equal(train_batch["sample_mask"], torch.ones(3))
    assert torch.equal(
        train_batch["mask_sample"],
        torch.tensor([True, False, False]),
    )
    assert torch.equal(
        train_batch["truncated"],
        torch.tensor([False, True, False]),
    )

    _, fields, _ = pack_payload(
        train_batch,
        weight_version=3,
        group_id="group",
        prompt_idx=17,
    )
    assert torch.equal(fields["mask_sample"], train_batch["mask_sample"])
    assert torch.equal(fields["truncated"], train_batch["truncated"])


def test_record_to_train_batch_broadcasts_prompt_loss_multiplier() -> None:
    record = _record(
        [
            _completion(route_start=10, reward=1.0),
            _completion(route_start=30, reward=2.0),
        ],
        loss_multiplier=0.25,
    )

    train_batch = record_to_train_batch(
        record,
        pad_value_dict={"token_ids": 0, "input_ids": 0},
        include_message_violation_fields=False,
    )

    expected = torch.full((2,), 0.25)
    assert torch.equal(train_batch["sample_mask"], expected)

    _, fields, _ = pack_payload(
        train_batch,
        weight_version=3,
        group_id="group",
        prompt_idx=17,
    )
    assert torch.equal(fields["sample_mask"], expected)


@pytest.mark.parametrize(
    "policy_failure_kinds, expected",
    [
        # exclude_infra: the evaluator error (masked, no kind) and the judge
        # failure lose their dataset weight; the policy-caused timeout keeps it.
        (frozenset({"agent_timeout"}), [0.25, 0.0, 0.0, 0.25]),
        # include/exclude: weights untouched.
        (None, [0.25, 0.25, 0.25, 0.25]),
    ],
)
def test_record_to_train_batch_zeroes_infra_failure_weights(
    policy_failure_kinds, expected
) -> None:
    completions = [_completion(route_start=10 * i, reward=1.0) for i in range(4)]
    completions[1].env_extras = {"mask_sample": True}
    completions[2].env_extras = {"mask_sample": True, "failure_kind": "judge_failed"}
    completions[3].env_extras = {"mask_sample": True, "failure_kind": "agent_timeout"}

    train_batch = record_to_train_batch(
        _record(completions, loss_multiplier=0.25),
        pad_value_dict={"token_ids": 0, "input_ids": 0},
        include_message_violation_fields=False,
        policy_failure_kinds=policy_failure_kinds,
    )

    assert train_batch["sample_mask"].tolist() == expected
    assert train_batch["is_placeholder"].tolist() == [False] * 4
    # The raw environment flag is carried unchanged either way.
    assert train_batch["mask_sample"].tolist() == [False, True, True, True]


def test_record_to_train_batch_writes_reward_component_columns() -> None:
    record = _record(
        [
            replace(
                _completion(route_start=10, reward=1.5),
                reward_components={"reward/format": 0.5, "reward/correctness": 1.0},
            ),
            replace(
                _completion(route_start=30, reward=0.25),
                reward_components={"reward/correctness": 0.0, "reward/format": 0.25},
            ),
        ]
    )

    train_batch = record_to_train_batch(
        record,
        pad_value_dict={"token_ids": 0, "input_ids": 0},
        include_message_violation_fields=False,
    )
    _, fields, _ = pack_payload(
        train_batch,
        weight_version=3,
        group_id="group",
        prompt_idx=17,
    )

    assert torch.equal(fields["reward/correctness"], torch.tensor([1.0, 0.0]))
    assert torch.equal(fields["reward/format"], torch.tensor([0.5, 0.25]))
    assert torch.equal(fields["total_reward"], torch.tensor([1.5, 0.25]))


def test_record_to_train_batch_omits_reward_components_for_single_reward() -> None:
    train_batch = record_to_train_batch(
        _record([_completion(route_start=10, reward=1.0)]),
        pad_value_dict={"token_ids": 0, "input_ids": 0},
        include_message_violation_fields=False,
    )

    assert not [key for key in train_batch if key.startswith("reward/")]


@pytest.mark.parametrize(
    ("components", "match"),
    [
        (
            [{"reward/correctness": 1.0}, {"reward/format": 1.0}],
            "share the same reward components",
        ),
        ([{"reward/correctness": 1.0}, None], "share the same reward components"),
        ([{"correctness": 1.0}, {"correctness": 0.0}], "start with 'reward/'"),
    ],
)
def test_record_to_train_batch_rejects_invalid_reward_components(
    components: list[dict[str, float] | None], match: str
) -> None:
    record = _record(
        [
            replace(
                _completion(route_start=10 + 20 * i, reward=1.0),
                reward_components=reward_components,
            )
            for i, reward_components in enumerate(components)
        ]
    )

    with pytest.raises(ValueError, match=match):
        record_to_train_batch(
            record,
            pad_value_dict={"token_ids": 0, "input_ids": 0},
            include_message_violation_fields=False,
        )


def _failed_completion() -> Completion:
    """A trajectory whose first generation raised: prompt only, no routes."""
    return Completion(
        message_log=[
            {
                "role": "user",
                "content": "prompt",
                "token_ids": torch.tensor([10, 11]),
            }
        ],
        env_extras=None,
        truncated=False,
        reward=0.0,
    )


def test_record_to_train_batch_backfills_routes_for_failed_completion() -> None:
    """A group is packable when only some completions generated (and so have routes)."""
    record = _record([_completion(route_start=10, reward=1.0), _failed_completion()])

    train_batch = record_to_train_batch(
        record,
        pad_value_dict={"token_ids": 0, "input_ids": 0},
        include_message_violation_fields=False,
    )

    assert train_batch["input_lengths"].tolist() == [5, 2]
    routes = train_batch["routed_experts"]
    assert routes.shape == (2, 5, 2, 2)
    assert torch.equal(routes[0, :5], torch.cat((_routes(10, 4), _fallback_routes(1))))
    # The completion that never generated gets the all--1 missing-route sentinel,
    # so Megatron routes those tokens with its own router.
    assert torch.equal(routes[1, :2], torch.full((2, 2, 2), -1, dtype=routes.dtype))
    # It is fully loss-masked either way.
    assert train_batch["token_mask"][1, :2].tolist() == [0, 0]

    _, fields, _ = pack_payload(
        train_batch,
        weight_version=3,
        group_id="group",
        prompt_idx=17,
    )
    assert "routed_experts" in fields
    assert list(fields["routed_experts"].unbind())[1].shape == (2, 2, 2)


def test_pack_payload_stamps_violation_counts_on_tags() -> None:
    """Each flag lands in its own counter; a row that never generated counts zero."""
    completions = [
        _completion(route_start=10, reward=1.0),
        _completion(route_start=30, reward=1.0),
        _failed_completion(),
    ]
    completions[0].message_log[1]["is_invalid_tool_call"] = True
    completions[1].message_log[1]["has_malformed_thinking"] = True

    train_batch = record_to_train_batch(
        _record(completions),
        pad_value_dict={"token_ids": 0, "input_ids": 0},
        include_message_violation_fields=False,
    )
    _, fields, tags = pack_payload(
        train_batch,
        weight_version=7,
        group_id="g",
        prompt_idx=17,
    )

    assert "violation_counts" not in fields
    assert tags == [
        {
            "weight_version": 7,
            "prompt_idx": 17,
            "group_id": "g",
            "num_invalid_tool_calls": 1,
            "num_malformed_thinking": 0,
            "num_assistant_messages": 1,
            "num_routed_experts_backfilled": 0,
        },
        {
            "weight_version": 7,
            "prompt_idx": 17,
            "group_id": "g",
            "num_invalid_tool_calls": 0,
            "num_malformed_thinking": 1,
            "num_assistant_messages": 1,
            "num_routed_experts_backfilled": 0,
        },
        {
            "weight_version": 7,
            "prompt_idx": 17,
            "group_id": "g",
            "num_invalid_tool_calls": 0,
            "num_malformed_thinking": 0,
            "num_assistant_messages": 0,
            # _failed_completion() has one message missing routed_experts; the
            # other two completions in this group carry real routes, so
            # backfill_missing_routed_experts finds a template and fills it.
            "num_routed_experts_backfilled": 1,
        },
    ]


@pytest.fixture
def sampler_buffer():
    client = create_autospec(DataPlaneClient, instance=True)
    buffer = TQReplayBuffer(
        client,
        partition_id="rollout_data",
        staging_partition_id="staging",
        pad_value_dict={"token_ids": 0, "input_ids": 0},
        include_message_violation_fields=False,
    )
    buffer.set_data_plane_checkpoint_barrier(DataPlaneCheckpointBarrier())
    return buffer, client


@pytest.mark.parametrize("missing", [True, False], ids=["missing", "wrong_length"])
def test_invalid_staged_candidates_abort_before_publication(sampler_buffer, missing):
    buffer, client = sampler_buffer
    completion = _completion(0, 1.0, with_routes=False)
    completion.message_log[1]["sampler_staging_key"] = "turn"
    if missing:
        client.get_samples.side_effect = KeyError("turn")
    else:
        # One staged row for a two-token assistant turn.
        client.get_samples.return_value = {
            field: torch.zeros(1, 1, 4) for field in SAMPLER_TOPK_FIELDS
        }
    group_id = buffer.reserve(weight_version=1)
    with pytest.raises(
        PostWriteEnrichmentError, match="staged sampler candidates"
    ) as exc:
        asyncio.run(buffer.commit(group_id, _record([completion]), 1, 1))
    assert isinstance(exc.value.__cause__, KeyError if missing else ValueError)
    client.put_samples.assert_not_called()


def test_commit_empty_sampler_turn(sampler_buffer):
    buffer, client = sampler_buffer
    result = RolloutResult.nothing_generated(top_logprobs=4)
    assert result.sampler_topk is not None
    completion = _completion(0, 1.0, with_routes=False)
    completion.message_log.pop()  # The prompt leaves no room for a response.
    turn = completion.message_log[1]
    turn.update(
        token_ids=torch.tensor(result.token_ids, dtype=torch.long),
        generation_logprobs=torch.tensor(result.logprobs),
        sampler_staging_key="empty",
    )
    client.get_samples.return_value = {
        field: torch.nested.as_nested_tensor([tensor], layout=torch.jagged)
        for field, tensor in zip(SAMPLER_TOPK_FIELDS, result.sampler_topk, strict=True)
    }
    group_id = buffer.reserve(weight_version=1)
    asyncio.run(buffer.commit(group_id, _record([completion]), 1, 1))
    client.put_samples.assert_called_once()
    fields = client.put_samples.call_args.kwargs["fields"]
    for field in SAMPLER_TOPK_FIELDS:
        assert turn[field].shape == (0, 4)
        (prompt,) = fields[field].unbind()
        assert prompt.shape == (2, 4) and not prompt.any()


def test_commit_staged_candidates_with_multiturn_payload(sampler_buffer) -> None:
    multi = _completion(route_start=0, reward=1.0, with_routes=False)
    multi.message_log[1]["sampler_staging_key"] = "first"
    multi.message_log.append(
        {
            "role": "assistant",
            "content": "second",
            "token_ids": torch.tensor([42]),
            "generation_logprobs": torch.tensor([-0.3]),
            "sampler_staging_key": "second",
        }
    )
    buffer, client = sampler_buffer
    staged = {
        SAMPLER_TOPK_TOKEN_IDS_FIELD: torch.tensor(
            [[20, 22], [21, 23], [42, 43]], dtype=torch.int32
        ),
        SAMPLER_TOPK_LOGPROBS_FIELD: torch.tensor(
            [[-0.1, -3.0], [-0.2, -2.0], [-0.3, -2.0]]
        ),
    }
    client.get_samples.return_value = {
        k: torch.nested.as_nested_tensor([t[:2], t[2:]], layout=torch.jagged)
        for k, t in staged.items()
    }
    group_id = buffer.reserve(weight_version=1)
    record = _record([_failed_completion(), multi])
    asyncio.run(buffer.commit(group_id, record, 1, 1))

    client.get_samples.assert_called_once_with(
        sample_ids=["first", "second"],
        partition_id="staging",
        select_fields=list(SAMPLER_TOPK_FIELDS),
    )
    client.put_samples.assert_called_once()
    fields = client.put_samples.call_args.kwargs["fields"]
    assert fields["prompt_ids_for_adv"].tolist() == [[10, 11], [10, 11]]
    assert fields["token_mask"].unbind()[1].tolist() == [0, 0, 1, 1, 0, 1]
    for name, expected in staged.items():
        failed, full = fields[name].unbind()
        assert failed.shape == (2, 2) and not failed.any()
        assert full.shape == (6, 2) and not full[[0, 1, 4]].any()
        torch.testing.assert_close(full[[2, 3, 5]], expected)
