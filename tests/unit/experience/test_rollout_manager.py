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

"""Tests for RolloutManager.

Two groups:

* TestGenerateAndPushFlow — lightweight unit tests for the reserve→run→commit
  flow in generate_and_push (no Ray/vLLM; fakes for impl + tq_buffer).
* AsyncRollout / AsyncNemoGymRollout tests — vLLM/Ray-backed end-to-end checks
  for the underlying run_rollout paths (AsyncRolloutImpl / AsyncNemoGymRolloutImpl).
"""

from __future__ import annotations

import asyncio
import gc
import json
import tempfile
import uuid
import weakref
from collections.abc import AsyncIterator
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch

from nemo_rl.algorithms.async_utils.replay_buffer import (
    DataPlaneCheckpointBarrier,
    PostWriteEnrichmentError,
)
from nemo_rl.algorithms.single_controller_utils.config import RolloutRecoveryConfig
from nemo_rl.data.collate_fn import rl_collate_fn
from nemo_rl.data.datasets.response_datasets import NemoGymDataset
from nemo_rl.data.interfaces import DatumSpec
from nemo_rl.data.multimodal_utils import PackedTensor
from nemo_rl.data.processors import nemo_gym_data_processor
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.environments.interfaces import EnvironmentReturn
from nemo_rl.environments.nemo_gym import NemoGymShardSet
from nemo_rl.environments.nemo_gym_multi_harness import MultiHarnessRoutes
from nemo_rl.experience.failures import (
    GenerationUnavailable,
    GymRowFailure,
    GymTerminalEpisodeFailure,
    RestoredHarnessChanged,
    RolloutDataFailure,
)
from nemo_rl.experience.interfaces import (
    NEMO_GYM_GROUP_ATTEMPT_KEY,
    NEMO_GYM_GROUP_ID_KEY,
    NEMO_GYM_MODEL_SAMPLING_KEY,
    NEMO_GYM_ROLLOUT_INDEX_KEY,
    NEMO_GYM_SKIP_TOKEN_CAPTURE_KEY,
    NEMO_GYM_TASK_INDEX_KEY,
    Completion,
    PromptGroupRecord,
)
from nemo_rl.experience.mask_sample_rules import parse_mask_sample_rules
from nemo_rl.experience.reward_penalties import (
    FinalizedReward,
    RewardLogContext,
    aggregate_capture_reward_metrics,
)
from nemo_rl.experience.rollout_manager import (
    AsyncNemoGymRolloutImpl,
    AsyncRolloutImpl,
    RolloutManager,
    RolloutOutcome,
    RolloutRetryPolicy,
    RolloutStats,
    ValidationRollout,
    _nemo_gym_metric_namespace,
    _nemo_gym_task_indices,
)
from nemo_rl.experience.rollout_recovery import (
    ROLLOUT_RECOVERY_SCHEMA_VERSION,
    PromptGroupPhase,
    RecoveryGranularity,
    RecoveryTargetLevel,
    RolloutAttemptRecord,
    RolloutAttemptStatus,
    RolloutRecoveryLedger,
    RolloutSiblingRecord,
)
from nemo_rl.experience.rollouts import (
    run_async_multi_turn_rollout,
    run_async_nemo_gym_rollout,
)
from nemo_rl.models.generation.interfaces import GenerationSamplingParams
from nemo_rl.utils.timer import Timer

# Fixtures shared with the heavyweight rollout tests.
from tests.unit.environments.test_nemo_gym import (
    cluster,  # noqa: F401
    nemo_gym,  # noqa: F401
    nemo_gym_sanity_test_data,  # noqa: F401
    nemo_gym_tokenizer,  # noqa: F401
    nemo_gym_vllm_generation,  # noqa: F401
)
from tests.unit.experience.test_rollout_generation_failures import _make_gym_impl
from tests.unit.experience.test_rollouts import (
    initial_multi_step_calculator_batch,  # noqa: F401
    multi_step_calculator_environment,  # noqa: F401
    multi_step_setup_vllm_async,  # noqa: F401
    rollout_cluster,  # noqa: F401
    rollout_tokenizer,  # noqa: F401
)
from tests.unit.osworld_gym_contract import GYM_ROOT, load_legacy_identity_contract
from tests.unit.test_envs import MultiStepCalcMetadata


def _run(coro):
    return asyncio.run(coro)


def _with_cut(buffer, callback):
    async def apply():
        async with buffer.data_plane_checkpoint_barrier.mutation() as cut:
            return callback(cut)

    return _run(apply())


@pytest.mark.parametrize(
    "sampling_params",
    [None, GenerationSamplingParams(temperature=0.0, top_p=0.9, top_k=17)],
)
def test_generate_response_forwards_vllm_inputs(
    sampling_params: GenerationSamplingParams | None,
) -> None:
    captured: dict[str, BatchedDataDict] = {}

    class _Generation:
        async def generate_async(self, data):
            captured["data"] = data
            input_len = int(data["input_lengths"][0])
            yield (
                0,
                BatchedDataDict(
                    {
                        "output_ids": torch.cat(
                            (data["input_ids"], torch.tensor([[42]])), dim=1
                        ),
                        "unpadded_sequence_lengths": torch.tensor([input_len + 1]),
                        "logprobs": torch.zeros(1, input_len + 1),
                    }
                ),
            )

    manager = object.__new__(AsyncRolloutImpl)
    manager._policy_generation = _Generation()
    manager._tokenizer = SimpleNamespace(
        pad_token_id=0,
        decode=lambda *_args, **_kwargs: "answer",
    )
    manager._timeouts = SimpleNamespace(generation_s=10.0)
    manager._deadline_registry = None
    pixel_values = PackedTensor(torch.ones(2, 3, 4, 4), dim_to_pack=0)
    imgs_sizes = PackedTensor(torch.tensor([[4, 4], [4, 4]]), dim_to_pack=0)
    native_image = object()
    message_log = [
        {
            "role": "user",
            "content": "image",
            "token_ids": torch.tensor([1, 2, 3]),
            "pixel_values": pixel_values,
            "imgs_sizes": imgs_sizes,
        },
        {
            "role": "assistant",
            "content": "follow-up",
            "token_ids": torch.tensor([4, 5]),
        },
    ]

    assistant_message, input_lengths, _ = _run(
        manager._generate_response(
            message_log,
            ["<stop>"],
            native_generation_data={
                "vllm_content": "rendered prompt",
                "vllm_multi_modal_data": {"image": native_image},
            },
            output_caps=[12],
            sampling_params=sampling_params,
        )
    )

    generation_data = captured["data"]
    assert generation_data["max_new_tokens_for_sample"] == [12]
    if sampling_params is None:
        assert "sampling_params" not in generation_data
    else:
        assert generation_data["sampling_params"] == [sampling_params]
    assert generation_data["input_ids"].tolist() == [[1, 2, 3, 4, 5]]
    assert generation_data["input_lengths"].tolist() == [5]
    assert generation_data["stop_strings"] == [["<stop>"]]
    assert generation_data["vllm_content"] == ["rendered prompt"]
    assert generation_data["vllm_multi_modal_data"] == [{"image": native_image}]
    assert isinstance(generation_data["pixel_values"], PackedTensor)
    assert isinstance(generation_data["imgs_sizes"], PackedTensor)
    assert torch.equal(
        generation_data["pixel_values"].as_tensor(), pixel_values.as_tensor()
    )
    assert torch.equal(
        generation_data["imgs_sizes"].as_tensor(), imgs_sizes.as_tensor()
    )
    assert input_lengths.tolist() == [5]
    assert assistant_message["content"] == "answer"
    assert assistant_message["token_ids"].tolist() == [42]


def test_run_single_rollout_accumulates_reward_components(monkeypatch) -> None:
    turn_rewards = [
        {"reward/correctness": 1.0, "reward/format": 0.5},
        {"reward/correctness": 0.0, "reward/format": 0.25},
    ]

    async def generate_response(
        _message_log,
        _stop_strings,
        *,
        native_generation_data=None,
        output_caps=None,
    ):
        assert output_caps is None
        return (
            {
                "role": "assistant",
                "content": "answer",
                "token_ids": torch.tensor([42]),
                "generation_logprobs": torch.tensor([0.0]),
            },
            torch.tensor(1),
            {},
        )

    def calculate_rewards(_batch, _task_to_env):
        rewards = turn_rewards.pop(0)
        return EnvironmentReturn(
            observations=[{"role": "user", "content": "next"}],
            metadata=[None],
            next_stop_strings=[None],
            rewards={name: torch.tensor([value]) for name, value in rewards.items()},
            terminateds=torch.tensor([not turn_rewards]),
            answers=[None],
        )

    class _Tokenizer:
        def __call__(self, *_args, **_kwargs):
            return SimpleNamespace(input_ids=torch.tensor([[7]]))

    monkeypatch.setattr(
        "nemo_rl.experience.rollout_manager.calculate_rewards", calculate_rewards
    )
    manager = object.__new__(AsyncRolloutImpl)
    manager._policy_generation = None
    manager._generate_response = generate_response
    manager._tokenizer = _Tokenizer()
    manager._task_to_env = {}
    manager._max_seq_len = 32
    manager._max_rollout_turns = 2
    manager._timeouts = SimpleNamespace(env_s=10.0)

    completion, _ = _run(
        manager._run_single_rollout(
            {
                "idx": 0,
                "message_log": [
                    {
                        "role": "user",
                        "content": "",
                        "token_ids": torch.tensor([1]),
                    }
                ],
                "extra_env_info": None,
                "task_name": "math_multi_reward",
            },
            traj_idx=0,
        )
    )

    assert completion.reward_components == {
        "reward/correctness": 1.0,
        "reward/format": 0.75,
    }
    assert completion.reward == 1.75


def test_run_single_rollout_preserves_native_media_across_turns(monkeypatch) -> None:
    calls: list[dict] = []
    image = object()
    audio = object()
    video = object()

    async def generate_response(
        _message_log,
        _stop_strings,
        *,
        native_generation_data=None,
        output_caps=None,
    ):
        assert output_caps is None
        calls.append(dict(native_generation_data or {}))
        return (
            {
                "role": "assistant",
                "content": "answer",
                "token_ids": torch.tensor([42]),
                "generation_logprobs": torch.tensor([0.0]),
            },
            torch.tensor(1),
            {},
        )

    def calculate_rewards(_batch, _task_to_env):
        return EnvironmentReturn(
            observations=[{"role": "user", "content": "next"}],
            metadata=[None],
            next_stop_strings=[None],
            rewards=torch.tensor([0.0]),
            terminateds=torch.tensor([len(calls) == 2]),
            answers=[None],
        )

    class _Tokenizer:
        def __call__(self, *_args, **_kwargs):
            return SimpleNamespace(input_ids=torch.tensor([[7]]))

    monkeypatch.setattr(
        "nemo_rl.experience.rollout_manager.calculate_rewards", calculate_rewards
    )
    manager = object.__new__(AsyncRolloutImpl)
    manager._policy_generation = None
    manager._generate_response = generate_response
    manager._tokenizer = _Tokenizer()
    manager._task_to_env = {}
    manager._max_seq_len = 32
    manager._max_rollout_turns = 2
    manager._timeouts = SimpleNamespace(env_s=10.0)

    _run(
        manager._run_single_rollout(
            {
                "idx": 0,
                "message_log": [
                    {
                        "role": "user",
                        "content": "",
                        "token_ids": torch.tensor([1]),
                    }
                ],
                "extra_env_info": None,
                "task_name": "vlm",
                "vllm_content": "<image><audio><video>",
                "vllm_multi_modal_data": {
                    "image": image,
                    "audio": audio,
                    "video": video,
                },
                # Dropped by #3803's key consolidation: must not be forwarded.
                "vllm_images": [image],
            },
            traj_idx=0,
        )
    )

    assert len(calls) == 2
    assert calls[0]["vllm_content"] == "<image><audio><video>"
    assert calls[1]["vllm_content"] is None
    for call in calls:
        assert call["vllm_multi_modal_data"] == {
            "image": image,
            "audio": audio,
            "video": video,
        }
        assert "vllm_images" not in call


class _FakeBuffer:
    """Minimal TQReplayBuffer stand-in that records reserve/commit calls."""

    def __init__(self) -> None:
        self.data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()
        self.reserve_calls: list[int] = []  # weight_versions passed to reserve
        self.commit_calls: list[tuple[str, object, int, int]] = []
        self.remove_calls: list[str] = []
        self.abort_calls: list[str] = []
        # reserve(weight_version=X) -> group_id; commit fills the slot.
        self._slots: list[str] = []

    def reserve(
        self,
        *,
        weight_version: int,
        target_step: int | None = None,
        group_id: str | None = None,
        rollout_ids: list[str] | None = None,
    ) -> str:
        del target_step, rollout_ids
        if group_id is None:
            group_id = str(uuid.uuid4())
        self.reserve_calls.append(weight_version)
        self._slots.append(group_id)
        return group_id

    def abort(self, group_id: str) -> bool:
        self.abort_calls.append(group_id)
        if group_id in self._slots:
            self._slots.remove(group_id)
            return True
        return False

    async def commit(
        self,
        group_id: str,
        record,
        start_weight_version: int,
        end_weight_version: int,
    ):
        self.commit_calls.append(
            (group_id, record, start_weight_version, end_weight_version)
        )
        return record

    async def remove_group(self, group_id: str, *, remove_in_dp: bool = False) -> int:
        del remove_in_dp
        self.remove_calls.append(group_id)
        self._slots.remove(group_id)
        return 1


class _FakeImpl:
    """Stand-in for AsyncRolloutImpl that returns a typed sentinel record."""

    def __init__(self, record="sentinel-record", on_run=None) -> None:
        self._record = (
            record
            if isinstance(record, PromptGroupRecord)
            else PromptGroupRecord(
                prompt_idx=0,
                prompt=[],
                extra_env_info=None,
                metadata={"sentinel": record},
                completions=[],
                rollout_metrics={},
            )
        )
        self._on_run = on_run

    async def run_rollout(self, input_sample):
        if self._on_run is not None:
            await self._on_run(input_sample)
        return self._record


def _make_manager(
    buffer: _FakeBuffer, impl: _FakeImpl, retry_policy: RolloutRetryPolicy | None = None
) -> RolloutManager:
    """Build a RolloutManager without firing the real __init__.

    The default policy is single-attempt, matching RolloutRetryPolicy's own default, so
    these tests keep exercising the no-retry path unless they ask for otherwise.
    """
    mgr = object.__new__(RolloutManager)
    mgr._impl = impl
    mgr._policy_failure_kinds = None
    mgr._tokenizer = None
    mgr._num_generations_per_prompt = 1
    mgr._rollout_recovery_config = RolloutRecoveryConfig()
    mgr._tq_buffer = buffer
    mgr._recovery_ledger = RolloutRecoveryLedger()
    mgr._data_plane_checkpoint_barrier = buffer.data_plane_checkpoint_barrier
    mgr._env_handles = {}
    mgr._weight_version = 0
    mgr._retry_policy = (
        retry_policy
        if retry_policy is not None
        else RolloutRetryPolicy.single_attempt()
    )
    mgr._stats = RolloutStats()
    mgr._canonical_groups_finalized = 0
    mgr._canonical_output_tokens = 0
    mgr._recovery_siblings_reused = 0
    mgr._recovery_siblings_redispatched = 0
    mgr._skipped_prompts = 0
    mgr._consecutive_infra_drops = 0
    mgr._filter_zero_variance_groups = False
    # Participation rules for the zero-variance predicate. None means no
    # group-relative baseline, so every row votes -- the shape these tests assert on.
    mgr._masked_reward_policy = None
    mgr._overlong_filtering = False
    mgr._step_rewards = {}
    return mgr


class TestGenerateAndPushFlow:
    @pytest.mark.parametrize("max_skipped_prompts", [0, 1])
    @pytest.mark.parametrize("grouped", [False, True])
    def test_terminal_gym_episode_is_not_retried(
        self, max_skipped_prompts: int, grouped: bool
    ) -> None:
        attempts = 0
        terminal = GymTerminalEpisodeFailure("resources rejected this task")
        error = (
            ExceptionGroup(
                "siblings failed", [GenerationUnavailable("worker lost"), terminal]
            )
            if grouped
            else terminal
        )

        async def fail_terminal(_sample: object) -> None:
            nonlocal attempts
            attempts += 1
            raise error

        buf = _FakeBuffer()
        mgr = _make_manager(
            buf,
            _FakeImpl(on_run=fail_terminal),
            retry_policy=RolloutRetryPolicy.single_attempt(
                max_infra_attempts=3,
                max_data_attempts=3,
                max_skipped_prompts=max_skipped_prompts,
                backoff_base_s=0.0,
            ),
        )

        if max_skipped_prompts:
            assert _run(mgr.generate_and_push({"prompt": "p", "idx": 0})) is (
                RolloutOutcome.SKIPPED
            )
            assert mgr._skipped_prompts == 1
        else:
            with pytest.raises(type(error)) as raised:
                _run(mgr.generate_and_push({"prompt": "p", "idx": 0}))
            assert raised.value is error

        assert attempts == 1
        assert len(buf.reserve_calls) == 1
        assert len(buf.remove_calls) == 1
        assert buf.commit_calls == []

    def test_post_write_failure_does_not_regenerate_the_rollout(self):
        class _EnrichmentFailBuffer(_FakeBuffer):
            async def commit(
                self,
                group_id: str,
                record,
                start_weight_version: int,
                end_weight_version: int,
            ):
                await super().commit(
                    group_id,
                    record,
                    start_weight_version,
                    end_weight_version,
                )
                raise PostWriteEnrichmentError("teacher stage failed")

        rollout_calls = 0

        async def _count_rollout(_sample):
            nonlocal rollout_calls
            rollout_calls += 1

        buf = _EnrichmentFailBuffer()
        mgr = _make_manager(
            buf,
            _FakeImpl(on_run=_count_rollout),
            retry_policy=RolloutRetryPolicy(
                max_infra_attempts=3,
                max_data_attempts=3,
                max_gym_row_attempts=1,
            ),
        )

        with pytest.raises(PostWriteEnrichmentError, match="teacher stage failed"):
            _run(mgr.generate_and_push({"prompt": "p"}))

        assert rollout_calls == 1
        assert len(buf.reserve_calls) == 1
        assert len(buf.remove_calls) == 1

    def test_grouped_post_write_failure_does_not_regenerate_the_rollout(self):
        """Rollback failures do not hide the post-write failure classification."""

        class _GroupedEnrichmentFailBuffer(_FakeBuffer):
            async def commit(
                self,
                group_id: str,
                record,
                start_weight_version: int,
                end_weight_version: int,
            ):
                await super().commit(
                    group_id,
                    record,
                    start_weight_version,
                    end_weight_version,
                )
                raise ExceptionGroup(
                    "commit and rollback both failed",
                    [
                        PostWriteEnrichmentError("teacher stage failed"),
                        RuntimeError("rollback failed"),
                    ],
                )

        rollout_calls = 0

        async def _count_rollout(_sample):
            nonlocal rollout_calls
            rollout_calls += 1

        buf = _GroupedEnrichmentFailBuffer()
        mgr = _make_manager(
            buf,
            _FakeImpl(on_run=_count_rollout),
            retry_policy=RolloutRetryPolicy(
                max_infra_attempts=3,
                max_data_attempts=3,
                max_gym_row_attempts=1,
            ),
        )

        with pytest.raises(ExceptionGroup, match="commit and rollback"):
            _run(mgr.generate_and_push({"prompt": "p"}))

        assert rollout_calls == 1
        assert len(buf.reserve_calls) == 1
        assert len(buf.remove_calls) == 1

    def test_explicit_registry_tracks_only_inflight_generation(self):
        registry: dict[str, tuple[asyncio.Task[None], int]] = {}
        buf = _FakeBuffer()

        async def _assert_registered(_sample):
            assert len(registry) == 1
            task, start_version = next(iter(registry.values()))
            assert task is asyncio.current_task()
            assert start_version == 3

        mgr = _make_manager(buf, _FakeImpl(on_run=_assert_registered))
        mgr.set_weight_version(3)

        _run(
            mgr.generate_and_push(
                {"prompt": "p"},
                inflight_registry=registry,
            )
        )

        assert registry == {}

    def test_rollout_failure_removes_reserved_group(self):
        async def _fail_rollout(_sample):
            raise RuntimeError("injected rollout failure")

        registry: dict[str, tuple[asyncio.Task[None], int]] = {}
        buf = _FakeBuffer()
        mgr = _make_manager(buf, _FakeImpl(on_run=_fail_rollout))

        with pytest.raises(RuntimeError, match="injected rollout failure"):
            _run(mgr.generate_and_push({"prompt": "p"}, inflight_registry=registry))

        assert len(buf.reserve_calls) == 1
        assert len(buf.remove_calls) == 1
        assert buf._slots == []
        assert buf.commit_calls == []
        assert registry == {}

    def test_cleanup_failure_does_not_mask_original_exception(self):
        class _RaisingBuffer(_FakeBuffer):
            async def remove_group(self, group_id, *, remove_in_dp=False):
                raise RuntimeError("remove_group cleanup boom")

        class _OriginalError(Exception):
            pass

        async def _raise_original(_sample):
            raise _OriginalError("original rollout failure")

        buf = _RaisingBuffer()
        mgr = _make_manager(buf, _FakeImpl(on_run=_raise_original))

        with pytest.raises(_OriginalError):
            _run(mgr.generate_and_push({"prompt": "p"}))

    def test_reserves_then_runs_then_commits(self):
        events: list[str] = []
        buf = _FakeBuffer()

        async def _track_run(_sample):
            events.append("run")

        impl = _FakeImpl(record="r0", on_run=_track_run)
        mgr = _make_manager(buf, impl)

        # Wrap reserve/commit to log ordering.
        original_reserve = buf.reserve
        original_commit = buf.commit

        def _logged_reserve(**kwargs):
            events.append("reserve")
            return original_reserve(**kwargs)

        async def _logged_commit(*args, **kwargs):
            events.append("commit")
            return await original_commit(*args, **kwargs)

        buf.reserve = _logged_reserve  # type: ignore[method-assign]
        buf.commit = _logged_commit  # type: ignore[method-assign]

        _run(mgr.generate_and_push({"prompt": "p"}))

        assert events == ["reserve", "run", "commit"]
        assert buf.reserve_calls == [0]
        assert len(buf.commit_calls) == 1
        gid, record, start_v, end_v = buf.commit_calls[0]
        assert gid in buf._slots
        assert isinstance(record, PromptGroupRecord)
        assert record.metadata["sentinel"] == "r0"
        assert start_v == 0
        assert end_v == 0
        assert len(mgr.recovery_ledger) == 0
        assert mgr.telemetry_snapshot()["committed_groups"] == 1

    def test_publication_and_recovery_telemetry_are_cumulative(self):
        mgr = _make_manager(_FakeBuffer(), _FakeImpl())

        mgr.record_canonical_publication(42)
        mgr.record_recovery_siblings(reused=3, redispatched=1)

        assert mgr.telemetry_snapshot() == {
            "committed_groups": 1,
            "committed_output_tokens": 42,
            "recovery_siblings_reused": 3,
            "recovery_siblings_rerun": 1,
        }

    @pytest.mark.parametrize(
        ("mean_output_tokens", "expected_output_tokens"),
        [(3.75, 8), (-2.0, 0)],
        ids=["rounded-group-total", "negative-total-clamped"],
    )
    def test_non_capture_commit_estimates_committed_output_tokens(
        self,
        mean_output_tokens: float,
        expected_output_tokens: int,
    ) -> None:
        """The legacy path rounds its per-sample mean and clamps bad totals."""
        completions = [
            Completion(
                message_log=[],
                env_extras=None,
                truncated=False,
                reward=0.0,
            )
            for _ in range(2)
        ]
        record = PromptGroupRecord(
            prompt_idx=0,
            prompt=[],
            extra_env_info=None,
            metadata={},
            completions=completions,
            rollout_metrics={"mean_gen_tokens_per_sample": mean_output_tokens},
        )
        mgr = _make_manager(_FakeBuffer(), _FakeImpl(record=record))

        _run(mgr.generate_and_push({"prompt": "p"}))

        assert (
            mgr.telemetry_snapshot()["committed_output_tokens"]
            == expected_output_tokens
        )

    def test_ledger_hands_ownership_to_canonical_buffer_on_commit(self):
        buf = _FakeBuffer()

        async def _assert_ledger_owns_inflight_prompt(_sample):
            groups = mgr.recovery_ledger.groups()
            assert len(groups) == 1
            assert groups[0].group_id in buf._slots

        mgr = _make_manager(
            buf,
            _FakeImpl(on_run=_assert_ledger_owns_inflight_prompt),
        )
        prompt = {"idx": 0, "message_log": [], "prompt": "p"}
        group_id = _with_cut(
            buf,
            lambda cut: mgr.reserve_prompt_group(
                cut,
                prompt,
                target_step=None,
            ),
        )

        _run(
            mgr.generate_and_push(
                prompt,
                lineage_group_id=group_id,
            )
        )

        assert len(mgr.recovery_ledger) == 0
        assert buf._slots == [group_id]
        assert buf.commit_calls[0][0] == group_id

    def test_reservation_persists_the_resolved_task_source_recovery_policy(self):
        buf = _FakeBuffer()
        mgr = _make_manager(buf, _FakeImpl())
        mgr._rollout_recovery_config = RolloutRecoveryConfig(
            task_source_target_level_overrides={
                "genrm_compare": RecoveryTargetLevel.PROMPT_GROUP
            }
        )
        prompt = {
            "idx": 0,
            "message_log": [],
            "task_name": "nemo_gym",
            "extra_env_info": {"task_source": "genrm_compare"},
        }

        group_id = _with_cut(
            buf,
            lambda cut: mgr.reserve_prompt_group(cut, prompt, target_step=0),
        )
        group = mgr.recovery_ledger.get_group(group_id)

        assert group.task_source == "genrm_compare"
        assert group.recovery_granularity is RecoveryGranularity.PROMPT_GROUP
        assert group.restore_level is RecoveryTargetLevel.PROMPT_GROUP

    def test_recovery_mutation_requires_the_controller_barrier(self):
        mgr = _make_manager(_FakeBuffer(), _FakeImpl())
        mgr._data_plane_checkpoint_barrier = None

        async def mutate() -> None:
            async with mgr._recovery_mutation():
                pass

        with pytest.raises(
            RuntimeError,
            match="must be bound to the SingleController data-plane checkpoint barrier",
        ):
            _run(mutate())

    def test_skipped_tracked_prompt_remains_owned_for_controller_handoff(self):
        async def _fail_rollout(_sample):
            raise RuntimeError("bad prompt")

        buf = _FakeBuffer()
        mgr = _make_manager(
            buf,
            _FakeImpl(on_run=_fail_rollout),
            RolloutRetryPolicy.single_attempt(max_skipped_prompts=1),
        )
        group_id = _with_cut(
            buf,
            lambda cut: mgr.reserve_prompt_group(
                cut,
                {"idx": 7, "message_log": []},
                target_step=7,
            ),
        )

        outcome = _run(
            mgr.generate_and_push(
                {"idx": 7, "message_log": []},
                target_step=7,
                lineage_group_id=group_id,
            )
        )

        assert outcome is RolloutOutcome.SKIPPED
        assert mgr.recovery_ledger.get_group(group_id).target_step == 7

    def test_tracked_dispatch_rejects_changed_generations_per_prompt(self):
        buf = _FakeBuffer()
        mgr = _make_manager(buf, _FakeImpl())
        _with_cut(
            buf,
            lambda cut: mgr.recovery_ledger.reserve_group(
                cut,
                group_id="g0",
                prompt_id="0",
                prompt_payload={"idx": 0, "message_log": []},
                expected_generations=2,
                target_step=0,
                start_weight_version=0,
                task_source=None,
                restore_level=RecoveryTargetLevel.SIBLING,
                admitted=True,
            ),
        )

        with pytest.raises(ValueError, match="expects 2 generation"):
            _run(
                mgr.generate_and_push(
                    {"idx": 0, "message_log": []},
                    target_step=0,
                    lineage_group_id="g0",
                )
            )

    def test_start_weight_version_pinned_at_reserve_time(self):
        """If set_weight_version is called mid-rollout, start != end."""
        buf = _FakeBuffer()

        async def _bump_weight_mid_rollout(_sample):
            # Simulate a sync_weights bump during the rollout.
            mgr.set_weight_version(5)

        impl = _FakeImpl(record="r0", on_run=_bump_weight_mid_rollout)
        mgr = _make_manager(buf, impl)
        mgr.set_weight_version(3)

        _run(mgr.generate_and_push({"prompt": "p"}))

        # reserve happened before run_rollout → captured weight 3.
        assert buf.reserve_calls == [3]
        # commit's start is the same dispatch-time value; end reflects the post-rollout weight.
        _, _, start_v, end_v = buf.commit_calls[0]
        assert start_v == 3
        assert end_v == 5

    def test_no_weight_change_means_start_equals_end(self):
        buf = _FakeBuffer()
        impl = _FakeImpl(record="r0")
        mgr = _make_manager(buf, impl)
        mgr.set_weight_version(7)

        _run(mgr.generate_and_push({"prompt": "p"}))

        _, _, start_v, end_v = buf.commit_calls[0]
        assert start_v == 7
        assert end_v == 7

    def test_concurrent_dispatch_preserves_reserve_order(self):
        """Two concurrent generate_and_push calls must reserve before either commits.

        The contract: reserve order == dispatch order, even if rollouts finish
        out of order. Slot order in the buffer reflects the order reserve was
        called (not the order run_rollout completed).
        """
        buf = _FakeBuffer()

        # First call's rollout blocks until second call has reserved.
        first_reserved = asyncio.Event()
        second_reserved = asyncio.Event()

        async def _first_run(_sample):
            first_reserved.set()
            await second_reserved.wait()

        async def _second_run(_sample):
            # Second is dispatched only after first reserves, so by the time
            # second's reserve fires, slots[0] == first's gid.
            second_reserved.set()

        first_impl = _FakeImpl(record="r0", on_run=_first_run)
        second_impl = _FakeImpl(record="r1", on_run=_second_run)

        first_mgr = _make_manager(buf, first_impl)
        # Share buffer across two managers (mimics two dispatches from one pump).
        # Built through the shared helper so new RolloutManager attributes only have to
        # be added in one place.
        second_mgr = _make_manager(buf, second_impl)

        async def _drive():
            t1 = asyncio.create_task(first_mgr.generate_and_push({"prompt": "p1"}))
            # Wait until first has reserved before kicking off second so the
            # reserve ordering is deterministic.
            await first_reserved.wait()
            t2 = asyncio.create_task(second_mgr.generate_and_push({"prompt": "p2"}))
            await asyncio.gather(t1, t2)

        _run(_drive())

        # Slots in buffer == reserve order.
        first_gid, second_gid = buf._slots
        # Commit recorded both, in either order, but each maps to its own gid.
        commit_gids = [c[0] for c in buf.commit_calls]
        assert set(commit_gids) == {first_gid, second_gid}
        assert buf.reserve_calls == [0, 0]

    def test_requires_tq_buffer(self):
        mgr = _make_manager(_FakeBuffer(), _FakeImpl())
        mgr._tq_buffer = None
        with pytest.raises(AssertionError, match="tq_buffer"):
            _run(mgr.generate_and_push({"prompt": "p"}))

    def test_failed_rollout_aborts_reserved_slot(self):
        """A dispatch that raises must not leave a phantom unready slot."""

        async def _boom(_input_sample):
            raise RuntimeError("rollout exploded")

        buf = _FakeBuffer()
        mgr = _make_manager(buf, _FakeImpl(on_run=_boom))

        with pytest.raises(RuntimeError, match="rollout exploded"):
            _run(mgr.generate_and_push({"prompt": "p"}))

        assert len(buf.reserve_calls) == 1
        assert buf.commit_calls == []
        assert len(buf.remove_calls) == 1
        assert buf._slots == []  # the reserved slot was dropped

    def test_failed_commit_aborts_reserved_slot(self):
        """Commit failures (e.g. evicted slot) also abort the reservation."""

        class _CommitBoomBuffer(_FakeBuffer):
            async def commit(
                self, group_id, record, start_weight_version, end_weight_version
            ):
                raise ValueError("no live slot")

        buf = _CommitBoomBuffer()
        mgr = _make_manager(buf, _FakeImpl())

        with pytest.raises(ValueError, match="no live slot"):
            _run(mgr.generate_and_push({"prompt": "p"}))
        assert len(buf.remove_calls) == 1


# ---------------------------------------------------------------------------
# Tests for RolloutManager
# ---------------------------------------------------------------------------


def test_rollout_manager_raises_without_impl_params():
    """RolloutManager raises AssertionError when required params are missing."""
    common = {
        "tokenizer": None,
        "task_to_env": {},
        "num_generations_per_prompt": 1,
        "max_seq_len": 1,
        "rollout_recovery_config": RolloutRecoveryConfig(),
    }

    with pytest.raises(AssertionError, match="num_generations_per_prompt must be >= 1"):
        updated_common = common.copy()
        updated_common["num_generations_per_prompt"] = 0
        RolloutManager(**updated_common, use_nemo_gym=False)

    with pytest.raises(AssertionError, match="policy_generation is required"):
        RolloutManager(**common, use_nemo_gym=False)

    with pytest.raises(AssertionError, match="generation_config is required"):
        RolloutManager(**common, use_nemo_gym=True)


def test_rollout_manager_forwards_mask_env_flagged_samples():
    """env.should_mask_flagged_samples reaches the NeMo-Gym impl through RolloutManager."""
    common = {
        "tokenizer": None,
        "task_to_env": {},
        "num_generations_per_prompt": 1,
        "max_seq_len": 1,
        "rollout_recovery_config": RolloutRecoveryConfig(),
        "generation_config": {
            "stop_strings": None,
            "stop_token_ids": None,
            "top_k": None,
        },
        "use_nemo_gym": True,
    }

    assert RolloutManager(**common)._impl._mask_env_flagged_samples is True
    manager = RolloutManager(**common, mask_env_flagged_samples=False)
    assert manager._impl._mask_env_flagged_samples is False
    reward_penalty_config = {"penalize_empty_final_answer": True}
    manager = RolloutManager(**common, reward_penalty_config=reward_penalty_config)
    assert manager._impl._reward_penalty_config is reward_penalty_config
    # grpo.masked_reward_policy=exclude_infra: token-capture finalization reads
    # the kinds from the manager itself (generate_for_finalization).
    assert RolloutManager(**common)._policy_failure_kinds is None
    kinds = frozenset({"agent_timeout"})
    manager = RolloutManager(**common, policy_failure_kinds=kinds)
    assert manager._policy_failure_kinds == kinds


@pytest.mark.parametrize("use_nemo_gym", [False, True], ids=["native", "nemo_gym"])
def test_rollout_manager_hands_its_deadline_registry_to_the_impl(use_nemo_gym):
    """The controller suspends deadlines through the manager, so the impl must arm
    its request deadlines on the manager's own registry rather than a private one."""
    manager = RolloutManager(
        tokenizer=None,
        task_to_env={},
        num_generations_per_prompt=1,
        max_seq_len=1,
        rollout_recovery_config=RolloutRecoveryConfig(),
        policy_generation=object(),
        generation_config={"stop_strings": None, "stop_token_ids": None, "top_k": None},
        use_nemo_gym=use_nemo_gym,
    )

    assert manager._impl._deadline_registry is manager._request_deadlines


def test_rollout_manager_forwards_log_full_result_tables():
    common = {
        "tokenizer": None,
        "task_to_env": {},
        "num_generations_per_prompt": 1,
        "max_seq_len": 1,
        "rollout_recovery_config": RolloutRecoveryConfig(),
        "generation_config": {
            "stop_strings": None,
            "stop_token_ids": None,
            "top_k": None,
        },
        "use_nemo_gym": True,
    }

    assert RolloutManager(**common)._impl._log_full_result_tables is False
    manager = RolloutManager(**common, log_full_result_tables=True)
    assert manager._impl._log_full_result_tables is True


def test_rollout_manager_forwards_mask_sample_rules():
    common = {
        "tokenizer": None,
        "task_to_env": {},
        "num_generations_per_prompt": 1,
        "max_seq_len": 1,
        "rollout_recovery_config": RolloutRecoveryConfig(),
        "generation_config": {
            "stop_strings": None,
            "stop_token_ids": None,
            "top_k": None,
        },
        "use_nemo_gym": True,
    }
    rules = parse_mask_sample_rules(
        {"mask_sample_rules": [{"field": "evaluation_completed", "equals": False}]}
    )

    assert RolloutManager(**common)._impl._mask_sample_rules == ()
    manager = RolloutManager(**common, mask_sample_rules=rules)
    assert manager._impl._mask_sample_rules == rules
    # The controller drains the step totals through the manager.
    manager._impl._results_to_completions(
        [{"message_log": [], "full_result": {"reward": 1.0}}], record_rule_hits=True
    )
    assert manager.pop_mask_rule_metrics()["mask_rules/rollouts_seen"] == 1.0
    assert manager.pop_mask_rule_metrics() == {}


@pytest.mark.parametrize(
    "backend,accepted",
    [("vllm", True), ("trtllm", True), ("megatron", False)],
)
def test_nemo_gym_rollout_accepts_top_k_for_supported_backends(backend, accepted):
    """NeMo-Gym requests leave top_k unset; only NeMo-RL's vLLM and TRT-LLM servers pin it."""
    kwargs = {
        "tokenizer": None,
        "task_to_env": {},
        "num_generations_per_prompt": 1,
        "max_seq_len": 1,
        "rollout_recovery_config": RolloutRecoveryConfig(),
        "generation_config": {
            "stop_strings": None,
            "stop_token_ids": None,
            "top_k": 20,
            "backend": backend,
        },
        "use_nemo_gym": True,
    }
    if accepted:
        RolloutManager(**kwargs)
    else:
        with pytest.raises(AssertionError, match="top_k"):
            RolloutManager(**kwargs)


def _nemo_gym_impl(
    mask_env_flagged_samples,
    reward_penalty_config=None,
    *,
    log_full_result_tables=False,
    mask_sample_rules=(),
):
    return AsyncNemoGymRolloutImpl(
        tokenizer=None,
        task_to_env={},
        num_generations_per_prompt=1,
        max_seq_len=100,
        max_rollout_turns=1,
        generation_config={
            "temperature": 1.0,
            "top_p": 1.0,
            "max_new_tokens": 100,
            "stop_strings": None,
            "stop_token_ids": None,
            "top_k": None,
        },
        mask_env_flagged_samples=mask_env_flagged_samples,
        mask_sample_rules=mask_sample_rules,
        log_full_result_tables=log_full_result_tables,
        reward_penalty_config=reward_penalty_config,
    )


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        (
            {
                "task_source": "shared_resources_server",
                "agent_ref": {"name": "resolved_agent"},
            },
            "resolved_agent",
        ),
        (
            {"task_source": "shared_resources_server"},
            "task-source:shared_resources_server",
        ),
        ({"agent_ref": {"name": "legacy_agent"}}, "legacy_agent"),
        (
            {"task_id": {"taskset": "usersim:train"}, "task_input": {}},
            "usersim:train",
        ),
        ({"attribution_key": "usersim:train"}, "usersim:train"),
        ({}, "nemo_gym"),
    ],
)
def test_nemo_gym_metric_namespace_supports_task_source_only_rows(
    row: dict, expected: str
) -> None:
    assert _nemo_gym_metric_namespace(row) == expected


def _mask_gate_result():
    return {
        "message_log": [
            {
                "role": "assistant",
                "token_ids": [1, 2],
                "generation_logprobs": [0.0, 0.0],
            }
        ],
        "full_result": {
            "reward": 1.0,
            # Both forms of the env mask flag: the verify response's
            # first-class field and the older instance_config mapping.
            "mask_sample": True,
            "instance_config": {"mask_sample": True, "other_key": "kept"},
        },
    }


def test_result_to_completion_keeps_mask_flag_when_gate_on():
    completion = _nemo_gym_impl(True)._results_to_completions([_mask_gate_result()])[0][
        0
    ]
    assert completion.env_extras["mask_sample"] is True
    assert completion.env_extras["instance_config"]["mask_sample"] is True


def test_result_to_completion_drops_mask_flag_when_gate_off():
    completion = _nemo_gym_impl(False)._results_to_completions([_mask_gate_result()])[
        0
    ][0]
    assert "mask_sample" not in completion.env_extras
    assert "mask_sample" not in completion.env_extras["instance_config"]
    assert completion.env_extras["instance_config"]["other_key"] == "kept"


def _component_result(reward, reward_components=None):
    result = _mask_gate_result()
    result["full_result"] = {"reward": reward}
    if reward_components is not None:
        result["full_result"]["reward_components"] = reward_components
    return result


def test_results_to_completions_carries_gym_reward_components():
    completions, _, _ = _nemo_gym_impl(True)._results_to_completions(
        [
            _component_result(3.0, {"correctness": 1.0, "format": 2.0}),
            _component_result(0.0),
        ]
    )
    assert completions[0].reward_components == {
        "reward/correctness": 1.0,
        "reward/format": 2.0,
    }
    assert completions[1].reward_components == {
        "reward/correctness": 0.0,
        "reward/format": 0.0,
    }


def test_results_to_completions_leaves_single_reward_components_unset():
    completions, _, _ = _nemo_gym_impl(True)._results_to_completions(
        [_component_result(1.0)]
    )
    assert completions[0].reward_components is None


def test_results_to_completions_preserves_mcqa_scalar_and_named_scores():
    completions, _, _ = _nemo_gym_impl(True)._results_to_completions(
        [_component_result(1.0, {"strict_boxed": 1.0, "normalized": 1.0})]
    )
    assert completions[0].reward == 1.0
    assert completions[0].reward_components == {
        "reward/strict_boxed": 1.0,
        "reward/normalized": 1.0,
    }


def test_gate_off_keeps_the_mask_flag_in_the_per_agent_metrics():
    """Dropping the flag from the completions must not drop it from the metrics:
    the gate-off mode exists for flags too coarse to honor, which is when the
    flagged rate is worth watching. The metrics read the results the caller
    still holds, not the completions."""
    impl = _nemo_gym_impl(False)
    result = _mask_gate_result()
    completions, _, _ = impl._results_to_completions([result])
    assert "mask_sample" not in completions[0].env_extras
    # The caller's result is untouched by the gate.
    assert result["full_result"]["mask_sample"] is True

    metrics = impl._compute_rollout_metrics(
        completions, "agent", full_results=[result["full_result"]]
    )
    assert metrics["agent/mask_sample/mean"] == 1.0


def test_mask_sample_rules_survive_gate_and_count_group_hits_once():
    """Rules apply after the env-flag gate, and only the group conversion records hits."""
    rules = parse_mask_sample_rules(
        {
            "mask_sample_rules": [
                {
                    "name": "eval_incomplete",
                    "field": "evaluation_completed",
                    "equals": False,
                }
            ]
        }
    )
    # Gate off: the environment's own mask_sample flags are dropped.
    impl = _nemo_gym_impl(False, mask_sample_rules=rules)
    flagged, clean = _mask_gate_result(), _mask_gate_result()
    flagged["full_result"]["evaluation_completed"] = False
    clean["full_result"]["evaluation_completed"] = True

    # The streamed per-row conversion masks the row but records nothing.
    (row,), _, _ = impl._results_to_completions([flagged])
    assert row.env_extras["instance_config"]["mask_sample"] is True
    assert impl.pop_mask_rule_metrics() == {}

    completions, _, _ = impl._results_to_completions(
        [flagged, clean], record_rule_hits=True
    )
    assert completions[0].env_extras["instance_config"]["mask_sample"] is True
    assert "mask_sample" not in completions[1].env_extras["instance_config"]
    metrics = impl.pop_mask_rule_metrics()
    assert metrics["mask_rules/rollouts_seen"] == 2.0
    assert metrics["mask_rules/eval_incomplete_count"] == 1.0
    assert impl.pop_mask_rule_metrics() == {}


def test_run_rollouts_records_rule_hits_for_the_step_and_only_rates_per_group():
    """The group path feeds pop_mask_rule_metrics; reward_mean is a step metric only."""
    from nemo_rl.utils.timer import Timer

    rules = parse_mask_sample_rules(
        {
            "mask_sample_rules": [
                {
                    "name": "eval_incomplete",
                    "field": "evaluation_completed",
                    "equals": False,
                }
            ]
        }
    )

    class Remote:
        def options(self, **kwargs):
            return self

        def remote(self, pending, *args, **kwargs):
            async def value(row):
                index = row["_rowidx"]
                result = _mask_gate_result()
                result["input_message_log"] = [{"role": "user", "token_ids": [9]}]
                # Row 0 matches the rule.
                result["full_result"]["evaluation_completed"] = index == 1
                result["full_result"]["reward"] = 0.25 if index == 0 else 1.0
                return index, {"name": "agent"}, result, None

            async def stream():
                for row in pending:
                    yield value(row)

            return stream()

    impl = _nemo_gym_impl(False, mask_sample_rules=rules)
    impl._num_generations_per_prompt = 2
    impl._task_to_env = {"nemo_gym": SimpleNamespace(run_rollouts=Remote())}
    inputs = [{"_rowidx": i, "agent_ref": {"name": "agent"}} for i in range(2)]
    _, _, metrics = _run(impl._run_rollouts(inputs, Timer(), "test"))

    assert metrics["mask_rules/eval_incomplete_rate"] == 0.5
    assert "mask_rules/eval_incomplete_reward_mean" not in metrics
    assert impl.pop_mask_rule_metrics() == {
        "mask_rules/rollouts_seen": 2.0,
        "mask_rules/eval_incomplete_count": 1.0,
        "mask_rules/eval_incomplete_frac": 0.5,
        "mask_rules/eval_incomplete_reward_mean": 0.25,
        "mask_rules/any_count": 1.0,
        "mask_rules/any_frac": 0.5,
    }


def _mask_gate_receipt_result():
    return {
        "message_log": [],
        "receipt": {"capture_key": "r0", "manifest": []},
        "scored_text_checks": (False, True),
        "rollout_id": "r0",
        "full_result": {
            "reward": 1.0,
            # Both forms, as in _mask_gate_result, so the receipt branch's
            # handling of the first-class field is observed too.
            "mask_sample": True,
            "instance_config": {"mask_sample": True, "other_key": "kept"},
        },
    }


def test_receipt_completion_carries_gym_reward_components():
    result = _mask_gate_receipt_result()
    result["full_result"]["reward"] = 1.5
    result["full_result"]["reward_components"] = {"correctness": 1.0, "format": 0.5}
    completion = _nemo_gym_impl(True)._results_to_completions([result])[0][0]
    assert completion.reward == 1.5
    assert completion.reward_components == {
        "reward/correctness": 1.0,
        "reward/format": 0.5,
    }


def test_forest_receipt_completion_skips_gym_reward_components():
    from nemo_rl.experience.rollout_reassembler import (
        ActionOutputFlags,
        RolloutSelection,
    )

    result = _mask_gate_receipt_result()
    result["full_result"]["reward"] = 1.5
    result["full_result"]["reward_components"] = {"correctness": 1.0, "format": 0.5}
    result["logical_selection"] = RolloutSelection(
        response_ids=("resp-0",),
        action_flags=(ActionOutputFlags(False, False),),
    )
    impl = _nemo_gym_impl(True)
    impl._forest_training = True
    completion = impl._results_to_completions([result])[0][0]
    assert completion.reward == 1.5
    assert completion.reward_components is None


@pytest.mark.parametrize(("reward", "expected"), [(0.25, 0.25), (None, 0.0)])
def test_receipt_completion_keeps_independent_scalar_and_components(reward, expected):
    result = _mask_gate_receipt_result()
    result["full_result"]["reward"] = reward
    result["full_result"]["reward_components"] = {"correctness": 1.0, "format": 0.5}
    completion = _nemo_gym_impl(True)._results_to_completions([result])[0][0]
    assert completion.reward == expected
    assert completion.reward_components == {
        "reward/correctness": 1.0,
        "reward/format": 0.5,
    }


def test_receipt_completion_keeps_mask_flag_when_gate_on():
    completion = _nemo_gym_impl(True)._results_to_completions(
        [_mask_gate_receipt_result()]
    )[0][0]
    assert completion.env_extras["mask_sample"] is True
    assert completion.env_extras["instance_config"]["mask_sample"] is True
    assert completion.truncated is False


def test_receipt_completion_drops_mask_flag_when_gate_off():
    completion = _nemo_gym_impl(False)._results_to_completions(
        [_mask_gate_receipt_result()]
    )[0][0]
    assert "mask_sample" not in completion.env_extras
    assert "mask_sample" not in completion.env_extras["instance_config"]
    assert completion.env_extras["instance_config"]["other_key"] == "kept"


@pytest.mark.parametrize(
    ("response", "expected_truncated"),
    [
        pytest.param(
            {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
            },
            True,
            id="length_incomplete",
        ),
        pytest.param(
            {"status": "completed", "incomplete_details": None},
            False,
            id="completed",
        ),
    ],
)
def test_result_to_completion_truncated_on_length_incomplete_response(
    response, expected_truncated
):
    result = _mask_gate_result()
    result["full_result"]["response"] = response
    completion = _nemo_gym_impl(True)._results_to_completions([result])[0][0]
    # Two tokens, far below max_seq_len: only the length cut marks truncation.
    assert completion.truncated is expected_truncated


@pytest.mark.parametrize("with_episode_end", [False, True])
@pytest.mark.parametrize("log_full_result_tables", [False, True])
@pytest.mark.parametrize("materialized", [False, True])
def test_streamed_receipt_callback_uses_current_completion_conversion(
    log_full_result_tables,
    materialized,
    with_episode_end,
):
    attribution_key = "usersim:train" if materialized else "resolved-agent"
    agent_ref = None if materialized else {"name": "resolved-agent"}
    gym_result = {**_mask_gate_receipt_result(), "attribution_key": attribution_key}
    if with_episode_end:
        gym_result["full_result"]["episode_end_forced_fail"] = 1.0

    class _RunRolloutsRemote:
        def options(self, *, num_returns):
            assert num_returns == "streaming"
            return self

        def remote(self, pending, timer_prefix, per_prompt=False):
            del pending, timer_prefix, per_prompt

            async def result_ref():
                return (
                    0,
                    agent_ref,
                    gym_result,
                    None,
                )

            async def stream():
                yield result_ref()

            return stream()

    impl = _nemo_gym_impl(False, log_full_result_tables=log_full_result_tables)
    env = type("_Environment", (), {"run_rollouts": _RunRolloutsRemote()})()
    results = [None]
    shaping = [None]
    streamed = []
    pending_row = {"_rowidx": 0}
    if materialized:
        pending_row.update(task_id={"taskset": "usersim:train"}, task_input={})

    async def on_completion(generation_index, completion):
        streamed.append((generation_index, completion))

    _run(
        impl._stream_rows(
            env,
            [pending_row],
            results,
            shaping,
            1,
            "timing/test",
            on_completion=on_completion,
        )
    )

    assert len(streamed) == 1
    generation_index, completion = streamed[0]
    assert generation_index == 0
    assert completion.env_extras["ng_rollout_id"] == "r0"
    assert completion.env_extras["attribution_key"] == attribution_key
    assert pending_row["attribution_key"] == attribution_key
    if materialized:
        assert "agent_ref" not in completion.env_extras
        assert "agent_ref" not in pending_row
    else:
        assert completion.env_extras["agent_ref"] == agent_ref
    assert "mask_sample" not in completion.env_extras["instance_config"]
    context = completion.env_extras["ng_reward_log_context"]
    assert context.agent_name == attribution_key
    if log_full_result_tables:
        logged = json.loads(context.full_result_json)
        assert "reward" not in logged
        assert ("episode_end_forced_fail" in logged) is with_episode_end
    elif with_episode_end:
        assert json.loads(context.full_result_json) == {"episode_end_forced_fail": 1.0}
    else:
        assert context.full_result_json is None


@pytest.mark.nemo_gym
def test_osworld_episode_end_metrics_survive_without_full_result_tables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Import the pinned component only in the Gym lane; no desktop is started.
    monkeypatch.syspath_prepend(str(GYM_ROOT))
    from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
    from responses_api_agents.osworld_agent.app import (
        OSWorldRunRequest,
        _build_response,
    )
    from responses_api_agents.osworld_agent.client import EPISODE_END_KINDS

    agent_ref = {"name": "osworld_nano_omni_agent"}
    request = OSWorldRunRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        verifier_metadata={"task_id": "task-1"},
    )
    episode_ends = (*EPISODE_END_KINDS, None)
    full_results = [
        _build_response(
            request,
            {"reward": 0.0, "mask_sample": False, "episode_end": episode_end},
            "test-policy",
            1.0,
            0.9,
        ).model_dump(mode="json")
        for episode_end in episode_ends
    ]

    async def stream() -> AsyncIterator[asyncio.Future]:
        for index, full_result in enumerate(full_results):
            rollout_id = f"rollout-{index}"
            result = {
                **_mask_gate_receipt_result(),
                "rollout_id": rollout_id,
                "receipt": {"capture_key": rollout_id, "manifest": []},
                "full_result": full_result,
            }
            ref = asyncio.get_running_loop().create_future()
            ref.set_result((index, agent_ref, result, None))
            yield ref

    run_rollouts = Mock()
    run_rollouts.options.return_value.remote.return_value = stream()
    env = SimpleNamespace(run_rollouts=run_rollouts)
    count = len(full_results)
    results = [None] * count
    impl = _nemo_gym_impl(False, log_full_result_tables=False)
    _run(
        impl._stream_rows(
            env,
            [{"_rowidx": index} for index in range(count)],
            results,
            [None] * count,
            count,
            "timing/test",
        )
    )

    observations = []
    for index, (result, episode_end) in enumerate(
        zip(results, episode_ends, strict=True)
    ):
        context = result["reward_log_context"]
        if episode_end is None:
            assert context.full_result_json is None
        else:
            assert json.loads(context.full_result_json) == {
                f"episode_end_{kind}": float(kind == episode_end)
                for kind in EPISODE_END_KINDS
            }
        observations.append(
            FinalizedReward(
                sample_id=f"sample-{index}",
                rollout_id=result["rollout_id"],
                reward=result["full_result"]["reward"],
                log_context=context,
            )
        )
    metrics = aggregate_capture_reward_metrics({}, observations)
    assert metrics["finalize/reward_count"] == count
    for kind in EPISODE_END_KINDS:
        assert metrics[f"{agent_ref['name']}/episode_end_{kind}"] == pytest.approx(
            1 / len(EPISODE_END_KINDS)
        )


def test_streamed_receipt_names_a_mixed_taskset_reward_by_harness():
    class _RunRolloutsRemote:
        def options(self, *, num_returns):
            assert num_returns == "streaming"
            return self

        def remote(self, pending, timer_prefix, per_prompt=False):
            del pending, timer_prefix, per_prompt

            async def result_ref():
                result = _mask_gate_receipt_result()
                result["full_result"]["_ng_harness"] = "pi_agent"
                return (0, None, {**result, "attribution_key": "swe"}, None)

            async def stream():
                yield result_ref()

            return stream()

    impl = _nemo_gym_impl(False)
    env = type("_Environment", (), {"run_rollouts": _RunRolloutsRemote()})()
    streamed = []
    pending_row = {"_rowidx": 0, "task_id": {"taskset": "swe"}, "task_input": {}}

    async def on_completion(generation_index, completion):
        streamed.append(completion)

    _run(
        impl._stream_rows(
            env,
            [pending_row],
            [None],
            [None],
            1,
            "timing/test",
            on_completion=on_completion,
        )
    )

    (completion,) = streamed
    # The finalizer names reward metrics after this context, per harness;
    # attribution stays the taskset.
    assert completion.env_extras["ng_reward_log_context"].agent_name == ("swe/pi_agent")
    assert completion.env_extras["attribution_key"] == "swe"


class _PiGroupGym:
    """A Gym actor stand-in whose rows all ran on Pi."""

    def options(self, **kwargs):
        return self

    def remote(self, pending, *args, **kwargs):
        async def value(row):
            result = _mask_gate_result()
            result["input_message_log"] = [{"role": "user", "token_ids": [9]}]
            result["full_result"]["_ng_harness"] = "pi_agent"
            return row["_rowidx"], None, {**result, "attribution_key": "swe"}, None

        async def stream():
            for row in pending:
                yield value(row)

        return stream()


def _run_one_pi_group(env):
    from nemo_rl.utils.timer import Timer

    impl = _nemo_gym_impl(True)
    impl._num_generations_per_prompt = 2
    impl._task_to_env = {"nemo_gym": env}
    inputs = [
        {"_rowidx": i, "task_id": {"taskset": "swe", "task_id": "1"}, "task_input": {}}
        for i in range(2)
    ]
    _, _, metrics = _run(impl._run_rollouts(inputs, Timer(), "test"))
    return metrics


def test_group_rollout_metrics_are_named_by_the_groups_harness():
    metrics = _run_one_pi_group(SimpleNamespace(run_rollouts=_PiGroupGym()))

    # One group runs on one harness, so its metrics are named by that harness.
    assert metrics["swe/pi_agent/reward/mean"] == pytest.approx(1.0)
    assert "swe/reward/mean" not in metrics
    assert metrics["swe/pi_agent/num_groups"] == 1


def test_group_counts_zero_for_the_tasksets_other_harnesses():
    env = NemoGymShardSet(
        handles={"only": [SimpleNamespace(run_rollouts=_PiGroupGym())]},
        multi_harness=_SWE_ROUTES,
    )

    metrics = _run_one_pi_group(env)

    assert metrics["swe/pi_agent/num_groups"] == 1
    assert metrics["swe/opencode_agent/num_groups"] == 0


_SWE_ROUTES = MultiHarnessRoutes(
    candidates=(
        (
            "swe",
            (
                ("opencode_agent", "swe_opencode", 1.0),
                ("pi_agent", "swe_pi", 1.0),
            ),
        ),
    )
)


def _swe_impl(routes):
    impl = _nemo_gym_impl(True)
    impl._task_to_env = {
        "nemo_gym": NemoGymShardSet(handles={"only": [Mock()]}, multi_harness=routes)
    }
    return impl


def _swe_sample():
    return {
        "extra_env_info": {
            "task_id": {"taskset": "swe", "task_id": "1"},
            "task_input": {},
        }
    }


def _restored_group(*recorded):
    """Group g-17: finished rows that recorded these names, then one unfinished row."""
    finished = [
        SimpleNamespace(
            current_attempt=SimpleNamespace(
                status=RolloutAttemptStatus.SEALED,
                reward_log_context=None
                if name is None
                else RewardLogContext(name, None),
            )
        )
        for name in recorded
    ]
    unfinished = SimpleNamespace(
        current_attempt=SimpleNamespace(
            status=RolloutAttemptStatus.DISPATCHED, reward_log_context=None
        )
    )
    return SimpleNamespace(group_id="g-17", siblings=[*finished, unfinished])


def _check_restored_group(routes, *recorded):
    """Run the resume check on group g-17 whose finished rows recorded these names."""
    RolloutManager._require_unchanged_harness(
        SimpleNamespace(_impl=_swe_impl(routes)),
        _swe_sample(),
        _restored_group(*recorded),
    )


def test_restored_group_continues_on_the_harness_its_rows_recorded():
    harness = _SWE_ROUTES.select("swe", "g-17").harness
    _check_restored_group(_SWE_ROUTES, f"swe/{harness}", f"swe/{harness}")
    # Single-harness tasksets, including ledgers that recorded no context.
    _check_restored_group(None, "swe", None)


def test_restored_group_that_would_change_harness_stops_the_run():
    harness = _SWE_ROUTES.select("swe", "g-17").harness
    other = "pi_agent" if harness == "opencode_agent" else "opencode_agent"
    for routes, recorded in (
        (_SWE_ROUTES, f"swe/{other}"),  # edited weights or routes
        (_SWE_ROUTES, "swe"),  # taskset moved into multi_harness
        (None, f"swe/{harness}"),  # taskset moved out of multi_harness
        (_SWE_ROUTES, None),  # nothing recorded to verify against
    ):
        with pytest.raises(RestoredHarnessChanged, match="'g-17'"):
            _check_restored_group(routes, recorded)


def test_harness_change_stops_a_restored_group_before_any_state_changes():
    harness = _SWE_ROUTES.select("swe", "g-17").harness
    other = "pi_agent" if harness == "opencode_agent" else "opencode_agent"
    manager = object.__new__(RolloutManager)
    manager._impl = _swe_impl(_SWE_ROUTES)
    manager._recovery_ledger = Mock()
    manager._recovery_ledger.get_group.return_value = _restored_group(f"swe/{other}")
    manager._recovery_mutation = Mock()
    manager._tq_buffer = Mock()

    with pytest.raises(RestoredHarnessChanged, match="'g-17'"):
        _run(
            manager._generate_for_finalization_attempt(
                _swe_sample(), recovery_group_id="g-17", inflight_registry=None
            )
        )
    # Raised before the ledger is rewritten or buffer slots are reserved.
    manager._recovery_mutation.assert_not_called()
    manager._tq_buffer.reserve.assert_not_called()


def test_harness_change_on_resume_is_not_retried():
    manager = SimpleNamespace(
        _tq_buffer=object(),
        _forest_training=False,
        _num_generations_per_prompt=2,
        _recovery_ledger=SimpleNamespace(
            get_group=lambda _: SimpleNamespace(
                phase=PromptGroupPhase.ADMITTED, expected_generations=2
            )
        ),
        _retry_policy=RolloutRetryPolicy(
            max_infra_attempts=3, max_data_attempts=3, max_gym_row_attempts=1
        ),
        _generate_for_finalization_attempt=AsyncMock(
            side_effect=RestoredHarnessChanged("moved")
        ),
    )

    with pytest.raises(RestoredHarnessChanged):
        _run(
            RolloutManager.generate_for_finalization(
                manager, {"idx": 0}, lineage_group_id="g-17"
            )
        )

    assert manager._generate_for_finalization_attempt.await_count == 1


_REWEIGHTED_SWE_ROUTES = MultiHarnessRoutes(
    candidates=(
        (
            "swe",
            (
                ("opencode_agent", "swe_opencode", 1.0),
                ("pi_agent", "swe_pi", 3.0),
            ),
        ),
    )
)


def test_resume_requires_the_routes_the_checkpoint_saved():
    manager = object.__new__(RolloutManager)
    saved = _SWE_ROUTES.to_state()
    manager._impl = _swe_impl(_SWE_ROUTES)
    manager.require_unchanged_multi_harness(saved)

    replaced = MultiHarnessRoutes(
        candidates=(
            (
                "swe",
                (
                    ("opencode_agent", "swe_opencode_v2", 1.0),
                    ("pi_agent", "swe_pi", 1.0),
                ),
            ),
        )
    )
    for current, checkpoint in (
        (_REWEIGHTED_SWE_ROUTES, saved),  # weights changed
        (replaced, saved),  # a server replaced by another running the same agent
        (_SWE_ROUTES, None),  # multi_harness added
        (None, saved),  # multi_harness removed
    ):
        manager._impl = _swe_impl(current)
        with pytest.raises(RestoredHarnessChanged, match="multi_harness differs"):
            manager.require_unchanged_multi_harness(checkpoint)

    # A run without multi_harness resumes a checkpoint saved without it.
    manager._impl = _swe_impl(None)
    manager.require_unchanged_multi_harness(None)


def test_changed_routes_stop_restore_before_any_group_is_restored(
    tmp_path, monkeypatch
):
    from nemo_rl.algorithms.rollout_checkpointing import restore as restore_mod

    # A group whose generations were all mid-episode passes the per-group check.
    _check_restored_group(_REWEIGHTED_SWE_ROUTES)
    manager = object.__new__(RolloutManager)
    manager._impl = _swe_impl(_REWEIGHTED_SWE_ROUTES)
    manager._recovery_ledger = Mock()
    restorer = object.__new__(restore_mod.RolloutRestorer)
    restorer._resume = SimpleNamespace(
        path=str(tmp_path),
        data_plane_metadata={"rollout_recovery_payload_sha256": "sha"},
    )
    restorer._rollout_manager = manager
    restorer._master_config = None
    restorer._groups_to_regenerate = []
    restorer._data_plane_checkpoint_barrier = Mock()
    restorer._validate_forest_checkpoint_metadata = lambda: None

    async def read_sidecar(*args, **kwargs):
        return SimpleNamespace(multi_harness_routes=_SWE_ROUTES.to_state())

    monkeypatch.setattr(restore_mod, "read_recovery_sidecar", read_sidecar)

    with pytest.raises(RestoredHarnessChanged, match="multi_harness differs"):
        _run(restorer._restore_recovery_ledger(restored_replay_groups=0))
    # Refused before the ledger is touched, so no group is restored.
    restorer._data_plane_checkpoint_barrier.mutation.assert_not_called()
    manager._recovery_ledger.load_state_dict.assert_not_called()


@pytest.mark.parametrize("log_full_result_tables", [False, True])
def test_nemo_gym_full_result_tables_are_opt_in(log_full_result_tables):
    impl = _nemo_gym_impl(True, log_full_result_tables=log_full_result_tables)
    completion = Completion(
        message_log=[
            {"role": "user", "token_ids": [1]},
            {"role": "assistant", "token_ids": [2, 3]},
        ],
        env_extras={"reward": 1.0, "payload": "large"},
        truncated=False,
        reward=1.0,
    )

    metrics = impl._compute_rollout_metrics([completion], "agent")

    assert ("agent/full_result" in metrics) is log_full_result_tables


def test_stream_closures_release_completed_receipts_without_cyclic_gc() -> None:
    class WeakResult(dict):
        pass

    references: list[weakref.ReferenceType[WeakResult]] = []

    class RunRollouts:
        def options(self, **kwargs):
            return self

        def remote(self, *args, **kwargs):
            async def result_ref():
                result = WeakResult(_mask_gate_receipt_result())
                references.append(weakref.ref(result))
                return 0, {"name": "agent"}, result, None

            async def stream():
                yield result_ref()

            return stream()

    async def exercise() -> None:
        await _nemo_gym_impl(True)._stream_rows(
            SimpleNamespace(run_rollouts=RunRollouts()),
            [{"_rowidx": 0}],
            [None],
            [None],
            1,
            "test",
        )

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        _run(exercise())
        assert len(references) == 1
        assert references[0]() is None
    finally:
        if was_enabled:
            gc.enable()


def _assert_stream_rows_frees_received_result(stream_tail, run_stream) -> None:
    """Land row 0, end the group through ``stream_tail``, and check row 0 is freed."""

    class WeakResult(dict):
        pass

    references: list[weakref.ReferenceType[WeakResult]] = []

    class RunRollouts:
        def options(self, **kwargs):
            return self

        def remote(self, *args, **kwargs):
            async def result_ref():
                result = WeakResult(_mask_gate_receipt_result())
                references.append(weakref.ref(result))
                return 0, {"name": "agent"}, result, None

            async def stream():
                yield result_ref()
                async for item_ref in stream_tail():
                    yield item_ref

            return stream()

    async def exercise() -> None:
        await run_stream(
            _nemo_gym_impl(True)._stream_rows(
                SimpleNamespace(run_rollouts=RunRollouts()),
                [{"_rowidx": 0}, {"_rowidx": 1}],
                [None, None],
                [None, None],
                2,
                "test",
            )
        )

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        _run(exercise())
        assert len(references) == 1
        assert references[0]() is None
    finally:
        if was_enabled:
            gc.enable()


def test_stream_rows_deadline_releases_received_results_without_cyclic_gc() -> None:
    async def hang():
        await asyncio.Event().wait()
        yield

    async def run_stream(stream_rows) -> None:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(stream_rows, timeout=0.1)

    _assert_stream_rows_frees_received_result(hang, run_stream)


def test_stream_rows_failed_stream_releases_received_results_without_cyclic_gc() -> (
    None
):
    async def broken():
        raise RuntimeError("stream broke")
        yield

    async def run_stream(stream_rows) -> None:
        with pytest.raises(RuntimeError, match="stream broke"):
            await stream_rows

    _assert_stream_rows_frees_received_result(broken, run_stream)


def test_stream_rows_deferred_row_failure_releases_received_results_without_cyclic_gc() -> (
    None
):
    async def infra_failure():
        async def failure_ref():
            # Built here so the test holds no reference to the raised error.
            return GymRowFailure(rowidx=1, error=ConnectionError("gym down"))

        yield failure_ref()

    async def run_stream(stream_rows) -> None:
        with pytest.raises(ConnectionError, match="gym down"):
            await stream_rows

    _assert_stream_rows_frees_received_result(infra_failure, run_stream)


def test_nemo_gym_rollout_metrics_include_per_agent_live_metrics():
    completions = [
        Completion(
            message_log=[
                {"role": "user", "token_ids": [1, 2]},
                {"role": "assistant", "token_ids": [3]},
            ],
            env_extras={
                "reward": 0.0,
                "reward_score_raw": 0.0,
                "optional_score": 1.0,
                "total_tokens_per_sample": 1000,
                "gen_tokens_per_sample": 1000,
            },
            truncated=False,
            reward=0.0,
        ),
        Completion(
            message_log=[
                {"role": "user", "token_ids": [1]},
                {"role": "assistant", "token_ids": [2, 3, 4]},
            ],
            env_extras={
                "reward": 1.0,
                "reward_score_raw": 1.0,
                "optional_score": None,
                "total_tokens_per_sample": 1000,
                "gen_tokens_per_sample": 1000,
            },
            truncated=True,
            reward=1.0,
        ),
    ]

    metrics = _nemo_gym_impl(True)._compute_rollout_metrics(completions, "agent")

    assert metrics["truncation_rate"] == pytest.approx(0.5)
    assert metrics["agent/truncation_rate"] == pytest.approx(0.5)
    # Live token counts win over similarly named env_extras (1000).
    assert metrics["agent/total_tokens_per_sample/mean"] == pytest.approx(3.5)
    assert metrics["agent/total_tokens_per_sample/max"] == 4
    assert metrics["agent/total_tokens_per_sample/histogram"] == [3, 4]
    assert metrics["agent/gen_tokens_per_sample/mean"] == pytest.approx(2.0)
    assert metrics["agent/gen_tokens_per_sample/max"] == 3
    assert metrics["agent/gen_tokens_per_sample/histogram"] == [1, 3]
    assert metrics["agent/optional_score/mean"] == pytest.approx(0.5)
    assert "agent/reward_score_raw/mean" not in metrics


@pytest.mark.parametrize("forest_training", [False, True])
def test_nemo_gym_receipt_rollout_metrics_leave_token_metrics_to_finalizer(
    forest_training,
):
    def _receipt_completion(manifest, truncated):
        manifest = [dict(entry, response_id=str(i)) for i, entry in enumerate(manifest)]
        return Completion(
            message_log=[],
            env_extras={
                "reward": 0.5,
                "ng_receipt": {"capture_key": "r", "manifest": manifest},
                "ng_logical_selection": SimpleNamespace(
                    response_ids=tuple(str(i) for i in range(len(manifest)))
                ),
            },
            truncated=truncated,
            reward=0.5,
        )

    completions = [
        _receipt_completion(
            [{"cum_len": 5, "delta_len": 2}, {"cum_len": 9, "delta_len": 3}],
            truncated=False,
        ),
        _receipt_completion([{"cum_len": 4, "delta_len": 4}], truncated=True),
    ]

    impl = _nemo_gym_impl(True)
    impl._forest_training = forest_training
    metrics = impl._compute_rollout_metrics(completions, "agent")

    # Receipt truncated flags are placeholders; the finalizer reports these rates.
    for key in ("truncation_rate", "natural_termination_rate", "agent/truncation_rate"):
        assert key not in metrics
    assert metrics["turns_per_sample/histogram"] == [2, 1]
    # The finalizer reports every token metric from the verified rows.
    assert not any("tokens" in key for key in metrics)


def test_reward_penalty_keeps_gym_reward_components():
    impl = _nemo_gym_impl(True, {"penalize_empty_final_answer": True})
    result = _reward_penalty_result([{"type": "message", "content": [{"text": ""}]}])
    result["full_result"]["reward_components"] = {"correctness": 0.5, "format": 0.5}
    result["reward_original"] = 1.0
    completions, penalty_counts, _ = impl._results_to_completions([result])
    assert completions[0].reward == 0.0
    assert penalty_counts["empty_final_answer"] == 1
    assert completions[0].reward_components == {
        "reward/correctness": 0.5,
        "reward/format": 0.5,
    }


def _reward_penalty_result(output, assistant_overrides=None, assistant_tokens=None):
    assistant_message = {
        "role": "assistant",
        "content": "answer",
        "token_ids": assistant_tokens or [2],
        "generation_logprobs": [0.0] * len(assistant_tokens or [2]),
    }
    assistant_message.update(assistant_overrides or {})
    return {
        "message_log": [
            {"role": "user", "content": "question", "token_ids": [1]},
            assistant_message,
        ],
        "full_result": {
            "reward": 1.0,
            "response": {"output": output},
        },
    }


@pytest.mark.parametrize(
    (
        "reward_penalty_config",
        "output",
        "assistant_overrides",
        "assistant_tokens",
        "count_key",
        "metric_name",
    ),
    [
        (
            {"penalize_duplicated_reasoning": True},
            [
                {"type": "reasoning", "summary": [{"text": "same"}]},
                {"type": "message", "content": [{"text": "same"}]},
            ],
            None,
            None,
            "duplicated_reasoning",
            "reasoning_equal_to_final_answer_rate",
        ),
        (
            {"penalize_empty_final_answer": True},
            [{"type": "message", "content": [{"text": ""}]}],
            None,
            None,
            "empty_final_answer",
            "empty_final_answer_rate",
        ),
        (
            {
                "penalize_unwanted_tokens": True,
                "token_ids": {"unwanted": [99]},
            },
            [{"type": "message", "content": [{"text": "answer"}]}],
            None,
            [2, 99],
            "unwanted_token",
            "unwanted_token_rate",
        ),
        (
            {
                "penalize_malformed_think_tag": True,
                "thinking_tags": ("<think>", "</think>"),
            },
            [{"type": "message", "content": [{"text": "answer"}]}],
            {"has_malformed_thinking": True},
            None,
            "malformed_think_tag",
            "malformed_think_tag_rate",
        ),
    ],
)
def test_nemo_gym_reward_penalties_match_legacy_rewards_counts_and_metrics(
    reward_penalty_config,
    output,
    assistant_overrides,
    assistant_tokens,
    count_key,
    metric_name,
):
    impl = _nemo_gym_impl(True, reward_penalty_config)
    result = _reward_penalty_result(output, assistant_overrides, assistant_tokens)
    result["reward_original"] = 1.0

    completions, penalty_counts, _ = impl._results_to_completions([result])

    assert completions[0].reward == 0.0
    # Dynamic sampling still sees the reward the penalty overwrote.
    assert completions[0].reward_original == 1.0
    assert penalty_counts[count_key] == 1
    assert sum(penalty_counts.values()) == 1
    assert impl._compute_reward_penalty_metrics(penalty_counts, 1) == {metric_name: 1.0}


def test_nemo_gym_reward_penalty_metrics_compute_fractional_rate():
    impl = _nemo_gym_impl(True, {"penalize_empty_final_answer": True})

    metrics = impl._compute_reward_penalty_metrics(
        {
            "duplicated_reasoning": 0,
            "empty_final_answer": 1,
            "unwanted_token": 0,
            "malformed_think_tag": 0,
        },
        3,
    )

    assert metrics == {"empty_final_answer_rate": 1 / 3}


def test_nemo_gym_build_inputs_stamps_logical_group_coordinates():
    impl = _nemo_gym_impl(True)
    impl._num_generations_per_prompt = 3
    input_sample = {"extra_env_info": {"responses_create_params": {}}}

    rows = impl._build_inputs(input_sample, task_index=7)

    assert [row[NEMO_GYM_TASK_INDEX_KEY] for row in rows] == [7, 7, 7]
    assert len({row[NEMO_GYM_GROUP_ID_KEY] for row in rows}) == 1
    assert [row[NEMO_GYM_GROUP_ATTEMPT_KEY] for row in rows] == [0, 0, 0]
    assert [row[NEMO_GYM_ROLLOUT_INDEX_KEY] for row in rows] == [0, 1, 2]
    assert [row["_rowidx"] for row in rows] == [0, 1, 2]


def test_nemo_gym_build_inputs_removes_a_leftover_skip_mark():
    impl = _nemo_gym_impl(True)
    impl._num_generations_per_prompt = 2
    extra_env_info = {
        "responses_create_params": {},
        NEMO_GYM_SKIP_TOKEN_CAPTURE_KEY: True,
    }

    rows = impl._build_inputs({"extra_env_info": extra_env_info}, task_index=7)

    assert [NEMO_GYM_SKIP_TOKEN_CAPTURE_KEY in row for row in rows] == [False, False]
    assert extra_env_info[NEMO_GYM_SKIP_TOKEN_CAPTURE_KEY] is True


def test_nemo_gym_validation_reads_reward_without_capture():
    impl = _nemo_gym_impl(True)
    impl._num_generations_per_prompt = 3
    impl._next_nemo_gym_task_index = 0

    class RunRollouts:
        def options(self, *, num_returns):
            assert num_returns == "streaming"
            return self

        def remote(self, rows, timer_prefix, *, per_prompt, skip_postprocess=False):
            assert skip_postprocess is True
            assert len(rows) == 2
            for row in rows:
                assert row[NEMO_GYM_SKIP_TOKEN_CAPTURE_KEY] is True
                assert row[NEMO_GYM_MODEL_SAMPLING_KEY]["temperature"] == 0.7

            async def result_ref(row_index):
                return (
                    row_index,
                    None,
                    {
                        "receipt": None,
                        "message_log": [],
                        "full_result": {
                            "reward": row_index,
                            "response": {
                                "usage": {"output_tokens": row_index + 2},
                                "output": [{"text": "scored"}],
                            },
                        },
                    },
                    None,
                )

            async def stream():
                for row in rows:
                    yield result_ref(row["_rowidx"])

            return stream()

    impl._task_to_env = {"nemo_gym": SimpleNamespace(run_rollouts=RunRollouts())}
    record = _run(
        impl.run_validation_rollout(
            {
                "idx": 0,
                "message_log": [],
                "extra_env_info": {"agent_ref": {"name": "validation_agent"}},
            },
            ValidationRollout(
                task_to_env={},
                num_generations_per_prompt=2,
                sampling_params=GenerationSamplingParams(
                    temperature=0.7, top_p=1.0, top_k=None
                ),
            ),
        )
    )
    assert [completion.reward for completion in record.completions] == [0.0, 1.0]
    assert impl.get_next_nemo_gym_task_index() == 1
    assert all("scored" in c.message_log[0]["content"] for c in record.completions)
    assert record.rollout_metrics["mean_gen_tokens_per_sample"] == 2.5


def test_nemo_gym_build_inputs_preserves_explicit_group_identity():
    impl = _nemo_gym_impl(True)
    impl._num_generations_per_prompt = 2
    input_sample = {
        "extra_env_info": {
            NEMO_GYM_GROUP_ATTEMPT_KEY: 2,
            NEMO_GYM_GROUP_ID_KEY: "stable-group",
            "responses_create_params": {},
        }
    }

    rows = impl._build_inputs(input_sample, task_index=8)

    assert [row[NEMO_GYM_GROUP_ID_KEY] for row in rows] == [
        "stable-group",
        "stable-group",
    ]
    assert [row[NEMO_GYM_GROUP_ATTEMPT_KEY] for row in rows] == [2, 2]
    assert [row[NEMO_GYM_ROLLOUT_INDEX_KEY] for row in rows] == [0, 1]


def test_nemo_gym_build_inputs_stamps_each_rows_own_task_index():
    impl = _nemo_gym_impl(True)
    impl._num_generations_per_prompt = 3
    input_sample = {"extra_env_info": {"responses_create_params": {}}}

    rows = impl._build_inputs(
        input_sample, task_indices={0: 4, 2: 9}, generation_indices=[0, 2]
    )

    assert [row[NEMO_GYM_TASK_INDEX_KEY] for row in rows] == [4, 9]
    with pytest.raises(ValueError, match="cover every generation index"):
        impl._build_inputs(input_sample, task_indices={0: 4}, generation_indices=[0, 2])
    with pytest.raises(ValueError, match="exactly one of task_index"):
        impl._build_inputs(input_sample, task_index=4, task_indices={0: 4})


def _sibling(generation_index: int, *, environment_attempt: int, task_index):
    return RolloutSiblingRecord(
        generation_index=generation_index,
        attempts=[
            RolloutAttemptRecord(
                attempt_uuid=uuid.uuid4(),
                status=RolloutAttemptStatus.RESERVED,
                environment_instance_id="tools/replica-0",
                environment_attempt=environment_attempt,
                environment_task_index=task_index,
            )
        ],
    )


def test_continued_rows_keep_their_task_index_and_the_rest_share_a_fresh_one():
    """Gym resumes a restored episode only for the task it recorded."""
    impl = _nemo_gym_impl(True)
    impl.set_next_nemo_gym_task_index(11)
    record = SimpleNamespace(
        siblings=[
            _sibling(0, environment_attempt=1, task_index=5),
            # Restarted from its prompt: it must not reuse the dead attempt's keys.
            _sibling(1, environment_attempt=0, task_index=5),
            _sibling(2, environment_attempt=0, task_index=None),
            # Restored from a checkpoint that predates the recorded index.
            _sibling(3, environment_attempt=1, task_index=None),
        ]
    )

    task_indices = _nemo_gym_task_indices(record, [0, 1, 2, 3], impl)

    assert task_indices == {0: 5, 1: 11, 2: 11, 3: 11}
    assert impl.get_next_nemo_gym_task_index() == 12


def test_all_continued_rows_take_no_fresh_task_index():
    impl = _nemo_gym_impl(True)
    impl.set_next_nemo_gym_task_index(11)
    record = SimpleNamespace(
        siblings=[_sibling(0, environment_attempt=2, task_index=5)]
    )

    assert _nemo_gym_task_indices(record, [0], impl) == {0: 5}
    assert impl.get_next_nemo_gym_task_index() == 11


def _osworld_sample() -> dict:
    return {
        "extra_env_info": {
            "agent_ref": {
                "type": "responses_api_agents",
                "name": "osworld_nano_omni_agent",
            },
            "responses_create_params": {},
            "verifier_metadata": {
                "task_id": "task-7",
                "osworld_task": {"id": "task-7"},
            },
            "context_compaction_group_id": "dataset-provenance-group",
            "context_compaction_task_id": "task-7",
            NEMO_GYM_GROUP_ATTEMPT_KEY: 2,
            NEMO_GYM_GROUP_ID_KEY: "runtime-group",
        }
    }


def test_nemo_gym_build_inputs_stamps_osworld_trajectory_identity() -> None:
    from nemo_rl.environments.nemo_gym import _OSWORLD_LEGACY_IDENTITY_FIELDS

    impl = _nemo_gym_impl(True)
    impl._num_generations_per_prompt = 2
    sample = _osworld_sample()
    resolve_identity, legacy_identity = load_legacy_identity_contract("task-7")
    assert legacy_identity.keys() <= set(_OSWORLD_LEGACY_IDENTITY_FIELDS)
    sample["extra_env_info"].update(legacy_identity)

    rows = impl._build_inputs(sample, task_index=0, rollout_ids=["owner-0", "owner-1"])

    assert [row["trajectory_identity"] for row in rows] == [
        {
            "schema_version": 1,
            "rollout_id": f"owner-{index}",
            "group_id": "runtime-group",
            "task_id": "task-7",
            "rollout_index": index,
            "attempt_index": 2,
        }
        for index in range(2)
    ]
    for row in rows:
        assert legacy_identity.keys().isdisjoint(row)
        identity = resolve_identity(
            request_extra=row,
            verifier_metadata=row["verifier_metadata"],
            model_name="policy",
        )
        assert identity == {
            key: value
            for key, value in row["trajectory_identity"].items()
            if key != "schema_version"
        } | {"identity_source": "caller"}


def test_nemo_gym_build_inputs_leaves_osworld_rows_without_capture_unstamped():
    impl = _nemo_gym_impl(True)
    impl._num_generations_per_prompt = 2

    rows = impl._build_inputs(_osworld_sample(), task_index=0)

    assert all("trajectory_identity" not in row for row in rows)


def test_trajectory_routing_uses_the_task_not_the_agent_alias():
    impl = _nemo_gym_impl(True)
    impl._num_generations_per_prompt = 1
    sample = _osworld_sample()
    info = sample["extra_env_info"]
    del info["context_compaction_task_id"]
    info["agent_ref"]["name"] = "non_osworld_math"
    info["verifier_metadata"] = {"task_id": "math"}
    [row] = impl._build_inputs(sample, task_index=0, rollout_ids=["owner"])
    assert "trajectory_identity" not in row

    info["agent_ref"]["name"] = "desktop"
    info["verifier_metadata"] = {}
    info["osworld_task"] = {"id": "task-7"}
    [row] = impl._build_inputs(sample, task_index=0, rollout_ids=["owner"])
    assert row["trajectory_identity"]["task_id"] == "task-7"

    info["verifier_metadata"]["task_id"] = "task-8"
    with pytest.raises(ValueError, match=r"owner.*task_id='task-8'.*id='task-7'"):
        impl._build_inputs(sample, task_index=0, rollout_ids=["owner"])
    info["verifier_metadata"] = {}
    info["osworld_task"] = {}
    with pytest.raises(ValueError, match=r"owner.*missing.*task id"):
        impl._build_inputs(sample, task_index=0, rollout_ids=["owner"])


def test_nemo_gym_build_inputs_rejects_dataset_trajectory_identity():
    impl = _nemo_gym_impl(True)
    impl._num_generations_per_prompt = 2
    sample = _osworld_sample()
    sample["extra_env_info"]["trajectory_identity"] = {"schema_version": 1}

    with pytest.raises(ValueError, match="runtime-owned"):
        impl._build_inputs(sample, task_index=0, rollout_ids=["owner-0", "owner-1"])


@pytest.mark.parametrize("route", ["osworld", "legacy-task", "other-agent"])
@pytest.mark.parametrize("returned", [1, 0], ids=["partial", "whole-group"])
def test_trajectory_identity_on_stream_resend(returned: int, route: str) -> None:
    dispatched: list[list[dict]] = []

    async def stream(rows: list[dict]) -> AsyncIterator[asyncio.Future]:
        for row in rows:
            owner = row["_ng_rollout_id"]
            result = {
                "input_message_log": [],
                "message_log": [],
                "full_result": {"reward": 1.0},
                "receipt": {"capture_key": owner, "manifest": []},
                "rollout_id": owner,
                "scored_text_checks": (False, False),
            }
            ref = asyncio.get_running_loop().create_future()
            ref.set_result((row["_rowidx"], row["agent_ref"], result, None))
            yield ref

    def remote(
        rows: list[dict], timer_prefix: str, *, per_prompt: bool
    ) -> AsyncIterator[asyncio.Future]:
        # The dispatcher reuses and re-stamps row dicts after a short stream.
        dispatched.append(deepcopy(rows))
        return stream(rows[:returned] if len(dispatched) == 1 else rows)

    method = Mock()
    method.options.return_value.remote.side_effect = remote
    manager = _make_capture_manager(_FakeCaptureBuffer())
    manager._impl = _make_gym_impl(method, row_attempts=2)
    sample = _osworld_sample() | {"idx": 7, "message_log": []}
    info = sample["extra_env_info"]
    info["task_source"] = route
    if route != "osworld":
        info["agent_ref"]["name"] = "custom_agent"
        del info["verifier_metadata"]
    if route == "other-agent":
        del info["context_compaction_task_id"]
        info["trajectory_identity"] = {"rollout_id": "user-defined", "attempt_index": 9}
    request, _ = _run(manager.generate_for_finalization(sample))

    first, resent = dispatched
    assert [row["_rowidx"] for row in first] == [0, 1]
    assert [row["_rowidx"] for row in resent] == ([1] if returned else [0, 1])
    if returned:
        assert request.rollout_ids[0] == first[0]["_ng_rollout_id"]
    for row in resent:
        index = row["_rowidx"]
        original = first[index]
        attempt = original[NEMO_GYM_GROUP_ATTEMPT_KEY] + (0 if returned else 1)
        assert row["_ng_rollout_id"] != original["_ng_rollout_id"]
        assert row["_ng_rollout_id"] == request.rollout_ids[index]
        assert row[NEMO_GYM_GROUP_ID_KEY] == original[NEMO_GYM_GROUP_ID_KEY]
        assert row[NEMO_GYM_GROUP_ID_KEY] == request.group_id
        assert row[NEMO_GYM_GROUP_ATTEMPT_KEY] == attempt
        assert row[NEMO_GYM_ROLLOUT_INDEX_KEY] == index
        if route == "other-agent":
            assert row["trajectory_identity"] == info["trajectory_identity"]
            assert row["trajectory_identity"] == original["trajectory_identity"]
            continue
        assert row["trajectory_identity"] == {
            **original["trajectory_identity"],
            "rollout_id": row["_ng_rollout_id"],
            "group_id": request.group_id,
            "attempt_index": attempt,
            "rollout_index": index,
        }


@pytest.mark.parametrize("dataset_task_index", [None, 99])
def test_nemo_gym_attempt_ids_are_fresh_and_resume_from_counter(
    monkeypatch: pytest.MonkeyPatch, dataset_task_index: int | None
) -> None:
    impl = _nemo_gym_impl(True)
    impl._num_generations_per_prompt = 3
    sample = {
        "extra_env_info": {
            "responses_create_params": {},
            NEMO_GYM_GROUP_ID_KEY: "stable-group",
            NEMO_GYM_GROUP_ATTEMPT_KEY: 2,
        }
    }
    if dataset_task_index is not None:
        sample["extra_env_info"][NEMO_GYM_TASK_INDEX_KEY] = dataset_task_index
    original = deepcopy(sample)
    dispatched = []

    async def fail_rollouts(rows: list[dict], *args: object, **kwargs: object) -> None:
        dispatched.append(deepcopy(rows))
        raise RuntimeError("simulated attempt failure")

    monkeypatch.setattr(impl, "_run_rollouts", fail_rollouts)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="simulated attempt failure"):
            asyncio.run(impl.run_rollout(sample))

    assert impl.get_next_nemo_gym_task_index() == 2
    assert [[row[NEMO_GYM_TASK_INDEX_KEY] for row in rows] for rows in dispatched] == [
        [0, 0, 0],
        [1, 1, 1],
    ]

    restored = _nemo_gym_impl(True)
    restored._num_generations_per_prompt = 3
    restored.set_next_nemo_gym_task_index(impl.get_next_nemo_gym_task_index())
    monkeypatch.setattr(restored, "_run_rollouts", fail_rollouts)
    with pytest.raises(RuntimeError, match="simulated attempt failure"):
        asyncio.run(
            restored.run_rollout(
                sample, rollout_ids=["r0", "r1", "r2"], generation_indices=[1, 2]
            )
        )
    assert [row[NEMO_GYM_TASK_INDEX_KEY] for row in dispatched[-1]] == [2, 2]
    assert [row[NEMO_GYM_ROLLOUT_INDEX_KEY] for row in dispatched[-1]] == [1, 2]
    assert [row["_ng_rollout_id"] for row in dispatched[-1]] == ["r1", "r2"]
    assert all(
        row[NEMO_GYM_GROUP_ID_KEY] == "stable-group"
        and row[NEMO_GYM_GROUP_ATTEMPT_KEY] == 2
        for rows in dispatched
        for row in rows
    )
    assert restored.get_next_nemo_gym_task_index() == 3
    assert sample == original


@pytest.mark.parametrize("value", [-1, True, 1.5, "1"])
def test_nemo_gym_task_counter_rejects_invalid_restore(value: object) -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        _nemo_gym_impl(True).set_next_nemo_gym_task_index(value)


@pytest.mark.parametrize("use_nemo_gym", [False, True])
def test_rollout_manager_task_counter_only_applies_to_gym(use_nemo_gym: bool) -> None:
    manager = RolloutManager(
        tokenizer=None,
        task_to_env={},
        num_generations_per_prompt=1,
        max_seq_len=1,
        rollout_recovery_config=RolloutRecoveryConfig(),
        policy_generation=object(),
        generation_config={"stop_strings": None, "stop_token_ids": None, "top_k": None},
        use_nemo_gym=use_nemo_gym,
    )
    assert manager.get_next_nemo_gym_task_index() == 0
    manager.set_next_nemo_gym_task_index(42)
    assert manager.get_next_nemo_gym_task_index() == (42 if use_nemo_gym else 0)


def test_nemo_gym_build_inputs_preserves_materialized_task_and_stamps_sampling():
    impl = _nemo_gym_impl(True)
    impl._num_generations_per_prompt = 2
    impl._generation_config.update(temperature=0.7, top_p=0.9, max_new_tokens=64)
    input_sample = {
        "extra_env_info": {
            "task_id": {"taskset": "workplace:train", "task_id": "17"},
            "task_input": {
                "responses_create_params": {
                    "input": [{"role": "user", "content": "Check my meetings."}],
                    "max_output_tokens": 32,
                    "metadata": {"extra_body": '{"seed": 8}'},
                },
                "task_data": {"state": ["meeting-1"]},
            },
        }
    }
    original = deepcopy(input_sample)

    rows = impl._build_inputs(input_sample, task_index=7)

    task_params = original["extra_env_info"]["task_input"]["responses_create_params"]
    assert input_sample == original
    assert len(rows) == 2
    for row in rows:
        assert row["task_id"] == original["extra_env_info"]["task_id"]
        assert row["task_input"]["task_data"] == {"state": ["meeting-1"]}
        # The task is left as the dataset wrote it; the values ride beside it.
        assert row["task_input"]["responses_create_params"] == task_params
        assert row[NEMO_GYM_MODEL_SAMPLING_KEY] == {
            "temperature": 0.7,
            "top_p": 0.9,
            "max_output_tokens": 64,
        }
        assert "responses_create_params" not in row
    assert [row["_rowidx"] for row in rows] == [0, 1]
    rows[0]["task_input"]["task_data"]["state"].append("meeting-2")
    assert rows[1]["task_input"]["task_data"] == {"state": ["meeting-1"]}


def test_nemo_gym_build_inputs_stamps_a_task_without_responses_create_params():
    impl = _nemo_gym_impl(True)
    input_sample = {
        "extra_env_info": {
            # A multi-turn Harbor task has no top-level responses_create_params.
            "task_id": {"taskset": "harbor:train", "task_id": "7"},
            "task_input": {"task_data": {"repo": "demo"}},
        }
    }

    rows = impl._build_inputs(input_sample, task_index=3)

    assert rows[0]["task_input"] == {"task_data": {"repo": "demo"}}
    assert rows[0][NEMO_GYM_MODEL_SAMPLING_KEY] == {
        "temperature": 1.0,
        "top_p": 1.0,
        "max_output_tokens": 100,
    }


@pytest.mark.parametrize(
    "task_id",
    [None, {}, {"taskset": ""}, {"taskset": []}],
    ids=["flat-no-route", "missing-taskset", "empty-taskset", "list-taskset"],
)
def test_nemo_gym_bare_and_routed_rollouts_reject_malformed_rows_before_dispatch(
    task_id: dict | None,
) -> None:
    if task_id is None:
        rows = [{"agent_ref": {"name": "alpha"}, "_rowidx": 0}, {"_rowidx": 1}]
        expected_error = (
            "A NeMo-Gym row must contain task_id.taskset and task_input, "
            "or a non-empty agent_ref.name or task_source"
        )
    else:
        rows = [
            {"task_id": identifier, "task_input": {}, "_rowidx": index}
            for index, identifier in enumerate(
                [{"taskset": "workplace:train"}, task_id]
            )
        ]
        expected_error = (
            "A NeMo-Gym materialized task must have a non-empty task_id.taskset"
        )
    actor = Mock()
    routed = NemoGymShardSet(
        handles={"only": [actor]},
        route_to_shard={"alpha": "only", "workplace_environment": "only"},
        environment_server_routes={"workplace:train": "workplace_environment"},
    )
    impl = _nemo_gym_impl(True)
    impl._num_generations_per_prompt = 2

    for environment in (actor, routed):
        impl._task_to_env = {"nemo_gym": environment}
        with pytest.raises(ValueError) as raised:
            _run(impl._run_rollouts(rows, Timer(), "test"))

        assert str(raised.value) == expected_error
        assert actor.mock_calls == []


# ---------------------------------------------------------------------------
# Tests for AsyncRolloutManager (native async path)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="function")
def single_multi_step_calculator_input_sample(rollout_tokenizer):  # noqa: F811
    """Returns a single DatumSpec prompt dict (problem 0) for AsyncRolloutManager tests."""
    problem_text = "(5 + 3) * 2"
    expected_answer = 16.0
    max_steps = 5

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
    return {
        "message_log": message_log,
        "extra_env_info": metadata,
        "task_name": "multi_step_calculator_game",
        "stop_strings": ["<call: calculator>"],
        "idx": 0,
    }


@pytest.mark.vllm
def test_async_rollout_manager(
    multi_step_setup_vllm_async,  # noqa: F811
    single_multi_step_calculator_input_sample,
):
    """Standalone test for AsyncRolloutManager.

    Given 1 prompt with num_generations_per_prompt=N, asserts:
    - output is a PromptGroupRecord with N Completion objects
    - each Completion has a reward (float) and a non-empty message_log
    - rollout_metrics has the expected keys with correct types
    - completions hold independent (not aliased) message_log objects
    """
    vllm_generation, tokenizer, task_to_env, _, _ = multi_step_setup_vllm_async
    input_sample = {
        **single_multi_step_calculator_input_sample,
        "loss_multiplier": 0.25,
    }
    num_generations = 2
    max_seq_len = 1024
    max_rollout_turns = input_sample["extra_env_info"]["max_steps"] + 1

    manager = RolloutManager(
        use_nemo_gym=False,
        tokenizer=tokenizer,
        task_to_env=task_to_env,
        num_generations_per_prompt=num_generations,
        max_seq_len=max_seq_len,
        rollout_recovery_config=RolloutRecoveryConfig(),
        max_rollout_turns=max_rollout_turns,
        policy_generation=vllm_generation,
    )

    vllm_generation.prepare_for_generation()
    record = asyncio.run(manager.run_rollout(input_sample))
    vllm_generation.finish_generation()

    assert isinstance(record, PromptGroupRecord)
    assert len(record.completions) == num_generations, (
        f"Expected {num_generations} completions, got {len(record.completions)}"
    )
    assert record.prompt_idx == input_sample["idx"]
    assert record.loss_multiplier == input_sample["loss_multiplier"]

    for i, completion in enumerate(record.completions):
        assert isinstance(completion, Completion)

        # 1. message_log length
        assert len(completion.message_log) >= 4, (
            f"Completion {i}: expected >= 4 messages, got {len(completion.message_log)}"
        )

        # 2. last assistant content
        last_assistant = next(
            (m for m in reversed(completion.message_log) if m["role"] == "assistant"),
            None,
        )
        assert last_assistant is not None, f"Completion {i}: no assistant message found"
        assert last_assistant["content"].strip() == "16", (
            f"Completion {i}: last assistant content {last_assistant['content']!r} != '16'"
        )

        # 3. reward
        assert completion.reward == 1.0, (
            f"Completion {i}: reward {completion.reward} != 1.0"
        )

    # completions must be independent objects
    assert record.completions[0].message_log is not record.completions[1].message_log


@pytest.mark.vllm
def test_async_rollout_manager_truncation(
    multi_step_setup_vllm_async,  # noqa: F811
    single_multi_step_calculator_input_sample,
):
    """Small max_seq_len forces truncation and truncation_rate=1.0."""
    vllm_generation, tokenizer, task_to_env, _, _ = multi_step_setup_vllm_async
    input_sample = single_multi_step_calculator_input_sample
    num_generations = 2
    max_seq_len = 290
    max_rollout_turns = input_sample["extra_env_info"]["max_steps"] + 1

    manager = RolloutManager(
        use_nemo_gym=False,
        tokenizer=tokenizer,
        task_to_env=task_to_env,
        num_generations_per_prompt=num_generations,
        max_seq_len=max_seq_len,
        rollout_recovery_config=RolloutRecoveryConfig(),
        max_rollout_turns=max_rollout_turns,
        policy_generation=vllm_generation,
    )
    vllm_generation.prepare_for_generation()
    record = asyncio.run(manager.run_rollout(input_sample))
    vllm_generation.finish_generation()

    assert len(record.completions) == num_generations
    assert all(c.truncated for c in record.completions)
    assert record.rollout_metrics["truncation_rate"] == 1.0
    assert record.rollout_metrics["natural_termination_rate"] == 0.0


@pytest.mark.vllm
def test_async_rollout_manager_matches_original(
    multi_step_setup_vllm_async,  # noqa: F811
    single_multi_step_calculator_input_sample,
):
    """Comparison test: AsyncRolloutManager output is structurally equivalent to the original.

    Calls run_async_multi_turn_rollout with a batch of N identical prompts,
    then calls AsyncRolloutManager with 1 prompt and N generations.
    Asserts that both produce N results with matching message-log depth, rewards,
    and rollout_metrics numeric values.

    TODO: remove this test together with run_async_multi_turn_rollout when the legacy path is deleted.
    """
    vllm_generation, tokenizer, task_to_env, _, _ = multi_step_setup_vllm_async
    input_sample = single_multi_step_calculator_input_sample
    num_generations = 2
    max_seq_len = 1024
    max_rollout_turns = input_sample["extra_env_info"]["max_steps"] + 1

    # Build a batch of N identical prompts for the original function
    batch = BatchedDataDict(
        {
            "message_log": [
                deepcopy(input_sample["message_log"]) for _ in range(num_generations)
            ],
            "extra_env_info": [
                deepcopy(input_sample["extra_env_info"]) for _ in range(num_generations)
            ],
            "task_name": [input_sample["task_name"]] * num_generations,
            "stop_strings": [input_sample["stop_strings"]] * num_generations,
            "idx": list(range(num_generations)),
            "loss_multiplier": [1.0] * num_generations,
        }
    )

    vllm_generation.prepare_for_generation()
    original_batch, original_metrics = run_async_multi_turn_rollout(
        policy_generation=vllm_generation,
        input_batch=batch,
        tokenizer=tokenizer,
        task_to_env=task_to_env,
        max_seq_len=max_seq_len,
        max_rollout_turns=max_rollout_turns,
    )

    manager = RolloutManager(
        use_nemo_gym=False,
        tokenizer=tokenizer,
        task_to_env=task_to_env,
        num_generations_per_prompt=num_generations,
        max_seq_len=max_seq_len,
        rollout_recovery_config=RolloutRecoveryConfig(),
        max_rollout_turns=max_rollout_turns,
        policy_generation=vllm_generation,
    )
    record = asyncio.run(manager.run_rollout(input_sample))
    vllm_generation.finish_generation()

    # Both should produce N results
    assert len(original_batch["message_log"]) == num_generations
    assert len(record.completions) == num_generations

    for i in range(num_generations):
        orig_msg_log = original_batch["message_log"][i]
        new_msg_log = record.completions[i].message_log

        # 1. message_log length matches
        assert len(orig_msg_log) == len(new_msg_log), (
            f"Completion {i}: message_log length {len(new_msg_log)} != original {len(orig_msg_log)}"
        )

        # 2. last assistant content matches
        def _last_assistant_content(msg_log):
            for m in reversed(msg_log):
                if m["role"] == "assistant":
                    return m.get("content", "")
            return ""

        orig_last = _last_assistant_content(orig_msg_log)
        new_last = _last_assistant_content(new_msg_log)
        assert orig_last == new_last, (
            f"Completion {i}: last assistant content mismatch\n"
            f"  original:  {orig_last!r}\n"
            f"  manager:   {new_last!r}"
        )

        # 3. reward matches
        orig_reward = original_batch["total_reward"][i].item()
        new_reward = record.completions[i].reward
        assert orig_reward == new_reward, (
            f"Completion {i}: reward mismatch — original {orig_reward}, manager {new_reward}"
        )

    # 4. rollout_metrics numeric values match (timing and histogram fields are excluded).
    # The new impl emits slash-style keys (X/mean, X/max, X/min) via calculate_single_metric;
    # translate the legacy prefix-style keys before comparing.
    def _translate_legacy_key(key: str) -> str:
        if key == "avg_turns_per_sample":
            return "turns_per_sample/mean"
        if key == "max_turns_reached_rate":
            return key
        # Keys already in slash-style (e.g. turns_per_sample/p95, max_gen_tokens_per_turn/max)
        # are new-style and should not be re-translated by the prefix-strip logic.
        if "/" in key:
            return key
        for prefix, suffix in (("mean_", "/mean"), ("max_", "/max"), ("min_", "/min")):
            if key.startswith(prefix):
                return f"{key[len(prefix) :]}{suffix}"
        return key

    new_metrics = record.rollout_metrics
    for key in original_metrics.keys():
        if key.startswith("timing/") or key.startswith("histogram/"):
            continue

        new_key = _translate_legacy_key(key)
        assert new_key in new_metrics, (
            f"rollout_metrics[{new_key!r}] missing from manager"
        )

        orig_val = original_metrics[key]
        new_val = new_metrics[new_key]

        assert type(orig_val) == type(new_val), (
            f"rollout_metrics[{key!r}] type mismatch: {type(orig_val)} != {type(new_val)}"
        )
        if not isinstance(orig_val, (bool, int, float)):
            continue

        assert orig_val == pytest.approx(new_val), (
            f"rollout_metrics[{key!r}] mismatch — original {orig_val}, manager {new_val}"
        )


# ---------------------------------------------------------------------------
# Tests for AsyncNemoGymRolloutManager
# ---------------------------------------------------------------------------


@pytest.mark.nemo_gym
def test_async_nemo_gym_rollout_manager(
    nemo_gym,  # noqa: F811
    nemo_gym_vllm_generation,  # noqa: F811
    nemo_gym_sanity_test_data,  # noqa: F811
    nemo_gym_tokenizer,  # noqa: F811
):
    """Standalone test for AsyncNemoGymRolloutManager.

    Given 1 prompt with num_generations_per_prompt=N, asserts:
    - output is a PromptGroupRecord with N Completion objects
    - each Completion has a reward (float) and a non-empty message_log
    - completions hold independent message_log objects

    If the result here does not match, please check the following:
    1. Test data changed: re-run test_nemo_gym_sanity (tests/unit/environments/test_nemo_gym.py)
       and use _write_actual_test_data output to refresh test_nemo_gym_sanity.json.
    2. Logic changed: inspect recent changes to AsyncNemoGymRolloutManager or the gym env.
    """
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        for data in nemo_gym_sanity_test_data["input"]:
            f.write(json.dumps(data) + "\n")
        data_path = f.name

    dataset = NemoGymDataset(data_path)
    examples = [
        nemo_gym_data_processor(dataset.dataset[idx], None, None, None, idx)
        for idx in range(len(dataset.dataset))
    ]
    input_batch: BatchedDataDict[DatumSpec] = rl_collate_fn(examples)

    # Use only the first prompt
    single_prompt = {
        "message_log": input_batch["message_log"][0],
        "extra_env_info": input_batch["extra_env_info"][0],
        "task_name": "nemo_gym",
        "idx": 0,
        "loss_multiplier": float(input_batch["loss_multiplier"][0]),
    }
    num_generations = 2

    manager = RolloutManager(
        use_nemo_gym=True,
        tokenizer=nemo_gym_tokenizer,
        task_to_env={"nemo_gym": nemo_gym},
        num_generations_per_prompt=num_generations,
        max_seq_len=nemo_gym_vllm_generation.cfg["vllm_cfg"]["max_model_len"],
        rollout_recovery_config=RolloutRecoveryConfig(),
        generation_config=nemo_gym_vllm_generation.cfg,
    )
    record = asyncio.run(manager.run_rollout(single_prompt))

    assert isinstance(record, PromptGroupRecord)
    assert len(record.completions) == num_generations, (
        f"Expected {num_generations} completions, got {len(record.completions)}"
    )
    assert record.prompt_idx == 0
    assert record.loss_multiplier == single_prompt["loss_multiplier"]

    for i, completion in enumerate(record.completions):
        assert isinstance(completion, Completion)

        # 1. message_log length
        assert len(completion.message_log) == 2, (
            f"Completion {i}: expected 2 messages, got {len(completion.message_log)}"
        )

        # 2. last assistant token_ids
        last_assistant = next(
            (m for m in reversed(completion.message_log) if m["role"] == "assistant"),
            None,
        )
        assert last_assistant is not None, f"Completion {i}: no assistant message found"
        # Sampling runs at temperature 1.0. On vLLM 0.33 the fifth token varies between
        # requests for the same prompt (279 or 1077), so only the first four ids are fixed.
        token_ids = last_assistant["token_ids"].tolist()
        assert len(token_ids) == 5 and token_ids[:4] == [151667, 198, 32313, 11], (
            f"Completion {i}: last assistant token_ids {token_ids}"
        )

        # 3. reward
        assert completion.reward == 0.0, (
            f"Completion {i}: reward {completion.reward} != 0.0"
        )

    # completions must be independent objects
    assert record.completions[0].message_log is not record.completions[1].message_log


@pytest.mark.nemo_gym
def test_async_nemo_gym_rollout_manager_matches_original(
    nemo_gym,  # noqa: F811
    nemo_gym_vllm_generation,  # noqa: F811
    nemo_gym_sanity_test_data,  # noqa: F811
    nemo_gym_tokenizer,  # noqa: F811
):
    """Comparison test: AsyncNemoGymRolloutManager output is structurally equivalent to the original.

    Calls run_async_nemo_gym_rollout with a batch of N identical rows,
    then calls AsyncNemoGymRolloutManager with 1 prompt, N generations.
    Asserts that both produce N results and rewards are in the same numeric domain.

    TODO: remove this test together with run_async_nemo_gym_rollout when the legacy path is deleted.
    """
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        for data in nemo_gym_sanity_test_data["input"]:
            f.write(json.dumps(data) + "\n")
        data_path = f.name

    dataset = NemoGymDataset(data_path)
    examples = [
        nemo_gym_data_processor(dataset.dataset[idx], None, None, None, idx)
        for idx in range(len(dataset.dataset))
    ]
    input_batch: BatchedDataDict[DatumSpec] = rl_collate_fn(examples)

    num_generations = 2
    single_prompt = {
        "message_log": input_batch["message_log"][0],
        "extra_env_info": input_batch["extra_env_info"][0],
        "task_name": "nemo_gym",
        "idx": 0,
        "loss_multiplier": float(input_batch["loss_multiplier"][0]),
    }

    # Build a batch of N identical rows for the original function
    repeated_batch = BatchedDataDict(
        {
            "message_log": [
                deepcopy(input_batch["message_log"][0]) for _ in range(num_generations)
            ],
            "extra_env_info": [
                deepcopy(input_batch["extra_env_info"][0])
                for _ in range(num_generations)
            ],
            "loss_multiplier": input_batch["loss_multiplier"][0:1].repeat(
                num_generations
            ),
            "idx": list(range(num_generations)),
            "task_name": ["nemo_gym"] * num_generations,
        }
    )

    async def _collect_original_results():
        return [
            result
            async for result in run_async_nemo_gym_rollout(
                policy_generation=nemo_gym_vllm_generation,
                input_batch=repeated_batch,
                tokenizer=nemo_gym_tokenizer,
                task_to_env={"nemo_gym": nemo_gym},
                generation_config=nemo_gym_vllm_generation.cfg,
                num_generations=num_generations,
                log_full_result_tables=False,
                max_seq_len=nemo_gym_vllm_generation.cfg["vllm_cfg"]["max_model_len"],
                max_rollout_turns=None,
            )
        ]

    original_results = asyncio.run(_collect_original_results())
    assert len(original_results) == 1
    original_result = original_results[0]

    manager = RolloutManager(
        use_nemo_gym=True,
        tokenizer=nemo_gym_tokenizer,
        task_to_env={"nemo_gym": nemo_gym},
        num_generations_per_prompt=num_generations,
        max_seq_len=nemo_gym_vllm_generation.cfg["vllm_cfg"]["max_model_len"],
        rollout_recovery_config=RolloutRecoveryConfig(),
        generation_config=nemo_gym_vllm_generation.cfg,
    )
    record = asyncio.run(manager.run_rollout(single_prompt))

    # Both should produce N completions
    assert len(original_result.final_batch["message_log"]) == num_generations
    assert len(record.completions) == num_generations

    for i in range(num_generations):
        orig_msg_log = original_result.final_batch["message_log"][i]
        new_msg_log = record.completions[i].message_log

        # 1. message_log length matches
        assert len(orig_msg_log) == len(new_msg_log), (
            f"Completion {i}: message_log length {len(new_msg_log)} != original {len(orig_msg_log)}"
        )

        # 2. last assistant token_ids match
        def _last_assistant_token_ids(msg_log):
            for m in reversed(msg_log):
                if m["role"] == "assistant":
                    return m.get("token_ids")
            return None

        orig_token_ids = _last_assistant_token_ids(orig_msg_log)
        new_token_ids = _last_assistant_token_ids(new_msg_log)
        assert orig_token_ids is not None, (
            f"Completion {i}: no assistant message in original"
        )
        assert new_token_ids is not None, (
            f"Completion {i}: no assistant message in manager"
        )
        # Sampling runs at temperature 1.0. On vLLM 0.33 the fifth token varies between
        # requests for the same prompt, so only the first four ids are compared.
        assert len(orig_token_ids) == len(new_token_ids) and torch.equal(
            orig_token_ids[:4], new_token_ids[:4]
        ), (
            f"Completion {i}: last assistant token_ids mismatch\n"
            f"  original:  {orig_token_ids.tolist()}\n"
            f"  manager:   {new_token_ids.tolist()}"
        )

        # 3. reward matches
        orig_reward = original_result.final_batch["total_reward"][i].item()
        new_reward = record.completions[i].reward
        assert orig_reward == new_reward, (
            f"Completion {i}: reward mismatch — original {orig_reward}, manager {new_reward}"
        )

    # 4. rollout_metrics numeric values match (timing and Table fields are excluded)
    orig_metrics = original_result.rollout_metrics
    new_metrics = record.rollout_metrics
    for key in orig_metrics.keys():
        # Skip timing and full_result fields
        if key.startswith("timing/") or key.endswith("/full_result"):
            continue

        # Check that the key is present in the new metrics
        assert key in new_metrics, f"rollout_metrics[{key!r}] missing from manager"

        orig_val = orig_metrics[key]
        new_val = new_metrics[key]

        # Skip non-numeric fields
        assert type(orig_val) == type(new_val), (
            f"rollout_metrics[{key!r}] type mismatch: {type(orig_val)} != {type(new_val)}"
        )
        if not isinstance(orig_val, (bool, int, float)):
            continue

        # Check equal
        assert orig_val == pytest.approx(new_val), (
            f"rollout_metrics[{key!r}] mismatch — original {orig_val}, manager {new_val}"
        )


class _FakeCaptureBuffer(_FakeBuffer):
    def __init__(self):
        super().__init__()
        self.reserve_rollout_ids: list[list[str] | None] = []
        self.cleared_staging_key_batches: list[list[str]] = []

    def reserve(
        self, *, weight_version, target_step=None, group_id=None, rollout_ids=None
    ):
        self.reserve_rollout_ids.append(rollout_ids)
        return super().reserve(
            weight_version=weight_version,
            target_step=target_step,
            group_id=group_id,
            rollout_ids=rollout_ids,
        )

    async def clear_staging_keys(self, cut, staging_keys):
        cut.require_live()
        self.cleared_staging_key_batches.append(list(staging_keys))


def _receipt_record(
    rollout_ids,
    receipts,
    instance_configs=None,
    *,
    loss_multiplier=1.0,
    verify_fields=None,
    rollout_metrics=None,
):
    """``instance_configs`` nests each entry under ``instance_config``;
    ``verify_fields`` spreads each entry's verify-response fields (such as the
    first-class ``mask_sample``) into the completion's env_extras as they are."""
    instance_configs = instance_configs or [None] * len(rollout_ids)
    verify_fields = verify_fields or [{}] * len(rollout_ids)
    completions = [
        Completion(
            message_log=[],
            env_extras={
                "reward": 0.5,
                "ng_receipt": receipt,
                "ng_rollout_id": rid,
                "agent_ref": {"name": "resolved-agent"},
                **({"instance_config": cfg} if cfg is not None else {}),
                **fields,
            },
            truncated=False,
            reward=0.5,
        )
        for rid, receipt, cfg, fields in zip(
            rollout_ids, receipts, instance_configs, verify_fields
        )
    ]
    return PromptGroupRecord(
        prompt_idx=0,
        prompt=[],
        extra_env_info={},
        metadata={"task_name": "nemo_gym"},
        completions=completions,
        rollout_metrics=dict(rollout_metrics or {}),
        loss_multiplier=loss_multiplier,
    )


def _make_capture_manager(
    buf,
    *,
    on_run=None,
    num_generations=2,
    retry_policy: RolloutRetryPolicy | None = None,
    instance_configs=None,
    verify_fields=None,
    recovery_config: RolloutRecoveryConfig | None = None,
    policy_failure_kinds=None,
):
    mgr = object.__new__(RolloutManager)
    mgr._policy_failure_kinds = policy_failure_kinds
    mgr._forest_training = False
    mgr._tokenizer = None
    mgr._num_generations_per_prompt = num_generations
    mgr._rollout_recovery_config = recovery_config or RolloutRecoveryConfig()
    mgr._tq_buffer = buf
    mgr._weight_version = 7
    mgr._retry_policy = (
        retry_policy
        if retry_policy is not None
        else RolloutRetryPolicy.single_attempt()
    )
    mgr._stats = RolloutStats()
    mgr._canonical_groups_finalized = 0
    mgr._canonical_output_tokens = 0
    mgr._recovery_siblings_reused = 0
    mgr._recovery_siblings_redispatched = 0
    mgr._skipped_prompts = 0
    mgr._consecutive_infra_drops = 0
    mgr._filter_zero_variance_groups = False
    mgr._step_rewards = {}
    mgr._recovery_ledger = RolloutRecoveryLedger()
    mgr._data_plane_checkpoint_barrier = buf.data_plane_checkpoint_barrier

    class _CaptureImpl:
        def __init__(self):
            self.seen_rollout_ids = None
            self.seen_generation_indices = None
            self.seen_recovery_granularity = None

        async def run_rollout(
            self,
            _sample,
            *,
            rollout_ids=None,
            generation_indices=None,
            on_completion=None,
            recovery_granularity=RecoveryGranularity.SIBLING,
            environment_instance_id=None,
            dispatch_recorder=None,
        ):
            self.seen_rollout_ids = rollout_ids
            self.seen_generation_indices = list(generation_indices or [])
            self.seen_recovery_granularity = recovery_granularity
            if on_run is not None:
                await on_run(_sample)
            indices = generation_indices or list(range(len(rollout_ids)))
            selected_ids = [rollout_ids[index] for index in indices]
            selected_configs = (
                [instance_configs[index] for index in indices]
                if instance_configs is not None
                else None
            )
            selected_fields = (
                [verify_fields[index] for index in indices]
                if verify_fields is not None
                else None
            )
            receipts = [
                {
                    "capture_key": rollout_id,
                    "manifest": [{"staging_key": f"{rollout_id}/call"}],
                }
                for rollout_id in selected_ids
            ]
            record = _receipt_record(
                selected_ids,
                receipts,
                instance_configs=selected_configs,
                loss_multiplier=float(_sample.get("loss_multiplier", 1.0)),
                verify_fields=selected_fields,
                rollout_metrics={"agent/rollout_time_taken/mean": 12.5},
            )
            if on_completion is not None:
                for generation_index, completion in zip(indices, record.completions):
                    await on_completion(generation_index, completion)
            return record

    mgr._impl = _CaptureImpl()
    return mgr


class TestGenerateForFinalizationFlow:
    @pytest.mark.parametrize(
        ("extra_env_info", "expected"),
        [
            ({"task_source": "ifbench", "agent_ref": {"name": "agent"}}, "ifbench"),
            ({"agent_ref": {"name": "agent"}}, "agent"),
            ({}, "math"),
        ],
    )
    def test_request_carries_prompt_category(self, extra_env_info, expected):
        mgr = _make_capture_manager(_FakeCaptureBuffer())
        request, _ = _run(
            mgr.generate_for_finalization(
                {
                    "prompt": "p",
                    "idx": 0,
                    "extra_env_info": extra_env_info,
                    "task_name": "math",
                }
            )
        )
        assert request is not None
        assert request.rollout_category == expected

    def test_streamed_identity_and_routing_do_not_copy_sealed_receipts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mgr = _make_capture_manager(_FakeCaptureBuffer())
        ledger = mgr.recovery_ledger
        original_copy = ledger._copy_group

        def copy_unsealed_group(record):
            assert all(
                sibling.current_attempt.receipt is None for sibling in record.siblings
            ), "identity/routing lookup copied sealed receipts"
            return original_copy(record)

        monkeypatch.setattr(ledger, "_copy_group", copy_unsealed_group)
        request, _ = _run(mgr.generate_for_finalization({"prompt": "p", "idx": 0}))

        assert len(request.receipts) == 2
        assert request.resolved_agent_name == "resolved-agent"
        assert request.attribution_key == "resolved-agent"

    @pytest.mark.parametrize("granularity", list(RecoveryGranularity))
    @pytest.mark.parametrize("materialized", [False, True])
    def test_resolved_route_survives_all_sealed_restore(
        self, granularity, materialized
    ):
        prompt = {
            "prompt": "p",
            "idx": 9,
            "extra_env_info": {"task_source": "source-not-agent-name"},
        }
        attribution_key = "usersim:train" if materialized else "resolved-agent"
        if materialized:
            prompt["extra_env_info"] = {
                "task_id": {"taskset": "usersim:train", "task_id": "1"},
                "task_input": {},
            }
        first = _make_capture_manager(
            _FakeCaptureBuffer(),
            recovery_config=RolloutRecoveryConfig(target_level=granularity),
            verify_fields=(
                [{"agent_ref": None, "attribution_key": attribution_key}] * 2
                if materialized
                else None
            ),
        )
        request, _ = _run(first.generate_for_finalization(prompt))
        assert request.attribution_key == attribution_key
        assert request.rollout_category == (
            "usersim:train" if materialized else "source-not-agent-name"
        )
        assert request.resolved_agent_name == (
            None if materialized else "resolved-agent"
        )
        assert "agent_ref" not in prompt["extra_env_info"]

        async def unexpected_rollout(_sample):
            pytest.fail("all-sealed recovery must not regenerate to resolve routing")

        restored = _make_capture_manager(
            _FakeCaptureBuffer(), on_run=unexpected_rollout
        )
        _with_cut(
            restored._tq_buffer,
            lambda cut: restored.recovery_ledger.load_state_dict(
                cut, first.recovery_ledger.state_dict()
            ),
        )
        _with_cut(
            restored._tq_buffer,
            lambda cut: restored.recovery_ledger.prepare_for_restart(cut),
        )
        recovered, _ = _run(
            restored.generate_for_finalization(
                prompt, lineage_group_id=request.group_id
            )
        )
        assert recovered.attribution_key == attribution_key
        assert recovered.rollout_category == request.rollout_category
        assert recovered.resolved_agent_name == request.resolved_agent_name
        assert recovered.receipts == request.receipts
        assert restored._impl.seen_generation_indices is None

    def test_restored_gym_turn_sends_and_records_each_row_task_index(self) -> None:
        """A continued sibling keeps its task index; a restarted one takes a fresh one."""
        prompt = {
            "prompt": "p",
            "idx": 0,
            "message_log": [],
            "extra_env_info": {"task_source": "workplace_assistant"},
        }
        first = _make_capture_manager(
            _FakeCaptureBuffer(),
            recovery_config=RolloutRecoveryConfig(
                target_level=RecoveryTargetLevel.TURN
            ),
        )
        group_id = _with_cut(
            first._tq_buffer,
            lambda cut: first.reserve_prompt_group(
                cut, prompt, target_step=None, admitted=True
            ),
        )
        _with_cut(
            first._tq_buffer,
            lambda cut: first.recovery_ledger.mark_group_dispatched(
                cut,
                group_id,
                environment_instance_id="nemo_gym/replica-0",
                environment_task_indices={0: 5, 1: 5},
            ),
        )

        restored = _make_capture_manager(_FakeCaptureBuffer())
        _with_cut(
            restored._tq_buffer,
            lambda cut: restored.recovery_ledger.load_state_dict(
                cut, first.recovery_ledger.state_dict()
            ),
        )
        # Gym restored only sibling 0's episode, so sibling 1 starts over.
        episode = restored.recovery_ledger.get_group(group_id).environment_episode(0)
        _with_cut(
            restored._tq_buffer,
            lambda cut: restored.recovery_ledger.prepare_for_restart(
                cut,
                continued_attempts={
                    ("nemo_gym/replica-0", episode.rollout_id, episode.attempt)
                },
            ),
        )

        class _RecordingGymMethod:
            def __init__(self) -> None:
                self.sent_task_indices: dict[int, int] = {}

            def options(self, **kwargs):
                del kwargs
                return self

            def remote(self, inputs, timer_prefix, per_prompt=False):
                del timer_prefix, per_prompt
                for row in inputs:
                    self.sent_task_indices[row["_rowidx"]] = row[
                        NEMO_GYM_TASK_INDEX_KEY
                    ]
                return self._stream(inputs)

            async def _stream(self, inputs):
                async def result(row):
                    rollout_id = row["_ng_rollout_id"]
                    return (
                        row["_rowidx"],
                        {"name": "agent"},
                        {
                            "input_message_log": [],
                            "message_log": [],
                            "full_result": {"reward": 1.0},
                            "receipt": {
                                "capture_key": rollout_id,
                                "manifest": [{"staging_key": f"{rollout_id}/call"}],
                            },
                            "rollout_id": rollout_id,
                            "scored_text_checks": (False, False),
                        },
                        None,
                    )

                for row in inputs:
                    yield result(row)

        method = _RecordingGymMethod()
        restored._impl = _make_gym_impl(method)
        restored._impl.set_next_nemo_gym_task_index(9)

        _run(restored.generate_for_finalization(prompt, lineage_group_id=group_id))

        assert method.sent_task_indices == {0: 5, 1: 9}
        siblings = restored.recovery_ledger.get_group(group_id).siblings
        assert siblings[0].current_attempt.environment_attempt == 1
        assert [s.current_attempt.environment_task_index for s in siblings] == [5, 9]

    def test_terminal_gym_episode_is_not_retried(self) -> None:
        attempts = 0

        async def fail_terminal(_sample: object) -> None:
            nonlocal attempts
            attempts += 1
            raise GymTerminalEpisodeFailure("resources rejected this task")

        buf = _FakeCaptureBuffer()
        mgr = _make_capture_manager(buf, on_run=fail_terminal)
        mgr._retry_policy = RolloutRetryPolicy.single_attempt(
            max_infra_attempts=3,
            max_data_attempts=3,
            backoff_base_s=0.0,
        )

        with pytest.raises(GymTerminalEpisodeFailure, match="resources rejected"):
            _run(mgr.generate_for_finalization({"prompt": "p", "idx": 0}))

        assert attempts == 1
        assert len(buf.abort_calls) == 1

    @pytest.mark.parametrize(
        ("error_type", "attempts"),
        [(ValueError, 2), (GymTerminalEpisodeFailure, 1)],
    )
    @pytest.mark.parametrize("caller_reserved", [False, True])
    def test_prompt_out_of_data_budget_is_skipped_and_counted(
        self, error_type: type[Exception], attempts: int, caller_reserved: bool
    ) -> None:
        """The method discards a group it reserved and leaves a caller's group to the caller."""
        calls = 0

        async def fail(_sample: object) -> None:
            nonlocal calls
            calls += 1
            raise error_type("bad prompt")

        buf = _FakeCaptureBuffer()
        mgr = _make_capture_manager(
            buf,
            on_run=fail,
            retry_policy=RolloutRetryPolicy.single_attempt(
                max_data_attempts=2, max_skipped_prompts=1
            ),
        )
        prompt = {"prompt": "p", "idx": 0}
        group_id = None
        if caller_reserved:
            group_id = _with_cut(
                buf,
                lambda cut: mgr.reserve_prompt_group(
                    cut, prompt, target_step=None, admitted=True
                ),
            )

        captured = _run(
            mgr.generate_for_finalization(prompt, lineage_group_id=group_id)
        )

        assert captured is None
        assert calls == attempts
        assert buf.commit_calls == []
        assert mgr._skipped_prompts == 1
        assert mgr.stats.skipped == 1
        assert mgr.stats.data_failures_by_reason == {error_type.__name__: 1}
        assert len(mgr.recovery_ledger) == int(caller_reserved)
        assert group_id is None or group_id in mgr.recovery_ledger

    def test_skip_limit_raises_the_error_of_generate_and_push(self) -> None:
        async def fail(_sample: object) -> None:
            raise ValueError("bad prompt")

        policy = RolloutRetryPolicy.single_attempt(max_skipped_prompts=1)
        capture = _make_capture_manager(
            _FakeCaptureBuffer(), on_run=fail, retry_policy=policy
        )
        plain = _make_manager(_FakeBuffer(), _FakeImpl(on_run=fail), policy)

        assert (
            _run(capture.generate_for_finalization({"prompt": "p", "idx": 0})) is None
        )
        assert _run(plain.generate_and_push({"prompt": "p", "idx": 0})) is (
            RolloutOutcome.SKIPPED
        )
        with pytest.raises(RolloutDataFailure) as from_capture:
            _run(capture.generate_for_finalization({"prompt": "p", "idx": 1}))
        with pytest.raises(RolloutDataFailure) as from_plain:
            _run(plain.generate_and_push({"prompt": "p", "idx": 1}))

        assert str(from_capture.value) == str(from_plain.value)
        assert "exceeding max_skipped_prompts=1" in str(from_capture.value)
        assert isinstance(from_capture.value.__cause__, ValueError)
        assert capture._skipped_prompts == plain._skipped_prompts == 1

    def test_default_skip_budget_raises_the_original_failure(self) -> None:
        error = ValueError("bad prompt")
        calls = 0

        async def fail(_sample: object) -> None:
            nonlocal calls
            calls += 1
            raise error

        mgr = _make_capture_manager(
            _FakeCaptureBuffer(),
            on_run=fail,
            retry_policy=RolloutRetryPolicy.single_attempt(max_data_attempts=2),
        )

        with pytest.raises(ValueError) as raised:
            _run(mgr.generate_for_finalization({"prompt": "p", "idx": 0}))

        assert raised.value is error
        assert calls == 2
        assert mgr.stats.skipped == 0

    def test_request_carries_env_mask_flags(self):
        buf = _FakeCaptureBuffer()
        mgr = _make_capture_manager(
            buf,
            # One row flagged through the first-class field alone, one through
            # the nested mapping beside a false first-class field (what a
            # nested-only environment emits on a Gym that defaults the
            # first-class field to False), and one unflagged.
            num_generations=3,
            verify_fields=[
                {"mask_sample": True},
                {"mask_sample": False, "instance_config": {"mask_sample": True}},
                {"other": 1},
            ],
        )

        request, _ = _run(mgr.generate_for_finalization({"prompt": "p", "idx": 0}))

        # The gym mask flag is read from env_extras exactly like the token
        # path's _mask_sample_flags: either form flags the row. truncated is
        # not part of this request -- the dispatcher has no real tokens to
        # measure it from; the finalizer computes it from each row's rebuilt
        # length instead.
        assert request.mask_sample == (True, True, False)
        # Only grpo.masked_reward_policy=exclude_infra asks for the flags.
        assert request.infra_failure is None

    @pytest.mark.parametrize("granularity", list(RecoveryGranularity))
    @pytest.mark.parametrize(
        "policy_failure_kinds, expected",
        [
            (frozenset({"agent_timeout"}), (True, False, False)),
            (None, None),
        ],
    )
    def test_request_carries_infra_failure_flags(
        self, policy_failure_kinds, expected, granularity
    ):
        """The receipt path classifies masks like the native payload path: a
        mask with no failure_kind (OSWorld's evaluator error) is an
        infrastructure failure, a listed policy kind is not, and an unmasked
        row never is. The raw kind is sealed in the recovery ledger."""
        buf = _FakeCaptureBuffer()
        mgr = _make_capture_manager(
            buf,
            num_generations=3,
            verify_fields=[
                {"mask_sample": True},
                {"mask_sample": True, "failure_kind": "agent_timeout"},
                {"mask_sample": False, "failure_kind": "judge_failed"},
            ],
            policy_failure_kinds=policy_failure_kinds,
            recovery_config=RolloutRecoveryConfig(default_granularity=granularity),
        )

        request, _ = _run(mgr.generate_for_finalization({"prompt": "p", "idx": 0}))

        assert request.mask_sample == (True, True, False)
        assert request.infra_failure == expected
        assert mgr.recovery_ledger.finalization_inputs(request.group_id)[7] == [
            None,
            "agent_timeout",
            "judge_failed",
        ]

    def test_mints_ids_and_returns_metadata_request(self):
        buf = _FakeCaptureBuffer()
        mgr = _make_capture_manager(buf)

        request, rollout_metrics = _run(
            mgr.generate_for_finalization(
                {"prompt": "p", "idx": 0, "loss_multiplier": 0.25}, target_step=5
            )
        )

        # Rollout ids were minted from the reserved group id and threaded
        # end to end: reserve -> impl -> metadata-only actor request.
        (group_id,) = buf._slots
        canonical_ids = [f"{group_id}_g0", f"{group_id}_g1"]
        attempt_ids = buf.reserve_rollout_ids[0]
        assert attempt_ids is not None
        assert all(
            attempt_id.startswith(f"{canonical_id}_a")
            for attempt_id, canonical_id in zip(attempt_ids, canonical_ids)
        )
        assert mgr._impl.seen_rollout_ids == attempt_ids
        assert request.group_id == group_id
        assert request.prompt_idx == 0
        assert request.rollout_ids == tuple(attempt_ids)
        assert request.canonical_sample_ids == tuple(canonical_ids)
        assert [r["capture_key"] for r in request.receipts] == attempt_ids
        assert request.rewards == (0.5, 0.5)
        assert request.mask_sample == (False, False)
        assert request.loss_multiplier == 0.25
        assert request.fallback_weight_version == 7
        # The group's rollout metrics travel next to the request.
        assert rollout_metrics == {"agent/rollout_time_taken/mean": 12.5}
        # Finalization and commit are exclusively owned by the controller's
        # actor-pool path; the manager leaves the reservation unready.
        assert buf.commit_calls == []

    def test_a_row_resent_under_a_fresh_attempt_seals_under_its_new_id(self):
        """A row re-sent after a broken stream reports the re-minted ID, not the first one."""
        buf = _FakeCaptureBuffer()
        mgr = _make_capture_manager(buf)
        base_run = mgr._impl.run_rollout

        async def resend_row_1(sample, *, rollout_ids, generation_indices, **kwargs):
            # What _replace_unreturned_rows and the re-send's submitting() record.
            (group_id,) = buf._slots
            async with mgr._recovery_mutation() as cut:
                mgr._recovery_ledger.replace_dropped_dispatch(
                    cut, group_id, generation_indices=[1]
                )
                mgr._recovery_ledger.mark_group_dispatched(
                    cut, group_id, generation_indices=[1]
                )
            fresh = mgr._recovery_ledger.get_group(group_id).gate_rollout_ids
            assert fresh[1] != rollout_ids[1]
            return await base_run(
                sample,
                rollout_ids=fresh,
                generation_indices=generation_indices,
                **kwargs,
            )

        mgr._impl.run_rollout = resend_row_1

        request, _ = _run(mgr.generate_for_finalization({"prompt": "p", "idx": 0}))

        first_ids = buf.reserve_rollout_ids[0]
        assert request.rollout_ids[0] == first_ids[0]
        assert request.rollout_ids[1] != first_ids[1]

    def test_failed_dispatch_aborts_the_reservation(self):
        buf = _FakeCaptureBuffer()

        async def _boom(_sample):
            raise RuntimeError("rollout exploded")

        mgr = _make_capture_manager(buf, on_run=_boom)
        events = []
        mgr.recovery_ledger.set_event_sink(
            lambda event, **fields: events.append((event, fields.get("reason")))
        )
        with pytest.raises(RuntimeError, match="rollout exploded"):
            _run(mgr.generate_for_finalization({"prompt": "p", "idx": 0}))
        assert len(buf.abort_calls) == 1
        assert ("attempt_abandoned", "failed") in events

    def test_failure_after_rollout_aborts_the_reservation(self, monkeypatch):
        buf = _FakeCaptureBuffer()
        mgr = _make_capture_manager(buf)

        def _boom(group_id):
            raise RuntimeError("ledger exploded")

        monkeypatch.setattr(mgr._recovery_ledger, "finalization_inputs", _boom)
        with pytest.raises(RuntimeError, match="ledger exploded"):
            _run(mgr.generate_for_finalization({"prompt": "p", "idx": 0}))
        assert len(buf.abort_calls) == 1

    def test_exhausted_capture_cleans_internally_owned_recovery_group(self, capsys):
        buf = _FakeCaptureBuffer()
        mgr = _make_capture_manager(buf)
        mgr._retry_policy = RolloutRetryPolicy.single_attempt(
            max_consecutive_dropped_prompts=1
        )

        class _PartialCaptureImpl:
            async def run_rollout(
                self,
                _sample,
                *,
                rollout_ids=None,
                generation_indices=None,
                on_completion=None,
                recovery_granularity=RecoveryGranularity.SIBLING,
                environment_instance_id=None,
                dispatch_recorder=None,
            ):
                del _sample, recovery_granularity
                generation_index = generation_indices[0]
                rollout_id = rollout_ids[generation_index]
                receipt = {
                    "capture_key": rollout_id,
                    "manifest": [{"staging_key": f"{rollout_id}/call"}],
                }
                completion = _receipt_record([rollout_id], [receipt]).completions[0]
                await on_completion(generation_index, completion)
                raise GenerationUnavailable("worker disappeared")

        mgr._impl = _PartialCaptureImpl()

        request = _run(mgr.generate_for_finalization({"prompt": "p", "idx": 0}))

        assert request is None
        assert len(mgr.recovery_ledger) == 0
        first_rollout_ids = buf.reserve_rollout_ids[0]
        assert first_rollout_ids is not None
        assert buf.cleared_staging_key_batches == [[f"{first_rollout_ids[0]}/call"]]
        assert (
            "dropping capture prompt idx=0 after 1 infrastructure failure(s) "
            "(GenerationUnavailable: worker disappeared) [consecutive drop 1/1]"
            in capsys.readouterr().out
        )

    @pytest.mark.parametrize("caller_reserved", [False, True])
    def test_skipped_prompt_clears_staged_rows_only_of_its_own_group(
        self, caller_reserved: bool
    ) -> None:
        """One sibling seals, then the prompt fails for its data and is skipped."""
        buf = _FakeCaptureBuffer()
        mgr = _make_capture_manager(
            buf,
            retry_policy=RolloutRetryPolicy.single_attempt(max_skipped_prompts=1),
        )

        class _PartialCaptureImpl:
            async def run_rollout(
                self,
                _sample,
                *,
                rollout_ids=None,
                generation_indices=None,
                on_completion=None,
                recovery_granularity=RecoveryGranularity.SIBLING,
                environment_instance_id=None,
                dispatch_recorder=None,
            ):
                del _sample, recovery_granularity
                generation_index = generation_indices[0]
                rollout_id = rollout_ids[generation_index]
                receipt = {
                    "capture_key": rollout_id,
                    "manifest": [{"staging_key": f"{rollout_id}/call"}],
                }
                completion = _receipt_record([rollout_id], [receipt]).completions[0]
                await on_completion(generation_index, completion)
                raise ValueError("bad prompt")

        mgr._impl = _PartialCaptureImpl()
        prompt = {"prompt": "p", "idx": 0}
        group_id = None
        if caller_reserved:
            group_id = _with_cut(
                buf,
                lambda cut: mgr.reserve_prompt_group(
                    cut, prompt, target_step=None, admitted=True
                ),
            )

        captured = _run(
            mgr.generate_for_finalization(prompt, lineage_group_id=group_id)
        )

        assert captured is None
        if caller_reserved:
            assert buf.cleared_staging_key_batches == []
            assert group_id in mgr.recovery_ledger
        else:
            first_rollout_ids = buf.reserve_rollout_ids[0]
            assert buf.cleared_staging_key_batches == [[f"{first_rollout_ids[0]}/call"]]
            assert len(mgr.recovery_ledger) == 0

    def test_cancel_after_controller_discard_preserves_cancelled_error(self):
        """A stale abort may delete lineage before rollout cleanup runs."""

        async def _scenario() -> None:
            started = asyncio.Event()

            async def _block(_sample: object) -> None:
                started.set()
                await asyncio.Event().wait()

            buf = _FakeCaptureBuffer()
            mgr = _make_capture_manager(buf, on_run=_block)
            task = asyncio.create_task(
                mgr.generate_for_finalization({"prompt": "p", "idx": 0})
            )
            await asyncio.wait_for(started.wait(), timeout=1.0)
            (group_id,) = buf._slots
            async with buf.data_plane_checkpoint_barrier.mutation() as cut:
                mgr.discard_prompt_group(cut, group_id)

            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            assert group_id not in mgr.recovery_ledger
            assert buf.abort_calls == [group_id]

        asyncio.run(_scenario())

    def test_retries_infrastructure_failure_with_stable_logical_ids(self):
        buf = _FakeCaptureBuffer()
        attempts = 0

        async def _fail_once(_sample):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise GenerationUnavailable("worker disappeared")

        mgr = _make_capture_manager(buf, on_run=_fail_once)
        mgr._retry_policy = RolloutRetryPolicy.single_attempt(
            max_infra_attempts=2,
            backoff_base_s=0.0,
        )

        request, _ = _run(mgr.generate_for_finalization({"prompt": "p", "idx": 4}))

        assert request.prompt_idx == 4
        assert attempts == 2
        assert len(buf.reserve_rollout_ids) == 2
        assert buf.reserve_rollout_ids[0] != buf.reserve_rollout_ids[1]
        assert len(buf.abort_calls) == 1
        assert buf.abort_calls[0] == request.group_id
        assert request.canonical_sample_ids == (
            f"{request.group_id}_g0",
            f"{request.group_id}_g1",
        )
        assert mgr.stats.as_metrics()["rollout/redispatch_total"] == 1.0

    def test_prompt_group_policy_retries_the_complete_live_cohort(self):
        buf = _FakeCaptureBuffer()
        mgr = _make_capture_manager(
            buf,
            recovery_config=RolloutRecoveryConfig(
                target_level=RecoveryTargetLevel.PROMPT_GROUP
            ),
        )
        mgr._retry_policy = RolloutRetryPolicy.single_attempt(
            max_infra_attempts=2,
            backoff_base_s=0.0,
        )

        class _PartialCaptureImpl:
            def __init__(self):
                self.generation_indices: list[list[int]] = []
                self.recovery_granularities: list[RecoveryGranularity] = []

            async def run_rollout(
                self,
                _sample,
                *,
                rollout_ids=None,
                generation_indices=None,
                on_completion=None,
                recovery_granularity=RecoveryGranularity.SIBLING,
                environment_instance_id=None,
                dispatch_recorder=None,
            ):
                indices = list(generation_indices)
                self.generation_indices.append(indices)
                self.recovery_granularities.append(recovery_granularity)
                completions = []
                for generation_index in indices:
                    rollout_id = rollout_ids[generation_index]
                    receipt = {
                        "capture_key": rollout_id,
                        "manifest": [{"staging_key": f"{rollout_id}/call"}],
                    }
                    completion = _receipt_record([rollout_id], [receipt]).completions[0]
                    completions.append(completion)
                    await on_completion(generation_index, completion)
                    if len(self.generation_indices) == 1:
                        raise GenerationUnavailable("worker disappeared")
                return PromptGroupRecord(
                    prompt_idx=0,
                    prompt=[],
                    extra_env_info={},
                    metadata={"task_name": "nemo_gym"},
                    completions=completions,
                    rollout_metrics={},
                )

        impl = _PartialCaptureImpl()
        mgr._impl = impl

        request, _ = _run(mgr.generate_for_finalization({"prompt": "p", "idx": 9}))

        assert request.prompt_idx == 9
        assert impl.generation_indices == [[0, 1], [0, 1]]
        assert impl.recovery_granularities == [
            RecoveryGranularity.PROMPT_GROUP,
            RecoveryGranularity.PROMPT_GROUP,
        ]
        first_ids, second_ids = buf.reserve_rollout_ids
        assert first_ids is not None and second_ids is not None
        assert second_ids[0] != first_ids[0]
        assert second_ids[1] != first_ids[1]
        assert request.rollout_ids == (second_ids[0], second_ids[1])

    def test_partial_sibling_retry_drops_the_groups_rollout_metrics(self):
        buf = _FakeCaptureBuffer()
        mgr = _make_capture_manager(buf)
        mgr._retry_policy = RolloutRetryPolicy.single_attempt(
            max_infra_attempts=2,
            backoff_base_s=0.0,
        )

        class _SealOneThenFailImpl:
            def __init__(self):
                self.generation_indices: list[list[int]] = []

            async def run_rollout(
                self,
                _sample,
                *,
                rollout_ids=None,
                generation_indices=None,
                on_completion=None,
                recovery_granularity=RecoveryGranularity.SIBLING,
                **_kwargs,
            ):
                indices = list(generation_indices)
                self.generation_indices.append(indices)
                for generation_index in indices:
                    rollout_id = rollout_ids[generation_index]
                    receipt = {
                        "capture_key": rollout_id,
                        "manifest": [{"staging_key": f"{rollout_id}/call"}],
                    }
                    completion = _receipt_record([rollout_id], [receipt]).completions[0]
                    await on_completion(generation_index, completion)
                    if len(self.generation_indices) == 1:
                        raise GenerationUnavailable("worker disappeared")
                return PromptGroupRecord(
                    prompt_idx=0,
                    prompt=[],
                    extra_env_info={},
                    metadata={"task_name": "nemo_gym"},
                    completions=[],
                    rollout_metrics={"agent/rollout_time_taken/mean": 12.5},
                )

        impl = _SealOneThenFailImpl()
        mgr._impl = impl

        _, rollout_metrics = _run(
            mgr.generate_for_finalization({"prompt": "p", "idx": 9})
        )

        # Sibling 0 sealed before the failure, so the retry ran only sibling 1;
        # its metrics would under-report the group and are dropped.
        assert impl.generation_indices == [[0, 1], [1]]
        assert rollout_metrics == {}

    def test_prompt_group_restore_redispatches_every_sibling(self):
        recovery_config = RolloutRecoveryConfig(
            target_level=RecoveryTargetLevel.PROMPT_GROUP
        )
        first = _make_capture_manager(
            _FakeCaptureBuffer(), recovery_config=recovery_config
        )
        prompt = {"prompt": "p", "idx": 9}
        group_id = _with_cut(
            first._tq_buffer,
            lambda cut: first.reserve_prompt_group(cut, prompt, target_step=7),
        )
        _with_cut(
            first._tq_buffer,
            lambda cut: first.recovery_ledger.mark_group_dispatched(cut, group_id),
        )

        restored = _make_capture_manager(
            _FakeCaptureBuffer(),
            # The saved group policy wins over the new process configuration.
            recovery_config=RolloutRecoveryConfig(
                target_level=RecoveryTargetLevel.SIBLING
            ),
        )
        _with_cut(
            restored._tq_buffer,
            lambda cut: restored.recovery_ledger.load_state_dict(
                cut, first.recovery_ledger.state_dict()
            ),
        )
        _with_cut(
            restored._tq_buffer,
            lambda cut: restored.recovery_ledger.prepare_for_restart(cut),
        )

        request, _ = _run(
            restored.generate_for_finalization(
                prompt,
                target_step=7,
                lineage_group_id=group_id,
            )
        )

        assert request.prompt_idx == 9
        assert restored._impl.seen_generation_indices == [0, 1]
        assert (
            restored._impl.seen_recovery_granularity is RecoveryGranularity.PROMPT_GROUP
        )


def test_capture_completion_preserves_checks_and_raw_reward_until_finalization():
    from nemo_rl.experience.reward_penalties import RewardChecks

    impl = _nemo_gym_impl(
        True, {"penalize_empty_final_answer": True}, log_full_result_tables=True
    )
    checks = RewardChecks(False, True, True)
    result = {
        "rollout_id": "r",
        "receipt": {"capture_key": "r", "manifest": []},
        "reward_checks": checks,
        "message_log": [],
        "input_message_log": [],
        "full_result": {"reward": -2.0, "response": {"output": []}},
    }
    completions, counts, _ = impl._results_to_completions([result])
    assert completions[0].reward == -2.0
    assert completions[0].env_extras["ng_reward_checks"] == checks
    assert sum(counts.values()) == 0
    assert impl._compute_reward_penalty_metrics(counts, 0) == {}
    metrics = impl._compute_rollout_metrics(completions, "agent")
    assert not any(k.startswith(("total_reward/", "agent/reward/")) for k in metrics)


@pytest.mark.parametrize("granularity", list(RecoveryGranularity))
def test_capture_manager_forwards_reward_components_to_reassembly(
    monkeypatch, granularity
):
    components = {"reward/correctness": 0.5, "reward/format": 0.0}
    original = _receipt_record

    def with_components(*args, **kwargs):
        record = original(*args, **kwargs)
        for completion in record.completions:
            completion.reward_components = dict(components)
        return record

    monkeypatch.setattr(f"{__name__}._receipt_record", with_components)
    mgr = _make_capture_manager(
        _FakeCaptureBuffer(),
        recovery_config=RolloutRecoveryConfig(
            target_level=RecoveryTargetLevel(granularity.value)
        ),
    )
    request, _ = _run(mgr.generate_for_finalization({"prompt": "p", "idx": 0}))
    assert request.reward_components == (components, components)


@pytest.mark.parametrize("granularity", list(RecoveryGranularity))
def test_forest_capture_manager_skips_reward_components_sealing_and_forwarding(
    monkeypatch, granularity
):
    from nemo_rl.experience.rollout_reassembler import (
        ActionOutputFlags,
        RolloutSelection,
    )

    selection = RolloutSelection(
        response_ids=("resp-0",),
        action_flags=(ActionOutputFlags(False, False),),
    )
    components = {"reward/correctness": 0.5, "reward/format": 0.0}
    original = _receipt_record

    def with_forest_and_components(*args, **kwargs):
        record = original(*args, **kwargs)
        for completion in record.completions:
            for entry in completion.env_extras["ng_receipt"]["manifest"]:
                entry["model_call_id"] = "call"
            completion.env_extras["ng_logical_selection"] = selection
            completion.reward_components = dict(components)
        return record

    monkeypatch.setattr(
        "nemo_rl.experience.rollout_recovery._owned_staging_key",
        lambda owner, call_id, source: f"{source or owner}/{call_id}",
    )
    monkeypatch.setattr(f"{__name__}._receipt_record", with_forest_and_components)
    mgr = _make_capture_manager(
        _FakeCaptureBuffer(),
        recovery_config=RolloutRecoveryConfig(
            target_level=RecoveryTargetLevel(granularity.value)
        ),
    )
    mgr._forest_training = True
    request, _ = _run(mgr.generate_for_finalization({"prompt": "p", "idx": 0}))
    assert request.logical_selections == (selection, selection)
    assert request.reward_components is None
    group = mgr.recovery_ledger.get_group(request.group_id)
    assert [s.current_attempt.reward_components for s in group.siblings] == [None, None]


def _components_by_generation(monkeypatch, by_generation):
    """Give sibling ``i`` of a capture manager's group ``by_generation[i]``.

    Returns the ``verify_fields`` to build that manager with.
    """
    original = _receipt_record

    def with_components(*args, **kwargs):
        record = original(*args, **kwargs)
        for completion in record.completions:
            index = completion.env_extras.pop("generation_index")
            completion.reward_components = by_generation[index]
        return record

    monkeypatch.setattr(f"{__name__}._receipt_record", with_components)
    return [{"generation_index": index} for index in range(len(by_generation))]


@pytest.mark.parametrize("saved_schema", [11, ROLLOUT_RECOVERY_SCHEMA_VERSION])
def test_restored_sibling_reward_components_join_the_regenerated_siblings(
    monkeypatch, saved_schema
):
    sealed_components = {"reward/correctness": 0.0, "reward/format": 0.5}
    new_components = {"reward/correctness": 1.0, "reward/format": 0.5}
    verify_fields = _components_by_generation(monkeypatch, [None, new_components])
    first = _make_capture_manager(_FakeCaptureBuffer())
    prompt = {"prompt": "p", "idx": 9}
    group_id = _with_cut(
        first._tq_buffer,
        lambda cut: first.reserve_prompt_group(cut, prompt, target_step=7),
    )
    ledger = first.recovery_ledger
    _with_cut(first._tq_buffer, lambda cut: ledger.mark_group_dispatched(cut, group_id))
    gate_id = ledger.get_group(group_id).gate_rollout_id(0)
    _with_cut(
        first._tq_buffer,
        lambda cut: ledger.mark_sibling_sealed(
            cut,
            group_id,
            generation_index=0,
            gate_rollout_id=gate_id,
            receipt={
                "capture_key": gate_id,
                "manifest": [{"staging_key": f"{gate_id}/call"}],
            },
            reward=0.5,
            mask_sample=False,
            resolved_agent_name="resolved-agent",
            reward_components=sealed_components,
        ),
    )
    state = ledger.state_dict()
    if saved_schema == 11:
        state["schema_version"] = saved_schema
        for sibling in state["groups"][0]["siblings"]:
            for attempt in sibling["attempts"]:
                del attempt["reward_components"]

    restored = _make_capture_manager(_FakeCaptureBuffer(), verify_fields=verify_fields)
    _with_cut(
        restored._tq_buffer,
        lambda cut: restored.recovery_ledger.load_state_dict(cut, state),
    )
    _with_cut(
        restored._tq_buffer,
        lambda cut: restored.recovery_ledger.prepare_for_restart(cut),
    )
    request, _ = _run(
        restored.generate_for_finalization(
            prompt, target_step=7, lineage_group_id=group_id
        )
    )
    assert restored._impl.seen_generation_indices == [1]
    assert request.reward_components == (
        None if saved_schema == 11 else sealed_components,
        new_components,
    )


@pytest.mark.parametrize("granularity", list(RecoveryGranularity))
def test_capture_manager_seals_checks_and_forwards_them_to_reassembly(
    monkeypatch, granularity
):
    from nemo_rl.experience.reward_penalties import RewardChecks, RewardLogContext

    checks = RewardChecks(True, True, True)
    log_context = RewardLogContext("agent", '{"answer":"ok"}')
    original = _receipt_record

    def with_checks(*args, **kwargs):
        record = original(*args, **kwargs)
        for completion in record.completions:
            completion.env_extras["ng_reward_checks"] = checks
            completion.env_extras["ng_reward_log_context"] = log_context
        return record

    monkeypatch.setattr(f"{__name__}._receipt_record", with_checks)
    mgr = _make_capture_manager(
        _FakeCaptureBuffer(),
        recovery_config=RolloutRecoveryConfig(
            target_level=RecoveryTargetLevel(granularity.value)
        ),
    )
    request, _ = _run(mgr.generate_for_finalization({"prompt": "p", "idx": 0}))
    assert request.rewards == (0.5, 0.5)
    assert request.reward_checks == (checks, checks)
    assert request.reward_log_contexts == (log_context, log_context)
    restored = RolloutRecoveryLedger.from_state_dict(mgr.recovery_ledger.state_dict())
    assert (
        tuple(restored.finalization_inputs(request.group_id)[5])
        == request.reward_checks
    )
    assert (
        tuple(restored.finalization_inputs(request.group_id)[6])
        == request.reward_log_contexts
    )


@pytest.mark.parametrize("honor_mask", [False, True])
def test_receipt_raw_metrics_preserve_mask_but_defer_reward(honor_mask: bool) -> None:
    impl = _nemo_gym_impl(honor_mask)
    result = _mask_gate_receipt_result()
    completions, _, _ = impl._results_to_completions([result])
    metrics = impl._compute_rollout_metrics(
        completions, "agent", full_results=[result["full_result"]]
    )
    assert metrics["agent/mask_sample/mean"] == 1.0
    assert not any("reward" in key for key in metrics)
    assert not any(
        "ng_receipt" in key or "ng_logical_selection" in key for key in metrics
    )
    assert ("mask_sample" in completions[0].env_extras) is honor_mask


def _scored_record(*rewards: float) -> PromptGroupRecord:
    return PromptGroupRecord(
        prompt_idx=0,
        prompt=[],
        extra_env_info=None,
        metadata={},
        completions=[
            SimpleNamespace(
                reward=reward, reward_original=None, env_extras=None, truncated=False
            )
            for reward in rewards
        ],
        rollout_metrics={},
    )


class TestStepRewardMetrics:
    def test_committed_group_is_tallied_under_its_target_step(self):
        buf = _FakeBuffer()
        mgr = _make_manager(buf, _FakeImpl(record=_scored_record(1.0, 0.0, 1.0, 0.0)))

        outcome = _run(mgr.generate_and_push({"idx": 0}, target_step=3))

        assert outcome is RolloutOutcome.COMMITTED
        metrics = mgr.drain_step_reward_metrics(3)
        assert metrics["generated_prompt_groups"] == 1.0
        assert metrics["zero_variance_prompt_groups"] == 0.0
        assert metrics["unfiltered_reward"] == pytest.approx(0.5)
        assert metrics["first_attempt_reward"] == pytest.approx(0.5)

    def test_dropped_zero_variance_group_still_counts_toward_the_reward(self):
        buf = _FakeBuffer()
        mgr = _make_manager(buf, _FakeImpl(record=_scored_record(0.0, 0.0, 0.0, 0.0)))
        mgr._filter_zero_variance_groups = True

        outcome = _run(mgr.generate_and_push({"idx": 0}, target_step=2))

        # FILTERED, not SKIPPED: the rollout succeeded, so the caller replaces it out
        # of the dynamic-sampling budget rather than the fault-tolerance one.
        assert outcome is RolloutOutcome.FILTERED
        assert len(buf.remove_calls) == 1
        metrics = mgr.drain_step_reward_metrics(2)
        assert metrics["generated_prompt_groups"] == 1.0
        assert metrics["zero_variance_prompt_groups"] == 1.0
        assert metrics["zero_variance_fraction"] == 1.0
        assert metrics["unfiltered_reward"] == 0.0

    def test_zero_variance_drop_clears_the_consecutive_drop_run(self):
        # Healthy filtered rollouts must reset consecutive infrastructure failures.
        buf = _FakeBuffer()
        mgr = _make_manager(buf, _FakeImpl(record=_scored_record(0.0, 0.0, 0.0, 0.0)))
        mgr._filter_zero_variance_groups = True
        mgr._consecutive_infra_drops = 3

        outcome = _run(mgr.generate_and_push({"idx": 0}, target_step=2))

        assert outcome is RolloutOutcome.FILTERED
        assert mgr._consecutive_infra_drops == 0

    def test_zero_variance_is_counted_even_when_the_filter_is_off(self):
        mgr = _make_manager(
            _FakeBuffer(), _FakeImpl(record=_scored_record(1.0, 1.0, 1.0, 1.0))
        )

        outcome = _run(mgr.generate_and_push({"idx": 0}, target_step=0))

        assert outcome is RolloutOutcome.COMMITTED
        assert mgr.drain_step_reward_metrics(0)["zero_variance_prompt_groups"] == 1.0

    def test_replacement_is_excluded_from_the_first_attempt_reward(self):
        mgr = _make_manager(
            _FakeBuffer(), _FakeImpl(record=_scored_record(1.0, 1.0, 0.0, 0.0))
        )

        _run(mgr.generate_and_push({"idx": 0}, target_step=0, replacement_index=1))

        metrics = mgr.drain_step_reward_metrics(0)
        assert metrics["unfiltered_reward"] == pytest.approx(0.5)
        assert "first_attempt_reward" not in metrics

    def test_unstamped_prompt_is_not_tallied(self):
        mgr = _make_manager(
            _FakeBuffer(), _FakeImpl(record=_scored_record(1.0, 0.0, 1.0, 0.0))
        )

        _run(mgr.generate_and_push({"idx": 0}))

        assert mgr._step_rewards == {}


@pytest.mark.parametrize("capture", [False, True])
def test_length_penalty_runs_after_group_collection_or_is_saved_for_capture(capture):
    from nemo_rl.utils.length_penalty import LengthPenaltyConfig, LengthPenaltyParams
    from nemo_rl.utils.timer import Timer

    class Remote:
        def options(self, **kwargs):
            return self

        def remote(self, pending, *args, **kwargs):
            async def value(row):
                index = row["_rowidx"]
                result = _mask_gate_receipt_result() if capture else _mask_gate_result()
                result["input_message_log"] = [{"role": "user", "token_ids": [9]}]
                result["full_result"]["response"] = {
                    "output": [
                        {
                            "type": "message",
                            "content": [{"text": "x" * (index + 1) * 10}],
                        }
                    ]
                }
                return index, {"name": "agent"}, result, None

            async def stream():
                for row in reversed(pending):
                    yield value(row)

            return stream()

    impl = _nemo_gym_impl(True)
    impl._length_penalty_config = LengthPenaltyConfig(
        default=LengthPenaltyParams(
            length_type="chars", group_total_length_penalty_coeff=0.2
        )
    )
    impl._num_generations_per_prompt = 2
    impl._task_to_env = {"nemo_gym": SimpleNamespace(run_rollouts=Remote())}
    inputs = [{"_rowidx": i, "agent_ref": {"name": "agent"}} for i in range(2)]
    completions, _, metrics = _run(impl._run_rollouts(inputs, Timer(), "test"))
    if capture:
        assert [completion.reward for completion in completions] == [1.0, 1.0]
        assert [
            completion.env_extras["ng_reward_checks"].length_penalty.answer_length
            for completion in completions
        ] == [10, 20]
        assert "length_penalty/adjusted_frac" not in metrics
    else:
        assert [completion.reward for completion in completions] == pytest.approx(
            [1.1, 0.9]
        )
        assert metrics["length_penalty/env_reward_mean"] == 1.0
        assert metrics["length_penalty/adjusted_frac"] == 1.0
