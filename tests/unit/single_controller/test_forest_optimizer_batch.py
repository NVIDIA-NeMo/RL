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

"""Actual train-pump/GRPO and PPO composition; storage, learners and sampler are doubles."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
import torch
from tensordict import TensorDict

from nemo_rl.algorithms.async_utils.replay_buffer import (
    DataPlaneCheckpointBarrier,
    TQReplayBuffer,
)
from nemo_rl.algorithms.async_utils.staleness_sampler import BaseSampler, InOrderSampler
from nemo_rl.algorithms.single_controller_utils.advantage_stage import AdvantageComputer
from nemo_rl.algorithms.single_controller_utils.config import (
    ForestConfig,
    TokenCaptureConfig,
)
from nemo_rl.data_plane import KVBatchMeta
from nemo_rl.data_plane.adapters.noop import NoOpDataPlaneClient
from nemo_rl.data_plane.schema import forest_step_padding_id
from tests.unit.single_controller.test_logical_advantage import (
    _batch,
    _controller,
    _ppo_controller,
)
from tests.unit.single_controller.test_single_controller_actor import (
    _DroppingSampler,
    _FullStepSampler,
    _NoOpTrainer,
    _NoOpValue,
    _SequenceSampler,
    _train_pump_controller,
)


def _setup(
    monkeypatch,
    *,
    failure=None,
    padding=True,
    batches: list[tuple[KVBatchMeta, TensorDict]] | None = None,
    plane: NoOpDataPlaneClient | None = None,
    loss: dict | None = None,
):
    if batches is None:
        batches = [
            _batch([("a", [(0.0, 2), (1.0, 1)])], padding=padding),
            _batch([("b", [(0.0, 3), (1.0, 2)])], padding=padding),
        ]
    num_prompts = len(batches)
    for meta, _ in batches:
        if meta.sequence_lengths is None:
            meta.sequence_lengths = [3] * meta.size
        for tag in meta.tags:
            tag["weight_version"] = 0
            tag.setdefault("uses_borrowed_input", tag["is_execution_padding"])
    if failure == "missing_version":
        del batches[0][0].tags[0]["weight_version"]
    elif failure == "boolean_version":
        batches[0][0].tags[0]["weight_version"] = False
    elif failure == "duplicate":
        batches[1] = batches[0]
    elif failure == "short":
        batches.pop()
    elif failure == "missing_segment":
        meta, data = batches[0]
        batches[0] = meta.subset([0, 2, 3]), data[[0, 2, 3]]
    metas = [meta for meta, _ in batches]
    sampler = (
        _FullStepSampler(metas[0])
        if failure == "group_tally"
        else _SequenceSampler(metas)
    )
    ctrl = _train_pump_controller(sampler=sampler)
    stage = _controller(*batches[0], loss=loss)
    ctrl._algo_cfg = stage._algo_cfg
    ctrl._algo_cfg.num_prompts_per_step = num_prompts
    ctrl._algo_cfg.max_num_steps = 1
    ctrl._master_config.grpo = ctrl._algo_cfg
    ctrl._master_config.loss_fn = stage._master_config.loss_fn
    ctrl._master_config.policy = {"train_global_batch_size": 2 * num_prompts}
    ctrl._master_config.token_capture = TokenCaptureConfig(
        enabled=True, forest=ForestConfig(enabled=True)
    )
    ctrl._async_cfg.rollout_failure.min_step_batch_fraction = 1
    ctrl._advantage_estimator = stage._advantage_estimator
    ctrl._step_log_dict = stage._step_log_dict
    if plane is None:
        plane = NoOpDataPlaneClient()
        plane.register_partition("train", [], 10, ["train"])
    for meta, data in batches:
        meta.partition_id = "train"
        data["prev_logprobs"] = torch.zeros_like(data["token_mask"])
        data["reference_policy_logprobs"] = data["prev_logprobs"].clone()
        data.setdefault("generation_logprobs", data["prev_logprobs"].clone())
        plane.put_samples(meta.sample_ids, "train", data, meta.tags)
    ctrl._dp_client = plane
    ctrl._advantage_stage_config = stage._advantage_stage_config
    ctrl._advantage_actors = []
    ctrl._train_data_dump_rows = 0
    ctrl._advantage_computer = AdvantageComputer(
        plane,
        config=ctrl._advantage_stage_config,
        advantage_estimator=ctrl._advantage_estimator,
    )
    ctrl._trainer = MagicMock(spec=_NoOpTrainer)
    ctrl._trainer.worker_group = MagicMock()
    ctrl._trainer.get_logprobs_from_meta = MagicMock()
    ctrl._trainer.get_reference_policy_logprobs_from_meta = MagicMock()
    ctrl._trainer.finish_train_step.return_value = {}
    ctrl._sync_weights = AsyncMock(return_value=0)
    ctrl._logger = MagicMock()
    monkeypatch.setattr(
        "nemo_rl.algorithms.single_controller.ray.cluster_resources", lambda: {}
    )
    monkeypatch.setattr(
        "nemo_rl.algorithms.single_controller.ray.get", lambda refs: None
    )
    return ctrl, metas


@pytest.mark.parametrize("padding", [False, True])
@pytest.mark.parametrize("logprobs", [False, True])
def test_train_pump_reuses_setup_router_validation(monkeypatch, padding, logprobs):
    ctrl, _ = _setup(monkeypatch, padding=padding)
    ctrl._policy_logprobs_required = logprobs
    ctrl._reference_logprobs_required = logprobs
    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=3))
    ctrl._trainer.worker_group.run_all_workers_single_data.assert_not_called()
    assert ctrl._trainer.train_microbatches_from_meta.call_count == 2
    assert ctrl._trainer.get_logprobs_from_meta.call_count == (2 if logprobs else 0)
    ctrl._trainer.finish_train_step.assert_called_once()


@pytest.mark.parametrize("tail", ["full", "short", "split"])
def test_reinforce_k_forest_requires_one_chunk_at_exhaustion(
    monkeypatch: pytest.MonkeyPatch, tail: str
) -> None:
    ctrl, metas = _setup(
        monkeypatch,
        failure="short" if tail == "short" else None,
        loss={
            "reinforce_k_beta": 0.001,
            "force_on_policy_ratio": True,
            "use_importance_sampling_correction": True,
            "reference_policy_kl_penalty": 0.0,
        },
    )
    ctrl._async_cfg.min_groups_for_streaming_train = 2
    ctrl._async_cfg.rollout_failure.min_step_batch_fraction = 0.5
    if tail == "full":
        ctrl._sampler = _FullStepSampler(metas[0].concat(metas[1]))
    # At EOF a custom sampler can legally return just one group per select.
    ctrl._sampler.closes_short_at_exhaustion = True
    ctrl._advantage_stage = AsyncMock(wraps=ctrl._advantage_stage)

    if tail == "split":
        with pytest.raises(ValueError, match="REINFORCE-K Forest requires one chunk"):
            asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=3))
        ctrl._trainer.finish_train_step.assert_not_called()
        ctrl._sync_weights.assert_not_awaited()
    else:
        asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=3))
        ctrl._trainer.finish_train_step.assert_called_once()
        assert ctrl._consumed_samples == len(metas)
    ctrl._advantage_stage.assert_awaited_once()
    ctrl._trainer.train_microbatches_from_meta.assert_called_once()


def test_data_exhausted_forest_step_below_floor_aborts_optimizer(monkeypatch):
    ctrl, _ = _setup(monkeypatch, failure="short")
    ctrl._rollout_runtime.steps_allowed_short.add(0)
    ctrl._rollout_runtime.batch_shortfall[0] = 1

    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=3))

    ctrl._trainer.abort_train_step.assert_called_once()
    ctrl._trainer.finish_train_step.assert_not_called()
    ctrl._sync_weights.assert_not_awaited()
    assert ctrl._consumed_samples == 0
    assert ctrl._train_steps == 1


@pytest.mark.parametrize("flag", [None, 0, "false"])
@pytest.mark.parametrize("field", ["is_execution_padding", "uses_borrowed_input"])
def test_malformed_input_layout_flag_fails_before_forward(monkeypatch, flag, field):
    ctrl, metas = _setup(monkeypatch, padding=False)
    ctrl._policy_logprobs_required = ctrl._reference_logprobs_required = True
    if flag is None:
        del metas[0].tags[0][field]
    else:
        metas[0].tags[0][field] = flag
    with pytest.raises(ValueError, match="padding flags"):
        asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=3))
    ctrl._trainer.prepare_for_lp_inference.assert_not_called()
    ctrl._trainer.get_logprobs_from_meta.assert_not_called()
    ctrl._trainer.get_reference_policy_logprobs_from_meta.assert_not_called()
    ctrl._trainer.train_microbatches_from_meta.assert_not_called()
    ctrl._trainer.finish_train_step.assert_not_called()


@pytest.mark.parametrize("async_versions", [False, True])
def test_complete_logical_batch_streams_all_segments_but_steps_once(
    monkeypatch, async_versions
):
    ctrl, metas = _setup(monkeypatch)
    if async_versions:
        ctrl._trainer_version = 3
        for meta in metas:
            for index, tag in enumerate(meta.tags):
                tag["weight_version"] = index % 3
    versions = [[tag["weight_version"] for tag in meta.tags] for meta in metas]

    def check_advantages(meta: KVBatchMeta, *, train_fields: tuple[str, ...]) -> dict:
        data = ctrl._dp_client.get_samples(
            sample_ids=meta.sample_ids,
            partition_id=meta.partition_id,
            select_fields=["advantages"],
        )
        for index, tag in enumerate(meta.tags):
            advantage = 0 if tag["is_execution_padding"] else tag["logical_slot"] - 0.5
            torch.testing.assert_close(
                data["advantages"][index],
                torch.full_like(data["advantages"][index], advantage),
            )
        return {}

    ctrl._trainer.train_microbatches_from_meta.side_effect = check_advantages

    async def exercise():
        if not async_versions:
            await asyncio.wait_for(ctrl._train_pump(), timeout=3)
            return
        buffer = TQReplayBuffer(
            ctrl._dp_client,
            "train",
            pad_value_dict={},
            include_message_violation_fields=False,
        )
        buffer.set_data_plane_checkpoint_barrier(ctrl._data_plane_checkpoint_barrier)
        for meta, row_versions in zip(metas, versions):
            group_id = meta.tags[0]["dispatch_group_id"]
            buffer.reserve(
                weight_version=min(row_versions),
                target_step=ctrl._trainer_version,
                group_id=group_id,
            )
            async with ctrl._data_plane_checkpoint_barrier.mutation() as cut:
                await buffer.commit_finalized(
                    cut, group_id, meta, min(row_versions), max(row_versions)
                )
        ctrl._buffer = buffer
        ctrl._sampler = InOrderSampler(buffer, max_lookahead_versions=2)
        await asyncio.wait_for(ctrl._train_pump(), timeout=3)
        assert buffer.meta_list == []

    asyncio.run(exercise())
    submitted = [
        call.args[0]
        for call in ctrl._trainer.train_microbatches_from_meta.call_args_list
    ]
    assert [meta.size for meta in submitted] == ([10] if async_versions else [4, 6])
    assert [key for meta in submitted for key in meta.sample_ids] == [
        key for meta in metas for key in meta.sample_ids
    ]
    ctrl._trainer.begin_train_step.assert_called_once_with(None)
    ctrl._trainer.finish_train_step.assert_called_once_with()
    assert ctrl._master_config.policy["train_global_batch_size"] == 4
    assert [tag["weight_version"] for meta in submitted for tag in meta.tags] == [
        value for row_versions in versions for value in row_versions
    ]
    assert ctrl._trainer_version == (4 if async_versions else 1)
    assert ctrl._train_steps == 1
    assert ctrl._consumed_samples == 2  # Existing counter is dataset prompts.
    ctrl._sync_weights.assert_awaited_once()
    assert not ctrl._dp_client.list_sample_ids("train")


@pytest.mark.parametrize(
    "failure,trained_chunks,reason",
    [
        ("missing_version", 0, "integer generation versions"),
        ("boolean_version", 0, "integer generation versions"),
        ("duplicate", 1, "new, complete logical groups"),
        ("short", 1, "before a complete training step"),
        ("group_tally", 0, "new, complete logical groups"),
        ("missing_segment", 0, "every segment exactly once"),
    ],
)
def test_invalid_logical_batch_never_completes_optimizer_step(
    monkeypatch, failure, trained_chunks, reason
):
    ctrl, _ = _setup(monkeypatch, failure=failure)
    initial_ids = set(ctrl._dp_client.list_sample_ids("train"))
    with pytest.raises((ValueError, RuntimeError), match=reason):
        asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=3))
    assert ctrl._trainer.train_microbatches_from_meta.call_count == trained_chunks
    ctrl._trainer.finish_train_step.assert_not_called()
    ctrl._sync_weights.assert_not_awaited()
    assert ctrl._trainer_version == ctrl._train_steps == ctrl._consumed_samples == 0
    assert set(ctrl._dp_client.list_sample_ids("train")) == initial_ids


@pytest.mark.parametrize("credit_in_evict", [False, True])
@pytest.mark.parametrize("padding", [False, True])
def test_forest_partial_step_matches_same_survivors_in_a_full_step(
    monkeypatch, credit_in_evict, padding
):
    """A drop changes the number of groups, not surviving owners' GRPO inputs."""
    reference, _ = _setup(
        monkeypatch,
        batches=[_batch([("a", [(0.0, 2), (1.0, 1)])], padding=padding)],
    )
    partial, metas = _setup(monkeypatch, failure="short", padding=padding)
    sampler = _DroppingSampler(metas[0], credit_in_evict=credit_in_evict)
    sampler.ctrl = partial
    partial._sampler = sampler
    partial._async_cfg.rollout_failure.min_step_batch_fraction = 0.5
    partial._rollout_exhausted.clear()
    captured = []
    for ctrl in (reference, partial):
        ids = ctrl._dp_client.list_sample_ids("train")
        ctrl._dp_client.put_samples(
            ids,
            "train",
            TensorDict(
                {
                    "input_ids": torch.arange(10, 10 + len(ids) * 3).reshape(
                        len(ids), 3
                    ),
                    "input_lengths": torch.full((len(ids),), 3),
                },
                batch_size=[len(ids)],
            ),
        )

        def collect(meta, *, train_fields):
            captured.append(
                ctrl._dp_client.get_samples(
                    sample_ids=meta.sample_ids,
                    partition_id=meta.partition_id,
                    select_fields=list(train_fields),
                ).clone()
            )
            return {}

        ctrl._trainer.train_microbatches_from_meta.side_effect = collect
        asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=3))
        ctrl._trainer.begin_train_step.assert_called_once_with(None)
        ctrl._trainer.finish_train_step.assert_called_once_with()
        ctrl._sync_weights.assert_awaited_once()
        assert ctrl._trainer_version == ctrl._train_steps == ctrl._consumed_samples == 1
        assert not ctrl._dp_client.list_sample_ids("train")
    assert len(captured) == 2
    for field in captured[0].keys():
        torch.testing.assert_close(captured[0][field], captured[1][field])
    assert captured[1]["advantages"].abs().sum() > 0
    assert (captured[1]["sample_mask"][:, None] * captured[1]["token_mask"]).sum() == 6
    assert reference._master_config.policy["train_global_batch_size"] == 2
    assert partial._master_config.policy["train_global_batch_size"] == 4
    metrics = partial._logger.log_metrics.call_args_list[0].args[0]
    assert metrics["dropped_prompt_groups"] == 1
    assert partial._rollout_runtime.batch_shortfall == {}


@pytest.mark.parametrize("fraction,dropped", [(0.75, 1), (0.5, 2)])
def test_forest_partial_step_enforces_floor_and_nonempty_batch(
    monkeypatch, fraction, dropped
):
    ctrl, _ = _setup(monkeypatch)
    ctrl._async_cfg.rollout_failure.min_step_batch_fraction = fraction
    ctrl._rollout_runtime.batch_shortfall[0] = dropped
    with pytest.raises(RuntimeError, match="below the floor"):
        asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=3))
    ctrl._trainer.train_microbatches_from_meta.assert_not_called()
    ctrl._trainer.finish_train_step.assert_not_called()
    assert ctrl._trainer_version == ctrl._train_steps == 0


@pytest.mark.parametrize("missing_sibling", [False, True])
def test_forest_partial_step_still_requires_complete_retained_groups(
    monkeypatch, missing_sibling
):
    batch = _batch([("a", [(0.0, 2), (1.0, 1)])], padding=False)
    meta, data = batch
    indices = [0, 1] if missing_sibling else [0, 2]
    ctrl, _ = _setup(monkeypatch, batches=[(meta.subset(indices), data[indices])])
    ctrl._algo_cfg.num_prompts_per_step = 2
    ctrl._master_config.policy["train_global_batch_size"] = 4
    ctrl._async_cfg.rollout_failure.min_step_batch_fraction = 0.5
    ctrl._rollout_runtime.batch_shortfall[0] = 1
    with pytest.raises(
        ValueError, match="every logical slot|every segment exactly once"
    ):
        asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=3))
    ctrl._trainer.train_microbatches_from_meta.assert_not_called()
    ctrl._trainer.finish_train_step.assert_not_called()
    assert ctrl._trainer_version == ctrl._train_steps == 0


def _ppo_setup(
    monkeypatch,
    *,
    streaming: bool = False,
    ppo_epochs: int = 1,
    critic_epochs: int = 2,
    **kwargs,
):
    """``_setup`` switched to PPO/GAE with a recording critic.

    Full-batch PPO receives the whole step as one chunk; streaming keeps one
    chunk per prompt group. Values are stored so the real GAE stage runs.
    """
    ctrl, metas = _setup(monkeypatch, **kwargs)
    stage = _ppo_controller(*_batch([("a", [(0.0, 1), (1.0, 1)])]))
    stage._algo_cfg.num_prompts_per_step = ctrl._algo_cfg.num_prompts_per_step
    stage._algo_cfg.max_num_steps = 1
    ctrl._algo_cfg = stage._algo_cfg
    ctrl._is_ppo = True
    ctrl._streaming_ppo = streaming
    # Forest PPO takes any group count (see resolve_ppo_chunk_alignment).
    min_groups = ctrl._async_cfg.min_groups_for_streaming_train
    ctrl._ppo_group_multiple = 1
    ctrl._ppo_min_remaining_groups = (
        (min_groups + 1) // 2 if min_groups < ctrl._algo_cfg.num_prompts_per_step else 0
    )
    ctrl._ppo_epochs = ppo_epochs
    ctrl._critic_ppo_epochs = critic_epochs
    calls: list[str] = []
    ctrl._value = _NoOpValue(calls, prefix="critic.")
    ctrl._value.train_from_meta = MagicMock(side_effect=ctrl._value.train_from_meta)
    ctrl._value_loss_fn = MagicMock(name="value_loss_fn")
    ctrl._advantage_estimator = stage._advantage_estimator
    ctrl._advantage_stage_config = stage._advantage_stage_config
    ctrl._advantage_computer = AdvantageComputer(
        ctrl._dp_client,
        config=ctrl._advantage_stage_config,
        advantage_estimator=ctrl._advantage_estimator,
    )
    ids = ctrl._dp_client.list_sample_ids("train")
    values = torch.rand(len(ids), 3, generator=torch.Generator().manual_seed(0))
    ctrl._dp_client.put_samples(
        ids, "train", TensorDict({"values": values}, batch_size=[len(ids)])
    )
    if not streaming and kwargs.get("failure") is None:
        ctrl._sampler = _FullStepSampler(metas[0].concat(*metas[1:]))
    ctrl._trainer.finish_train_step.side_effect = lambda: (
        calls.append("policy.finish_train_step") or {}
    )

    async def sync_weights(**kwargs) -> int:
        calls.append("refit")
        return 0

    ctrl._sync_weights = AsyncMock(side_effect=sync_weights)
    return ctrl, metas, calls


def _critic_calls(ctrl):
    return ctrl._value.train_from_meta.call_args_list


def test_full_batch_ppo_trains_every_forest_row_per_epoch(monkeypatch):
    ctrl, metas, calls = _ppo_setup(monkeypatch, ppo_epochs=2, critic_epochs=3)
    all_ids = [key for meta in metas for key in meta.sample_ids]
    assert len(all_ids) == 10  # Two padded groups, padding included.
    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=3))
    submitted = [
        call.args[0]
        for call in ctrl._trainer.train_microbatches_from_meta.call_args_list
    ]
    assert [meta.sample_ids for meta in submitted] == [all_ids, all_ids]
    # Full-batch PPO closes one policy optimizer step per actor epoch.
    assert ctrl._trainer.begin_train_step.call_count == 2
    assert calls.count("policy.finish_train_step") == 2
    critic = _critic_calls(ctrl)
    assert len(critic) == 3
    for call in critic:
        assert call.args[0].sample_ids == all_ids
        assert call.kwargs["gbs"] == len(all_ids)
    assert calls.index("refit") < calls.index("critic.prepare_for_training")
    ctrl._sync_weights.assert_awaited_once()
    assert ctrl._trainer_version == ctrl._train_steps == 1
    assert ctrl._consumed_samples == 2
    assert not ctrl._dp_client.list_sample_ids("train")


def _padded_chunks(chunks: list[list[str]], multiple: int) -> list[list[str]]:
    """Each chunk followed by its copies of its last row, up to the multiple."""
    return [
        ids + [forest_step_padding_id(ids[-1], k) for k in range(-len(ids) % multiple)]
        for ids in chunks
    ]


@pytest.mark.parametrize("streaming,multiple", [(False, 3), (True, 3), (True, 2)])
def test_forest_step_padding_trains_and_clears_copies(monkeypatch, streaming, multiple):
    """Step padding: both models see the copies; step cleanup deletes them."""
    ctrl, metas, _ = _ppo_setup(monkeypatch, streaming=streaming, padding=False)
    ctrl._master_config.token_capture = TokenCaptureConfig(
        enabled=True, forest=ForestConfig(enabled=True)
    )
    # Groups hold 3 and 5 real rows. Multiple 3: full batch pads 8 to 9, streaming
    # pads only the 5-row chunk; multiple 2 pads both streaming chunks.
    ctrl._forest_step_row_multiple = multiple
    ctrl._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()

    def get_values_from_meta(meta, **kwargs):
        # The real critic writes values for every row it is given, copies included.
        pad_ids = [sid for sid in meta.sample_ids if "_pad" in sid]
        if not pad_ids:
            return
        values = TensorDict(
            {"values": torch.zeros(len(pad_ids), 3)}, batch_size=[len(pad_ids)]
        )
        ctrl._dp_client.put_samples(pad_ids, "train", values)

    ctrl._value.get_values_from_meta = get_values_from_meta
    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=3))
    submitted = [
        call.args[0]
        for call in ctrl._trainer.train_microbatches_from_meta.call_args_list
    ]
    a_ids, b_ids = metas[0].sample_ids, metas[1].sample_ids
    expected = _padded_chunks(
        [a_ids, b_ids] if streaming else [a_ids + b_ids], multiple
    )
    assert [meta.sample_ids for meta in submitted] == expected
    all_ids = [sid for ids in expected for sid in ids]
    critic = _critic_calls(ctrl)
    assert critic
    for call in critic:
        assert call.args[0].sample_ids == all_ids
        assert call.kwargs["gbs"] == len(all_ids)
    metrics = ctrl._logger.log_metrics.call_args_list[0].args[0]
    assert metrics["forest_padding_rows"] == len(all_ids) - 8
    assert not ctrl._dp_client.list_sample_ids("train")


def test_forest_step_padding_runs_on_grpo(monkeypatch):
    ctrl, metas = _setup(monkeypatch, padding=False)
    ctrl._forest_step_row_multiple = 3
    ctrl._data_plane_checkpoint_barrier = DataPlaneCheckpointBarrier()
    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=3))
    submitted = [
        meta.sample_ids
        for meta in (
            call.args[0]
            for call in ctrl._trainer.train_microbatches_from_meta.call_args_list
        )
    ]
    real_ids = [sid for meta in metas for sid in meta.sample_ids]
    assert [sid for ids in submitted for sid in ids if "_pad" not in sid] == real_ids
    assert all(len(ids) % 3 == 0 for ids in submitted)
    pads = sum(len(ids) for ids in submitted) - len(real_ids)
    assert pads > 0
    metrics = ctrl._logger.log_metrics.call_args_list[0].args[0]
    assert metrics["forest_padding_rows"] == pads
    assert not ctrl._dp_client.list_sample_ids("train")


def test_streaming_ppo_steps_once_and_trains_critic_on_all_chunks(monkeypatch):
    ctrl, metas, calls = _ppo_setup(monkeypatch, streaming=True)
    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=3))
    submitted = [
        call.args[0]
        for call in ctrl._trainer.train_microbatches_from_meta.call_args_list
    ]
    assert [meta.sample_ids for meta in submitted] == [
        meta.sample_ids for meta in metas
    ]
    ctrl._trainer.begin_train_step.assert_called_once()
    assert calls.count("policy.finish_train_step") == 1
    all_ids = [key for meta in metas for key in meta.sample_ids]
    critic = _critic_calls(ctrl)
    assert len(critic) == 2
    for call in critic:
        assert call.args[0].sample_ids == all_ids
        assert call.kwargs["gbs"] == len(all_ids) == 10
    assert calls.count("critic.get_values_from_meta") == len(metas)
    # Policy update, then refit, then critic training.
    assert (
        calls.index("policy.finish_train_step")
        < calls.index("refit")
        < calls.index("critic.prepare_for_training")
    )
    assert ctrl._trainer_version == ctrl._train_steps == 1
    assert not ctrl._dp_client.list_sample_ids("train")


@pytest.mark.parametrize(
    "failure,trained_chunks,reason",
    [
        ("missing_version", 0, "integer generation versions"),
        ("boolean_version", 0, "integer generation versions"),
        ("duplicate", 1, "new, complete logical groups"),
        ("short", 1, "before a complete training step"),
        ("group_tally", 0, "new, complete logical groups"),
        ("missing_segment", 0, "every segment exactly once"),
    ],
)
def test_invalid_logical_batch_never_trains_critic_or_steps_ppo(
    monkeypatch, failure, trained_chunks, reason
):
    ctrl, _, calls = _ppo_setup(monkeypatch, streaming=True, failure=failure)
    initial_ids = set(ctrl._dp_client.list_sample_ids("train"))
    with pytest.raises((ValueError, RuntimeError), match=reason):
        asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=3))
    assert ctrl._trainer.train_microbatches_from_meta.call_count == trained_chunks
    assert "policy.finish_train_step" not in calls
    assert "critic.prepare_for_training" not in calls
    ctrl._value.train_from_meta.assert_not_called()
    ctrl._sync_weights.assert_not_awaited()
    assert ctrl._trainer_version == ctrl._train_steps == ctrl._consumed_samples == 0
    assert set(ctrl._dp_client.list_sample_ids("train")) == initial_ids


@pytest.mark.parametrize("streaming", [False, True])
def test_all_invalid_forest_owners_refuse_the_ppo_step(monkeypatch, streaming):
    """Full batch fails right after GAE; streaming fails when the step closes."""
    ctrl, _, calls = _ppo_setup(monkeypatch, streaming=streaming)
    ids = ctrl._dp_client.list_sample_ids("train")
    ctrl._dp_client.put_samples(
        ids,
        "train",
        TensorDict(
            {"mask_sample": torch.ones(len(ids), dtype=torch.bool)},
            batch_size=[len(ids)],
        ),
    )
    with pytest.raises(RuntimeError, match="no valid response tokens"):
        asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=3))
    assert calls.count("critic.get_values_from_meta") == (2 if streaming else 1)
    ctrl._trainer.train_microbatches_from_meta.assert_not_called()
    assert "policy.finish_train_step" not in calls
    ctrl._value.train_from_meta.assert_not_called()
    ctrl._sync_weights.assert_not_awaited()
    assert ctrl._trainer_version == ctrl._train_steps == 0


class _AligningDroppingSampler(_DroppingSampler):
    """Also applies the real sampler's group-alignment checks to each select."""

    def __init__(self, meta: KVBatchMeta, *, credit_in_evict: bool) -> None:
        super().__init__(meta, credit_in_evict=credit_in_evict)
        self.group_multiples: list[int] = []

    async def select(self, **kwargs):
        self.group_multiples.append(kwargs.get("group_multiple", 1))
        # No candidates, so this only validates and never claims.
        await BaseSampler._finalize_selection(
            self,
            [],
            kwargs["min_prompt_groups"],
            kwargs["max_prompt_groups"],
            group_multiple=kwargs.get("group_multiple", 1),
            min_remaining_groups=kwargs.get("min_remaining_groups", 0),
        )
        return await super().select(**kwargs)


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("credit_in_evict", [False, True])
def test_forest_ppo_partial_step_trains_critic_on_surviving_rows(
    monkeypatch, streaming, credit_in_evict
):
    """A dropped group shrinks both models' step to the surviving rows."""
    ctrl, metas, calls = _ppo_setup(monkeypatch, streaming=streaming, failure="short")
    sampler = _AligningDroppingSampler(metas[0], credit_in_evict=credit_in_evict)
    sampler.ctrl = ctrl
    ctrl._sampler = sampler
    ctrl._async_cfg.rollout_failure.min_step_batch_fraction = 0.5
    ctrl._rollout_exhausted.clear()
    asyncio.run(asyncio.wait_for(ctrl._train_pump(), timeout=3))
    survivors = metas[0].sample_ids
    assert len(survivors) == 4  # One group of three segments plus padding.
    if streaming:
        # Forest skips the streaming group alignment a drop cannot satisfy.
        assert set(sampler.group_multiples) == {1}
    (trained,) = ctrl._trainer.train_microbatches_from_meta.call_args_list
    assert trained.args[0].sample_ids == survivors
    assert calls.count("policy.finish_train_step") == 1
    critic = _critic_calls(ctrl)
    assert len(critic) == 2
    for call in critic:
        assert call.args[0].sample_ids == survivors
        assert call.kwargs["gbs"] == len(survivors)
    assert ctrl._trainer_version == ctrl._train_steps == ctrl._consumed_samples == 1
    metrics = ctrl._logger.log_metrics.call_args_list[0].args[0]
    assert metrics["dropped_prompt_groups"] == 1
    assert not ctrl._dp_client.list_sample_ids("train")
