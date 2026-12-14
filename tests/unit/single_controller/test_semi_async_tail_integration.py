# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from omegaconf import OmegaConf

from nemo_rl.algorithms.single_controller import SingleControllerActor
from nemo_rl.algorithms.single_controller_utils import setup as sc_setup
from nemo_rl.algorithms.single_controller_utils.config import (
    MasterConfig,
    validate_single_controller_config,
)
from nemo_rl.data.collate_fn import rl_collate_fn
from nemo_rl.data.interfaces import TaskDataSpec
from nemo_rl.data.processors import math_hf_data_processor
from nemo_rl.experience.rollout_manager import (
    AsyncRolloutImpl,
    use_native_rollout_generation,
)
from nemo_rl.experience.semi_async_rollout_gate import SemiAsyncRolloutGate
from nemo_rl.utils.config import load_config, register_omegaconf_resolvers
from nemo_rl.utils.timer import Timer


def _recipe(mode):
    register_omegaconf_resolvers()
    root = Path(__file__).resolve().parents[3]
    cfg = load_config(
        root / f"examples/configs/grpo_math_1B_vllm_{mode}_single_controller.yaml"
    )
    return OmegaConf.to_container(cfg, resolve=True)


def test_tail_and_reference_recipes_are_valid():
    for mode in ("tail", "colocated"):
        validate_single_controller_config(MasterConfig(**_recipe(mode)))


def test_tail_configuration_rejects_larger_policy_lag():
    cfg = _recipe("tail")
    cfg["async_rl"]["sampler"]["max_staleness_versions"] = 2
    with pytest.raises(ValueError, match="windowed sampling"):
        validate_single_controller_config(MasterConfig(**cfg))


def test_tail_estimate_requires_a_tail_pool():
    cfg = _recipe("colocated")
    cfg["async_rl"]["semi_async_tail_min_estimated_decode_tokens"] = 512
    with pytest.raises(ValueError, match="requires a semi-async tail pool"):
        validate_single_controller_config(MasterConfig(**cfg))


def test_math_decode_estimate_is_scheduler_metadata_only():
    tokenizer = MagicMock()
    tokenizer.apply_chat_template.return_value = "Solve this problem"
    tokenizer.return_value = {"input_ids": torch.tensor([[1, 2]])}
    datum = {
        "messages": [{"content": "1 + 1"}, {"content": "2"}],
        "task_name": "math",
        "estimated_decode_tokens": 512,
    }
    processed = math_hf_data_processor(datum, TaskDataSpec(), tokenizer, 32, 0)
    assert processed["estimated_decode_tokens"] == 512
    assert processed["extra_env_info"] == {"ground_truth": "2"}
    without_hint = math_hf_data_processor(
        {**datum, "estimated_decode_tokens": None}, TaskDataSpec(), tokenizer, 32, 1
    )
    assert rl_collate_fn([processed, without_hint])["estimated_decode_tokens"] == [
        512,
        None,
    ]
    assert "estimated_decode_tokens" not in rl_collate_fn([without_hint])
    with pytest.raises(ValueError, match="positive integer"):
        math_hf_data_processor(
            {**datum, "estimated_decode_tokens": True}, TaskDataSpec(), tokenizer, 32, 0
        )


def test_math_decode_cap_and_routing_hint_are_independent():
    tokenizer = MagicMock()
    tokenizer.apply_chat_template.return_value = "Solve this problem"
    tokenizer.return_value = {"input_ids": torch.tensor([[1, 2]])}
    datum = {
        "messages": [{"content": "1 + 1"}, {"content": "2"}],
        "task_name": "math",
        "estimated_decode_tokens": 512,
        "max_new_tokens_for_sample": 2048,
    }
    result = math_hf_data_processor(datum, TaskDataSpec(), tokenizer, 4096, 0)
    assert result["estimated_decode_tokens"] == 512
    assert rl_collate_fn([result])["extra_env_info"] == [
        {"ground_truth": "2", "max_new_tokens_for_sample": 2048}
    ]
    for invalid in (True, 0, -1, 1.5):
        with pytest.raises(ValueError, match="max_new_tokens_for_sample"):
            math_hf_data_processor(
                {**datum, "max_new_tokens_for_sample": invalid},
                TaskDataSpec(),
                tokenizer,
                4096,
                0,
            )


def test_tail_nodes_come_out_of_the_same_total_budget(monkeypatch):
    monkeypatch.setattr(sc_setup, "RayVirtualCluster", SimpleNamespace)
    monkeypatch.setattr(
        sc_setup, "prepare_segment_topology", lambda *args, **kwargs: (None, [], {})
    )
    cfg = MasterConfig(**_recipe("tail"))
    trainer, primary, value, _ = sc_setup._build_clusters(cfg)
    tail = sc_setup._build_tail_cluster(cfg)
    assert trainer is primary
    assert value is None
    assert trainer.max_colocated_worker_groups == 2
    assert tail.max_colocated_worker_groups == 1
    assert sum(trainer.bundle_ct_per_node_list + tail.bundle_ct_per_node_list) == (
        cfg.cluster.num_nodes * cfg.cluster.gpus_per_node
    )


def test_group_generation_override_is_local_to_the_group_and_its_children():
    async def run():
        primary = object()
        tail = object()
        source = object.__new__(AsyncRolloutImpl)
        source._policy_generation = primary

        async def one_turn():
            await asyncio.sleep(0)
            return source._generation_for_group()

        async def tail_group():
            with use_native_rollout_generation(tail):
                return await asyncio.gather(one_turn(), one_turn())

        assert await asyncio.gather(tail_group(), one_turn()) == [[tail, tail], primary]
        assert source._generation_for_group() is primary

    asyncio.run(run())


def test_estimated_long_groups_use_only_available_tail_slots():
    async def run():
        gate = SemiAsyncRolloutGate(asyncio.Event(), 1)
        gate.publish(2)
        primary, tail = object(), object()
        source = object.__new__(AsyncRolloutImpl)
        source._policy_generation = primary
        occupied, release = asyncio.Event(), asyncio.Event()

        async def generate_and_push(_prompt, *, hold=False):
            route = source._generation_for_group()
            if hold:
                occupied.set()
                await release.wait()
            return route

        ctrl = SimpleNamespace(
            _semi_async_gate=gate,
            _async_cfg=SimpleNamespace(semi_async_tail_min_estimated_decode_tokens=512),
            _master_config=SimpleNamespace(env={}),
            _tail_generation=tail,
            _rollout_manager=SimpleNamespace(generate_and_push=generate_and_push),
        )
        actor_class = SingleControllerActor.__ray_metadata__.modified_class
        ctrl._rollout_group_pool = actor_class._rollout_group_pool.__get__(ctrl)
        route = actor_class._generate_native_group.__get__(ctrl)
        assert await route({}) is primary
        assert await route({"estimated_decode_tokens": 511}) is primary
        held = asyncio.create_task(route({"estimated_decode_tokens": 512}, hold=True))
        await occupied.wait()
        assert await route({"estimated_decode_tokens": 1024}) is primary
        release.set()
        assert await held is tail
        assert await route({"estimated_decode_tokens": 1024}) is tail

    asyncio.run(run())


@pytest.mark.parametrize("tail_refit_fails", [False, True])
@pytest.mark.parametrize("token_capture", [False, True])
def test_publish_requires_tail_and_primary_refits(tail_refit_fails, token_capture):
    async def run():
        permitted = asyncio.Event()
        gate = SemiAsyncRolloutGate(permitted, 1)
        phases = []
        scales = {"layer": 0.5}

        async def calibrate(_data):
            return scales

        async def sync_weights(kv_scales, what, **_kwargs):
            assert kv_scales is scales
            assert not permitted.is_set()
            phases.append(what)
            if what == "tail" and tail_refit_fails:
                raise RuntimeError("lost tail refit")

        def mark_capture(fleet, version):
            assert not permitted.is_set()
            phases.append((fleet, version))

        ctrl = SimpleNamespace(
            _semi_async_gate=gate,
            _colocated_rollout_gate=None,
            _timer=Timer(),
            _async_cfg=SimpleNamespace(rollout_drain_timeout_s=1),
            _master_config=SimpleNamespace(
                token_capture=SimpleNamespace(enabled=token_capture)
            ),
            _trainer=SimpleNamespace(
                sync_params_before_refit=lambda: phases.append("policy")
            ),
            _calibrate_refit_kv_scales=calibrate,
            _sync_weights_within=sync_weights,
            _tail_synchronizer=object(),
            _tail_generation=SimpleNamespace(
                invalidate_kv_cache=lambda: phases.append("tail cache") or True,
                set_rollout_weight_version=lambda version: mark_capture(
                    "tail", version
                ),
            ),
            _gen=SimpleNamespace(
                invalidate_kv_cache=lambda: phases.append("primary cache") or True,
                set_rollout_weight_version=lambda version: mark_capture(
                    "primary", version
                ),
            ),
            _rollout_manager=SimpleNamespace(
                set_weight_version=lambda version: phases.append(version),
                resume_request_deadlines=lambda: None,
            ),
            _trainer_version=4,
            _rollout_trace=SimpleNamespace(emit=lambda *args, **kwargs: None),
            _record_refit_landed=lambda _: None,
            _refit_participants=lambda: set(),
        )
        sync = SingleControllerActor.__ray_metadata__.modified_class._sync_weights
        if tail_refit_fails:
            with pytest.raises(RuntimeError, match="lost tail refit"):
                await sync(ctrl)
            assert phases == ["policy", "tail"]
            assert not permitted.is_set()
        else:
            assert await sync(ctrl) == 0
            assert phases == [
                "policy",
                "tail",
                "tail cache",
                "colocated",
                "primary cache",
                *([("primary", 4), ("tail", 4)] if token_capture else []),
                4,
            ]
            assert permitted.is_set()
            timings = ctrl._timer.get_timing_metrics(reduction_op="sum")
            assert set(timings) == {
                "drain_rollouts_before_refit",
                "prepare_colocated_refit",
                "refit_tail_vllm",
                "refit_colocated_vllm",
            }
            async with gate.admit() as admitted:
                assert admitted.version == 4

    asyncio.run(run())
