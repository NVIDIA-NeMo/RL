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

"""Dynamo P/D topology, KV handoff, and native-worker refit ordering."""

import asyncio
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytestmark = pytest.mark.vllm
pytest.importorskip("ray")
pytest.importorskip("dynamo._core")
pytest.importorskip("vllm")

import ray
from dynamo.common.constants import DisaggregationMode
from dynamo.llm.exceptions import InvalidArgument

from nemo_rl.distributed.refit_watchdog import RefitAborted
from nemo_rl.models.generation.disagg_layout import plan_engines
from nemo_rl.models.generation.dynamo import engine_adapter
from nemo_rl.models.generation.dynamo.disaggregation import (
    dynamo_worker_role,
    resolve_dynamo_disaggregation,
    validate_dynamo_pd_config,
)
from nemo_rl.models.generation.dynamo.vllm.adapter import DynamoVllmAdapter
from nemo_rl.models.generation.vllm.vllm_generation import VllmGeneration
from tests.unit.models.generation.test_dynamo_vllm_adapter import (
    _collect,
    _completion,
    _FakeLLM,
    _gym_call,
    _host,
    _output,
    _rollout_request,
)


def _config():
    return {
        "backend": "vllm",
        "dynamo": True,
        "colocated": {"enabled": False},
        "disaggregation": {"enabled": True},
        "vllm_cfg": {
            "max_model_len": 32,
            "async_engine": True,
            "tensor_parallel_size": 2,
            "pipeline_parallel_size": 1,
            "expert_parallel_size": 1,
        },
    }


def test_pd_roles_tile_the_generation_budget(monkeypatch):
    config = _config()
    config["disaggregation"].update(num_prefill_engines=1, num_decode_engines=3)
    layout = resolve_dynamo_disaggregation(config)
    roles, widths, replicas = plan_engines(
        16,
        layout=layout,
        aggregated_width=2,
        prefill_width=2,
        decode_width=2,
        backend_cfg_key="vllm_cfg",
    )
    assert roles == ["prefill", "decode", "decode", "decode"] * 2
    assert sum(widths) == 16 and replicas == 2
    monkeypatch.setenv("WORLD_SIZE", "16")
    for rank in range(16):
        monkeypatch.setenv("RANK", str(rank))
        assert dynamo_worker_role(config) == roles[rank // 2]
    with pytest.raises(ValueError, match="does not divide"):
        plan_engines(
            14,
            layout=layout,
            aggregated_width=2,
            prefill_width=2,
            decode_width=2,
            backend_cfg_key="vllm_cfg",
        )


@pytest.mark.parametrize(
    ("section", "key", "value", "error"),
    [
        (None, "dynamo", False, "requires backend"),
        ("colocated", "enabled", True, "colocated"),
        ("disaggregation", "frontend_tokenize", True, "frontend_tokenize"),
        ("disaggregation", "num_frontend_workers", 2, "num_frontend_workers"),
        ("vllm_cfg", "pipeline_parallel_size", 2, "PP=1"),
        ("vllm_cfg", "expert_parallel_size", 4, "cross-engine EP"),
        (
            "vllm_kwargs",
            "kv_transfer_config",
            {"kv_connector": "other"},
            "kv_transfer_config",
        ),
        (
            "vllm_kwargs",
            "speculative_config",
            {"num_speculative_tokens": 1},
            "speculative_config",
        ),
        ("vllm_kwargs", "enable_return_routed_experts", True, "routed_experts"),
        ("sampler_replay", "enabled", True, "sampler replay"),
    ],
)
def test_pd_rejects_unimplemented_combinations(section, key, value, error):
    config = _config()
    target = config if section is None else config.setdefault(section, {})
    target[key] = value
    with pytest.raises(ValueError, match=error):
        resolve_dynamo_disaggregation(config)


def _engine(monkeypatch, role, llm):
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "0" if role == "prefill" else "2")
    return DynamoVllmAdapter(_host(llm, **_config()), leader_worker_idx=0)


def _handoff():
    return {
        "do_remote_prefill": True,
        "remote_engine_id": "producer",
        "remote_block_ids": [[1, 2]],
        "remote_lease_slot": 3,
        "remote_lease_nonce": 123,
        "future_field": {"keep": True},
    }


def test_prefill_returns_handoff_without_a_training_result(monkeypatch):
    output = _output([1, 2, 3], _completion([10], "length"))
    output.kv_transfer_params = _handoff()
    llm = _FakeLLM([output])
    (chunk,) = _collect(
        _engine(monkeypatch, "prefill", llm), _rollout_request([1, 2, 3])
    )
    assert chunk["disaggregated_params"]["kv_transfer_params"] == _handoff()
    assert "engine_data" not in chunk
    params = llm.calls[0][1]
    assert params.max_tokens == 1 and params.ignore_eos
    assert params.extra_args["kv_transfer_params"]["do_remote_decode"]


def test_decode_preserves_complete_handoff_and_native_sampling(monkeypatch):
    output = _output([1, 2, 3], _completion([10, 11], "stop"))
    llm = _FakeLLM([output])
    request = _rollout_request([1, 2, 3], greedy=True)
    request["prefill_result"] = {
        "disaggregated_params": {"kv_transfer_params": _handoff()}
    }
    original = deepcopy(request)
    (chunk,) = _collect(_engine(monkeypatch, "decode", llm), request)
    params = llm.calls[0][1]
    assert params.extra_args["kv_transfer_params"] == _handoff()
    assert params.temperature == 0.0 and params.max_tokens == 8
    assert chunk["engine_data"]["rollout"]["token_ids"] == [10, 11]
    assert request == original


@pytest.mark.parametrize(
    "handoff",
    [
        None,
        {},
        {"kv_transfer_params": {}},
        {"kv_transfer_params": {"do_remote_prefill": True}},
    ],
)
def test_decode_refuses_missing_handoff(monkeypatch, handoff):
    llm = _FakeLLM()
    request = _rollout_request([1, 2, 3])
    if handoff is not None:
        request["prefill_result"] = {"disaggregated_params": handoff}
    with pytest.raises(InvalidArgument, match="no NIXL"):
        _collect(_engine(monkeypatch, "decode", llm), request)
    assert not llm.calls


def test_prefill_refuses_missing_transfer_metadata(monkeypatch):
    output = _output([1, 2], _completion([10], "length"))
    output.kv_transfer_params = None
    with pytest.raises(InvalidArgument, match="without a NIXL"):
        _collect(
            _engine(monkeypatch, "prefill", _FakeLLM([output])),
            _rollout_request([1, 2]),
        )


def _fleet(monkeypatch, *, fail_prefill=False, unfinished=(1, 0)):
    events = []
    generation = VllmGeneration.__new__(VllmGeneration)
    workers = {role: MagicMock() for role in ("prefill", "decode")}
    generation.cfg = {
        "vllm_cfg": {"async_engine": True},
        "disaggregation": {"enabled": True},
    }
    generation.worker_group = SimpleNamespace(workers=list(workers.values()))
    generation._dynamo_role_workers = lambda role: [workers[role]]
    for role, worker in workers.items():
        worker.pause_generation_async.remote.side_effect = (
            lambda *, clear_cache, mode, role=role: (
                events.append(("pause", role, mode))
                or (not fail_prefill or role != "prefill")
            )
        )
        worker.resume_generation_async.remote.side_effect = lambda role=role: (
            events.append(("resume", role)) or True
        )
    counts = iter(unfinished)
    workers["decode"].unfinished_dynamo_requests_async.remote.side_effect = lambda: (
        next(counts)
    )
    monkeypatch.setattr(ray, "get", lambda values, timeout=None: values)
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.vllm_generation.time.sleep", lambda _: None
    )
    return generation, workers, events


def test_refit_drains_prefill_then_decode_and_resumes_consumers_first(monkeypatch):
    generation, _, events = _fleet(monkeypatch)
    assert generation._pause_dynamo_pd(clear_cache=True, timeout_s=1)
    assert generation.resume_generation_after_refit(timeout_s=1)
    assert events == [
        ("pause", "prefill", "wait"),
        ("pause", "decode", "wait"),
        ("resume", "decode"),
        ("resume", "prefill"),
    ]


def test_refit_does_not_pause_decode_after_a_producer_failure(monkeypatch):
    generation, workers, _ = _fleet(monkeypatch, fail_prefill=True)
    with pytest.raises(RuntimeError, match="prefill"):
        generation._pause_dynamo_pd(clear_cache=True, timeout_s=1)
    workers["decode"].pause_generation_async.remote.assert_not_called()


def test_refit_requires_cache_invalidation(monkeypatch):
    generation, _, events = _fleet(monkeypatch)
    with pytest.raises(ValueError, match="clear_cache=true"):
        generation._pause_dynamo_pd(clear_cache=False, timeout_s=1)
    assert not events


def test_refit_deadline_bounds_waiting_for_a_handoff(monkeypatch):
    generation, workers, _ = _fleet(monkeypatch)
    workers["decode"].unfinished_dynamo_requests_async.remote.side_effect = None
    workers["decode"].unfinished_dynamo_requests_async.remote.return_value = 1
    ticks = iter([0, 0.1, 0.2, 0.3, 1.1])
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.vllm_generation.time.monotonic",
        lambda: next(ticks),
    )
    with pytest.raises(RefitAborted, match="deadline"):
        generation._pause_dynamo_pd(clear_cache=True, timeout_s=1)
    workers["decode"].pause_generation_async.remote.assert_not_called()


def test_gym_prefill_does_not_capture_a_completion(monkeypatch):
    output = _output([1, 2, 3], _completion([10], "length"))
    output.kv_transfer_params = _handoff()
    llm = _FakeLLM([output])
    engine = _engine(monkeypatch, "prefill", llm)
    request = _gym_call([1, 2, 3])
    (chunk,) = _collect(engine, request)
    assert chunk["disaggregated_params"]["kv_transfer_params"] == _handoff()
    assert "engine_data" not in chunk
    assert not engine._host._capture_registry


def test_gym_decode_forwards_handoff_with_native_logprobs(monkeypatch):
    output = _output([1, 2, 3], _completion([10, 11], "stop"))
    llm = _FakeLLM([output])
    request = _gym_call([1, 2, 3])
    request["prefill_result"] = {
        "disaggregated_params": {"kv_transfer_params": _handoff()}
    }
    (chunk,) = _collect(_engine(monkeypatch, "decode", llm), request)
    params = llm.calls[0][1]
    assert params.extra_args["kv_transfer_params"] == _handoff()
    assert chunk["engine_data"]["result"]["generation_token_ids"] == [10, 11]


@pytest.mark.parametrize(
    ("role", "component", "mode"),
    [
        ("aggregated", "backend", DisaggregationMode.AGGREGATED),
        ("prefill", "prefill", DisaggregationMode.PREFILL),
        ("decode", "backend", DisaggregationMode.DECODE),
    ],
)
def test_sdk_registration_advertises_the_worker_role(
    monkeypatch, role, component, mode
):
    configs = []

    class Worker:
        def __init__(self, adapter, config):
            configs.append(config)

        async def run(self):
            return None

    monkeypatch.setattr(engine_adapter, "Worker", Worker)
    env = {
        "DYN_DISCOVERY_BACKEND": "etcd",
        "DYN_REQUEST_PLANE": "tcp",
        "DYN_EVENT_PLANE": "nats",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    async def run():
        await engine_adapter.start_dynamo_endpoint(
            MagicMock(),
            model_name="model",
            namespace="test",
            engine_env=env,
            role=role,
        )

    asyncio.run(run())
    assert configs[0].component == component
    assert configs[0].disaggregation_mode == mode
    assert configs[0].configure_logging is False


def test_refit_translates_a_worker_timeout_without_pausing_decode(monkeypatch):
    generation, workers, _ = _fleet(monkeypatch)

    def timed_out(values, timeout=None):
        raise ray.exceptions.GetTimeoutError("worker did not drain")

    monkeypatch.setattr(ray, "get", timed_out)
    with pytest.raises(RefitAborted, match="deadline"):
        generation._pause_dynamo_pd(clear_cache=True, timeout_s=1)
    workers["decode"].pause_generation_async.remote.assert_not_called()


@pytest.mark.parametrize("entrypoint_name", ["GRPO", "SINGLE_CONTROLLER"])
@pytest.mark.parametrize(
    "invalid_setting",
    [None, "is_vlm", "router_replay", "async_grpo", "prefix_cuts", "no_recompute"],
)
def test_pd_entrypoint_validation(entrypoint_name, invalid_setting):
    from nemo_rl.algorithms.grpo import AsyncGRPOConfig, GRPOConfig
    from nemo_rl.algorithms.single_controller_utils.config import (
        AsyncRLConfig,
        MasterConfig,
        RolloutRecoveryConfig,
    )
    from nemo_rl.config import EntryPoint

    if invalid_setting == "async_grpo" and entrypoint_name != "GRPO":
        pytest.skip("Legacy asynchronous GRPO restriction")
    if (
        invalid_setting in ("prefix_cuts", "no_recompute")
        and entrypoint_name != "SINGLE_CONTROLLER"
    ):
        pytest.skip("SingleController recovery restrictions")
    config = MasterConfig.model_construct(
        policy={
            "generation": _config(),
            "is_vlm": invalid_setting == "is_vlm",
            "router_replay": {"enabled": invalid_setting == "router_replay"},
        },
        grpo=GRPOConfig.model_construct(
            async_grpo=AsyncGRPOConfig(enabled=invalid_setting == "async_grpo")
        ),
        async_rl=AsyncRLConfig.model_construct(
            recompute_kv_cache_after_weight_updates=invalid_setting != "no_recompute"
        ),
        rollout_recovery=RolloutRecoveryConfig(
            target_level="prefix" if invalid_setting == "prefix_cuts" else "sibling"
        ),
    )
    entrypoint = EntryPoint[entrypoint_name]
    if invalid_setting is None:
        validate_dynamo_pd_config(config, entrypoint=entrypoint)
    else:
        error = {
            "is_vlm": "text policy",
            "router_replay": "router replay",
            "async_grpo": "SingleController",
            "prefix_cuts": "prefix cuts",
            "no_recompute": "recompute_kv_cache",
        }[invalid_setting]
        with pytest.raises(ValueError, match=error):
            validate_dynamo_pd_config(config, entrypoint=entrypoint)
