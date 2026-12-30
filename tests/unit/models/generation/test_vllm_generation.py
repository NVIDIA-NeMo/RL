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

import asyncio
import contextlib
import contextvars
import gc
import importlib.util
import inspect
import json
import logging
import os
import pickle
import re
import sys
import threading
import time
import types
import warnings
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
import ray
import requests
import torch
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, ValidationError

from nemo_rl.algorithms.grpo import refit_policy_generation
from nemo_rl.algorithms.loss import NLLLossFn
from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.data.captured_media import MediaCaptureRejected
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.refit_watchdog import RefitAborted
from nemo_rl.distributed.virtual_cluster import (
    DEFAULT_GENERATION_PORT_RANGE_HIGH,
    DEFAULT_GENERATION_PORT_RANGE_LOW,
    RayVirtualCluster,
)
from nemo_rl.models.generation import configure_generation_config
from nemo_rl.models.generation.interfaces import (
    GenerationDatumSpec,
    SamplerReplayConfig,
    sampler_replay_enabled,
)
from nemo_rl.models.generation.openai_server_utils import replace_prefix_tokens
from nemo_rl.models.generation.prefix_recovery.write_pipeline import PREFIX_WRITE_LIMITS
from nemo_rl.models.generation.vllm import (
    VllmConfig,
    VllmGeneration,
    generation_cut_route,
)
from nemo_rl.models.generation.vllm.config import (
    NVFP4_PERTOKEN_VALIDATED_ENTRY_POINTS,
    normalize_nvfp4_pertoken_policy_config,
    normalize_vllm_refit_config,
)
from nemo_rl.models.generation.vllm.generation_cut_route import (
    CUT_REPLY_MARGIN_S,
    FRONTEND_CUT_ROUTE,
    GENERATION_CUT_ROUTE,
)
from nemo_rl.models.generation.vllm.multi_api import MultiAPIServerPool
from nemo_rl.models.generation.vllm.vllm_worker import (
    BaseVllmGenerationWorker,
    VllmGenerationWorkerImpl,
    _context_capped_max_new_tokens,
    _engine_defaults_kept_from_vllm_033,
    _resolve_enable_prefix_caching,
)
from nemo_rl.models.generation.vllm.vllm_worker_async import (
    VllmAsyncGenerationWorkerImpl,
    _apply_engine_start_settings,
    _AsyncLLMHTTPClient,
    _tune_actor_interpreter,
)
from nemo_rl.models.policy import LoRAConfig, PolicyConfig
from nemo_rl.models.policy.draft_config import Eagle3DraftConfig
from nemo_rl.models.policy.lm_policy import Policy

model_name = "Qwen/Qwen3-0.6B"
# Define basic vLLM test config
basic_vllm_test_config: VllmConfig = {
    "backend": "vllm",
    "model_name": model_name,
    "tokenizer": {
        "name": model_name,
    },
    "dtype": "bfloat16",
    "max_new_tokens": 5,  # Small number of tokens for testing
    # Set temperature=1.0 to ensure consistent probability scaling when comparing vLLM and HF policy outputs.
    # Note: greedy=True is only used in tests for deterministic behavior and not used in the real training.
    # In vLLM, enabling greedy=True disables temperature scaling (temperature is overridden to None).
    # The HF policy worker does not currently support greedy=True for get_logprobs.
    # Using temperature=1.0 allows us to meaningfully test the average probability multiplicative error between the two implementations,
    # while still maintaining the deterministic behavior.
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": None,
    "val_temperature": 1.0,
    "val_top_p": 1.0,
    "val_top_k": None,
    "stop_token_ids": None,
    "stop_strings": None,
    "vllm_cfg": {
        "precision": "bfloat16",
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "expert_parallel_size": 1,
        "gpu_memory_utilization": 0.7,
        "max_model_len": 1024,
        "async_engine": False,  # Default to False for synchronous tests
        "skip_tokenizer_init": False,
        "load_format": "auto",
        "enforce_eager": "False",
        "kv_cache_dtype": "auto",
        "discard_weights_on_sleep": False,
    },
    "colocated": {
        "enabled": True,
        "resources": {
            "gpus_per_node": None,
            "num_nodes": None,
        },
    },
    "vllm_kwargs": {},
}


def test_sync_sleep_uses_requested_sleep_level():
    worker = VllmGenerationWorkerImpl.__new__(VllmGenerationWorkerImpl)
    worker.cfg = {"vllm_cfg": {"async_engine": False}}
    worker.llm = MagicMock()
    worker.llm.llm_engine.engine_core.engine_core.batch_queue = []

    worker.sleep(sleep_level=2)

    worker.llm.sleep.assert_called_once_with(level=2)


@pytest.mark.asyncio
async def test_async_sleep_uses_requested_sleep_level():
    worker = VllmAsyncGenerationWorkerImpl.__new__(VllmAsyncGenerationWorkerImpl)
    worker.cfg = {"vllm_cfg": {"async_engine": True}}
    worker.llm = MagicMock()
    worker.llm.reset_prefix_cache = AsyncMock()
    worker.llm.reset_mm_cache = AsyncMock()
    worker.llm.sleep = AsyncMock()

    await worker.sleep_async(sleep_level=2)

    worker.llm.sleep.assert_awaited_once_with(level=2)


@pytest.mark.parametrize(
    ("discard_weights", "expected_sleep_level"),
    [
        (False, 1),
        (True, 2),
    ],
)
def test_finish_generation_uses_requested_sleep_level(
    monkeypatch: pytest.MonkeyPatch,
    discard_weights: bool,
    expected_sleep_level: int,
) -> None:
    generation = VllmGeneration.__new__(VllmGeneration)
    generation.cfg = {
        "colocated": {"enabled": True},
        "vllm_cfg": {"async_engine": False},
    }
    generation.worker_group = MagicMock()
    generation.worker_group.run_all_workers_single_data.return_value = [True]
    monkeypatch.setattr(ray, "get", lambda futures: futures)

    assert generation.finish_generation(discard_weights=discard_weights)

    generation.worker_group.run_all_workers_single_data.assert_called_once_with(
        "sleep",
        run_rank_0_only_axes=["tensor_parallel", "pipeline_parallel"],
        sleep_level=expected_sleep_level,
    )


@pytest.mark.parametrize(
    ("async_engine", "expected_method"),
    [(False, "reset_prefix_cache"), (True, "reset_prefix_cache_async")],
)
def test_finish_generation_never_sends_sleep_level_to_non_colocated_workers(
    monkeypatch: pytest.MonkeyPatch,
    async_engine: bool,
    expected_method: str,
) -> None:
    generation = VllmGeneration.__new__(VllmGeneration)
    generation.cfg = {
        "colocated": {"enabled": False},
        "vllm_cfg": {"async_engine": async_engine},
        "vllm_kwargs": {},
    }
    generation.worker_group = MagicMock()
    generation.worker_group.run_all_workers_single_data.return_value = [True]
    monkeypatch.setattr(ray, "get", lambda futures: futures)

    assert generation.finish_generation(discard_weights=True)

    generation.worker_group.run_all_workers_single_data.assert_called_once_with(
        expected_method,
        run_rank_0_only_axes=["tensor_parallel", "pipeline_parallel"],
    )


def test_finish_generation_selects_level_two_for_async_colocated_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generation = VllmGeneration.__new__(VllmGeneration)
    generation.cfg = {
        "colocated": {"enabled": True},
        "vllm_cfg": {"async_engine": True},
        "vllm_kwargs": {},
    }
    generation.worker_group = MagicMock()
    generation.worker_group.run_all_workers_single_data.return_value = [True]
    monkeypatch.setattr(ray, "get", lambda futures: futures)

    assert generation.finish_generation(discard_weights=True)

    generation.worker_group.run_all_workers_single_data.assert_called_once_with(
        "sleep_async",
        run_rank_0_only_axes=["tensor_parallel", "pipeline_parallel"],
        sleep_level=2,
    )


def _make_nvfp4_pertoken_generation_config() -> VllmConfig:
    config = deepcopy(basic_vllm_test_config)
    config["nvfp4_pertoken_rollout"] = {"enabled": True}
    return config


def _deep_update(target: dict, update: dict) -> None:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = value


def test_normalize_vllm_refit_config_validates_nvfp4_pertoken_schema_first():
    """Direct refit normalization must not accept a typoed per-token config."""
    with pytest.raises(ValidationError, match="unknown_key"):
        normalize_vllm_refit_config(
            {
                "nvfp4_pertoken_rollout": {"enabled": True, "unknown_key": 1},
                "refit_transport": None,
            }
        )


def test_normalize_vllm_refit_config_rejects_nvfp4_with_explicit_transport():
    """Direct normalization must enforce the per-token null-transport contract."""
    with pytest.raises(ValueError, match="refit_transport=null"):
        normalize_vllm_refit_config(
            {
                "nvfp4_pertoken_rollout": {"enabled": True},
                "refit_transport": "nixl",
            }
        )


def test_nvfp4_pertoken_normalization_is_silent_when_the_mode_is_off():
    """A run that never asked for NVFP4 must not warn, whatever the entry point.

    The early return also keeps the HF config load off the path of every
    ordinary PPO/distillation run.
    """
    policy_config = {"generation": {"backend": "vllm"}, "megatron_cfg": {}}
    for entry_point in ("grpo", "ppo", "distillation", "some_future_algorithm"):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            normalize_nvfp4_pertoken_policy_config(
                dict(policy_config), entry_point=entry_point
            )


def test_nvfp4_pertoken_warns_on_an_entry_point_without_end_to_end_coverage():
    """PPO and distillation reuse GRPO's worker and refit path but are unvalidated.

    The warning has to precede the HF config load so it is emitted even when
    boundary resolution later fails, which is why the model name below never
    has to resolve.
    """
    assert "grpo" in NVFP4_PERTOKEN_VALIDATED_ENTRY_POINTS
    policy_config = {
        "model_name": "nvfp4-pertoken-entry-point-probe",
        "generation": {
            "backend": "vllm",
            "nvfp4_pertoken_rollout": {"enabled": True},
        },
        "megatron_cfg": {
            "first_last_layers_bf16": True,
            "num_layers_at_start_in_bf16": 2,
            "num_layers_at_end_in_bf16": 4,
        },
    }

    for entry_point in ("ppo", "distillation"):
        with pytest.warns(UserWarning, match="has end-to-end coverage"):
            with contextlib.suppress(Exception):
                normalize_nvfp4_pertoken_policy_config(
                    dict(policy_config), entry_point=entry_point
                )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with contextlib.suppress(Exception):
            normalize_nvfp4_pertoken_policy_config(
                dict(policy_config), entry_point="grpo"
            )
    assert not [w for w in caught if "has end-to-end coverage" in str(w.message)]


basic_automodel_test_config: PolicyConfig = {
    "model_name": basic_vllm_test_config["model_name"],
    "tokenizer": {
        "name": basic_vllm_test_config["tokenizer"]["name"],
    },
    # Required training parameters
    "train_global_batch_size": 1,
    "train_micro_batch_size": 1,
    "learning_rate": 5e-6,
    "logprob_batch_size": 1,
    "max_new_tokens": 16,
    "do_sample": False,
    "precision": "float32",
    "offload_optimizer_for_logprob": False,
    "optimizer": {
        "name": "torch.optim.AdamW",
        "kwargs": {
            "lr": 5e-6,
            "weight_decay": 0.01,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
        },
    },
    "automodel_cfg": {
        "enabled": True,
        "checkpoint": {
            "model_save_format": "safetensors",
            "save_consolidated": "false",
        },
        "cpu_offload": False,
        "sequence_parallel": False,
        "activation_checkpointing": False,
        "tensor_parallel_size": 1,
        "context_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "custom_parallel_plan": None,
    },
    "dynamic_batching": {
        "enabled": True,
        "train_mb_tokens": 40,
        "logprob_mb_tokens": 40,
        "sequence_length_round": 4,
    },
    "sequence_packing": {
        "enabled": False,
    },
    "max_grad_norm": 1.0,
    "make_sequence_length_divisible_by": 1,
    "generation": deepcopy(basic_vllm_test_config),
}


def test_tune_actor_interpreter_applies_gil_and_gc_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    monkeypatch.setattr(sys, "setswitchinterval", lambda s: calls.append(("si", s)))
    monkeypatch.setattr(gc, "set_threshold", lambda *t: calls.append(("th", t)))
    monkeypatch.setattr(gc, "collect", lambda: calls.append(("collect",)))
    monkeypatch.setattr(gc, "freeze", lambda: calls.append(("freeze",)))

    _tune_actor_interpreter(
        {
            "actor_gil_switch_interval_ms": 0.5,
            "actor_gc_threshold": [50000, 50, 100],
            "actor_gc_freeze": True,
        }
    )

    assert calls == [
        ("si", 0.0005),
        ("th", (50000, 50, 100)),
        ("collect",),
        ("freeze",),
    ]


def test_tune_actor_interpreter_leaves_defaults_when_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for module, name in (
        (sys, "setswitchinterval"),
        (gc, "set_threshold"),
        (gc, "freeze"),
    ):
        monkeypatch.setattr(module, name, MagicMock(side_effect=AssertionError(name)))

    _tune_actor_interpreter(
        {
            "actor_gil_switch_interval_ms": None,
            "actor_gc_threshold": None,
            "actor_gc_freeze": False,
        }
    )
    _tune_actor_interpreter({})


@pytest.mark.parametrize("budget_ms", [20, None])
def test_apply_engine_start_settings_installs_yield_and_tunes_interpreter(
    monkeypatch: pytest.MonkeyPatch, budget_ms: float | None
) -> None:
    install_yield = MagicMock()
    tune_interpreter = MagicMock()
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.patches.install_output_loop_yield",
        install_yield,
    )
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.vllm_worker_async._tune_actor_interpreter",
        tune_interpreter,
    )
    engine = object()
    vllm_cfg = {"output_loop_yield_budget_ms": budget_ms}

    _apply_engine_start_settings(engine, vllm_cfg)

    if budget_ms is None:
        install_yield.assert_not_called()
    else:
        install_yield.assert_called_once_with(engine, reader_budget_s=0.02)
    tune_interpreter.assert_called_once_with(vllm_cfg)


@pytest.mark.vllm
def test_prepare_refit_info_skips_missing_metadata():
    generation = VllmGeneration.__new__(VllmGeneration)
    generation.worker_group = MagicMock()

    assert generation.prepare_refit_info(None) is None
    generation.worker_group.run_all_workers_single_data.assert_not_called()


@pytest.mark.vllm
def test_prepare_refit_info_uses_live_leaders_and_unions_prequant_names():
    generation = VllmGeneration.__new__(VllmGeneration)
    generation.cfg = {"vllm_cfg": {"async_engine": False}}

    first_worker = MagicMock()
    first_worker.prepare_refit_info.remote.return_value = "first"
    second_worker = MagicMock()
    second_worker.prepare_refit_info.remote.return_value = "second"
    generation._refit_leader_workers = MagicMock(
        return_value=[first_worker, second_worker]
    )
    state_dict_info = {"model.layers.0.weight": object()}

    with (
        patch(
            "nemo_rl.models.generation.vllm.vllm_generation.ray.get",
            return_value=[
                ["model.layers.1.weight", "model.layers.0.weight"],
                ["model.layers.2.weight", "model.layers.1.weight"],
            ],
        ) as ray_get,
    ):
        result = generation.prepare_refit_info(state_dict_info)

    assert result == [
        "model.layers.0.weight",
        "model.layers.1.weight",
        "model.layers.2.weight",
    ]
    generation._refit_leader_workers.assert_called_once_with()
    first_worker.prepare_refit_info.remote.assert_called_once_with(
        state_dict_info=state_dict_info
    )
    second_worker.prepare_refit_info.remote.assert_called_once_with(
        state_dict_info=state_dict_info
    )
    ray_get.assert_called_once_with(["first", "second"])


def test_vllm_generation_rejects_discard_for_non_colocated_workers() -> None:
    config = deepcopy(basic_vllm_test_config)
    config["colocated"]["enabled"] = False
    config["vllm_cfg"]["discard_weights_on_sleep"] = True
    cluster = MagicMock()
    cluster.world_size.return_value = 1

    with pytest.raises(ValueError, match="has no effect"):
        VllmGeneration(cluster, config, defer_model_load=True)


@pytest.mark.parametrize("method", ["deepseek_mtp", "mtp", "eagle3", "ngram"])
def test_vllm_generation_rejects_discard_for_unsupported_speculation(
    method: str,
) -> None:
    config = deepcopy(basic_vllm_test_config)
    config["vllm_cfg"]["discard_weights_on_sleep"] = True
    config["vllm_kwargs"]["speculative_config"] = {
        "method": method,
        "num_speculative_tokens": 5,
    }
    cluster = MagicMock()
    cluster.world_size.return_value = 1

    with pytest.raises(
        ValueError, match="this speculative decoding method and policy refit"
    ):
        VllmGeneration(cluster, config, defer_model_load=True)


@pytest.mark.parametrize("pipeline_parallel_size", [1, 2])
@pytest.mark.parametrize("full_draft_refit", [False, None], ids=["partial", "unset"])
def test_vllm_generation_rejects_discard_for_partial_draft_refit(
    pipeline_parallel_size: int,
    full_draft_refit: bool | None,
) -> None:
    config = deepcopy(basic_vllm_test_config)
    config["vllm_cfg"].update(
        async_engine=True,
        pipeline_parallel_size=pipeline_parallel_size,
        discard_weights_on_sleep=True,
    )
    config["vllm_kwargs"]["speculative_config"] = {
        "method": "eagle3",
        "num_speculative_tokens": 5,
    }
    config["_draft_weights_from_refit"] = True
    if full_draft_refit is not None:
        config["_draft_full_refit"] = full_draft_refit
    cluster = MagicMock()
    cluster.world_size.return_value = pipeline_parallel_size

    with (
        patch(
            "nemo_rl.models.generation.vllm.vllm_generation.get_actor_python_env",
            side_effect=AssertionError("Partial draft refit reached worker setup"),
        ) as actor_env,
        pytest.raises(
            ValueError, match="this speculative decoding method and policy refit"
        ),
    ):
        VllmGeneration(cluster, config, defer_model_load=True)

    actor_env.assert_not_called()


@pytest.mark.parametrize("method", ["eagle3", "dspark", "dflash"])
def test_full_draft_refit_allows_weight_discard(method: str) -> None:
    generation = VllmGeneration.__new__(VllmGeneration)
    generation.cfg = deepcopy(basic_vllm_test_config)
    generation.cfg["vllm_kwargs"]["speculative_config"] = {
        "method": method,
        "num_speculative_tokens": 5,
    }
    generation.cfg["_draft_weights_from_refit"] = True
    generation.cfg["_draft_full_refit"] = True

    assert not generation._speculation_blocks_weight_discard()


@pytest.mark.parametrize("method", ["deepseek_mtp", "mtp"])
@pytest.mark.parametrize("weights_from_refit", [False, True])
def test_mtp_discard_uses_mtp_refit_coverage(
    method: str,
    weights_from_refit: bool,
) -> None:
    generation = VllmGeneration.__new__(VllmGeneration)
    generation.cfg = deepcopy(basic_vllm_test_config)
    generation.cfg["vllm_kwargs"]["speculative_config"] = {
        "method": method,
        "num_speculative_tokens": 5,
    }
    generation.cfg["_mtp_weights_from_refit"] = weights_from_refit

    assert generation._speculation_blocks_weight_discard() is not weights_from_refit


def test_disabled_speculation_has_no_static_drafter_weights() -> None:
    generation = VllmGeneration.__new__(VllmGeneration)
    generation.cfg = deepcopy(basic_vllm_test_config)
    generation.cfg["vllm_kwargs"]["speculative_config"] = {
        "method": "eagle3",
        "num_speculative_tokens": 0,
    }
    assert not generation._speculation_blocks_weight_discard()


@pytest.mark.parametrize("async_engine", [False, True])
@pytest.mark.parametrize("custom", [False, True])
def test_vllm_generation_selects_worker_extension(
    async_engine: bool,
    custom: bool,
) -> None:
    config = deepcopy(basic_vllm_test_config)
    config["vllm_cfg"]["async_engine"] = async_engine
    extension_fqn = "tests.extensions.CustomGenerationWorker"
    if custom:
        config["worker_extension_cls_fqn"] = extension_fqn
        expected = extension_fqn
    elif async_engine:
        expected = (
            "nemo_rl.models.generation.vllm.vllm_worker_async.VllmAsyncGenerationWorker"
        )
    else:
        expected = "nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker"

    cluster = MagicMock()
    cluster.world_size.return_value = 1
    cluster.num_gpus_per_node = 1

    with (
        patch.dict(
            "nemo_rl.distributed.ray_actor_environment_registry.ACTOR_ENVIRONMENT_REGISTRY",
            {extension_fqn: "python"},
        ),
        patch(
            "nemo_rl.models.generation.vllm.vllm_generation.RayWorkerBuilder"
        ) as worker_builder,
        patch(
            "nemo_rl.models.generation.vllm.vllm_generation.RayWorkerGroup"
        ) as worker_group,
        patch(
            "nemo_rl.models.generation.vllm.vllm_generation.ray.get",
            return_value=[None],
        ),
    ):
        worker_group.return_value.dp_size = 1
        VllmGeneration(cluster, config, defer_model_load=True)

    assert worker_builder.call_args.args[:2] == (expected, config)
    assert worker_builder.call_args.kwargs == (
        {"defer_model_load": True} if async_engine else {}
    )


class _StopAtWorkerGroup(Exception):
    pass


@pytest.mark.parametrize("tensor_parallel_size", [1, 2])
def test_vllm_generation_leaves_shared_gpu_metrics_to_training_workers(
    tensor_parallel_size,
):
    """Both RayWorkerGroup constructions (TP=1, TP>1) yield the GPU-metrics claim."""
    config = deepcopy(basic_vllm_test_config)
    config["vllm_cfg"]["tensor_parallel_size"] = tensor_parallel_size
    cluster = MagicMock()
    cluster.world_size.return_value = tensor_parallel_size
    cluster.num_gpus_per_node = tensor_parallel_size

    with (
        patch("nemo_rl.models.generation.vllm.vllm_generation.RayWorkerBuilder"),
        patch(
            "nemo_rl.models.generation.vllm.vllm_generation.RayWorkerGroup",
            side_effect=_StopAtWorkerGroup,
        ) as worker_group,
        patch.object(
            VllmGeneration,
            "_get_tied_worker_bundle_indices",
            return_value=[(0, list(range(tensor_parallel_size)))],
        ),
        pytest.raises(_StopAtWorkerGroup),
    ):
        VllmGeneration(cluster, config)

    assert worker_group.call_args.kwargs["nsys_gpu_metrics_on_shared_gpu"] is False


def test_vllm_generation_accepts_null_env_vars():
    config = deepcopy(basic_vllm_test_config)
    config["vllm_cfg"]["env_vars"] = None
    cluster = MagicMock()
    cluster.world_size.return_value = 1
    cluster.num_gpus_per_node = 1

    with (
        patch("nemo_rl.models.generation.vllm.vllm_generation.RayWorkerBuilder"),
        patch(
            "nemo_rl.models.generation.vllm.vllm_generation.RayWorkerGroup",
            side_effect=_StopAtWorkerGroup,
        ) as worker_group,
        pytest.raises(_StopAtWorkerGroup),
    ):
        VllmGeneration(cluster, config)

    assert worker_group.call_args.kwargs["env_vars"] == {}


_VLLM_QUANT_WORKERS = {
    False: "nemo_rl.modelopt.models.generation.vllm_quant_worker.VllmQuantGenerationWorker",
    True: "nemo_rl.modelopt.models.generation.vllm_quant_worker.VllmQuantAsyncGenerationWorker",
}


@pytest.mark.parametrize("async_engine", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_vllm_generation_selects_quant_worker(
    async_engine: bool, explicit: bool
) -> None:
    config = deepcopy(basic_vllm_test_config)
    config["vllm_cfg"]["async_engine"] = async_engine
    config["quant_cfg"] = "NVFP4"
    expected = _VLLM_QUANT_WORKERS[async_engine]
    if explicit:
        config["worker_extension_cls_fqn"] = expected
    cluster = MagicMock()
    cluster.world_size.return_value = 1
    cluster.num_gpus_per_node = 1

    with (
        patch(
            "nemo_rl.models.generation.vllm.vllm_generation.RayWorkerBuilder"
        ) as worker_builder,
        patch(
            "nemo_rl.models.generation.vllm.vllm_generation.RayWorkerGroup"
        ) as worker_group,
        patch(
            "nemo_rl.models.generation.vllm.vllm_generation.ray.get",
            return_value=[None],
        ),
        warnings.catch_warnings(record=True) as recorded,
    ):
        warnings.simplefilter("always")
        worker_group.return_value.dp_size = 1
        VllmGeneration(cluster, config, defer_model_load=True)

    assert worker_builder.call_args.args[0] == expected
    assert worker_builder.call_args.args[1]["worker_extension_cls_fqn"] == expected
    assert worker_builder.call_args.kwargs == (
        {"defer_model_load": True} if async_engine else {}
    )
    assert config["worker_extension_cls_fqn"] == expected
    filled = [
        w
        for w in recorded
        if issubclass(w.category, UserWarning)
        and "setting it automatically" in str(w.message)
    ]
    assert len(filled) == (0 if explicit else 1)


@pytest.mark.parametrize("async_engine", [False, True])
@pytest.mark.parametrize("configured", ["custom", "other_engine"])
@pytest.mark.parametrize(("quant_cfg", "real_quant"), [("NVFP4", False), (None, True)])
def test_vllm_generation_rejects_worker_extension_with_quantization(
    async_engine: bool, configured: str, quant_cfg: str | None, real_quant: bool
) -> None:
    config = deepcopy(basic_vllm_test_config)
    config["vllm_cfg"]["async_engine"] = async_engine
    config["quant_cfg"] = quant_cfg
    config["real_quant"] = real_quant
    config["worker_extension_cls_fqn"] = (
        "tests.extensions.CustomGenerationWorker"
        if configured == "custom"
        else _VLLM_QUANT_WORKERS[not async_engine]
    )
    required = _VLLM_QUANT_WORKERS[async_engine]
    cluster = MagicMock()
    cluster.world_size.return_value = 1
    cluster.num_gpus_per_node = 1

    with (
        patch(
            "nemo_rl.models.generation.vllm.vllm_generation.get_actor_python_env",
            return_value="python",
        ) as actor_environment,
        patch(
            "nemo_rl.models.generation.vllm.vllm_generation.RayWorkerBuilder",
            side_effect=AssertionError("must reject before worker construction"),
        ) as worker_builder,
        pytest.raises(
            ValueError,
            match=re.escape(
                f"quantization requires worker_extension_cls_fqn={required!r}"
            ),
        ),
    ):
        VllmGeneration(cluster, config, defer_model_load=True)

    actor_environment.assert_not_called()
    worker_builder.assert_not_called()
    cluster._init_placement_groups.assert_not_called()


@pytest.mark.parametrize("async_engine", [False, True])
def test_vllm_generation_rejects_unregistered_worker_extension(
    async_engine: bool,
) -> None:
    config = deepcopy(basic_vllm_test_config)
    config["vllm_cfg"]["async_engine"] = async_engine
    config["worker_extension_cls_fqn"] = "tests.extensions.UnregisteredGenerationWorker"
    cluster = MagicMock()
    cluster.world_size.return_value = 1
    cluster.num_gpus_per_node = 1

    with (
        patch(
            "nemo_rl.models.generation.vllm.vllm_generation.RayWorkerGroup"
        ) as worker_group,
        pytest.raises(ValueError, match="No actor environment registered"),
    ):
        VllmGeneration(cluster, config, defer_model_load=True)

    worker_group.assert_not_called()
    cluster._init_placement_groups.assert_not_called()


def test_vllm_rejects_unregistered_resolved_worker_without_worker_extension() -> None:
    """The resolved worker is checked even when the config names no extension."""
    config = deepcopy(basic_vllm_test_config)
    cluster = MagicMock()
    cluster.world_size.return_value = 1
    cluster.num_gpus_per_node = 1

    with (
        patch(
            "nemo_rl.models.generation.vllm.vllm_generation.resolve_generation_worker_cls",
            return_value="tests.extensions.UnregisteredGenerationWorker",
        ),
        patch(
            "nemo_rl.models.generation.vllm.vllm_generation.RayWorkerGroup"
        ) as worker_group,
        pytest.raises(ValueError, match="No actor environment registered"),
    ):
        VllmGeneration(cluster, config, defer_model_load=True)

    assert config.get("worker_extension_cls_fqn") is None
    worker_group.assert_not_called()
    cluster._init_placement_groups.assert_not_called()


@pytest.mark.parametrize("backend", ["sglang", "megatron", "trtllm"])
def test_generation_config_rejects_worker_extension_for_other_backends(
    backend: str,
) -> None:
    config = deepcopy(basic_vllm_test_config)
    config["backend"] = backend
    config["worker_extension_cls_fqn"] = "tests.extensions.CustomGenerationWorker"

    with pytest.raises(ValueError, match="only supported by the vLLM backend"):
        configure_generation_config(config, MagicMock())


@pytest.mark.parametrize("backend", ["vllm", "sglang", "megatron", "trtllm"])
@pytest.mark.parametrize("include_null", [False, True])
def test_generation_config_allows_no_worker_extension(
    backend: str,
    include_null: bool,
) -> None:
    config = deepcopy(basic_vllm_test_config)
    config["backend"] = backend
    if backend == "trtllm":
        config["trtllm_cfg"] = {}
    if include_null:
        config["worker_extension_cls_fqn"] = None

    configure_generation_config(config, MagicMock())


def test_generation_config_allows_vllm_worker_extension() -> None:
    config = deepcopy(basic_vllm_test_config)
    extension_fqn = "tests.extensions.CustomGenerationWorker"
    config["worker_extension_cls_fqn"] = extension_fqn

    configured = configure_generation_config(config, MagicMock())

    assert configured["worker_extension_cls_fqn"] == extension_fqn


def test_context_capped_max_new_tokens():
    assert (
        _context_capped_max_new_tokens(
            configured_max_new_tokens=8192,
            input_length=3058,
            max_model_len=8192,
        )
        == 5134
    )
    assert (
        _context_capped_max_new_tokens(
            configured_max_new_tokens=256,
            input_length=3058,
            max_model_len=8192,
        )
        == 256
    )
    with pytest.raises(ValueError, match="exhausts the model context"):
        _context_capped_max_new_tokens(
            configured_max_new_tokens=8192,
            input_length=8192,
            max_model_len=8192,
        )


@pytest.mark.parametrize("defer_model_load", [False, True])
@pytest.mark.parametrize("api_server_count", [1, 2])
@pytest.mark.parametrize("port_range", [None, (3400, 3410)])
def test_async_vllm_worker_reserves_distinct_ports_in_range(
    defer_model_load: bool,
    api_server_count: int,
    port_range: tuple[int, int] | None,
    monkeypatch,
) -> None:
    config = deepcopy(basic_vllm_test_config)
    config["vllm_cfg"]["async_engine"] = True
    config["vllm_cfg"]["expose_http_server"] = True
    config["vllm_cfg"]["http_api_server_count"] = api_server_count
    if port_range is not None:
        config["port_range_low"], config["port_range_high"] = port_range
    low, high = port_range or (
        DEFAULT_GENERATION_PORT_RANGE_LOW,
        DEFAULT_GENERATION_PORT_RANGE_HIGH,
    )

    def initialize_base(worker: Any, worker_config: VllmConfig, *args: Any) -> None:
        worker.cfg = worker_config
        worker.is_model_owner = True

    monkeypatch.setattr(BaseVllmGenerationWorker, "__init__", initialize_base)
    with contextlib.ExitStack() as cleanup:
        workers = []
        for index in range(2):
            worker = VllmAsyncGenerationWorkerImpl(
                config, bundle_indices=[index], defer_model_load=defer_model_load
            )
            cleanup.callback(worker._reserved_socket.close)
            assert low <= worker._reserved_port < high
            assert worker._reserved_socket.getsockname()[1] == worker._reserved_port
            workers.append(worker)
        assert workers[0]._reserved_port != workers[1]._reserved_port


@pytest.mark.asyncio
async def test_async_vllm_worker_uses_native_keep_pause_and_resume() -> None:
    worker = VllmAsyncGenerationWorkerImpl.__new__(VllmAsyncGenerationWorkerImpl)
    worker.cfg = {"vllm_cfg": {"async_engine": True}}
    worker.llm = MagicMock(
        pause_generation=AsyncMock(),
        resume_generation=AsyncMock(),
    )

    assert await worker.pause_generation_async(clear_cache=False)
    assert await worker.resume_generation_async()

    worker.llm.pause_generation.assert_awaited_once_with(mode="keep", clear_cache=False)
    worker.llm.resume_generation.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_async_vllm_worker_gpu_profiling_awaits_collective_rpc(
    monkeypatch,
) -> None:
    monkeypatch.setattr(torch.cuda.profiler, "start", MagicMock())
    monkeypatch.setattr(torch.cuda.profiler, "stop", MagicMock())
    worker = VllmAsyncGenerationWorkerImpl.__new__(VllmAsyncGenerationWorkerImpl)
    worker.llm = MagicMock(collective_rpc=AsyncMock())

    await worker.start_gpu_profiling()
    worker.llm.collective_rpc.assert_awaited_once_with("start_gpu_profiling", args=())

    worker.llm.collective_rpc.reset_mock()
    await worker.stop_gpu_profiling()
    worker.llm.collective_rpc.assert_awaited_once_with("stop_gpu_profiling", args=())


class _ScriptedAsyncLLM:
    """Yields one scripted final RequestOutput and records what it was asked to generate."""

    def __init__(self, generated: list[int], finish_reason: str = "stop") -> None:
        self.generated = generated
        self.finish_reason = finish_reason
        self.calls: list[tuple[dict[str, Any], dict[str, Any]]] = []

    async def generate(self, prompt, sampling_params, request_id):
        self.calls.append((prompt, sampling_params))
        yield types.SimpleNamespace(
            prompt_token_ids=prompt["prompt_token_ids"],
            prompt_routed_experts=None,
            num_cached_tokens=0,
            outputs=[
                types.SimpleNamespace(
                    token_ids=self.generated,
                    # The second token has no reported logprob.
                    logprobs=[
                        {} if i == 1 else {t: types.SimpleNamespace(logprob=-0.5)}
                        for i, t in enumerate(self.generated)
                    ],
                    finish_reason=self.finish_reason,
                    routed_experts=None,
                )
            ],
        )


def _rollout_worker(llm: _ScriptedAsyncLLM, **cfg) -> VllmAsyncGenerationWorkerImpl:
    worker = VllmAsyncGenerationWorkerImpl.__new__(VllmAsyncGenerationWorkerImpl)
    worker.cfg = {
        "max_new_tokens": 8,
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": None,
        "stop_token_ids": [2],
        "stop_strings": ["</done>"],
        "_pad_token_id": 0,
        "vllm_cfg": {"async_engine": True, "max_model_len": 16},
        **cfg,
    }
    # Records the sampling kwargs instead of building vLLM's SamplingParams.
    worker.SamplingParams = dict
    worker.routed_experts_dtype = torch.int16
    worker.llm = llm
    return worker


async def _generate_one(
    worker: VllmAsyncGenerationWorkerImpl,
    prompt: list[int],
    stop_strings: list[str] | None = None,
) -> BatchedDataDict:
    data = BatchedDataDict(
        {
            "input_ids": torch.tensor([prompt]),
            "input_lengths": torch.tensor([len(prompt)]),
            "stop_strings": [stop_strings],
        }
    )
    ((sample_idx, output),) = [item async for item in worker.generate_async(data)]
    assert sample_idx == 0
    return output


@pytest.mark.asyncio
async def test_async_vllm_generate_async_samples_and_returns_the_rollout() -> None:
    llm = _ScriptedAsyncLLM([10, 11, 2], finish_reason="stop")
    worker = _rollout_worker(llm)

    output = await _generate_one(worker, [1, 2, 3, 4, 5], stop_strings=["</x>"])

    ((prompt, sampling),) = llm.calls
    assert prompt == {"prompt_token_ids": [1, 2, 3, 4, 5]}
    assert sampling["max_tokens"] == 8
    assert sampling["temperature"] == 0.7
    assert sampling["top_k"] == -1
    assert sorted(sampling["stop"]) == ["</done>", "</x>"]
    assert output["output_ids"].tolist() == [[1, 2, 3, 4, 5, 10, 11, 2]]
    # A position without a reported logprob stays 0.0, aligned with its token.
    assert output["logprobs"].tolist() == [[0.0] * 5 + [-0.5, 0.0, -0.5]]
    assert output["generation_lengths"].tolist() == [3]
    assert output["unpadded_sequence_lengths"].tolist() == [8]
    assert output["truncated"].tolist() == [False]
    # No router replay keys when R3 is off.
    assert set(output) == {
        "output_ids",
        "logprobs",
        "generation_lengths",
        "unpadded_sequence_lengths",
        "truncated",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prompt_length", "speculative_config", "expected_max_tokens"),
    [
        # min(max_new_tokens=8, max_model_len 16 - prompt 12)
        (12, None, 4),
        # The drafter reads 2 tokens ahead: 16 - 12 - (2 + 1)
        (12, {"num_speculative_tokens": 2}, 1),
        # Nothing fits: the prompt comes back without calling vLLM.
        (16, None, 0),
        # The spec-decode clamp floors at 1 token; a full context must not reach it.
        (16, {"num_speculative_tokens": 2}, 0),
    ],
)
async def test_async_vllm_generate_async_budget(
    prompt_length, speculative_config, expected_max_tokens
) -> None:
    llm = _ScriptedAsyncLLM([10], finish_reason="length")
    worker = _rollout_worker(
        llm, vllm_kwargs={"speculative_config": speculative_config}
    )
    prompt = list(range(1, prompt_length + 1))

    output = await _generate_one(worker, prompt)

    if expected_max_tokens == 0:
        assert llm.calls == []
        assert output["output_ids"].tolist() == [prompt]
        assert output["logprobs"].tolist() == [[0.0] * prompt_length]
        assert output["generation_lengths"].tolist() == [0]
        assert output["truncated"].tolist() == [False]
    else:
        ((_, sampling),) = llm.calls
        assert sampling["max_tokens"] == expected_max_tokens
        assert output["truncated"].tolist() == [True]


@pytest.mark.asyncio
async def test_async_vllm_worker_gpu_profiling_leaves_outer_profiler_alone(
    monkeypatch,
) -> None:
    """The outer async actor never opens its own capture (no near-empty outer report);
    a non-owner worker (llm is None) is a no-op."""
    start, stop = MagicMock(), MagicMock()
    monkeypatch.setattr(torch.cuda.profiler, "start", start)
    monkeypatch.setattr(torch.cuda.profiler, "stop", stop)
    worker = VllmAsyncGenerationWorkerImpl.__new__(VllmAsyncGenerationWorkerImpl)
    worker.llm = MagicMock(collective_rpc=AsyncMock())

    await worker.start_gpu_profiling()
    await worker.stop_gpu_profiling()
    start.assert_not_called()
    stop.assert_not_called()

    worker.llm = None
    await worker.start_gpu_profiling()
    await worker.stop_gpu_profiling()
    start.assert_not_called()
    stop.assert_not_called()


@pytest.mark.parametrize(
    "installed,vllm_plugins,error",
    [
        (["nemo_rl"], None, None),
        (["other_plugin"], None, "is not installed"),
        (["nemo_rl"], "other_plugin", "excludes"),
        (["nemo_rl"], "other_plugin,nemo_rl", None),
        (["nemo_rl"], "", "excludes"),  # vLLM loads no plugin with VLLM_PLUGINS=""
    ],
)
def test_vllm_nsight_plugin_check(installed, vllm_plugins, error, monkeypatch):
    """Profiling the inner TP workers fails at engine startup unless vLLM will load
    NeMo RL's vLLM plugin: installed, not excluded by VLLM_PLUGINS, and importable."""
    loaded = []

    def fake_entry_points(group):
        assert group == "vllm.general_plugins"
        return [
            types.SimpleNamespace(
                name=name,
                value=f"{name}:register",
                load=lambda n=name: loaded.append(n),
            )
            for name in installed
        ]

    monkeypatch.setattr("importlib.metadata.entry_points", fake_entry_points)
    if vllm_plugins is None:
        monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    else:
        monkeypatch.setenv("VLLM_PLUGINS", vllm_plugins)
    if error is None:
        VllmGenerationWorkerImpl._check_vllm_nsight_plugin()
        assert loaded == ["nemo_rl"]
    else:
        with pytest.raises(RuntimeError, match=error):
            VllmGenerationWorkerImpl._check_vllm_nsight_plugin()
        assert loaded == []


def test_vllm_nsight_plugin_check_loads_the_plugin(monkeypatch):
    """vLLM only logs a plugin that fails to import and runs without it, so the check
    imports it: a stale entry point (moved module) fails at engine startup."""

    def load():
        raise ModuleNotFoundError("No module named 'nemo_rl.utils.vllm_plugin'")

    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda group: [
            types.SimpleNamespace(
                name="nemo_rl", value="nemo_rl.utils.vllm_plugin:register", load=load
            )
        ],
    )
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    with pytest.raises(RuntimeError, match="fails to import") as excinfo:
        VllmGenerationWorkerImpl._check_vllm_nsight_plugin()
    assert isinstance(excinfo.value.__cause__, ModuleNotFoundError)


def test_vllm_nsight_plugin_check_loads_the_last_entry_point_of_the_name(monkeypatch):
    """vLLM keeps the last entry point of a name, so the check imports that one."""
    loaded = []
    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda group: [
            types.SimpleNamespace(
                name="nemo_rl", value=value, load=lambda v=value: loaded.append(v)
            )
            for value in ("first:register", "last:register")
        ],
    )
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    VllmGenerationWorkerImpl._check_vllm_nsight_plugin()
    assert loaded == ["last:register"]


@pytest.mark.parametrize(
    "worker_cls", [VllmGenerationWorkerImpl, VllmAsyncGenerationWorkerImpl]
)
@pytest.mark.parametrize("value", [True, False])
def test_vllm_kwargs_ray_workers_use_nsight_is_rejected(worker_cls, value):
    """NeMo RL sets ray_workers_use_nsight from NRL_NSYS_WORKER_PATTERNS; config may not."""
    worker = worker_cls.__new__(worker_cls)
    worker.cfg = {"vllm_kwargs": {"ray_workers_use_nsight": value}}
    with pytest.raises(ValueError, match="ray_workers_use_nsight is not supported"):
        worker_cls._load_model.__wrapped__(worker, None, 0)


@pytest.mark.asyncio
async def test_async_vllm_http_client_runs_generation_on_owner_loop() -> None:
    engine_loop = asyncio.get_running_loop()
    engine_thread = threading.get_ident()
    calls = []

    class FakeEngine:
        model_config = "model-config"
        renderer = "renderer"
        input_processor = "input-processor"
        vllm_config = "vllm-config"

        @property
        def errored(self):
            calls.append(("errored", asyncio.get_running_loop(), threading.get_ident()))
            return False

        @property
        def dead_error(self):
            return RuntimeError("engine dead")

        async def is_tracing_enabled(self):
            calls.append(
                (
                    "is_tracing_enabled",
                    asyncio.get_running_loop(),
                    threading.get_ident(),
                )
            )
            return False

        async def generate(self, *args, **kwargs):
            calls.append(
                ("generate", asyncio.get_running_loop(), threading.get_ident())
            )
            yield "first"
            yield "second"

        async def abort(self, _request_id: str) -> None:
            calls.append(("abort", asyncio.get_running_loop(), threading.get_ident()))

    client = _AsyncLLMHTTPClient(FakeEngine(), engine_loop, flat_logprobs=False)
    assert (
        await client._run_on_engine_loop(
            lambda: asyncio.sleep(0, result="same-loop-result")
        )
        == "same-loop-result"
    )

    def use_client_from_http_thread():
        async def use_client():
            tracing_enabled = await client.is_tracing_enabled()
            outputs = [
                output
                async for output in client.generate(
                    None, types.SimpleNamespace(extra_args=None), "request"
                )
            ]
            errored = client.errored
            return (
                tracing_enabled,
                outputs,
                errored,
                asyncio.get_running_loop(),
                threading.get_ident(),
            )

        return asyncio.run(use_client())

    tracing_enabled, outputs, errored, http_loop, http_thread = await asyncio.to_thread(
        use_client_from_http_thread
    )

    assert tracing_enabled is False
    assert outputs == ["first", "second"]
    assert errored is False
    assert client.model_config == "model-config"
    assert client.renderer == "renderer"
    assert client.input_processor == "input-processor"
    assert client.vllm_config == "vllm-config"
    assert str(client.dead_error) == "engine dead"
    assert not hasattr(client, "check_health")
    assert http_loop is not engine_loop
    assert http_thread != engine_thread
    assert [call[0] for call in calls] == [
        "is_tracing_enabled",
        "generate",
        "errored",
    ]
    assert calls[0][1:] == (http_loop, http_thread)
    assert calls[1][1:] == (engine_loop, engine_thread)
    assert calls[2][1:] == (http_loop, http_thread)


@pytest.mark.parametrize(
    "abort_error",
    [None, RuntimeError("abort failed")],
    ids=["success", "failure"],
)
@pytest.mark.asyncio
async def test_async_vllm_http_client_aborts_cancelled_generation(
    abort_error: RuntimeError | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    engine_loop = asyncio.get_running_loop()
    started = threading.Event()
    aborts = []

    class FakeEngine:
        model_config = None
        renderer = None
        input_processor = None
        vllm_config = None

        async def generate(self, *args, **kwargs):
            started.set()
            await asyncio.Event().wait()
            yield None

        async def abort(self, request_id):
            aborts.append((request_id, asyncio.get_running_loop()))
            if abort_error is not None:
                raise abort_error

    client = _AsyncLLMHTTPClient(FakeEngine(), engine_loop, flat_logprobs=False)

    def cancel_from_http_thread():
        async def cancel():
            async def consume():
                async for _ in client.generate(
                    None, types.SimpleNamespace(extra_args=None), "cancelled-request"
                ):
                    pass

            task = asyncio.create_task(consume())
            await asyncio.to_thread(started.wait)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(cancel())

    await asyncio.to_thread(cancel_from_http_thread)

    assert aborts == [("cancelled-request", engine_loop)]
    if abort_error is not None:
        assert "Failed to abort vLLM request cancelled-request" in caplog.text


@pytest.mark.asyncio
async def test_async_vllm_worker_stops_http_server_before_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    class ServerThread:
        def join(self) -> None:
            calls.append("server")

    class SparseRefitReceiver:
        def shutdown(self) -> None:
            calls.append("sparse-refit")

    class Engine:
        async def collective_rpc(self, *args, **kwargs) -> None:
            calls.append("engine-cleanup")

        def shutdown(self) -> None:
            calls.append("engine-shutdown")

    worker = VllmAsyncGenerationWorkerImpl.__new__(VllmAsyncGenerationWorkerImpl)
    worker.server_thread = ServerThread()
    worker.http_server = MagicMock()
    worker._sparse_refit_receiver = SparseRefitReceiver()
    worker.llm = Engine()
    worker._api_server_pool = None
    worker.tokenizer = MagicMock()
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.vllm_worker_async.shutdown_telemetry",
        lambda: None,
    )
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.vllm_worker_async.gc.collect", lambda: None
    )
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.vllm_worker_async.torch.cuda.empty_cache",
        lambda: None,
    )

    assert await worker.shutdown()
    assert calls == ["server", "sparse-refit", "engine-cleanup", "engine-shutdown"]
    assert worker.http_server.should_exit is True
    assert worker.server_thread is None
    assert worker.llm is None


@pytest.mark.asyncio
async def test_failed_pool_does_not_update_owner_weight_version() -> None:
    worker = object.__new__(VllmAsyncGenerationWorkerImpl)
    pool = MultiAPIServerPool(worker, 2)
    pool.children = [MagicMock(is_alive=MagicMock(return_value=False))]
    pool.connections = [MagicMock()]
    worker._api_server_pool = pool
    worker._rollout_weight_version = 3
    with pytest.raises(RuntimeError, match="exited"):
        await pool.command("version", 4)
    with pytest.raises(RuntimeError, match="exited"):
        await worker.set_rollout_weight_version(4)
    assert worker._rollout_weight_version == 3


@pytest.mark.asyncio
async def test_worker_shutdown_cleans_up_an_unavailable_pool(monkeypatch) -> None:
    worker = object.__new__(VllmAsyncGenerationWorkerImpl)
    worker._init_frontend_state()
    worker.server_thread = MagicMock()
    worker.http_server = MagicMock()
    worker._sparse_refit_receiver = None
    worker.llm = MagicMock(collective_rpc=AsyncMock())
    engine = worker.llm
    pool = MultiAPIServerPool(worker, 2)
    pool.children = [MagicMock(is_alive=MagicMock(return_value=False))]
    pool.connections = [MagicMock()]
    manager, coordinator = MagicMock(), MagicMock()
    pool.engine_manager = manager
    pool.coordinator = coordinator
    worker._api_server_pool = pool
    with pytest.raises(RuntimeError, match="exited"):
        await pool.command("version", 4)
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.vllm_worker_async.shutdown_telemetry",
        lambda: None,
    )
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.vllm_worker_async.torch.cuda.empty_cache",
        lambda: None,
    )
    assert await worker.shutdown()
    assert worker.http_server.should_exit
    assert worker.server_thread is None
    engine.collective_rpc.assert_not_awaited()
    engine.shutdown.assert_called_once_with()
    manager.shutdown.assert_called_once_with()
    coordinator.shutdown.assert_called_once_with()
    assert worker._api_server_pool is None
    assert worker.llm is None


@pytest.mark.parametrize("timeout_s", [None, 0.25])
def test_vllm_generation_broadcasts_native_refit_pause_and_resume(
    monkeypatch: pytest.MonkeyPatch,
    timeout_s: float | None,
) -> None:
    generation = VllmGeneration.__new__(VllmGeneration)
    generation.cfg = {"vllm_cfg": {"async_engine": True}}
    leaders = [MagicMock(), MagicMock()]
    generation.worker_group = MagicMock(workers=leaders)
    pause_futures = [object(), object()]
    resume_futures = [object(), object()]
    for worker, pause_future, resume_future in zip(
        leaders, pause_futures, resume_futures
    ):
        worker.pause_generation_async.remote.return_value = pause_future
        worker.resume_generation_async.remote.return_value = resume_future
    generation._refit_membership = None
    generation.dp_size = 2
    generation.fleet_monitor = None
    ray_get = MagicMock(side_effect=[[True, True], True, True])
    monkeypatch.setattr(ray, "get", ray_get)
    ray_wait = MagicMock(return_value=(resume_futures, []))
    monkeypatch.setattr(ray, "wait", ray_wait)

    assert generation.pause_generation_for_refit(clear_cache=True, timeout_s=timeout_s)
    assert generation.resume_generation_after_refit(timeout_s=timeout_s)

    for worker in leaders:
        worker.pause_generation_async.remote.assert_called_once_with(clear_cache=True)
        worker.resume_generation_async.remote.assert_called_once_with()
    assert ray_get.call_args_list == [
        call(pause_futures, timeout=timeout_s),
        call(resume_futures[0]),
        call(resume_futures[1]),
    ]
    ray_wait.assert_called_once_with(resume_futures, num_returns=2, timeout=timeout_s)


@pytest.mark.parametrize("operation", ["pause", "resume"])
def test_vllm_generation_refit_pause_and_resume_raise_on_timeout(
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    generation = VllmGeneration.__new__(VllmGeneration)
    generation.cfg = {"vllm_cfg": {"async_engine": True}}
    worker = MagicMock()
    generation.worker_group = MagicMock(workers=[worker])
    generation._refit_membership = None
    generation.dp_size = 1
    ray_get = MagicMock(side_effect=ray.exceptions.GetTimeoutError("timed out"))
    monkeypatch.setattr(ray, "get", ray_get)
    resume_future = worker.resume_generation_async.remote.return_value
    ray_wait = MagicMock(return_value=([], [resume_future]))
    monkeypatch.setattr(ray, "wait", ray_wait)

    with pytest.raises(RefitAborted, match=rf"{operation} did not return within 0.25s"):
        if operation == "pause":
            generation.pause_generation_for_refit(clear_cache=True, timeout_s=0.25)
        else:
            generation.resume_generation_after_refit(timeout_s=0.25)

    future = getattr(worker, f"{operation}_generation_async").remote.return_value
    if operation == "pause":
        ray_get.assert_called_once_with([future], timeout=0.25)
    else:
        ray_wait.assert_called_once_with([future], num_returns=1, timeout=0.25)
        ray_get.assert_not_called()


def test_vllm_generation_rejects_partial_refit_pause_and_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generation = VllmGeneration.__new__(VllmGeneration)
    generation.cfg = {"vllm_cfg": {"async_engine": True}}
    leaders = [MagicMock(), MagicMock()]
    generation.worker_group = MagicMock(workers=leaders)
    generation._refit_membership = None
    generation.dp_size = 2
    monkeypatch.setattr(ray, "wait", MagicMock(return_value=([], [])))
    monkeypatch.setattr(
        ray,
        "get",
        MagicMock(side_effect=[[True, False], False, True]),
    )

    with pytest.raises(RuntimeError, match="pause every async vLLM engine"):
        generation.pause_generation_for_refit(clear_cache=False)
    with pytest.raises(RuntimeError, match="resume every async vLLM engine"):
        generation.resume_generation_after_refit()


def test_sampling_params_preserve_bad_words():
    worker = object.__new__(VllmGenerationWorkerImpl)
    worker.cfg = {
        "top_k": None,
        "temperature": 1.0,
        "top_p": 1.0,
        "max_new_tokens": 128,
        "stop_token_ids": None,
        "bad_words": ["<image>", "<img>"],
        "ignore_eos": False,
    }
    worker.SamplingParams = lambda **kwargs: kwargs

    sampling_params = worker._build_sampling_params(
        greedy=False,
        stop_strings=None,
    )

    assert sampling_params["bad_words"] == ["<image>", "<img>"]


def test_vllm_latest_metric_drain_prunes_worker_histories():
    worker = object.__new__(VllmAsyncGenerationWorkerImpl)
    worker.cfg = {"vllm_cfg": {"enable_vllm_metrics_logger": True}}
    worker._vllm_metrics_lock = threading.Lock()
    worker.inflight_batch_sizes = [1, 2]
    worker.num_pending_samples = [3, 4]
    worker.kv_cache_usage_perc = [0.2, 0.6]
    worker.generation_tokens = [10, 30]

    latest = worker.drain_latest_vllm_logger_metrics()

    assert latest == {
        "inflight_batch_sizes": [2],
        "num_pending_samples": [4],
        "kv_cache_usage_perc": [0.6],
        "generation_tokens": [30],
    }
    assert worker.inflight_batch_sizes == [2]
    assert worker.num_pending_samples == [4]
    assert worker.kv_cache_usage_perc == [0.6]
    assert worker.generation_tokens == [30]
    assert latest["generation_tokens"] is not worker.generation_tokens


def test_resolve_enable_prefix_caching_respects_explicit_config(monkeypatch):
    def raise_if_called():
        raise AssertionError("CUDA capability should not be queried")

    monkeypatch.setattr(torch.cuda, "get_device_capability", raise_if_called)

    assert _resolve_enable_prefix_caching({"enable_prefix_caching": False}) is False
    assert _resolve_enable_prefix_caching({"enable_prefix_caching": True}) is True


def test_resolve_enable_prefix_caching_uses_cuda_capability_for_auto(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 0))

    assert _resolve_enable_prefix_caching({}) is True
    assert _resolve_enable_prefix_caching({"enable_prefix_caching": None}) is True

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (7, 5))

    assert _resolve_enable_prefix_caching({}) is False


def test_engine_defaults_kept_from_vllm_033():
    assert _engine_defaults_kept_from_vllm_033({}) == {
        "enable_extensible_kv_cache": False,
        "numa_bind": False,
    }


def test_engine_defaults_kept_from_vllm_033_yield_to_user_vllm_kwargs():
    user = {"numa_bind": True, "enable_extensible_kv_cache": True}
    assert _engine_defaults_kept_from_vllm_033(user) == {}


basic_lora_test_config: LoRAConfig = {
    "enabled": False,
    "target_modules": [],
    "exclude_modules": [],
    "match_all_linear": True,
    "dim": 8,
    "alpha": 32,
    "dropout": 0.0,
    "dropout_position": "post",
    "lora_A_init": "xavier",
    "use_triton": False,
}


def skip_fp8_known_failures() -> None:
    device_name = torch.cuda.get_device_name()
    if any(gpu_name in device_name for gpu_name in ("H100", "GB200")):
        # TODO(https://github.com/NVIDIA-NeMo/RL/issues/2081): Re-enable these
        # FP8 vLLM tests once the known H100/GB200 failures are fixed.
        pytest.skip(
            f"Skipping FP8 vLLM test on {device_name} due to a known failure. "
            "See https://github.com/NVIDIA-NeMo/RL/issues/2081"
        )


def _install_fake_vllm_openai_modules(monkeypatch):
    # chat_server imports vLLM at module level: drop the cached copy so the
    # server is built against these fakes, and restore it afterwards.
    for name in ("chat_server", "prompt_and_capture"):
        module_name = f"nemo_rl.models.generation.vllm.{name}"
        monkeypatch.setitem(sys.modules, module_name, None)
        del sys.modules[module_name]
        monkeypatch.delattr(
            sys.modules["nemo_rl.models.generation.vllm"], name, raising=False
        )
    for module_name in (
        "vllm",
        "vllm.entrypoints",
        "vllm.entrypoints.openai",
        "vllm.entrypoints.openai.chat_completion",
        "vllm.entrypoints.openai.engine",
        "vllm.entrypoints.openai.models",
        "vllm.entrypoints.serve",
        "vllm.entrypoints.serve.engine",
        "vllm.entrypoints.serve.exception_handling",
        "vllm.entrypoints.serve.tokenize",
        "vllm.entrypoints.serve.utils",
        "vllm.reasoning",
        "vllm.renderers",
        "vllm.tool_parsers",
        "vllm.v1",
        "vllm.v1.engine",
    ):
        monkeypatch.setitem(sys.modules, module_name, types.ModuleType(module_name))

    def make_module(name: str, **attrs):
        module = types.ModuleType(name)
        for attr_name, attr_value in attrs.items():
            setattr(module, attr_name, attr_value)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    class BaseModelPath:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class OpenAIServingModels:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.registry = "registry"

    class OnlineRenderer:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.renderer = kwargs["renderer"]

    ChatCompletionResponse = type("ChatCompletionResponse", (), {})

    class ErrorResponse:
        """The shape the route reads back: ``.error.code`` and ``model_dump()``."""

        def __init__(self, message: str = "", code: int = 400):
            self.error = types.SimpleNamespace(message=message, code=code)

        def model_dump(self):
            return {"error": vars(self.error)}

    class OpenAIServingChat:
        instances = []

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.return_tokens_as_token_ids = kwargs.get("return_tokens_as_token_ids")
            self.instances.append(self)

        async def chat_completion_full_generator(
            self,
            request,
            result_generator,
            request_id=None,
            model_name=None,
            conversation=None,
            tokenizer=None,
            request_metadata=None,
            parser=None,
            mm_token_counts=None,
        ):
            """Drain the engine generator the way vLLM 0.29 does.

            vLLM catches the CancelledError of a cancelled handler task and
            returns ``ErrorResponse("Client disconnected")`` instead of
            re-raising it (``OpenAIServingChat.chat_completion_full_generator``
            in ``vllm/entrypoints/openai/chat_completion/serving.py``).
            """
            try:
                async for _ in result_generator:
                    pass
            except asyncio.CancelledError:
                return ErrorResponse("Client disconnected")
            return ChatCompletionResponse()

    class ServingTokenization:
        instances = []

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.instances.append(self)

    # Not a ValueError, matching vLLM 0.29 (VLLMValidationError -> VLLMClientError
    # -> VLLMError -> Exception). A ValueError fake would fall into the handler's
    # plain-ValueError overflow branch and mask a missing VLLMValidationError clause.
    class VLLMValidationError(Exception):
        def __init__(self, message, *, parameter=None, value=None):
            super().__init__(message)
            self.parameter = parameter
            self.value = value

        def __str__(self):
            base = super().__str__()
            extras = [
                f"{name}={value}"
                for name, value in (
                    ("parameter", self.parameter),
                    ("value", self.value),
                )
                if value is not None
            ]
            return f"{base} ({', '.join(extras)})" if extras else base

    class ToolParserManager:
        import_tool_parser = MagicMock()

    class ReasoningParserManager:
        import_reasoning_parser = MagicMock()

    # The server resolves the chat template through vLLM's own loader, so the
    # stub tree needs this leaf even though the test does not assert on it.
    make_module(
        "vllm.renderers.chat_utils.chat_template",
        load_chat_template=MagicMock(return_value=None),
    )
    make_module(
        "vllm.entrypoints.openai.chat_completion.protocol",
        # A pydantic model that keeps unknown fields, as vLLM's request models are.
        ChatCompletionRequest=type(
            "ChatCompletionRequest",
            (BaseModel,),
            {
                "model_config": ConfigDict(extra="allow"),
                # What vLLM's rule for reasoning_ended reads off a request.
                "__annotations__": {"include_reasoning": bool},
                "include_reasoning": True,
                "_grammar_from_parser": False,
            },
        ),
        ChatCompletionResponse=ChatCompletionResponse,
    )
    make_module(
        "vllm.entrypoints.openai.chat_completion.serving",
        OpenAIServingChat=OpenAIServingChat,
    )
    make_module(
        "vllm.entrypoints.openai.engine.protocol",
        ErrorResponse=ErrorResponse,
    )
    # vLLM 0.29 location of the engine protocol (vllm-project/vllm#54492).
    make_module(
        "vllm.entrypoints.serve.engine.protocol",
        ErrorResponse=ErrorResponse,
    )
    make_module(
        "vllm.entrypoints.openai.models.protocol",
        BaseModelPath=BaseModelPath,
    )
    make_module(
        "vllm.entrypoints.openai.models.serving",
        OpenAIServingModels=OpenAIServingModels,
    )
    make_module(
        "vllm.entrypoints.serve.tokenize.protocol",
        TokenizeChatRequest=type("TokenizeChatRequest", (), {}),
        TokenizeCompletionRequest=type("TokenizeCompletionRequest", (), {}),
        TokenizeResponse=type("TokenizeResponse", (), {}),
    )
    make_module(
        "vllm.renderers.online_renderer",
        OnlineRenderer=OnlineRenderer,
    )
    make_module(
        "vllm.renderers.hf",
        HfRenderer=type("HfRenderer", (), {}),
        resolve_chat_template=MagicMock(return_value="chat-template"),
        resolve_chat_template_content_format=lambda **kwargs: (
            "string" if kwargs["given_format"] == "auto" else kwargs["given_format"]
        ),
    )

    def with_cancellation(handler):
        handler.cancels_on_disconnect = True
        return handler

    make_module(
        "vllm.entrypoints.serve.utils.api_utils",
        with_cancellation=with_cancellation,
    )
    make_module(
        "vllm.entrypoints.serve.tokenize.serving",
        ServingTokenization=ServingTokenization,
    )
    make_module(
        "vllm.exceptions",
        VLLMValidationError=VLLMValidationError,
        VLLMClientError=type("VLLMClientError", (Exception,), {}),
        GracefulHTTPError=type("GracefulHTTPError", (Exception,), {}),
    )
    make_module(
        "vllm.entrypoints.serve.exception_handling.error_response",
        create_error_response=MagicMock(),
    )
    make_module("vllm.sampling_params", StructuredOutputsParams=MagicMock())
    make_module(
        "vllm.reasoning.abs_reasoning_parsers",
        ReasoningParserManager=ReasoningParserManager,
    )
    make_module(
        "vllm.tool_parsers.abstract_tool_parser",
        ToolParserManager=ToolParserManager,
    )
    make_module("vllm.v1.engine.async_llm", logger=MagicMock())
    return ToolParserManager, ReasoningParserManager, OpenAIServingChat


class _FakeFastAPIApp:
    def __init__(self):
        self.routes = []

    def post(self, path):
        def decorator(func):
            self.routes.append((path, func))
            return func

        return decorator

    def exception_handler(self, error_type):
        return lambda func: func


def test_vllm_async_http_server_loads_reasoning_parser_plugin(monkeypatch):
    (
        tool_parser_manager,
        reasoning_parser_manager,
        openai_serving_chat,
    ) = _install_fake_vllm_openai_modules(monkeypatch)

    worker = VllmAsyncGenerationWorkerImpl.__new__(VllmAsyncGenerationWorkerImpl)
    worker.cfg = {
        "temperature": 1.0,
        "top_p": 1.0,
        "vllm_cfg": {
            "tool_parser_plugin": "/plugins/tool_parser.py",
            "reasoning_parser_plugin": "/plugins/reasoning_parser.py",
            "http_server_serving_chat_kwargs": {
                "reasoning_parser": "nano_v3",
            },
        },
    }
    worker.llm = MagicMock(
        model_config="model-config", renderer=types.SimpleNamespace(tokenizer=None)
    )
    worker._http_engine_client = worker.llm
    model_config = MagicMock(served_model_name="served-model", model="model-path")
    worker.llm_async_engine_args = MagicMock()
    worker.llm_async_engine_args.create_model_config.return_value = model_config

    app = _FakeFastAPIApp()
    assert worker._setup_vllm_openai_api_server(app) is app

    tool_parser_manager.import_tool_parser.assert_called_once_with(
        "/plugins/tool_parser.py"
    )
    reasoning_parser_manager.import_reasoning_parser.assert_called_once_with(
        "/plugins/reasoning_parser.py"
    )
    assert openai_serving_chat.instances[0].kwargs["reasoning_parser"] == "nano_v3"
    # make sure that the config attribute does not leak into `http_server_serving_chat_kwargs`
    assert "reasoning_parser_plugin" not in openai_serving_chat.instances[0].kwargs


def _nemo_gym_recognizes_context_overflow(
    *, status: int, response_content: str
) -> bool:
    """Mirror responses_api_models/vllm_model/app.py overflow detection."""
    return status == 400 and (
        "context length" in response_content or "max_tokens" in response_content
    )


def _setup_fake_vllm_app(
    monkeypatch,
    *,
    with_cancellation: Callable[..., Any] | None = None,
    openai_serving_chat: type | None = None,
    vllm_cfg: dict[str, Any] | None = None,
    hf_tokenizer: Any | None = None,
):
    """Build the worker's HTTP routes against the fake vLLM modules.

    Args:
        monkeypatch: The pytest fixture used to install the fake module tree.
        with_cancellation: Route decorator to use instead of the stub, e.g. the
            real pinned vLLM one. The stub only tags the handler.
        openai_serving_chat: ``OpenAIServingChat`` base class to use instead of
            the stub, e.g. the real pinned one with a stub constructor. It must
            record its instances in a class-level ``instances`` list like the
            stub does.
        vllm_cfg: The worker's ``vllm_cfg``; empty when omitted.
        hf_tokenizer: When given, the engine serves this tokenizer through
            vLLM's Hugging Face renderer and returns no routed experts.

    Returns:
        The worker, the OpenAIServingChat instance, and the app holding the
        registered routes.
    """
    _, _, fake_serving_chat = _install_fake_vllm_openai_modules(monkeypatch)
    if with_cancellation is not None:
        monkeypatch.setattr(
            sys.modules["vllm.entrypoints.serve.utils.api_utils"],
            "with_cancellation",
            with_cancellation,
        )
    serving_chat_cls = fake_serving_chat
    if openai_serving_chat is not None:
        monkeypatch.setattr(
            sys.modules["vllm.entrypoints.openai.chat_completion.serving"],
            "OpenAIServingChat",
            openai_serving_chat,
        )
        serving_chat_cls = openai_serving_chat

    worker = VllmAsyncGenerationWorkerImpl.__new__(VllmAsyncGenerationWorkerImpl)
    worker.cfg = {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": None,
        "val_temperature": 0.0,
        "val_top_p": 1.0,
        "val_top_k": None,
        "vllm_cfg": vllm_cfg or {},
    }
    worker.llm = MagicMock(
        model_config="model-config", renderer=types.SimpleNamespace(tokenizer=None)
    )
    worker._http_engine_client = worker.llm
    from nemo_rl.models.generation.prefix_recovery import (
        CaptureRegistry,
        NoPrefixRecovery,
    )

    worker._capture_registry = CaptureRegistry()
    worker._prefix_recovery = NoPrefixRecovery()
    worker._generation_cut_peer_urls = []
    worker._capture_top_logprobs = 0
    worker._cut_routes_dtype = None
    worker._capture_media = False
    worker._capture_read_executor = ThreadPoolExecutor(max_workers=1)
    worker._capture_write_executor = ThreadPoolExecutor(max_workers=1)
    worker.token_capture = None
    worker.llm_async_engine_args = MagicMock()
    worker.llm_async_engine_args.create_model_config.return_value = MagicMock(
        served_model_name="served-model", model="model-path"
    )
    if hf_tokenizer is not None:
        renderer = sys.modules["vllm.renderers.hf"].HfRenderer()
        renderer.get_tokenizer = lambda: hf_tokenizer
        renderer.tokenizer = hf_tokenizer
        worker.llm.renderer = renderer
        worker.llm_async_engine_args.enable_return_routed_experts = False

    app = _FakeFastAPIApp()
    worker._setup_vllm_openai_api_server(app)
    return worker, serving_chat_cls.instances[0], app


def _route_handler(app: _FakeFastAPIApp, route: str) -> Callable[..., Any]:
    return next(handler for path, handler in app.routes if path == route)


def _setup_fake_vllm_chat_handler(
    monkeypatch,
    *,
    with_cancellation: Callable[..., Any] | None = None,
    openai_serving_chat: type | None = None,
):
    """Build the /v1/chat/completions handler against the fake vLLM modules.

    Takes the arguments of ``_setup_fake_vllm_app``.

    Returns:
        The worker, the OpenAIServingChat instance, and the route handler.
    """
    worker, serving_chat, app = _setup_fake_vllm_app(
        monkeypatch,
        with_cancellation=with_cancellation,
        openai_serving_chat=openai_serving_chat,
    )
    return worker, serving_chat, _route_handler(app, "/v1/chat/completions")


def _fake_chat_request():
    return types.SimpleNamespace(
        top_k=-1,
        min_p=None,
        repetition_penalty=None,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        logit_bias=None,
        top_p=1.0,
        temperature=1.0,
        max_tokens=1,
        max_completion_tokens=None,
        n=1,
        # Read by NeMoRLOpenAIServingChatMixin.chat_completion_full_generator.
        stream=False,
        return_tokens_as_token_ids=None,
        logprobs=False,
        top_logprobs=None,
        # NeMoRLChatCompletionRequest's private defaults for a call that
        # restores no generation prefix.
        _restored_generation_token_ids=(),
        _restored_prompt_token_ids=(),
        _restored_prefix_terminal=None,
    )


class _StopAfterValidation(Exception):
    pass


@pytest.mark.parametrize(
    "temperature,expected_top_k",
    [(1.0, 20), (0.0, -1)],  # train profile, validation profile (val_top_k=None)
)
def test_chat_request_pins_top_k_and_disables_min_p(
    monkeypatch: pytest.MonkeyPatch, temperature: float, expected_top_k: int
) -> None:
    """Unset top_k/min_p/repetition_penalty would fall back to generation_config.json."""
    worker, serving_chat, chat_handler = _setup_fake_vllm_chat_handler(monkeypatch)
    worker.cfg.update(top_k=20)
    serving_chat.create_chat_completion = AsyncMock(side_effect=_StopAfterValidation)
    request = _fake_chat_request()
    request.temperature = temperature
    request.top_k = None

    with pytest.raises(_StopAfterValidation):
        asyncio.run(chat_handler(request, MagicMock()))

    assert (request.top_k, request.min_p, request.repetition_penalty) == (
        expected_top_k,
        0.0,
        1.0,
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("top_k", 50),
        ("min_p", 0.1),
        ("repetition_penalty", 1.05),
        # Logits modifiers the trainer does not replay.
        ("presence_penalty", 0.5),
        ("frequency_penalty", 0.5),
        ("logit_bias", {"1": 5.0}),
    ],
)
def test_chat_request_rejects_unreplayed_sampling_params(
    monkeypatch: pytest.MonkeyPatch, field: str, value: float
) -> None:
    worker, serving_chat, chat_handler = _setup_fake_vllm_chat_handler(monkeypatch)
    worker.cfg.update(top_k=20)
    serving_chat.create_chat_completion = AsyncMock(side_effect=_StopAfterValidation)
    request = _fake_chat_request()
    request.top_k = None
    setattr(request, field, value)

    response = asyncio.run(chat_handler(request, MagicMock()))

    # A client error Gym sees, not a server failure.
    assert response.status_code == 400
    assert field in json.loads(response.body)["error"]["message"]
    serving_chat.create_chat_completion.assert_not_called()


def _track_request_capture(worker, request):
    """Register in-flight capture state for request; return the sink and its call."""
    from nemo_rl.models.generation.prefix_recovery.state import _RequestCaptureState

    call = types.SimpleNamespace(model_call_id="call")
    worker._capture_registry.add(request, _RequestCaptureState(call, []))
    worker.token_capture = MagicMock()
    return worker.token_capture, call


def test_vllm_chat_endpoint_serves_a_streamed_call_and_fails_its_capture(
    monkeypatch,
) -> None:
    """vLLM streams the reply, several choices included; capture cannot stage it."""
    worker, serving_chat, chat_handler = _setup_fake_vllm_chat_handler(monkeypatch)

    async def chunks():
        yield "data: [DONE]\n\n"  # pragma: no cover - never iterated

    stream = chunks()
    serving_chat.create_chat_completion = AsyncMock(return_value=stream)
    request = _fake_chat_request()
    request.stream = True
    request.n = 2
    token_capture, call = _track_request_capture(worker, request)

    response = asyncio.run(chat_handler(request, MagicMock()))

    assert isinstance(response, StreamingResponse)
    assert response.body_iterator is stream
    token_capture.fail_call.assert_called_once_with(call, reason="streaming_response")


def _stalled_engine_generator(started: asyncio.Event, cancelled: asyncio.Event):
    """Engine result generator for a generation that never finishes.

    Sets ``started`` once awaited and ``cancelled`` when the awaiting task is
    cancelled, then re-raises the way ``AsyncLLM.generate`` does.
    """

    async def generate():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        yield  # pragma: no cover - unreachable; makes this an async generator

    return generate()


def _route_through_full_generator(serving_chat, result_generator) -> None:
    """Point create_chat_completion straight at chat_completion_full_generator.

    Skips vLLM's request rendering and engine scheduling, so only the engine
    result generator is stubbed: the request still goes through the RL mixin's
    ``chat_completion_full_generator`` and the serving base class beneath it,
    which is where a disconnect cancellation lands mid-generation.
    """

    async def create_chat_completion(request, _raw_request):
        return await serving_chat.chat_completion_full_generator(
            request,
            result_generator,
            request_id="chatcmpl-test",
            model_name="served-model",
            conversation=[],
            tokenizer=MagicMock(),
            request_metadata=MagicMock(),
        )

    serving_chat.create_chat_completion = create_chat_completion


@pytest.mark.asyncio
@pytest.mark.parametrize("top_k", [None, 20])
@pytest.mark.parametrize("gym_sampling_header", [None, "null"])
async def test_only_trained_agents_calls_must_match_the_policy_sampling(
    monkeypatch, gym_sampling_header, top_k
):
    """Gym marks a call from an agent NeMo-RL does not train, such as an LLM
    judge, with ``x-ng-sampling: null``; it keeps its own sampling, top_k included."""
    _, serving_chat, chat_handler = _setup_fake_vllm_chat_handler(monkeypatch)
    reached = []

    async def create_chat_completion(request, _raw_request):
        reached.append((request.temperature, request.top_p, request.top_k))
        raise ValueError("Input length (2) exceeds model's maximum context length (1).")

    serving_chat.create_chat_completion = create_chat_completion
    request = _fake_chat_request()
    # Neither the train (1.0, 1.0) nor the validation (0.0, 1.0) sampling.
    request.temperature, request.top_p, request.top_k = 0.0, 0.5, top_k
    raw_request = MagicMock(
        headers={"x-ng-sampling": gym_sampling_header} if gym_sampling_header else {}
    )

    response = await chat_handler(request, raw_request)
    assert response.status_code == 400
    message = json.loads(response.body)["error"]["message"]
    if gym_sampling_header is None:
        assert "matches neither" in message
        assert reached == []
    else:
        assert "maximum context length" in message
        assert reached == [(0.0, 0.5, top_k)]


@pytest.mark.asyncio
async def test_context_overflow_returns_http_400_for_nemo_gym(monkeypatch):
    """Overflow from clamp_max_tokens must be HTTP 400 that NeMo Gym recognizes."""
    _, serving_chat, chat_handler = _setup_fake_vllm_chat_handler(monkeypatch)
    prompt_and_capture = sys.modules[
        "nemo_rl.models.generation.vllm.prompt_and_capture"
    ]

    max_model_len = 128

    async def create_chat_completion(request, _raw_request):
        prompt_and_capture.clamp_max_tokens(
            request.max_tokens, max_model_len, max_model_len
        )

    serving_chat.create_chat_completion = create_chat_completion
    response = await chat_handler(_fake_chat_request(), MagicMock())

    response_content = response.body.decode()
    assert response.status_code == 400
    assert "maximum context length" in response_content
    assert "(parameter=input_tokens, value=128)" in response_content
    assert _nemo_gym_recognizes_context_overflow(
        status=response.status_code,
        response_content=response_content,
    )
    error = json.loads(response_content)["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "input_tokens"
    assert error["code"] == 400


@pytest.mark.parametrize(
    ("max_tokens", "max_completion_tokens", "expected"),
    [
        # A request that set no limit still gets one. Otherwise vLLM falls
        # back to the generation config's budget, which a restored call's
        # remaining budget must not exceed.
        (None, None, {"max_tokens": 424, "max_completion_tokens": None}),
        (1, None, {"max_tokens": 424, "max_completion_tokens": None}),
        (None, 1, {"max_tokens": None, "max_completion_tokens": 424}),
    ],
)
def test_clamp_max_tokens_sets_the_limit_the_request_uses(
    monkeypatch, max_tokens, max_completion_tokens, expected
):
    _setup_fake_vllm_chat_handler(monkeypatch)
    prompt_and_capture = sys.modules[
        "nemo_rl.models.generation.vllm.prompt_and_capture"
    ]
    request = types.SimpleNamespace(
        max_tokens=max_tokens, max_completion_tokens=max_completion_tokens
    )

    prompt_and_capture.set_max_tokens(
        request, prompt_and_capture.clamp_max_tokens(424, 1024, 2048)
    )

    assert vars(request) == expected


@pytest.mark.asyncio
async def test_vllm_parser_does_not_see_parallel_tool_calls_false(monkeypatch):
    """vLLM 0.33 turns the flag into a grammar that masks sampling."""
    _, serving_chat, _ = _setup_fake_vllm_chat_handler(monkeypatch)
    renderer = serving_chat.kwargs["online_renderer"]
    seen_by_vllm = []

    async def preprocess_chat(self, request, **kwargs):
        seen_by_vllm.append(request.parallel_tool_calls)
        return [], [{"prompt_token_ids": [1, 2]}]

    vllm_online_renderer = sys.modules["vllm.renderers.online_renderer"].OnlineRenderer
    monkeypatch.setattr(
        vllm_online_renderer, "preprocess_chat", preprocess_chat, raising=False
    )
    request = types.SimpleNamespace(parallel_tool_calls=False)

    await renderer._render_chat_call(request, [], {}, admission=None)

    assert seen_by_vllm == [None]
    # vLLM reads the flag again to trim the response to the first tool call.
    assert request.parallel_tool_calls is False


@pytest.mark.parametrize(
    ("stream", "expected_kind"), [(False, "final_only"), (True, "delta")]
)
def test_captured_requests_keep_vllm_output_kind(monkeypatch, stream, expected_kind):
    """Cuts read progress from vLLM's request state, not from its outputs."""
    worker, _, chat_handler = _setup_fake_vllm_chat_handler(monkeypatch)
    worker._prefix_recovery = MagicMock()
    monkeypatch.setattr(
        sys.modules[
            "vllm.entrypoints.openai.chat_completion.protocol"
        ].ChatCompletionRequest,
        "to_sampling_params",
        # vLLM's own choice: DELTA when streaming, FINAL_ONLY otherwise.
        lambda self, *args, **kwargs: types.SimpleNamespace(
            output_kind="delta" if self.stream else "final_only", max_tokens=16
        ),
        raising=False,
    )
    request_cls = inspect.signature(chat_handler).parameters["request"].annotation
    request = request_cls.model_construct(
        messages=[],
        stream=stream,
        ng_capture={"rollout_id": "r0", "model_call_id": "c1", "mode": "text"},
    )

    assert request.to_sampling_params().output_kind == expected_kind


def _generation_cut_route(
    monkeypatch,
    *,
    enabled: bool = True,
    token: str | None = "control-token",
    timeout_s: float | None = None,
    peer_urls: tuple[str, ...] = (),
    route: str = GENERATION_CUT_ROUTE,
):
    """A generation-cut control route, with the cut it runs stubbed.

    ``peer_urls`` are the worker's other HTTP frontends.

    Returns:
        The route handler and the ``(inventory, deadline, held_only)`` of each
        cut it ran.
    """
    from nemo_rl.models.generation.prefix_recovery import (
        NoPrefixRecovery,
        PrefixRecovery,
        PrefixRecoveryParts,
    )

    worker, _, app = _setup_fake_vllm_app(monkeypatch)
    cuts = []

    def submit(inventory, *, deadline, held_only):
        cuts.append((inventory, deadline, held_only))
        receipt: Future = Future()
        receipt.set_result(
            types.SimpleNamespace(model_dump=lambda mode: {"acked": inventory})
        )
        return receipt

    if enabled:
        recovery = PrefixRecovery(
            PrefixRecoveryParts(
                capture=None,
                sink=None,
                staging_source=None,
                registry=None,
                tokenizer=None,
                weight_version=lambda: 0,
                control_token=token,
                control_timeout_s=timeout_s,
                progress_reader=None,
                prefix_row_extras=lambda state: None,
                router_replay=False,
                sampler_top_k=0,
                prefix_write_max_rows=256,
                prefix_write_max_tokens=4_194_304,
                prefix_read_max_rows=256,
                write_limits=PREFIX_WRITE_LIMITS,
            )
        )
        # Every cut goes through the write pipeline; record what it is handed.
        recovery._pipeline.submit = submit
        worker._prefix_recovery = recovery
    else:
        worker._prefix_recovery = NoPrefixRecovery()
    worker._generation_cut_peer_urls = list(peer_urls)
    # nemo_gym is an optional extra; the route only uses it to type the inventory.
    generation_cut = types.ModuleType("nemo_gym._checkpoint.generation_cut")
    generation_cut.GenerationCutInventory = types.SimpleNamespace(
        model_validate=lambda inventory: ("typed", inventory)
    )
    monkeypatch.setitem(
        sys.modules, "nemo_gym._checkpoint.generation_cut", generation_cut
    )
    return _route_handler(app, route), cuts


@pytest.mark.asyncio
@pytest.mark.parametrize(("enabled", "token"), [(False, "control-token"), (True, None)])
async def test_generation_cut_route_is_absent_while_cuts_are_disabled(
    monkeypatch, enabled, token
):
    route, cuts = _generation_cut_route(monkeypatch, enabled=enabled, token=token)

    with pytest.raises(HTTPException) as error:
        await route({}, authorization="Bearer control-token")

    assert error.value.status_code == 404
    assert cuts == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "authorization",
    [None, "Bearer wrong-token", "control-token", "bearer control-token"],
)
async def test_generation_cut_route_rejects_a_bad_control_bearer(
    monkeypatch, authorization
):
    route, cuts = _generation_cut_route(monkeypatch)

    with pytest.raises(HTTPException) as error:
        await route({}, authorization=authorization)

    assert error.value.status_code == 401
    assert cuts == []


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_s", [None, 30.0])
async def test_generation_cut_route_runs_the_cut_against_its_deadline(
    monkeypatch, timeout_s
):
    route, cuts = _generation_cut_route(monkeypatch, timeout_s=timeout_s)
    inventory = {"checkpoint_id": "checkpoint-1"}

    arrived = time.monotonic()
    receipt = await route(inventory, authorization="Bearer control-token")
    returned = time.monotonic()

    assert receipt == {"acked": ("typed", inventory)}
    # Gym reached the only frontend, so its receipt answers for every call.
    ((typed_inventory, deadline, held_only),) = cuts
    assert not held_only
    assert typed_inventory == ("typed", inventory)
    if timeout_s is None:
        assert deadline is None
    else:
        # The deadline counts from the request's arrival.
        assert arrived + timeout_s <= deadline <= returned + timeout_s


def _typed_inventory(monkeypatch) -> types.SimpleNamespace:
    """Make the faked Gym type every inventory as one recognizable object."""
    typed = types.SimpleNamespace(
        checkpoint_id="checkpoint-1", model_dump=lambda mode: {"typed": True}
    )
    monkeypatch.setattr(
        sys.modules["nemo_gym._checkpoint.generation_cut"],
        "GenerationCutInventory",
        types.SimpleNamespace(model_validate=lambda inventory: typed),
    )
    return typed


@pytest.mark.asyncio
async def test_generation_cut_route_fans_out_to_every_http_frontend(monkeypatch):
    peers = ("http://127.0.0.1:1", "http://127.0.0.1:3")
    route, cuts = _generation_cut_route(monkeypatch, timeout_s=30.0, peer_urls=peers)
    typed = _typed_inventory(monkeypatch)
    peer_requests = []

    async def cut_on_peer(self, url, inventory, deadline):
        peer_requests.append((url, inventory, deadline))
        return [f"{url}-ack"]

    merged = []

    def merge_cut_receipts(inventory, prefixes):
        merged.append((inventory, sorted(map(tuple, prefixes))))
        return types.SimpleNamespace(model_dump=lambda mode: {"merged": True})

    monkeypatch.setattr(
        generation_cut_route.FrontendCutFanOut, "_cut_on_peer", cut_on_peer
    )
    monkeypatch.setattr(generation_cut_route, "merge_cut_receipts", merge_cut_receipts)
    monkeypatch.setattr(generation_cut_route, "held_acks", lambda r: ["own"])

    arrived_wall, arrived = time.time(), time.monotonic()
    receipt = await route(
        {"checkpoint_id": "checkpoint-1"}, authorization="Bearer control-token"
    )

    assert receipt == {"merged": True}
    # Every frontend works to one deadline, counted from the cut's arrival.
    ((own_inventory, own_deadline, held_only),) = cuts
    # The merge answers for the calls no frontend holds.
    assert held_only
    assert own_inventory is typed
    assert own_deadline <= time.monotonic() + 30.0 - CUT_REPLY_MARGIN_S
    assert own_deadline >= arrived + 30.0 - CUT_REPLY_MARGIN_S - 1.0
    assert [(url, inventory) for url, inventory, _ in peer_requests] == [
        (url, typed) for url in peers
    ]
    assert all(
        arrived_wall + 30.0 <= deadline <= time.time() + 30.0
        for _, _, deadline in peer_requests
    )
    assert merged == [(typed, sorted([("own",), *((f"{url}-ack",) for url in peers)]))]


@pytest.mark.asyncio
async def test_generation_cut_fan_out_merges_without_a_late_frontend(
    monkeypatch, caplog
):
    route, _ = _generation_cut_route(
        monkeypatch, timeout_s=0.2, peer_urls=("http://127.0.0.1:1",)
    )
    typed = _typed_inventory(monkeypatch)

    async def cut_on_peer(self, url, inventory, deadline):
        await asyncio.sleep(5)
        return ["late-ack"]

    merged = []

    def merge_cut_receipts(inventory, prefixes):
        merged.append((inventory, list(prefixes)))
        return types.SimpleNamespace(model_dump=lambda mode: {})

    monkeypatch.setattr(
        generation_cut_route.FrontendCutFanOut, "_cut_on_peer", cut_on_peer
    )
    monkeypatch.setattr(generation_cut_route, "merge_cut_receipts", merge_cut_receipts)
    monkeypatch.setattr(generation_cut_route, "held_acks", lambda r: ["own"])

    started = time.monotonic()
    await route({}, authorization="Bearer control-token")

    # The late frontend's calls regenerate; the cut still answers in time.
    assert time.monotonic() - started < 2.0
    assert merged == [(typed, [["own"]])]
    assert "['http://127.0.0.1:1'] did not answer in time" in caplog.text


@pytest.mark.asyncio
async def test_fan_out_cut_merges_in_target_order_and_names_late_targets(
    monkeypatch, caplog
):
    merged = []

    def merge_cut_receipts(inventory, prefixes):
        merged.append(list(prefixes))
        return "receipt"

    monkeypatch.setattr(generation_cut_route, "merge_cut_receipts", merge_cut_receipts)

    async def answer(acks, delay):
        await asyncio.sleep(delay)
        return acks

    receipt = await generation_cut_route.fan_out_cut(
        types.SimpleNamespace(checkpoint_id="checkpoint-1"),
        {
            "first": answer(["a"], 0.05),
            "late": answer(["late"], 5),
            "second": answer(["b"], 0),
        },
        deadline=time.time() + 0.3,
    )

    assert receipt == "receipt"
    # Target order, not the order they finished in.
    assert merged == [[["a"], ["b"]]]
    assert "['late'] did not answer in time" in caplog.text


@pytest.mark.asyncio
async def test_frontend_cut_peer_timeout_costs_only_its_calls(monkeypatch):
    def timed_out(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(generation_cut_route.aiohttp, "ClientSession", timed_out)
    fan_out = generation_cut_route.FrontendCutFanOut(
        types.SimpleNamespace(control_token="control-token"), ()
    )
    inventory = types.SimpleNamespace(
        checkpoint_id="checkpoint-1", model_dump=lambda mode: {"calls": []}
    )

    # Not one of aiohttp's own errors, so only a broad catch keeps the cut alive.
    assert await fan_out._cut_on_peer("http://127.0.0.1:1", inventory, None) == ()


@pytest.mark.asyncio
async def test_frontend_cut_route_answers_this_frontends_durable_acks(monkeypatch):
    route, cuts = _generation_cut_route(monkeypatch, route=FRONTEND_CUT_ROUTE)
    typed = _typed_inventory(monkeypatch)
    monkeypatch.setattr(generation_cut_route, "held_acks", lambda r: ["ack"])
    request = {"inventory": {"checkpoint_id": "checkpoint-1"}, "deadline": None}

    with pytest.raises(HTTPException) as error:
        await route(request, authorization="Bearer wrong-token")
    assert error.value.status_code == 401
    answer = await route(
        {**request, "deadline": time.time() + 30.0},
        authorization="Bearer control-token",
    )

    assert answer == {"prefixes": ["ack"]}
    ((inventory, deadline, held_only),) = cuts
    assert held_only
    assert inventory is typed
    # The coordinator's wall-clock deadline, on this frontend's monotonic clock.
    assert deadline <= time.monotonic() + 30.0 - CUT_REPLY_MARGIN_S


# A peer answers for every call it holds; the log names only the ones it cut.
_PEER_ACKS = [
    {"model_call_id": "call-1", "disposition": "durable_prefix"},
    {"model_call_id": "call-2", "disposition": "durable_failure"},
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (200, {"prefixes": _PEER_ACKS}, _PEER_ACKS),
        (500, {}, ()),
        (200, {}, ()),
    ],
)
async def test_frontend_cut_peer_request_over_http(status, body, expected, caplog):
    from aiohttp import web

    seen = []

    async def frontend_cut(request):
        seen.append((request.headers["authorization"], await request.json()))
        return web.json_response(body, status=status)

    app = web.Application()
    app.router.add_post(FRONTEND_CUT_ROUTE, frontend_cut)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    fan_out = generation_cut_route.FrontendCutFanOut(
        types.SimpleNamespace(control_token="control-token"), ()
    )
    inventory = types.SimpleNamespace(
        checkpoint_id="checkpoint-1", model_dump=lambda mode: {"calls": []}
    )
    url = f"http://127.0.0.1:{port}"
    caplog.set_level(logging.INFO, logger=generation_cut_route.__name__)
    try:
        prefixes = await fan_out._cut_on_peer(url, inventory, 123.0)
    finally:
        await runner.cleanup()

    assert prefixes == expected
    assert seen == [
        ("Bearer control-token", {"inventory": {"calls": []}, "deadline": 123.0})
    ]
    # The functional test's snapshot selection reads which calls a peer cut.
    assert (
        f"generation cut checkpoint-1: HTTP frontend {url} cut 1 model calls: "
        "['call-1']" in caplog.text
    ) == bool(expected)


@pytest.mark.asyncio
async def test_plain_value_error_context_overflow_returns_http_400(monkeypatch):
    """vLLM's get_max_tokens overflow is a plain ValueError; it must still be a 400."""
    worker, serving_chat, chat_handler = _setup_fake_vllm_chat_handler(monkeypatch)
    # Verbatim from vllm/entrypoints/serve/utils/api_utils.py::get_max_tokens.
    message = "Input length (196609) exceeds model's maximum context length (196608)."

    async def create_chat_completion(_request, _raw_request):
        raise ValueError(message)

    serving_chat.create_chat_completion = create_chat_completion
    request = _fake_chat_request()
    token_capture, call = _track_request_capture(worker, request)
    response = await chat_handler(request, MagicMock())

    response_content = response.body.decode()
    assert response.status_code == 400
    assert _nemo_gym_recognizes_context_overflow(
        status=response.status_code,
        response_content=response_content,
    )
    assert json.loads(response_content)["error"] == {
        "message": message,
        "type": "invalid_request_error",
        "param": "input_tokens",
        "code": 400,
    }
    token_capture.fail_call.assert_called_once_with(call, reason="context_length")


@pytest.mark.nemo_gym
@pytest.mark.asyncio
@pytest.mark.parametrize("validation_error", [False, True])
async def test_context_refusal_acknowledges_unstaged_capture(
    monkeypatch, validation_error
):
    from nemo_gym.token_id_capture.protocols import CAPTURE_REFUSAL_HEADER
    from nemo_gym.token_id_capture.staging.capture import RolloutTokenCapture

    worker, serving_chat, chat_handler = _setup_fake_vllm_chat_handler(monkeypatch)
    message = "Input length (129) exceeds model's maximum context length (128)."
    error_type = (
        sys.modules["vllm.exceptions"].VLLMValidationError
        if validation_error
        else ValueError
    )

    async def refuse(_request, _raw_request):
        raise error_type(message)

    serving_chat.create_chat_completion = refuse
    request = _fake_chat_request()
    request.ng_capture = {
        "capture_key": "r1",
        "model_call_id": "refused",
        "mode": "text",
    }
    sink = MagicMock()
    worker.token_capture = RolloutTokenCapture(sink=sink, weight_version_fn=lambda: 7)
    worker._begin_request_capture(request, [10, 11])
    response = await chat_handler(request, MagicMock())
    assert response.status_code == 400
    assert response.headers[CAPTURE_REFUSAL_HEADER] == "refused"
    assert len(worker._capture_registry) == 0
    sink.stage.assert_not_called()


@pytest.mark.asyncio
async def test_unrelated_value_error_is_reraised(monkeypatch):
    """Only context overflow is a client error; other ValueErrors stay loud."""
    worker, serving_chat, chat_handler = _setup_fake_vllm_chat_handler(monkeypatch)

    async def create_chat_completion(_request, _raw_request):
        raise ValueError("unexpected internal failure")

    serving_chat.create_chat_completion = create_chat_completion
    request = _fake_chat_request()
    token_capture, call = _track_request_capture(worker, request)
    with pytest.raises(ValueError, match="unexpected internal failure"):
        await chat_handler(request, MagicMock())
    token_capture.fail_call.assert_called_once_with(call, reason="engine_error")


@pytest.mark.nemo_gym
@pytest.mark.asyncio
async def test_unknown_length_error_does_not_acknowledge_unstaged_capture(monkeypatch):
    worker, serving_chat, chat_handler = _setup_fake_vllm_chat_handler(monkeypatch)

    async def fail(_request, _raw_request):
        raise ValueError("engine failure mentioning maximum context length")

    serving_chat.create_chat_completion = fail
    request = _fake_chat_request()
    request.ng_capture = {
        "capture_key": "r1",
        "model_call_id": "uncertain",
        "mode": "text",
    }
    _track_request_capture(worker, request)
    response = await chat_handler(request, MagicMock())
    assert response.status_code == 400  # Existing error translation is unchanged.
    assert "x-ng-capture-refused" not in response.headers


@pytest.mark.asyncio
async def test_capture_abort_waits_for_the_call_lifecycle_off_the_event_loop(
    monkeypatch,
):
    """An abort queued behind a TQ write must not stall the worker's other requests."""
    worker, serving_chat, chat_handler = _setup_fake_vllm_chat_handler(monkeypatch)

    async def create_chat_completion(_request, _raw_request):
        raise RuntimeError("engine failed")

    serving_chat.create_chat_completion = create_chat_completion
    request = _fake_chat_request()
    token_capture, call = _track_request_capture(worker, request)
    lifecycle_lock = worker._capture_registry.get(request)._lifecycle_lock
    # Stands in for a generation cut or terminal write staging this call to TQ.
    lifecycle_lock.acquire()
    # Bounds the stall if the abort ever blocks the loop again.
    releaser = threading.Timer(2.0, lifecycle_lock.release)
    releaser.start()
    loop = asyncio.get_running_loop()
    try:
        handler = asyncio.create_task(chat_handler(request, MagicMock()))
        started = loop.time()
        await asyncio.sleep(0.05)
        loop_stall_s = loop.time() - started
        abort_was_waiting = not handler.done()
    finally:
        releaser.cancel()
        if lifecycle_lock.locked():
            lifecycle_lock.release()

    with pytest.raises(RuntimeError, match="engine failed"):
        await handler
    assert abort_was_waiting
    assert loop_stall_s < 1.0
    token_capture.fail_call.assert_called_once_with(call, reason="engine_error")


@pytest.mark.asyncio
async def test_media_capture_rejected_keeps_its_own_code(monkeypatch):
    """MediaCaptureRejected is a ValueError; the overflow handler must not shadow it."""
    _, serving_chat, chat_handler = _setup_fake_vllm_chat_handler(monkeypatch)

    async def create_chat_completion(_request, _raw_request):
        raise MediaCaptureRejected(
            "retained image was re-tiled", code="retained_media_changed"
        )

    serving_chat.create_chat_completion = create_chat_completion
    response = await chat_handler(_fake_chat_request(), MagicMock())

    assert response.status_code == 400
    error = json.loads(response.body)["error"]
    assert error["code"] == "retained_media_changed"
    assert error["param"] == "messages"


@pytest.mark.asyncio
async def test_chat_handler_rejects_off_policy_sampling_and_pins_top_k(monkeypatch):
    """The route rejects off-policy sampling, then hands vLLM top_k=-1."""
    _, serving_chat, chat_handler = _setup_fake_vllm_chat_handler(monkeypatch)
    response_type = sys.modules[
        "vllm.entrypoints.openai.chat_completion.protocol"
    ].ChatCompletionResponse
    serving_chat.create_chat_completion = AsyncMock(return_value=response_type())
    # The server module was just imported against the fakes; patch that copy.
    monkeypatch.setattr(
        sys.modules["nemo_rl.models.generation.vllm.chat_server"],
        "model_dump_chat_response_with_dynamic_message_fields",
        lambda _response: {"choices": []},
    )

    off_policy = _fake_chat_request()
    off_policy.temperature = 0.5
    response = await chat_handler(off_policy, MagicMock())
    assert response.status_code == 400
    assert "matches neither" in json.loads(response.body)["error"]["message"]
    serving_chat.create_chat_completion.assert_not_awaited()

    request = _fake_chat_request()
    request.top_k = None
    await chat_handler(request, MagicMock())
    serving_chat.create_chat_completion.assert_awaited_once()
    assert request.top_k == -1


@pytest.mark.asyncio
@pytest.mark.parametrize("logprobs", [False, True])
async def test_chat_completion_cancelled_on_client_disconnect(monkeypatch, logprobs):
    """A client disconnect cancels the chat handler and releases its capture state.

    The fake serving layer mirrors vLLM 0.29: it swallows the cancellation and
    returns ``ErrorResponse("Client disconnected")``. The RL mixin re-raises
    it, so the route labels the capture ``client_disconnect`` rather than
    ``error_response`` and the handler task finishes cancelled.
    """
    worker, serving_chat, chat_handler = _setup_fake_vllm_chat_handler(monkeypatch)
    # The route is wrapped with vLLM's with_cancellation (the stub tags it).
    assert getattr(chat_handler, "cancels_on_disconnect", False)

    started = asyncio.Event()
    cancelled = asyncio.Event()
    _route_through_full_generator(
        serving_chat, _stalled_engine_generator(started, cancelled)
    )
    request = _fake_chat_request()
    request.logprobs = logprobs
    request.return_tokens_as_token_ids = True
    request.top_logprobs = 0
    token_capture, call = _track_request_capture(worker, request)
    task = asyncio.create_task(chat_handler(request, MagicMock()))
    try:
        await asyncio.wait_for(started.wait(), 5)
        # with_cancellation cancels the handler task on http.disconnect.
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert cancelled.is_set()
        token_capture.fail_call.assert_called_once_with(
            call, reason="client_disconnect"
        )
        assert request not in worker._capture_registry
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_capture_io_without_pools_runs_on_the_default_executor() -> None:
    """A worker built without _init_token_capture_state still runs capture I/O."""
    worker = VllmAsyncGenerationWorkerImpl.__new__(VllmAsyncGenerationWorkerImpl)

    async def run() -> tuple[int, str]:
        return await worker._run_capture_io(
            worker._capture_read_executor,
            lambda a, b: (a + b, threading.current_thread().name),
            1,
            2,
        )

    total, thread_name = asyncio.run(run())
    assert total == 3
    assert not thread_name.startswith("nrl-capture-")


def test_capture_io_on_a_pool_keeps_the_callers_contextvars() -> None:
    """Capture I/O sees the request's contextvars, as asyncio.to_thread did."""
    var = contextvars.ContextVar("capture_io_probe", default=None)
    worker = VllmAsyncGenerationWorkerImpl.__new__(VllmAsyncGenerationWorkerImpl)
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nrl-capture-write")

    async def run() -> tuple[str | None, str]:
        var.set("call-1")
        return await worker._run_capture_io(
            pool, lambda: (var.get(), threading.current_thread().name)
        )

    try:
        value, thread_name = asyncio.run(run())
    finally:
        pool.shutdown()
    assert value == "call-1"
    assert thread_name.startswith("nrl-capture-write")


def test_chat_disconnect_releases_capture_queued_for_finalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A disconnect releases capture when the write pool has not started staging."""
    worker, serving_chat, chat_handler = _setup_fake_vllm_chat_handler(monkeypatch)
    response_type = sys.modules[
        "vllm.entrypoints.openai.chat_completion.protocol"
    ].ChatCompletionResponse
    serving_chat.create_chat_completion = AsyncMock(return_value=response_type())
    # The server module was just imported against the fakes; patch that copy.
    monkeypatch.setattr(
        sys.modules["nemo_rl.models.generation.vllm.chat_server"],
        "model_dump_chat_response_with_dynamic_message_fields",
        lambda _response: {"choices": []},
    )
    finish_capture = MagicMock()
    monkeypatch.setattr(worker, "_finish_request_capture", finish_capture)
    request = _fake_chat_request()
    token_capture, call = _track_request_capture(worker, request)

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        busy = asyncio.Event()
        release = threading.Event()

        def occupy_executor() -> None:
            loop.call_soon_threadsafe(busy.set)
            release.wait()

        blocker = loop.run_in_executor(worker._capture_write_executor, occupy_executor)
        task = None
        try:
            await asyncio.wait_for(busy.wait(), 5)
            task = asyncio.create_task(chat_handler(request, MagicMock()))
            # The serving stub completes synchronously; the handler's first
            # suspension queues the staging write behind the blocker.
            await asyncio.sleep(0)
            serving_chat.create_chat_completion.assert_awaited_once()
            assert not task.done()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            token_capture.fail_call.assert_called_once_with(
                call, reason="client_disconnect"
            )
            assert request not in worker._capture_registry
        finally:
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            release.set()
            await blocker
        finish_capture.assert_not_called()

    asyncio.run(exercise())


@pytest.mark.vllm
@pytest.mark.asyncio
@pytest.mark.parametrize("logprobs", [False, True])
async def test_pinned_with_cancellation_aborts_chat_completion_on_http_disconnect(
    monkeypatch,
    logprobs,
):
    """A real http.disconnect cancels the route through the pinned serving layer.

    Contract check against the two pinned vLLM pieces that decide the outcome:
    ``with_cancellation``, fed a real Starlette Request carrying the
    disconnect, and ``OpenAIServingChat.chat_completion_full_generator``,
    which swallows the cancellation and returns
    ``ErrorResponse("Client disconnected")``. The RL mixin re-raises it, so
    the engine generator is cancelled and the capture state is released with
    reason ``client_disconnect``. The engine itself stays stubbed, so this does
    not show that the request is aborted in the engine.
    """
    # Deferred imports: the real vLLM package is only present in the vllm
    # extra, and they must run before the fake module tree is installed.
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    from vllm.entrypoints.serve.utils.api_utils import with_cancellation

    class PinnedServingChat(OpenAIServingChat):
        """The pinned serving layer with no engine behind it."""

        instances: list = []

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.return_tokens_as_token_ids = kwargs["return_tokens_as_token_ids"]
            self.instances.append(self)

    worker, serving_chat, chat_handler = _setup_fake_vllm_chat_handler(
        monkeypatch,
        with_cancellation=with_cancellation,
        openai_serving_chat=PinnedServingChat,
    )
    # functools.wraps exposes the route's own signature, which is how FastAPI
    # still injects `raw_request: Request` through the wrapper.
    assert chat_handler.__wrapped__.__name__ == "create_chat_completion"
    # The RL mixin sits above the pinned serving class, as in the worker.
    assert OpenAIServingChat in type(serving_chat).__mro__

    started = asyncio.Event()
    cancelled = asyncio.Event()
    _route_through_full_generator(
        serving_chat, _stalled_engine_generator(started, cancelled)
    )
    request = _fake_chat_request()
    request.logprobs = logprobs
    request.return_tokens_as_token_ids = True
    request.top_logprobs = 0
    token_capture, call = _track_request_capture(worker, request)
    released = asyncio.Event()
    token_capture.fail_call.side_effect = lambda *_args, **_kwargs: released.set()

    receive_queue: asyncio.Queue = asyncio.Queue()
    raw_request = Request(
        {"type": "http", "app": FastAPI(), "headers": []}, receive=receive_queue.get
    )
    task = asyncio.create_task(chat_handler(request, raw_request))
    await asyncio.wait_for(started.wait(), 1)
    await receive_queue.put({"type": "http.disconnect"})

    # The wrapper returns an empty response once the disconnect listener wins, as
    # in vLLM's own routes; the handler task is cancelled behind it.
    response = await asyncio.wait_for(task, 1)
    assert type(response) is Response
    assert response.body == b""
    await asyncio.wait_for(released.wait(), 1)
    assert cancelled.is_set()
    token_capture.fail_call.assert_called_once_with(call, reason="client_disconnect")
    assert request not in worker._capture_registry


def test_nano_v3_reasoning_parser_swaps_reasoning_when_thinking_disabled(
    monkeypatch,
):
    registered_reasoning_parsers = {}

    for module_name in (
        "vllm",
        "vllm.reasoning",
    ):
        monkeypatch.setitem(sys.modules, module_name, types.ModuleType(module_name))

    class ReasoningParserManager:
        @staticmethod
        def register_module(name):
            def decorator(parser_cls):
                registered_reasoning_parsers[name] = parser_cls
                return parser_cls

            return decorator

    class DeepSeekR1ReasoningParser:
        def __init__(self, tokenizer, *args, **kwargs):
            self.tokenizer = tokenizer

        def extract_reasoning(self, model_output, request):
            return model_output

    abs_reasoning_parsers = types.ModuleType("vllm.reasoning.abs_reasoning_parsers")
    abs_reasoning_parsers.ReasoningParserManager = ReasoningParserManager
    monkeypatch.setitem(
        sys.modules,
        "vllm.reasoning.abs_reasoning_parsers",
        abs_reasoning_parsers,
    )

    deepseek_reasoning_parser = types.ModuleType(
        "vllm.reasoning.deepseek_r1_reasoning_parser"
    )
    deepseek_reasoning_parser.DeepSeekR1ReasoningParser = DeepSeekR1ReasoningParser
    monkeypatch.setitem(
        sys.modules,
        "vllm.reasoning.deepseek_r1_reasoning_parser",
        deepseek_reasoning_parser,
    )

    repo_root = Path(__file__).resolve().parents[4]
    parser_path = (
        repo_root
        / "nemo_rl/models/generation/vllm/reasoning_parsers/nano_v3_reasoning_parser.py"
    )
    spec = importlib.util.spec_from_file_location(
        "test_nano_v3_reasoning_parser",
        parser_path,
    )
    assert spec is not None
    assert spec.loader is not None
    parser_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser_module)

    assert (
        registered_reasoning_parsers["nano_v3"] is parser_module.NanoV3ReasoningParser
    )
    parser = parser_module.NanoV3ReasoningParser(tokenizer=object())

    request = types.SimpleNamespace(chat_template_kwargs={"enable_thinking": False})
    assert parser.extract_reasoning(("answer", None), request) == (None, "answer")

    request.chat_template_kwargs["enable_thinking"] = True
    assert parser.extract_reasoning(("reasoning", None), request) == (
        "reasoning",
        None,
    )

    request.chat_template_kwargs["enable_thinking"] = False
    assert parser.extract_reasoning(("reasoning", "final"), request) == (
        "reasoning",
        "final",
    )


@pytest.mark.parametrize("filters", [{"top_p": 0.9, "top_k": 20}, {"top_k": 20}])
def test_configure_generation_config_requires_processed_logprobs_for_filtering(
    filters: dict,
) -> None:
    """The trainer replays the filters, so vLLM must report filtered logprobs."""
    tokenizer = MagicMock(pad_token_id=0, eos_token_id=1)
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config.update(filters)

    with pytest.raises(ValueError, match="logprobs_mode=processed_logprobs"):
        configure_generation_config(deepcopy(vllm_config), tokenizer)
    # Evaluation has no trainer to match.
    configure_generation_config(deepcopy(vllm_config), tokenizer, is_eval=True)

    vllm_config["vllm_kwargs"]["logprobs_mode"] = "processed_logprobs"
    configure_generation_config(deepcopy(vllm_config), tokenizer)
    # vllm_cfg overrides vllm_kwargs when building the engine.
    vllm_config["vllm_cfg"]["logprobs_mode"] = "raw_logprobs"
    with pytest.raises(ValueError, match="logprobs_mode=processed_logprobs"):
        configure_generation_config(deepcopy(vllm_config), tokenizer)


@pytest.mark.parametrize("backend", ["vllm", "megatron"])
def test_configure_generation_config_requires_top_k_for_top_p_replay(
    backend: str,
) -> None:
    """Top-p alone is fine when the trainer recomputes it; replay needs top_k to bound S_q."""
    tokenizer = MagicMock(pad_token_id=0, eos_token_id=1)
    config = deepcopy(basic_vllm_test_config)
    config.update(backend=backend, top_p=0.9, top_k=None, top_logprobs=20)
    config["vllm_cfg"]["logprobs_mode"] = "processed_logprobs"
    configure_generation_config(deepcopy(config), tokenizer)

    # Replay itself needs vLLM (see the test below).
    config.update(backend="vllm", sampler_replay=SamplerReplayConfig(enabled=True))
    with pytest.raises(ValueError, match="top_p < 1 requires .*top_k"):
        configure_generation_config(deepcopy(config), tokenizer)


@pytest.mark.parametrize("backend", ["sglang", "megatron", "trtllm", "dynamo"])
def test_configure_generation_config_sampler_replay_requires_vllm(
    backend: str,
) -> None:
    """Only vLLM captures the sampler head; say so before asking for top_k/top_logprobs."""
    tokenizer = MagicMock(pad_token_id=0, eos_token_id=1)
    config = deepcopy(basic_vllm_test_config)
    config.update(
        backend=backend,
        sampler_replay=SamplerReplayConfig(enabled=True),
        top_k=None,
        top_p=0.9,
        top_logprobs=0,
    )
    with pytest.raises(ValueError, match="requires the vllm generation backend"):
        configure_generation_config(deepcopy(config), tokenizer)


@pytest.mark.parametrize(
    "sampler_replay,enabled",
    [
        (None, False),
        ({"enabled": True}, True),
        (SamplerReplayConfig(enabled=True), True),
        (SamplerReplayConfig(), False),
    ],
)
def test_sampler_replay_enabled_reads_a_dict_or_a_validated_model(
    sampler_replay, enabled
) -> None:
    """The block is a dict until MasterConfig validates it; absent means off."""
    config = {} if sampler_replay is None else {"sampler_replay": sampler_replay}
    assert sampler_replay_enabled(config) is enabled


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"top_k": None, "top_p": 1.0, "top_logprobs": 20}, "needs top-k/top-p"),
        ({"top_k": 20, "top_p": 0.9, "top_logprobs": 0}, "captured sampler head"),
    ],
)
def test_configure_generation_config_checks_sampler_support_replay(
    overrides: dict, match: str
) -> None:
    """Replaying S_q needs filtered sampling and the captured top-K head."""
    tokenizer = MagicMock(pad_token_id=0, eos_token_id=1)
    config = deepcopy(basic_vllm_test_config)
    config["vllm_cfg"]["logprobs_mode"] = "processed_logprobs"
    config.update(sampler_replay=SamplerReplayConfig(enabled=True), **overrides)
    with pytest.raises(ValueError, match=match):
        configure_generation_config(deepcopy(config), tokenizer)
    config.update(top_k=20, top_p=0.9, top_logprobs=20)
    configure_generation_config(config, tokenizer)


def test_configure_generation_config_uses_real_startup_weights_without_draft_refit():
    """Speculative training should not start the drafter from dummy weights without refit."""
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config["vllm_kwargs"] = {
        "speculative_config": {
            "method": "eagle3",
            "model": "/tmp/draft-model",
            "num_speculative_tokens": 3,
        }
    }
    tokenizer = MagicMock(pad_token_id=0, eos_token_id=1)

    with pytest.warns(UserWarning, match="Speculative decoding is enabled"):
        configured = configure_generation_config(
            vllm_config,
            tokenizer,
            is_eval=False,
            has_refit_draft_weights=False,
        )

    assert configured["vllm_cfg"]["load_format"] == "auto"
    assert configured["_draft_weights_from_refit"] is False


@pytest.mark.parametrize("transport", ["vllm_s3_sparse", "vllm_zmq_sparse"])
def test_configure_generation_config_uses_real_delta_baseline(transport: str):
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config["refit_transport"] = transport

    configured = configure_generation_config(
        vllm_config, MagicMock(pad_token_id=0, eos_token_id=1)
    )

    assert configured["vllm_cfg"]["load_format"] == "auto"


def test_configure_generation_config_keeps_dummy_startup_weights_for_nixl():
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config["refit_transport"] = "nixl"
    del vllm_config["vllm_cfg"]["load_format"]

    configured = configure_generation_config(
        vllm_config, MagicMock(pad_token_id=0, eos_token_id=1)
    )

    assert configured["vllm_cfg"]["load_format"] == "dummy"


def test_configure_generation_config_respects_explicit_training_load_format():
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config["vllm_cfg"]["load_format"] = "auto"

    configured = configure_generation_config(
        vllm_config, MagicMock(pad_token_id=0, eos_token_id=1)
    )

    assert configured["vllm_cfg"]["load_format"] == "auto"


@pytest.mark.vllm
@pytest.mark.parametrize(
    ("real_quant", "family_matches", "requested", "expected"),
    [
        (True, True, "dummy", "dummy"),
        (False, True, "dummy", "auto"),
        (False, True, "auto", "auto"),
        (True, False, "dummy", "dummy"),
        (False, False, "dummy", "dummy"),
        (False, False, "auto", "auto"),
    ],
)
def test_load_model_preserves_native_quant_loader(
    monkeypatch, real_quant, family_matches, requested, expected
):
    cfg = deepcopy(basic_vllm_test_config)
    cfg["real_quant"] = real_quant
    cfg["vllm_cfg"]["load_format"] = requested
    cfg["vllm_kwargs"]["speculative_config"] = {
        "method": "mtp",
        "num_speculative_tokens": 1,
    }
    hf_config = types.SimpleNamespace(
        model_type="nemotron_h_omni" if family_matches else "qwen3",
        architectures=[],
    )
    monkeypatch.setattr(
        "transformers.AutoConfig.from_pretrained", lambda *args, **kwargs: hf_config
    )
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.vllm_worker.log_gpu_memory_diagnostics",
        lambda **kwargs: None,
    )
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.vllm_worker.get_nsight_config_if_pattern_matches",
        lambda pattern: [],
    )
    engines = []
    worker = types.SimpleNamespace(
        cfg=cfg,
        model_name="test-model",
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        expert_parallel_size=1,
        enable_expert_parallel=False,
        gpu_memory_utilization=0.7,
        precision="bfloat16",
        _create_engine=engines.append,
    )

    BaseVllmGenerationWorker._load_model(worker, bundle_indices=[], seed=42)

    assert len(engines) == 1
    assert engines[0]["load_format"] == expected
    assert worker._mtp_load_from_disk is (expected == "dummy")


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ({"quant_cfg": "recipe.yaml"}, "quant_cfg"),
        ({"real_quant": True}, "real_quant"),
        ({"refit_transport": "nixl"}, "refit_transport"),
        (
            {
                "vllm_kwargs": {
                    "speculative_config": {
                        "method": "mtp",
                        "num_speculative_tokens": 1,
                    }
                }
            },
            "speculative decoding",
        ),
    ],
)
def test_nvfp4_pertoken_rejects_incompatible_generation_modes(mutation, message):
    """Reject modes whose startup/refit contracts cannot carry per-token NVFP4."""
    config = _make_nvfp4_pertoken_generation_config()
    config.update(mutation)
    with pytest.raises(ValueError, match=message):
        configure_generation_config(
            config, MagicMock(pad_token_id=0, eos_token_id=1), is_eval=False
        )


def test_nvfp4_pertoken_accepts_non_colocated_rollout():
    """Non-colocated rollout refits through the collective native reload path."""
    config = _make_nvfp4_pertoken_generation_config()
    _deep_update(config, {"colocated": {"enabled": False}})
    configure_generation_config(
        config, MagicMock(pad_token_id=0, eos_token_id=1), is_eval=False
    )


def test_nvfp4_pertoken_rejects_standalone_eval():
    """Per-token rollout requires a refit before generation and cannot evaluate alone."""
    with pytest.raises(ValueError, match="standalone evaluation"):
        configure_generation_config(
            _make_nvfp4_pertoken_generation_config(),
            MagicMock(pad_token_id=0, eos_token_id=1),
            is_eval=True,
        )


@pytest.mark.parametrize(
    "mutation",
    [
        {"vllm_cfg": {"pipeline_parallel_size": 2}},
        {"vllm_cfg": {"expert_parallel_size": 2}},
        {"vllm_cfg": {"kv_cache_dtype": "fp8"}},
        {"vllm_cfg": {"precision": "fp8"}},
    ],
)
def test_nvfp4_pertoken_rejects_unsupported_topology(mutation):
    """The fused refit stream requires vLLM EP=1 and PP=1."""
    config = _make_nvfp4_pertoken_generation_config()
    _deep_update(config, mutation)
    with pytest.raises(ValueError, match="nvfp4_pertoken_rollout"):
        configure_generation_config(
            config, MagicMock(pad_token_id=0, eos_token_id=1), is_eval=False
        )


@pytest.mark.parametrize("async_engine", [False, True])
@pytest.mark.parametrize("tensor_parallel_size", [1, 2])
def test_nvfp4_pertoken_validation_accepts_vllm_tensor_parallelism(
    async_engine: bool, tensor_parallel_size: int
) -> None:
    """TP remains configurable with either engine mode and PP=1."""
    config = _make_nvfp4_pertoken_generation_config()
    config["vllm_cfg"].update(
        tensor_parallel_size=tensor_parallel_size, async_engine=async_engine
    )
    configure_generation_config(
        config, MagicMock(pad_token_id=0, eos_token_id=1), is_eval=False
    )


@pytest.mark.parametrize("async_engine", [False, True])
def test_nvfp4_pertoken_rejects_pipeline_parallel_refit(async_engine: bool) -> None:
    config = _make_nvfp4_pertoken_generation_config()
    config["vllm_cfg"].update(pipeline_parallel_size=2, async_engine=async_engine)
    with pytest.raises(ValueError, match="does not support vLLM PP>1.*refit"):
        configure_generation_config(
            config, MagicMock(pad_token_id=0, eos_token_id=1), is_eval=False
        )


@pytest.mark.parametrize("rollout", [None, {"enabled": False}])
def test_disabled_nvfp4_preserves_async_pipeline_parallelism(
    rollout: dict[str, bool] | None,
) -> None:
    config = deepcopy(basic_vllm_test_config)
    if rollout is not None:
        config["nvfp4_pertoken_rollout"] = rollout
    config["vllm_cfg"].update(pipeline_parallel_size=2, async_engine=True)
    configure_generation_config(
        config, MagicMock(pad_token_id=0, eos_token_id=1), is_eval=False
    )


@pytest.mark.parametrize("architecture", ["LlamaForCausalLM", "Qwen3_8ForCausalLM"])
def test_nvfp4_pertoken_rejects_dense_models(architecture):
    from nemo_rl.models.generation.vllm.config import (
        validate_nvfp4_pertoken_model,
    )

    hf_config = types.SimpleNamespace(architectures=[architecture])
    with pytest.raises(ValueError, match="requires a model with routed experts"):
        validate_nvfp4_pertoken_model(hf_config)


@pytest.mark.parametrize(
    ("architecture", "expert_field"),
    [
        ("Qwen3MoeForCausalLM", {"num_experts": 128}),
        ("Qwen3_5MoeForConditionalGeneration", {"num_experts": 256}),
        ("DeepseekV2ForCausalLM", {"n_routed_experts": 64}),
    ],
)
def test_nvfp4_pertoken_accepts_generic_moe_layouts(architecture, expert_field):
    from nemo_rl.models.generation.vllm.config import (
        validate_nvfp4_pertoken_model,
    )

    hf_config = types.SimpleNamespace(architectures=[architecture], **expert_field)
    validate_nvfp4_pertoken_model(hf_config)


def test_nvfp4_policy_boundary_normalization_uses_megatron_as_source(
    monkeypatch,
):
    from nemo_rl.models.generation.vllm import config as vllm_config

    monkeypatch.setattr(
        "transformers.AutoConfig.from_pretrained",
        lambda *_args, **_kwargs: types.SimpleNamespace(num_hidden_layers=48),
    )
    policy_config = {
        "model_name": "dummy-moe",
        "generation": {
            "backend": "vllm",
            "nvfp4_pertoken_rollout": {"enabled": True},
        },
        "megatron_cfg": {
            "first_last_layers_bf16": True,
            "num_layers_at_start_in_bf16": 2,
            "num_layers_at_end_in_bf16": 4,
        },
    }

    vllm_config.normalize_nvfp4_pertoken_policy_config(policy_config)

    assert policy_config["generation"]["nvfp4_pertoken_rollout"][
        "additional_ignore"
    ] == [
        "*.layers.0.mlp.experts*",
        "*.layers.1.mlp.experts*",
        "*.layers.44.mlp.experts*",
        "*.layers.45.mlp.experts*",
        "*.layers.46.mlp.experts*",
        "*.layers.47.mlp.experts*",
    ]


def test_nvfp4_policy_boundary_normalization_uses_mcore_count_defaults(
    monkeypatch,
):
    from nemo_rl.models.generation.vllm import config as vllm_config

    monkeypatch.setattr(
        "transformers.AutoConfig.from_pretrained",
        lambda *_args, **_kwargs: types.SimpleNamespace(num_hidden_layers=48),
    )
    policy_config = {
        "model_name": "dummy-moe",
        "generation": {
            "backend": "vllm",
            "nvfp4_pertoken_rollout": {"enabled": True},
        },
        "megatron_cfg": {"first_last_layers_bf16": True},
    }

    vllm_config.normalize_nvfp4_pertoken_policy_config(policy_config)

    assert policy_config["generation"]["nvfp4_pertoken_rollout"][
        "additional_ignore"
    ] == [
        "*.layers.0.mlp.experts*",
        "*.layers.47.mlp.experts*",
    ]


def test_main_worker_configures_nvfp4_pertoken_engine_kwargs(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_worker
    from nemo_rl.models.generation.vllm.quantization.nvfp4_pertoken_config import (
        DEFAULT_NVFP4_PERTOKEN_IGNORE,
    )

    module_name = "nemo_rl.models.generation.vllm.quantization.nvfp4_pertoken"
    fake_vllm_module = types.ModuleType(module_name)
    captured = {}

    def configure(llm_kwargs, ignore, explicit_engine_kwargs):
        captured["kwargs"] = llm_kwargs
        captured["ignore"] = ignore
        captured["explicit_engine_kwargs"] = explicit_engine_kwargs
        llm_kwargs["quantization"] = "nvfp4_pertoken"

    fake_vllm_module.configure_nvfp4_pertoken_engine_kwargs = configure
    monkeypatch.setitem(sys.modules, module_name, fake_vllm_module)

    llm_kwargs = {"hf_overrides": {"max_position_embeddings": 4096}}
    layer_ignore = "*.layers.0.mlp.experts*"
    vllm_worker._configure_nvfp4_pertoken_engine_kwargs(
        {
            "nvfp4_pertoken_rollout": {
                "enabled": True,
                "additional_ignore": [layer_ignore],
            },
            "vllm_kwargs": {"hf_overrides": {"max_position_embeddings": 4096}},
        },
        llm_kwargs,
    )

    assert captured == {
        "kwargs": llm_kwargs,
        "ignore": [*DEFAULT_NVFP4_PERTOKEN_IGNORE, layer_ignore],
        "explicit_engine_kwargs": {"hf_overrides": {"max_position_embeddings": 4096}},
    }
    assert llm_kwargs["quantization"] == "nvfp4_pertoken"


@pytest.mark.vllm
@pytest.mark.parametrize(
    "explicit_kwargs", [{}, {"kernel_config": {"enable_flashinfer_autotune": False}}]
)
def test_main_worker_accepts_nvfp4_pertoken_over_framework_defaults(
    explicit_kwargs: dict[str, Any],
) -> None:
    """Framework defaults must not look like explicit user conflicts."""
    pytest.importorskip("vllm")
    from vllm.model_executor.layers.quantization import get_quantization_config

    from nemo_rl.models.generation.vllm import vllm_worker
    from nemo_rl.models.generation.vllm.quantization.nvfp4_pertoken import (
        DEFAULT_NVFP4_PERTOKEN_IGNORE,
        NVFP4_PER_TOKEN_METHOD,
        NvFp4PerTokenConfig,
        build_nvfp4_pertoken_hf_quant_config,
    )

    llm_kwargs = {
        "quantization": "fp8",
        "load_format": "dummy",
        "hf_overrides": {"max_position_embeddings": 4096},
        **deepcopy(explicit_kwargs),
    }
    vllm_worker._configure_nvfp4_pertoken_engine_kwargs(
        {"nvfp4_pertoken_rollout": {"enabled": True}, "vllm_kwargs": explicit_kwargs},
        llm_kwargs,
    )

    assert llm_kwargs["quantization"] == NVFP4_PER_TOKEN_METHOD
    assert get_quantization_config(NVFP4_PER_TOKEN_METHOD) is NvFp4PerTokenConfig
    assert llm_kwargs["load_format"] == "dummy"
    assert llm_kwargs["kernel_config"]["enable_flashinfer_autotune"] is False
    assert llm_kwargs["worker_extension_cls"].endswith(".NvFp4PerTokenWorkerExtension")
    assert llm_kwargs["hf_overrides"]["quantization_config"] == (
        build_nvfp4_pertoken_hf_quant_config(DEFAULT_NVFP4_PERTOKEN_IGNORE)
    )
    assert llm_kwargs["hf_overrides"]["max_position_embeddings"] == 4096


@pytest.mark.vllm
def test_main_worker_rejects_explicit_quantization_for_nvfp4_pertoken():
    pytest.importorskip("vllm")
    from nemo_rl.models.generation.vllm import vllm_worker

    with pytest.raises(ValueError, match="quantization"):
        vllm_worker._configure_nvfp4_pertoken_engine_kwargs(
            {
                "nvfp4_pertoken_rollout": {"enabled": True},
                "vllm_kwargs": {"quantization": "fp8"},
            },
            {"quantization": "fp8", "load_format": "dummy"},
        )


@pytest.mark.parametrize(
    "llm_kwargs",
    [
        {"worker_extension_cls": "pkg.CustomExtension"},
        {"quantization": "fp8"},
        {"load_format": "auto"},
        {"hf_overrides": {"quantization_config": {}}},
        {"enable_flashinfer_autotune": True},
        {"enable_flashinfer_autotune": False},
        {"enable_flashinfer_autotune": None},
        {"kernel_config": {"enable_flashinfer_autotune": True}},
    ],
)
@pytest.mark.vllm
def test_nvfp4_pertoken_rejects_conflicting_engine_kwargs(llm_kwargs):
    pytest.importorskip("vllm")
    from nemo_rl.models.generation.vllm.quantization.nvfp4_pertoken import (
        DEFAULT_NVFP4_PERTOKEN_IGNORE,
        configure_nvfp4_pertoken_engine_kwargs,
    )

    with pytest.raises(ValueError, match="nvfp4_pertoken"):
        configure_nvfp4_pertoken_engine_kwargs(
            llm_kwargs, ignore=DEFAULT_NVFP4_PERTOKEN_IGNORE
        )


def test_main_worker_without_nvfp4_pertoken_keeps_engine_kwargs():
    from nemo_rl.models.generation.vllm import vllm_worker

    llm_kwargs = {
        "quantization": "fp8",
        "load_format": "auto",
        "worker_extension_cls": (
            "nemo_rl.models.generation.vllm.vllm_backend.VllmInternalWorkerExtension"
        ),
    }
    expected = dict(llm_kwargs)

    vllm_worker._configure_nvfp4_pertoken_engine_kwargs({}, llm_kwargs)

    assert llm_kwargs == expected


@pytest.mark.parametrize(
    ("user_value", "expected"),
    [(None, "vllm"), ("auto", "auto"), ("/path/to/config", "/path/to/config")],
)
def test_engine_ignores_model_sampling_defaults_unless_vllm_kwargs_sets_them(
    user_value, expected
):
    from nemo_rl.models.generation.vllm import vllm_worker

    llm_kwargs = {} if user_value is None else {"generation_config": user_value}

    vllm_worker._use_vllm_sampling_defaults(llm_kwargs)

    assert llm_kwargs["generation_config"] == expected


def test_main_worker_rejects_custom_worker_extension():
    from nemo_rl.models.generation.vllm import vllm_worker

    with pytest.raises(ValueError, match="worker_extension_cls is not supported"):
        vllm_worker._validate_worker_extension_cls(
            {"worker_extension_cls": "pkg.CustomExtension"},
            "pkg.NemoInternalExtension",
        )


def test_configure_generation_config_keeps_dummy_startup_weights_with_draft_refit():
    """Speculative training can keep dummy startup weights when draft refit is available."""
    vllm_config = deepcopy(basic_vllm_test_config)
    del vllm_config["vllm_cfg"]["load_format"]
    vllm_config["vllm_kwargs"] = {
        "speculative_config": {
            "method": "eagle3",
            "model": "/tmp/draft-model",
            "num_speculative_tokens": 3,
        }
    }
    tokenizer = MagicMock(pad_token_id=0, eos_token_id=1)

    configured = configure_generation_config(
        vllm_config,
        tokenizer,
        is_eval=False,
        has_refit_draft_weights=True,
    )

    assert configured["vllm_cfg"]["load_format"] == "dummy"
    assert configured["_draft_weights_from_refit"] is True


def test_configure_generation_config_keeps_real_quant_export_on_cpu() -> None:
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config["real_quant"] = True
    vllm_config["real_quant_export_cpu_offload"] = True

    configured = configure_generation_config(
        vllm_config, MagicMock(pad_token_id=0, eos_token_id=1)
    )

    assert configured["real_quant_export_cpu_offload"] is True


@pytest.mark.parametrize("colocated", [True, False])
def test_configure_generation_config_keeps_real_quant_export_on_gpu(
    colocated: bool,
) -> None:
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config["real_quant"] = True
    vllm_config["real_quant_export_cpu_offload"] = False
    vllm_config["colocated"]["enabled"] = colocated

    configured = configure_generation_config(
        vllm_config, MagicMock(pad_token_id=0, eos_token_id=1)
    )

    assert configured["real_quant_export_cpu_offload"] is False
    assert configured["colocated"]["enabled"] is colocated


def test_configure_generation_config_rejects_missing_real_quant_export_placement() -> (
    None
):
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config["real_quant"] = True

    with pytest.raises(ValueError, match="must be a boolean"):
        configure_generation_config(
            vllm_config, MagicMock(pad_token_id=0, eos_token_id=1)
        )


def test_configure_generation_config_rejects_non_boolean_real_quant_export() -> None:
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config["real_quant"] = True
    vllm_config["real_quant_export_cpu_offload"] = "false"

    with pytest.raises(ValueError, match="must be a boolean"):
        configure_generation_config(
            vllm_config, MagicMock(pad_token_id=0, eos_token_id=1)
        )


def test_configure_generation_config_rejects_gpu_export_without_colocated_config() -> (
    None
):
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config["real_quant"] = True
    vllm_config["real_quant_export_cpu_offload"] = False
    del vllm_config["colocated"]

    with pytest.raises(ValueError, match="CUDA-IPC or non-colocated collective"):
        configure_generation_config(
            vllm_config, MagicMock(pad_token_id=0, eos_token_id=1)
        )


@pytest.mark.parametrize("colocated", [True, False])
@pytest.mark.parametrize("refit_transport", ["vllm_zmq_sparse", "nixl", "nccl_reshard"])
def test_configure_generation_config_rejects_gpu_export_for_explicit_refit_transport(
    refit_transport: str,
    colocated: bool,
) -> None:
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config["real_quant"] = True
    vllm_config["real_quant_export_cpu_offload"] = False
    vllm_config["refit_transport"] = refit_transport
    vllm_config["colocated"]["enabled"] = colocated

    with pytest.raises(ValueError, match="CUDA-IPC or non-colocated collective"):
        configure_generation_config(
            vllm_config, MagicMock(pad_token_id=0, eos_token_id=1)
        )


@pytest.mark.parametrize("method", ["deepseek_mtp", "mtp"])
def test_configure_generation_config_keeps_dummy_startup_weights_for_mtp(method):
    """MTP keeps dummy startup weights even without draft refit.

    The policy weights arrive via refit and only the MTP draft layer is loaded
    from disk on the worker, so we must not force load_format="auto" (which would
    read the full base-model checkpoint).
    """
    vllm_config = deepcopy(basic_vllm_test_config)
    del vllm_config["vllm_cfg"]["load_format"]
    vllm_config["vllm_kwargs"] = {
        "speculative_config": {
            "method": method,
            "num_speculative_tokens": 1,
        }
    }
    tokenizer = MagicMock(pad_token_id=0, eos_token_id=1)

    configured = configure_generation_config(
        vllm_config,
        tokenizer,
        is_eval=False,
        has_refit_draft_weights=False,
    )

    assert configured["vllm_cfg"]["load_format"] == "dummy"


def get_basic_megatron_test_config(
    tp: int = 1,
    pp: int = 1,
    precision: str = "float32",
    activation_checkpointing: bool = False,
    sequence_parallel: bool = False,
    empty_unused_memory_level: int = 0,
) -> PolicyConfig:
    """Create a test config for Megatron policy worker."""
    # Use the exact same model as vLLM tests for perfect compatibility
    model_name = basic_vllm_test_config["model_name"]  # Use same model as vLLM config

    return {
        "model_name": model_name,
        "tokenizer": {"name": model_name},
        "generation_batch_size": 2,  # Small batch size for testing
        "train_global_batch_size": 4,
        "train_micro_batch_size": 2,
        "learning_rate": 5e-6,
        "logprob_batch_size": 2,
        "precision": precision,
        "offload_optimizer_for_logprob": False,
        "offload_policy_before_refit": False,
        "offload_optimizer_for_refit": True,
        "automodel_cfg": {
            "enabled": False,  # Disabled for Megatron tests
        },
        "dynamic_batching": {
            "enabled": False,  # Start with simple batching
        },
        "sequence_packing": {
            "enabled": False,
        },
        "make_sequence_length_divisible_by": 1,
        "megatron_cfg": {
            "enabled": True,
            "empty_unused_memory_level": empty_unused_memory_level,
            "activation_checkpointing": activation_checkpointing,
            "tensor_model_parallel_size": tp,
            "expert_tensor_parallel_size": 1,
            "expert_model_parallel_size": 1,
            "pipeline_model_parallel_size": pp,
            "num_layers_in_first_pipeline_stage": None,
            "num_layers_in_last_pipeline_stage": None,
            "context_parallel_size": 1,
            "pipeline_dtype": precision,
            "sequence_parallel": sequence_parallel,
            "freeze_moe_router": True,
            "moe_router_dtype": "fp64",
            "moe_router_load_balancing_type": "none",
            "moe_router_bias_update_rate": 0.0,
            "moe_permute_fusion": False,
            "moe_enable_deepep": False,
            "moe_token_dispatcher_type": "alltoall",
            "moe_shared_expert_overlap": False,
            "apply_rope_fusion": True,
            "bias_activation_fusion": True,
            "moe_per_layer_logging": False,
            "gradient_accumulation_fusion": False,
            "use_fused_weighted_squared_relu": False,
            "train_iters": 100,  # Required for Megatron training
            "optimizer": {
                "optimizer": "adam",
                "lr": 5.0e-6,
                "min_lr": 5.0e-7,
                "weight_decay": 0.01,
                "bf16": precision == "bfloat16",
                "fp16": precision == "float16",
                "params_dtype": "float32",
                "adam_beta1": 0.9,
                "adam_beta2": 0.999,
                "adam_eps": 1e-8,
                "use_distributed_optimizer": True,
                "use_precision_aware_optimizer": True,
                "clip_grad": 1.0,
                "optimizer_cpu_offload": False,
                "optimizer_offload_fraction": 0.0,
                "overlap_cpu_optimizer_d2h_h2d": False,
            },
            "scheduler": {
                "start_weight_decay": 0.01,
                "end_weight_decay": 0.01,
                "weight_decay_incr_style": "constant",
                "lr_decay_style": "constant",
                "lr_decay_iters": None,
                "lr_warmup_iters": 50,
                "lr_warmup_init": 5.0e-7,
            },
            "distributed_data_parallel_config": {
                "grad_reduce_in_fp32": False,
                "overlap_grad_reduce": True,
                "overlap_param_gather": False,
                "data_parallel_sharding_strategy": "optim_grads_params",
            },
        },
        "draft": Eagle3DraftConfig(enabled=False),
        "optimizer": None,  # Remove default Automodel optimizer
        "scheduler": None,  # Remove default scheduler
        "max_grad_norm": 1.0,
        "generation": deepcopy(basic_vllm_test_config),
    }


@pytest.fixture(scope="function")
def cluster():
    """Create a virtual cluster for testing."""
    # Create a cluster with 1 node that has 2 GPU bundles
    virtual_cluster = RayVirtualCluster(
        bundle_ct_per_node_list=[2],  # 1 node with 2 GPU bundle
        use_gpus=True,
        max_colocated_worker_groups=2,
        num_gpus_per_node=2,  # Use available GPUs
        name="vllm-test-cluster",
    )
    yield virtual_cluster
    virtual_cluster.shutdown()


@pytest.fixture(scope="function")
def moe_cluster():
    """Create a virtual cluster for testing MoE models."""
    virtual_cluster = RayVirtualCluster(
        bundle_ct_per_node_list=[2],  # 1 node with 8 GPU bundle
        use_gpus=True,
        max_colocated_worker_groups=2,
        num_gpus_per_node=2,
        name="vllm-test-moe-cluster",
    )
    yield virtual_cluster
    virtual_cluster.shutdown()


@pytest.fixture(scope="function")
def tokenizer():
    """Initialize tokenizer for the test model."""
    tokenizer = get_tokenizer(basic_vllm_test_config["tokenizer"])
    return tokenizer


@pytest.fixture(scope="function")
def policy(cluster, tokenizer):
    """Initialize the vLLM policy (synchronous by default)."""
    vllm_config = deepcopy(basic_vllm_test_config)
    # Ensure async_engine is False for the standard policy fixture
    vllm_config["vllm_cfg"]["async_engine"] = False
    vllm_config = configure_generation_config(vllm_config, tokenizer)
    p = VllmGeneration(cluster, vllm_config)
    yield p
    try:
        p.shutdown()
        import gc

        gc.collect()
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"Error during policy cleanup: {e}")


def _create_ray_virtual_cluster_for_test(name: str) -> RayVirtualCluster:
    """Helper function to create a standard RayVirtualCluster for tests."""
    return RayVirtualCluster(
        bundle_ct_per_node_list=[1],
        use_gpus=True,
        max_colocated_worker_groups=1,
        num_gpus_per_node=1,
        name=name,
    )


@pytest.fixture(scope="function")
def policy_cluster_separate():
    """Create a virtual cluster for the Policy, using 1 GPU."""
    cluster = _create_ray_virtual_cluster_for_test("vllm-test-policy-cluster-separate")
    yield cluster
    try:
        cluster.shutdown()
    except Exception as e:
        print(f"Error during policy_cluster_separate shutdown: {e}")


def get_generation_cluster_separate(num_gpus_per_node: int = 1) -> RayVirtualCluster:
    """Create a virtual cluster for the VllmGeneration policy, using num_gpus_per_node GPU."""
    return RayVirtualCluster(
        bundle_ct_per_node_list=[num_gpus_per_node],
        use_gpus=True,
        max_colocated_worker_groups=1,
        num_gpus_per_node=num_gpus_per_node,
        name="vllm-test-generation-cluster-separate",
    )


@pytest.fixture(scope="function")
def test_input_data(tokenizer):
    """Create test input data for inference."""
    test_prompts = [
        "Hello, my name is",
        "The capital of France is",
    ]

    # Tokenize prompts
    encodings = tokenizer(
        test_prompts,
        padding="max_length",
        max_length=20,
        truncation=True,
        return_tensors="pt",
        padding_side="right",
    )

    # Calculate input lengths from attention mask
    input_lengths = encodings["attention_mask"].sum(dim=1).to(torch.int32)

    # Create input data dictionary
    return BatchedDataDict(
        {
            "input_ids": encodings["input_ids"],
            "input_lengths": input_lengths,
        }
    )


def test_vllm_missing_required_config_key(cluster):
    """Test that an assertion error is raised when a required config key is missing."""
    # Create a config missing a required key by removing 'model_name'
    incomplete_config = deepcopy(basic_vllm_test_config)
    del incomplete_config["model_name"]  # Remove a required key

    # Also need to ensure skip_tokenizer_init and load_format are there
    # since these are checked in VllmConfig.__annotations__
    incomplete_config["skip_tokenizer_init"] = True
    incomplete_config["load_format"] = "auto"

    # Attempt to initialize VllmGeneration with incomplete config - should raise AssertionError
    with pytest.raises(AssertionError) as excinfo:
        VllmGeneration(cluster, incomplete_config)

    # Verify the error message contains information about the missing key
    error_message = str(excinfo.value)
    assert "Missing required keys in VllmConfig" in error_message
    assert "model_name" in error_message, (
        "Error should mention the missing 'model_name' key"
    )
    print(f"Successfully caught missing config key with error: {error_message}")


@pytest.mark.parametrize(
    ("world_size", "tensor_parallel_size", "expert_parallel_size"),
    [(6, 2, 8), (4, 1, 8)],
)
def test_vllm_generation_rejects_partial_vllm_dp_group(
    world_size, tensor_parallel_size, expert_parallel_size
):
    cluster = MagicMock()
    cluster.world_size.return_value = world_size
    config = deepcopy(basic_vllm_test_config)
    config["vllm_cfg"]["tensor_parallel_size"] = tensor_parallel_size
    config["vllm_cfg"]["expert_parallel_size"] = expert_parallel_size

    with pytest.raises(AssertionError, match="multiple of vLLM data parallel size"):
        VllmGeneration(cluster, config)

    cluster._init_placement_groups.assert_not_called()


@pytest.mark.parametrize(
    ("config_updates", "error_match"),
    [
        ({"colocated.enabled": True}, "not supported yet.*colocated"),
        ({"refit_transport": "nccl_reshard"}, "explicitly unsupported.*nccl_reshard"),
        (
            {"refit_transport": "nixl"},
            "not supported yet.*update_weights_from_checkpoint_engine",
        ),
        (
            {"refit_transport": "custom.module:Engine"},
            "not supported yet.*update_weights_from_checkpoint_engine",
        ),
        ({"refit_transport": "vllm_s3_sparse"}, "refit_transport"),
        ({"refit_transport": "vllm_zmq_sparse"}, "refit_transport"),
        ({"quant_cfg": "NVFP4_DEFAULT_CFG"}, "explicitly unsupported.*quant_cfg"),
        ({"_draft_weights_from_refit": True}, "policy.draft.enabled=true"),
        (
            {
                "vllm_kwargs": {
                    "speculative_config": {
                        "method": "mtp",
                        "num_speculative_tokens": 1,
                    }
                },
                "_mtp_weights_from_refit": True,
            },
            "not supported yet.*MTP draft weights",
        ),
    ],
)
def test_vllm_generation_rejects_unsupported_reload_refit_config(
    config_updates, error_match
):
    class DummyCluster:
        num_gpus_per_node = 1

        def world_size(self):
            return 1

    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config["colocated"]["enabled"] = False
    vllm_config["refit_transport"] = None
    vllm_config["vllm_cfg"]["refit_with_reload_api"] = True
    for path, value in config_updates.items():
        target = vllm_config
        parts = path.split(".")
        for part in parts[:-1]:
            target = target[part]
        target[parts[-1]] = value

    with pytest.raises(AssertionError, match=error_match):
        VllmGeneration(DummyCluster(), vllm_config)


def test_vllm_validate_settings_rejects_unsupported_reload_refit_config():
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config["colocated"]["enabled"] = True
    vllm_config["vllm_cfg"]["refit_with_reload_api"] = True
    master_config = types.SimpleNamespace(policy={"generation": vllm_config})

    with pytest.raises(AssertionError, match="not supported yet.*colocated"):
        VllmGeneration.validate_settings(master_config)


def test_vllm_validate_settings_accepts_default_non_colocated_reload_refit():
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config["colocated"]["enabled"] = False
    vllm_config["refit_transport"] = None
    vllm_config["vllm_cfg"]["refit_with_reload_api"] = True
    master_config = types.SimpleNamespace(policy={"generation": vllm_config})

    VllmGeneration.validate_settings(master_config)


def test_vllm_validate_settings_accepts_missing_vllm_cfg_as_refit_disabled():
    vllm_config = {
        "backend": "vllm",
        "colocated": {"enabled": False, "resources": {}},
    }
    master_config = types.SimpleNamespace(policy={"generation": vllm_config})

    VllmGeneration.validate_settings(master_config)


def _dynamo_master_config(
    *, router=False, fleet_health=False, gym=False, skip_tokenizer_init=False
):
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config["dynamo"] = True
    vllm_config["vllm_cfg"]["async_engine"] = True
    vllm_config["vllm_cfg"]["expose_http_server"] = True
    vllm_config["vllm_cfg"]["skip_tokenizer_init"] = skip_tokenizer_init
    return types.SimpleNamespace(
        env={"should_use_nemo_gym": gym},
        policy={"generation": vllm_config},
        async_rl=types.SimpleNamespace(
            generation_router=types.SimpleNamespace(enabled=router),
            generation_fleet_health=types.SimpleNamespace(enabled=fleet_health),
        ),
    )


@pytest.mark.parametrize(
    ("settings", "error"),
    [
        ({}, None),
        ({"router": True}, "each of which routes to the whole fleet"),
        ({"fleet_health": True}, "Disable fleet health"),
        # Gym's replies need the engine's tokenizer; NeMo RL's rollouts do not.
        ({"gym": True, "skip_tokenizer_init": True}, "skip_tokenizer_init"),
        ({"skip_tokenizer_init": True}, None),
    ],
)
def test_vllm_validate_settings_rejects_what_dynamo_cannot_serve(settings, error):
    master_config = _dynamo_master_config(**settings)
    if error is None:
        VllmGeneration.validate_settings(master_config)
        return
    with pytest.raises(ValueError, match=error):
        VllmGeneration.validate_settings(master_config)


@pytest.mark.parametrize("announced", [True, False])
def test_vllm_dynamo_chat_settings_reach_the_frontend_while_the_engines_load(
    monkeypatch, announced: bool
):
    from ray.util.queue import Empty

    from nemo_rl.models.generation.vllm import vllm_generation

    events: list = []
    settings = {"nemo_rl_chat": {"engine_args": {}}}

    class _Queue:
        def __init__(self, actor_options):
            self.shut_down = False

        def get(self, timeout):
            if not announced:
                raise Empty
            return settings

        def shutdown(self):
            self.shut_down = True

    monkeypatch.setattr(vllm_generation, "RayQueue", _Queue)
    monkeypatch.setattr(vllm_generation.ray, "get", lambda refs: refs)
    # A load that ends before any settings arrive: the driver stops waiting.
    monkeypatch.setattr(
        vllm_generation.ray, "wait", lambda refs, num_returns, timeout: (refs, [])
    )
    for step in (
        "_post_init",
        "_report_dp_openai_server_base_urls",
        "_report_device_id",
        "_register_dynamo_engines",
    ):
        monkeypatch.setattr(VllmGeneration, step, lambda self: None)
    leader = types.SimpleNamespace(
        announce_dynamo_chat_settings_to=types.SimpleNamespace(
            remote=lambda queue: events.append(("announce to", queue))
        )
    )
    generation = object.__new__(VllmGeneration)
    generation.worker_group = types.SimpleNamespace(
        workers=[leader],
        get_dp_leader_worker_idx=lambda shard: 0,
        run_all_workers_single_data=lambda method, **kwargs: (
            events.append(method) or ["load"]
        ),
    )
    generation._dynamo_runtime = types.SimpleNamespace(
        serves_chat=True,
        publish_chat_settings=lambda published: events.append(("publish", published)),
    )

    generation.load_and_start()

    # The leader is asked before it loads, and the frontend gets what it sent.
    (_, queue), load, *published = events
    assert load == "load_model"
    assert published == ([("publish", settings)] if announced else [])
    assert queue.shut_down


def test_vllm_dynamo_rollouts_go_through_the_frontend(monkeypatch):
    from nemo_rl.experience.failures import GenerationUnavailable
    from nemo_rl.models.generation.dynamo import rollout_client
    from nemo_rl.models.generation.rollout_result import (
        RolloutResult,
        rollout_result_to_wire,
    )
    from nemo_rl.models.generation.vllm.request_pipeline import rollout_output

    result = RolloutResult([7, 8], [-0.5, -0.25], False, None, None)
    responses = [
        {"rollout": rollout_result_to_wire(result), "gen_leader_worker_idx": 3},
        RuntimeError("Dynamo rollout request to frontend failed: HTTP 503"),
    ]
    requests = []

    async def frontend(url, payload, timeout_s):
        requests.append((url, payload, timeout_s))
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(rollout_client, "post_rollout", frontend)
    generation = object.__new__(VllmGeneration)
    generation.cfg = {
        "model_name": "model",
        "_pad_token_id": 0,
        "vllm_cfg": {"max_model_len": 16},
    }
    generation.dynamo_frontend_urls = ("http://frontend-0/v1", "http://frontend-1/v1")
    data = BatchedDataDict(
        {
            "input_ids": torch.tensor([[5, 6, 0]]),
            "input_lengths": torch.tensor([2]),
            "stop_strings": [["</answer>"]],
        }
    )
    # The frontend request carries token IDs only, so media prompts stay native.
    media = BatchedDataDict({**data, "vllm_content": [None]})
    assert generation._dynamo_serves(data) and not generation._dynamo_serves(media)
    # NeMo-Gym is pointed at every frontend.
    assert generation.client_base_urls == [
        "http://frontend-0/v1",
        "http://frontend-1/v1",
    ]

    _, output = asyncio.run(anext(generation.generate_async(data, greedy=True)))

    ((url, payload, timeout_s),) = requests
    # A rollout goes to one of them.
    assert url in {f"{base}/completions" for base in generation.dynamo_frontend_urls}
    assert timeout_s is None
    # The unpadded prompt; the engine samples it from the generation config, and
    # the frontend's own stop rules never end the stream before the engine does.
    assert payload["prompt"] == [5, 6]
    assert payload["ignore_eos"] is True and payload["max_tokens"] == 14
    assert "stop" not in payload and "temperature" not in payload
    (annotation,) = payload["nvext"]["annotations"]
    assert json.loads(annotation.removeprefix(rollout_client.ROLLOUT_ANNOTATION)) == {
        "greedy": True,
        "stop_strings": ["</answer>"],
    }
    assert payload["nvext"]["extra_fields"] == ["engine_data"]
    # The driver returns what native dispatch returns.
    native = rollout_output(result, input_ids=data["input_ids"][0], input_length=2)
    assert output["gen_leader_worker_idx"] == [3]
    for key in native:
        assert torch.equal(output[key], native[key]), key
    # An infrastructure failure is re-dispatched; an unmapped RuntimeError would
    # count as a DATA failure against the prompt.
    with pytest.raises(GenerationUnavailable, match="HTTP 503"):
        asyncio.run(anext(generation.generate_async(data)))


def test_vllm_dynamo_rejects_per_sample_output_caps(monkeypatch):
    from nemo_rl.experience.failures import UnsupportedOutputCap
    from nemo_rl.models.generation.dynamo import rollout_client
    from nemo_rl.models.generation.rollout_result import (
        RolloutResult,
        rollout_result_to_wire,
    )

    result = RolloutResult([7], [-0.5], False, None, None)
    frontend = AsyncMock(
        return_value={
            "rollout": rollout_result_to_wire(result),
            "gen_leader_worker_idx": 0,
        }
    )
    monkeypatch.setattr(rollout_client, "post_rollout", frontend)
    generation = object.__new__(VllmGeneration)
    generation.cfg = {
        "model_name": "model",
        "_pad_token_id": 0,
        "vllm_cfg": {"max_model_len": 16},
    }
    generation.dynamo_frontend_urls = ("http://frontend/v1",)
    data = {"input_ids": torch.tensor([[5, 6, 0]]), "input_lengths": torch.tensor([2])}

    # A capped row would lose its cap at the frontend, so it is rejected before sending.
    capped = BatchedDataDict({**data, "max_new_tokens_for_sample": [4]})
    with pytest.raises(
        UnsupportedOutputCap, match="not supported through the Dynamo frontend"
    ):
        asyncio.run(anext(generation.generate_async(capped)))
    frontend.assert_not_called()

    # An uncapped row from a partly capped batch still goes through the frontend.
    uncapped = BatchedDataDict({**data, "max_new_tokens_for_sample": [None]})
    asyncio.run(anext(generation.generate_async(uncapped)))
    frontend.assert_awaited_once()


def test_vllm_dynamo_output_cap_rejection_stops_async_rollout():
    from nemo_rl.experience.failures import UnsupportedOutputCap
    from nemo_rl.experience.rollouts import _run_multi_turn_rollout_async

    generation = object.__new__(VllmGeneration)
    generation.cfg = {
        "backend": "vllm",
        "model_name": "model",
        "_pad_token_id": 0,
        "vllm_cfg": {"async_engine": True, "max_model_len": 16},
    }
    generation.dynamo_frontend_urls = ("http://frontend/v1",)
    batch = BatchedDataDict(
        message_log=[
            [{"role": "user", "content": "hi", "token_ids": torch.tensor([5, 6])}]
        ],
        extra_env_info=[{"max_new_tokens_for_sample": 4}],
        task_name=["math"],
    )

    # The per-turn handler ends a sample on generation errors; this one must
    # stop the run instead of returning an empty, zero-reward rollout.
    with pytest.raises(RuntimeError, match="not supported through the Dynamo") as err:
        asyncio.run(
            _run_multi_turn_rollout_async(
                generation,
                batch,
                types.SimpleNamespace(pad_token_id=0),
                task_to_env={},
                max_seq_len=16,
            )
        )
    assert isinstance(err.value.__cause__, UnsupportedOutputCap)


def test_vllm_frontend_load_is_drained_from_a_pickled_copy(monkeypatch):
    from nemo_rl.models.generation.dynamo import managed_runtime

    load = {"dynamo_frontend_queued_requests": {0: [7.0]}}
    asked = []
    monkeypatch.setattr(
        managed_runtime, "frontend_load", lambda urls: asked.append(urls) or load
    )
    monkeypatch.setattr(
        VllmGeneration,
        "drain_latest_vllm_logger_metrics",
        lambda self: {"inflight_batch_sizes": {0: [1]}},
    )
    generation = object.__new__(VllmGeneration)
    generation._dynamo_runtime = object()
    generation.dynamo_frontend_urls = ("http://frontend-0/v1",)

    # The SingleController's actor drains a pickled copy, which has no runtime.
    copy = pickle.loads(pickle.dumps(generation))

    assert copy._dynamo_runtime is None
    assert copy.drain_latest_logger_metrics() == {
        "inflight_batch_sizes": {0: [1]},
        **load,
    }
    assert asked == [generation.dynamo_frontend_urls]


def test_vllm_policy_generation(policy, test_input_data, tokenizer):
    """Test vLLM policy generation capabilities."""
    # Test generation
    print("Testing generation...")
    outputs = policy.generate(test_input_data)

    # Validate outputs format
    assert "output_ids" in outputs, "output_ids not found in generation output"
    assert "logprobs" in outputs, "logprobs not found in generation output"
    assert "generation_lengths" in outputs, (
        "generation_lengths not found in generation output"
    )
    assert "unpadded_sequence_lengths" in outputs, (
        "unpadded_sequence_lengths not found in generation output"
    )

    # Validate outputs shape and content
    assert outputs["output_ids"].shape[0] == len(test_input_data["input_ids"]), (
        "Wrong batch size in output"
    )
    assert outputs["generation_lengths"].shape[0] == len(
        test_input_data["input_ids"]
    ), "Wrong batch size in generation_lengths"

    # Decode and check outputs
    generated_sequences = outputs["output_ids"]
    generated_texts = tokenizer.batch_decode(
        generated_sequences, skip_special_tokens=True
    )

    print(f"Generated texts: {generated_texts}")

    # All texts should have a non-zero length and be longer than inputs
    assert all(len(text) > 0 for text in generated_texts), (
        "Some generated texts are empty"
    )


@pytest.mark.vllm
def test_vllm_policy_generation_with_fastokens_enabled(
    monkeypatch, cluster, test_input_data, tokenizer
):
    """Test real vLLM generation when vLLM's fastokens patch is enabled."""
    # Keep this on the VLLM-only flag path; NeMo-RL mirrors NRL_USE_FASTOKENS.
    monkeypatch.delenv("NRL_USE_FASTOKENS", raising=False)
    monkeypatch.setenv("VLLM_USE_FASTOKENS", "1")

    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config = configure_generation_config(vllm_config, tokenizer)
    vllm_policy = VllmGeneration(cluster, vllm_config)

    try:
        outputs = vllm_policy.generate(test_input_data)

        assert "output_ids" in outputs, "output_ids not found in generation output"
        assert outputs["output_ids"].shape[0] == len(test_input_data["input_ids"]), (
            "Wrong batch size in output"
        )

        generated_texts = tokenizer.batch_decode(
            outputs["output_ids"], skip_special_tokens=True
        )
        print(f"Generated texts with fastokens enabled: {generated_texts}")
        assert all(len(text) > 0 for text in generated_texts), (
            "Some generated texts are empty"
        )
    finally:
        vllm_policy.shutdown()


async def _generate_async(vllm_policy, tokenizer, test_input_data, greedy=False):
    collected_indexed_outputs = []
    # generate_async is restricted to handle only single samples
    input_generator = test_input_data.make_microbatch_iterator(microbatch_size=1)
    for single_item_input in input_generator:
        async for original_idx, single_item_output in vllm_policy.generate_async(
            single_item_input, greedy=greedy
        ):
            collected_indexed_outputs.append((original_idx, single_item_output))

    # Sort by original_idx to ensure order matches generation_input_data
    collected_indexed_outputs.sort(key=lambda x: x[0])

    # Extract in correct order
    outputs = [item for _, item in collected_indexed_outputs]
    pad_token_id = vllm_policy.cfg.get("_pad_token_id", tokenizer.pad_token_id)
    outputs = BatchedDataDict.from_batches(
        outputs,
        pad_value_dict={"output_ids": pad_token_id, "logprobs": 0.0},
    )
    return outputs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tensor_parallel_size,pipeline_parallel_size", [(2, 1), (1, 2)]
)
async def test_vllm_policy_generation_async(
    cluster, test_input_data, tokenizer, tensor_parallel_size, pipeline_parallel_size
):
    """Test vLLM policy async generation capabilities."""
    # Ensure the policy is configured for async generation
    # Create separate configs for each policy
    lm_policy = None
    async_policy = None
    try:
        vllm_config = deepcopy(basic_vllm_test_config)
        vllm_config = configure_generation_config(vllm_config, tokenizer)
        vllm_config["vllm_cfg"]["async_engine"] = True
        vllm_config["vllm_cfg"]["tensor_parallel_size"] = tensor_parallel_size
        vllm_config["vllm_cfg"]["pipeline_parallel_size"] = pipeline_parallel_size
        automodel_config = basic_automodel_test_config
        from nemo_rl.models.policy.lm_policy import Policy

        print("creating vllm policy...")
        async_policy = VllmGeneration(cluster, vllm_config)
        async_policy.finish_generation()

        print("creating lm policy...")
        lm_policy = Policy(cluster, automodel_config, tokenizer)

        print("preparing refit info...")
        state_dict_info = lm_policy.prepare_refit_info()
        async_policy.prepare_refit_info(state_dict_info)

        print("refitting vllm policy...")
        refit_policy_generation(
            lm_policy, async_policy, vllm_config["colocated"]["enabled"]
        )

        outputs = await _generate_async(async_policy, tokenizer, test_input_data)

        # Validate outputs format
        assert "output_ids" in outputs, "output_ids not found in generation output"
        assert "logprobs" in outputs, "logprobs not found in generation output"
        assert "generation_lengths" in outputs, (
            "generation_lengths not found in generation output"
        )
        assert "unpadded_sequence_lengths" in outputs, (
            "unpadded_sequence_lengths not found in generation output"
        )

        # Validate outputs shape and content
        assert outputs["output_ids"].shape[0] == len(test_input_data["input_ids"]), (
            "Wrong batch size in output"
        )
        assert outputs["generation_lengths"].shape[0] == len(
            test_input_data["input_ids"]
        ), "Wrong batch size in generation_lengths"

        # Decode and check outputs
        generated_sequences = outputs["output_ids"]
        generated_texts = tokenizer.batch_decode(
            generated_sequences, skip_special_tokens=True
        )

        print(f"Generated texts: {generated_texts}")

        # All texts should have a non-zero length and be longer than inputs
        assert all(len(text) > 0 for text in generated_texts), (
            "Some generated texts are empty"
        )

    finally:
        # Clean up resources
        print("Cleaning up resources...")
        if async_policy:
            async_policy.shutdown()
        if lm_policy and hasattr(lm_policy, "shutdown"):
            lm_policy.shutdown()


@pytest.mark.skip(
    reason="Skipping for now, will be fixed in https://github.com/NVIDIA-NeMo/RL/issues/408"
)
def test_vllm_worker_seed_behavior(cluster, tokenizer):
    """
    1. Different workers generate different outputs for identical prompts due to different seeds
    2. When forced to use the same seed, workers generate identical outputs
    """
    from nemo_rl.models.generation.vllm import VllmGenerationWorker

    unique_prompts = [
        "Hello, my name is",
        "The capital of France is",
    ]

    # Create a batch where each prompt appears twice
    # When sharded, different workers will get the same prompt
    duplicated_prompts = unique_prompts + unique_prompts

    # Tokenize prompts
    encodings = tokenizer(
        duplicated_prompts,
        padding="max_length",
        max_length=20,
        truncation=True,
        return_tensors="pt",
        padding_side="right",
    )

    input_lengths = encodings["attention_mask"].sum(dim=1).to(torch.int32)

    # Create input data dictionary
    duplicated_batch = BatchedDataDict(
        {
            "input_ids": encodings["input_ids"],
            "input_lengths": input_lengths,
        }
    )

    # Part 1: Test that different workers generate different outputs due to different seeds
    print("Creating vLLM policy with default seed behavior...")
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config = configure_generation_config(vllm_config, tokenizer)
    policy = VllmGeneration(cluster, vllm_config)
    policy.finish_generation()

    from nemo_rl.models.policy.lm_policy import Policy

    automodel_config = basic_automodel_test_config
    lm_policy = Policy(cluster, automodel_config, tokenizer)

    state_dict_info = lm_policy.prepare_refit_info()
    policy.prepare_refit_info(state_dict_info)

    print("refitting vllm policy...")
    refit_policy_generation(lm_policy, policy, vllm_config["colocated"]["enabled"])

    try:
        # Generate with duplicated prompts
        print("Running generation with duplicated prompts...")
        outputs = policy.generate(duplicated_batch, greedy=False)

        # Decode the generated sequences
        gen_texts = tokenizer.batch_decode(
            outputs["output_ids"], skip_special_tokens=True
        )

        print(f"Generated texts with duplicated prompts: {gen_texts}")

        # Check if the duplicated prompts generated different texts
        # The first half and second half should be different due to different worker seeds
        first_half = gen_texts[: len(unique_prompts)]
        second_half = gen_texts[len(unique_prompts) :]

        print(f"First worker outputs: {first_half}")
        print(f"Second worker outputs: {second_half}")

        # At least one of the pairs should be different due to different seeds
        assert first_half != second_half, (
            "Different workers should generate different outputs for identical prompts due to different seeds"
        )

        # Clean up before the second test
        policy.shutdown()

        # Part 2: Test with fixed seed to verify identical outputs
        print("\nNow testing with fixed seed...")

        # Store the original configure_worker method
        original_configure_worker = VllmGenerationWorker.configure_worker

        # Override the configure_worker method to always use the same seed
        def configure_worker_fixed_seed(
            num_gpus, bundle_indices=None, num_gpus_per_node=None
        ):
            resources, env_vars, init_kwargs, runtime_env = original_configure_worker(
                num_gpus, bundle_indices, num_gpus_per_node
            )
            # Override with fixed seed
            init_kwargs["seed"] = 42
            return resources, env_vars, init_kwargs, runtime_env

        VllmGenerationWorker.configure_worker = configure_worker_fixed_seed

        # Create a new policy with fixed seed
        fixed_seed_policy = VllmGeneration(cluster, vllm_config)

        # Generate with the same duplicated prompts
        print("Running generation with fixed seed...")
        fixed_seed_outputs = fixed_seed_policy.generate(duplicated_batch, greedy=False)

        # Decode the generated sequences
        fixed_seed_gen_texts = tokenizer.batch_decode(
            fixed_seed_outputs["output_ids"], skip_special_tokens=True
        )

        print(f"Generated texts with fixed seed: {fixed_seed_gen_texts}")

        # Check if the duplicated prompts now generate the same texts
        fixed_seed_first_half = fixed_seed_gen_texts[: len(unique_prompts)]
        fixed_seed_second_half = fixed_seed_gen_texts[len(unique_prompts) :]

        print(f"First worker outputs (fixed seed): {fixed_seed_first_half}")
        print(f"Second worker outputs (fixed seed): {fixed_seed_second_half}")

        # With the same seed, outputs should be identical
        assert fixed_seed_first_half == fixed_seed_second_half, (
            "Workers with the same fixed seed should generate identical outputs for identical prompts"
        )

    finally:
        # Restore the original method if we patched it
        if "original_configure_worker" in locals():
            VllmGenerationWorker.configure_worker = original_configure_worker

        # Clean up resources
        if "policy" in locals() and hasattr(policy, "shutdown"):
            policy.shutdown()
        if "fixed_seed_policy" in locals() and hasattr(fixed_seed_policy, "shutdown"):
            fixed_seed_policy.shutdown()

        # Force garbage collection
        import gc

        gc.collect()
        torch.cuda.empty_cache()


async def run_hf_train_process(
    lm_policy,
    vllm_policy,
    tokenizer,
    async_engine,
    colocated,
    vllm_precision,
    enable_lora,
):
    """Validates that the two policies can work together.

    1. Use vLLM for generation
    2. Use HF policy for training and logprob computation
    """
    from tests.unit.test_utils import SimpleNLLLossFn

    try:
        prompts = [
            "Write a story about a magical forest",
            "Explain how photosynthesis works",
            "What are the benefits of exercise?",
            "Describe the water cycle",
            "What is the capital of France?",
            "Who is the president of the USA?",
            "What is the capital of the moon?",
            "Where is the sun?",
        ]

        # Tokenize the prompts the same way as in test_hf_ray_policy
        tokenized = tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=64,
            return_tensors="pt",
            padding_side="right",
        )
        # Calculate input lengths from attention mask
        input_lengths = tokenized["attention_mask"].sum(dim=1).to(torch.int32)

        test_input_data = BatchedDataDict(
            {
                "input_ids": tokenized["input_ids"],
                "input_lengths": input_lengths,
            }
        )

        print("refitting vllm policy...")
        refit_policy_generation(lm_policy, vllm_policy, colocated)

        # Step 1: Use vLLM for generation
        print("Using vLLM policy for fast generation...")
        if async_engine:
            generation_results = await _generate_async(
                vllm_policy, tokenizer, test_input_data, greedy=True
            )
        else:
            generation_results = vllm_policy.generate(test_input_data, greedy=True)

        vllm_policy.finish_generation()

        # Validate generation outputs
        assert "output_ids" in generation_results, (
            "output_ids not found in vLLM generation output"
        )
        assert "logprobs" in generation_results, (
            "logprobs not found in vLLM generation output"
        )

        # Decode generations
        generated_texts = tokenizer.batch_decode(
            generation_results["output_ids"], skip_special_tokens=True
        )
        print(f"vLLM generated texts: {generated_texts}")

        # Run logprob calculation with HF policy to verify
        fprop_logprob_data = BatchedDataDict(
            {
                "input_ids": generation_results["output_ids"],
                "input_lengths": generation_results["unpadded_sequence_lengths"],
            }
        )
        # Get logprobs from HF policy
        lm_policy.prepare_for_lp_inference()
        fprop_results = lm_policy.get_logprobs(fprop_logprob_data)
        # Zero out logprobs for input tokens

        print(f"HF logprobs: {fprop_results['logprobs']}")
        print(f"vLLM logprobs: {generation_results['logprobs']}")

        # Validate that the logprobs are correct (comparing vLLM generation logprobs with HF computed logprobs)

        # Create a mask for padding tokens to only include tokens up to generation_lengths
        padding_mask = torch.zeros_like(
            generation_results["logprobs"], dtype=torch.bool
        )
        for i, (input_len, total_valid_len) in enumerate(
            zip(
                test_input_data.get("input_lengths"),
                generation_results["unpadded_sequence_lengths"],
            )
        ):
            padding_mask[i, input_len:total_valid_len] = True

        abs_diff = torch.abs(generation_results["logprobs"] - fprop_results["logprobs"])
        masked_abs_diff = abs_diff.masked_select(padding_mask)
        avg_prob_mult_error = (
            torch.mean(torch.exp(masked_abs_diff))
            if masked_abs_diff.numel() > 0
            else torch.tensor(0.0)
        )

        print(f"Average probability multiplicative error: {avg_prob_mult_error}")
        if vllm_precision == "fp8":
            assert avg_prob_mult_error <= 1.080, (
                "vLLM and HF logprobs should closely match"
            )
        else:
            assert avg_prob_mult_error <= 1.043, (
                "vLLM and HF logprobs should closely match"
            )

        # Step 2: Prepare simplified training data (smaller and with padding removed to prevent OOM)
        # Use a very small sequence for training to ensure it works
        max_seq_len = min(40, generation_results["output_ids"].shape[1])
        # cap generation lengths to max_seq_len
        generation_results["unpadded_sequence_lengths"] = torch.clamp(
            generation_results["unpadded_sequence_lengths"], max=max_seq_len
        )

        train_input_ids = generation_results["output_ids"][:, :max_seq_len]
        token_loss_mask = torch.ones_like(train_input_ids)
        # Only compute loss on generated tokens, not input
        input_len = test_input_data.get("input_ids").size(1)
        token_loss_mask[:, :input_len] = 0

        for idx, length in enumerate(generation_results["unpadded_sequence_lengths"]):
            token_loss_mask[idx, length:] = 0

        train_data = BatchedDataDict(
            {
                "input_ids": train_input_ids,
                "input_lengths": generation_results["unpadded_sequence_lengths"],
                "token_mask": token_loss_mask,
                "sample_mask": torch.ones(train_input_ids.shape[0]),
            }
        )

        # Step 3: Try a minimal training step with HF policy
        print("Training with HF policy (single step)...")
        lm_policy.prepare_for_training()

        # Just do one training step to verify it works
        results = lm_policy.train(train_data, SimpleNLLLossFn())
        print(f"Training loss: {results['loss']}")

        lm_policy.finish_training()
        refit_policy_generation(lm_policy, vllm_policy, colocated)

        # Step 4: Use vLLM for generation again to complete the workflow
        print("Using vLLM for generation again...")
        vllm_policy.prepare_for_generation()
        if async_engine:
            final_generation = await _generate_async(
                vllm_policy, tokenizer, test_input_data
            )
        else:
            final_generation = vllm_policy.generate(test_input_data)

        assert "output_ids" in final_generation, (
            "Final generation should contain output_ids"
        )

        print("Successfully demonstrated vLLM generation + HF training workflow!")

    finally:
        # Clean up resources
        print("Cleaning up resources...")
        if vllm_policy:
            vllm_policy.shutdown()
        if lm_policy and hasattr(lm_policy, "shutdown"):
            lm_policy.shutdown()


@pytest.mark.asyncio
@pytest.mark.automodel
@pytest.mark.timeout(360)
@pytest.mark.parametrize(
    ("async_engine", "cpu_offload", "vllm_precision", "enable_lora"),
    [
        (True, False, "bfloat16", False),
        (False, True, "bfloat16", False),
        (True, False, "fp8", False),
        (False, True, "fp8", False),
        (False, False, "bfloat16", True),
        (True, False, "bfloat16", True),
    ],
)
async def test_vllm_generation_with_hf_training_colocated(
    cluster, tokenizer, async_engine, cpu_offload, vllm_precision, enable_lora
):
    """This test validates that Automodel policy can work together with colocated vLLM policy."""
    if vllm_precision == "fp8":
        skip_fp8_known_failures()

    # Create VllmGeneration Policy
    print("Creating vLLM policy...")
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config["vllm_cfg"]["async_engine"] = async_engine
    vllm_config["vllm_cfg"]["precision"] = vllm_precision
    vllm_config["vllm_cfg"]["lora_cfg"] = deepcopy(basic_lora_test_config)
    vllm_config["vllm_cfg"]["lora_cfg"]["enabled"] = enable_lora
    if enable_lora:
        # This legacy integration test exercises both synchronous and async
        # engines, so keep it on the refit representation supported by both.
        vllm_config["lora_refit_mode"] = "merged"

    vllm_config = configure_generation_config(vllm_config, tokenizer)
    vllm_policy = VllmGeneration(cluster, vllm_config)
    vllm_policy.finish_generation()

    # Create Policy
    print("Creating Automodel policy...")
    automodel_config = deepcopy(basic_automodel_test_config)
    automodel_config["automodel_cfg"]["cpu_offload"] = cpu_offload
    automodel_config["automodel_cfg"]["lora_cfg"] = deepcopy(basic_lora_test_config)
    automodel_config["automodel_cfg"]["lora_cfg"]["enabled"] = enable_lora
    if enable_lora:
        automodel_config["generation"]["lora_refit_mode"] = "merged"
    automodel_config["train_global_batch_size"] = 4
    lm_policy = Policy(cluster, automodel_config, tokenizer)

    # Prepare refit info
    print("Preparing refit info...")
    state_dict_info = lm_policy.prepare_refit_info()
    vllm_policy.prepare_refit_info(state_dict_info)

    # Test
    await run_hf_train_process(
        lm_policy,
        vllm_policy,
        tokenizer,
        async_engine,
        True,
        vllm_precision,
        enable_lora,
    )


@pytest.mark.asyncio
@pytest.mark.automodel
@pytest.mark.timeout(360)
@pytest.mark.parametrize(
    ("async_engine", "cpu_offload", "vllm_precision", "enable_lora"),
    [
        # cpu_offload stays off here: the policy gets 1 GPU and automodel rejects
        # world_size=1 + cpu_offload (automodel/setup.py).
        (True, False, "bfloat16", False),
        (False, False, "bfloat16", False),
        # NOTE: non-colocated FP8 tests fail on main as of 3/9/2026 with
        # avg_prob_mult_error=1.13 > 1.08 threshold. Left unskipped to match main.
        (True, False, "fp8", False),
        (False, False, "fp8", False),
        (False, False, "bfloat16", True),
        (True, False, "bfloat16", True),
    ],
)
async def test_vllm_generation_with_hf_training_non_colocated(
    policy_cluster_separate,
    tokenizer,
    async_engine,
    cpu_offload,
    vllm_precision,
    enable_lora,
):
    if vllm_precision == "fp8":
        skip_fp8_known_failures()

    """This test validates that Automodel policy can work together with non-colocated vLLM policy."""
    generation_cluster_separate = get_generation_cluster_separate(1)

    # Create VllmGeneration Policy
    print("Creating vLLM policy...")
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config["vllm_cfg"]["lora_cfg"] = deepcopy(basic_lora_test_config)
    vllm_config["vllm_cfg"]["async_engine"] = async_engine
    vllm_config["vllm_cfg"]["precision"] = vllm_precision
    vllm_config["vllm_cfg"]["lora_cfg"]["enabled"] = enable_lora
    if enable_lora:
        vllm_config["lora_refit_mode"] = "merged"
    vllm_config["colocated"]["enabled"] = False
    if vllm_precision == "fp8":
        vllm_config["vllm_cfg"]["kv_cache_dtype"] = "fp8"
    vllm_config = configure_generation_config(vllm_config, tokenizer)
    vllm_policy = VllmGeneration(generation_cluster_separate, vllm_config)
    vllm_policy.finish_generation()

    assert not (enable_lora and vllm_precision == "fp8"), (
        "LoRA is not supported with FP8"
    )
    # Create Policy
    print("Creating Automodel policy...")
    automodel_config = deepcopy(basic_automodel_test_config)
    automodel_config["generation"]["colocated"]["enabled"] = False
    automodel_config["automodel_cfg"]["cpu_offload"] = cpu_offload
    automodel_config["train_global_batch_size"] = 4
    automodel_config["automodel_cfg"]["lora_cfg"] = deepcopy(basic_lora_test_config)
    automodel_config["automodel_cfg"]["lora_cfg"]["enabled"] = enable_lora
    if enable_lora:
        automodel_config["generation"]["lora_refit_mode"] = "merged"
    lm_policy = Policy(policy_cluster_separate, automodel_config, tokenizer)

    # Refit
    # initialize collective communication for update weights
    ip, port = policy_cluster_separate.get_master_address_and_port()
    train_world_size = policy_cluster_separate.world_size()
    inference_world_size = generation_cluster_separate.world_size()
    world_size = train_world_size + inference_world_size
    futures_train = lm_policy.init_collective(
        ip, port, world_size=world_size, train_world_size=train_world_size
    )
    futures_inference = vllm_policy.init_collective(
        ip, port, world_size=world_size, train_world_size=train_world_size
    )
    ray.get(futures_train + futures_inference)

    # prepare refit info
    state_dict_info = lm_policy.prepare_refit_info()
    vllm_policy.prepare_refit_info(state_dict_info)

    # Test
    await run_hf_train_process(
        lm_policy,
        vllm_policy,
        tokenizer,
        async_engine,
        False,
        vllm_precision,
        enable_lora,
    )


def test_vllm_policy_tensor_parallel(cluster, tokenizer):
    """Test vLLM policy with tensor parallelism > 1."""
    # Configure with tensor_parallel_size=2
    tp_config = deepcopy(basic_vllm_test_config)
    tp_config = configure_generation_config(tp_config, tokenizer)
    tp_config["vllm_cfg"]["tensor_parallel_size"] = 2

    # Ensure we specify the distributed executor backend
    tp_config["vllm_kwargs"] = {"distributed_executor_backend": "ray"}

    vllm_policy = None
    try:
        vllm_policy = VllmGeneration(cluster, tp_config)

        # Create simple test input
        test_prompts = ["Hello, my name is", "The capital of France is"]
        encodings = tokenizer(
            test_prompts,
            padding="max_length",
            max_length=10,
            truncation=True,
            return_tensors="pt",
            padding_side="right",
        )

        test_input_data = BatchedDataDict(
            {
                "input_ids": encodings["input_ids"],
                "input_lengths": encodings["attention_mask"].sum(dim=1).to(torch.int32),
            }
        )

        # Test generation with tensor parallelism
        outputs = vllm_policy.generate(test_input_data)

        vllm_policy.finish_generation()
        vllm_policy.prepare_for_generation()
        # Validate outputs
        # Test generation with tensor parallelism
        outputs = vllm_policy.generate(test_input_data)

        assert "output_ids" in outputs, "output_ids not found in generation output"
        assert outputs["output_ids"].shape[0] == 2, "Wrong batch size in output"

        # Decode and check output
        generated_text = tokenizer.decode(
            outputs["output_ids"][0], skip_special_tokens=True
        )
        print(f"Generated text with TP=2: {generated_text}")
        assert len(generated_text) > 0, "Generated text is empty"

    finally:
        # Clean up resources
        if vllm_policy:
            vllm_policy.shutdown()


def test_vllm_generate_text(cluster, tokenizer):
    """Test that vLLM can generate text."""
    # Prepare test data
    test_prompts = [
        "Hello, my name is",
        "The capital of France is",
    ]
    test_prompts = BatchedDataDict({"prompts": test_prompts})

    # Create separate configs for each policy
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config = configure_generation_config(vllm_config, tokenizer, is_eval=True)

    # Ensure we can get same output
    assert vllm_config["model_name"] == "Qwen/Qwen3-0.6B", (
        "Model name should be Qwen/Qwen3-0.6B to get expected output"
    )
    assert vllm_config["vllm_cfg"]["tensor_parallel_size"] == 1, (
        "Tensor parallel size should be 1 to get expected output"
    )

    # Create vLLM generation
    vllm_generation = VllmGeneration(cluster, vllm_config)

    # Generate and check result
    output = vllm_generation.generate_text(test_prompts, greedy=True)
    assert output["texts"] == [
        " Lina. I'm",
        " Paris. The capital of",
    ], "Output should be the same as the expected output"

    # Clean up
    vllm_generation.shutdown()


def configure_http_server_config(tokenizer) -> VllmConfig:
    # Create separate configs for each policy
    generation_config = deepcopy(basic_vllm_test_config)
    generation_config = configure_generation_config(
        generation_config, tokenizer, is_eval=True
    )

    # Enable the http server. Requires both async engine and the expose_http_server flag
    generation_config["vllm_cfg"]["async_engine"] = True
    generation_config["vllm_cfg"]["expose_http_server"] = True

    return generation_config


def _wait_for_vllm_http_server_spinup(base_url: str):
    while True:
        try:
            requests.get(base_url, timeout=5)
            # We don't check the status code since there may not be a route at /
            break
        except (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            Exception,
        ):
            pass


def test_vllm_http_server(cluster, tokenizer):
    """Test that vLLM http server works."""

    generation_config = configure_http_server_config(tokenizer)

    # Ensure we can get same output
    assert generation_config["model_name"] == "Qwen/Qwen3-0.6B", (
        "Model name should be Qwen/Qwen3-0.6B to get expected output"
    )
    assert generation_config["vllm_cfg"]["tensor_parallel_size"] == 1, (
        "Tensor parallel size should be 1 to get expected output"
    )

    # Set to greedy for test reproducibility.
    generation_config["temperature"] = 0.0

    # Create vLLM generation
    vllm_generation = VllmGeneration(cluster, generation_config)

    # We expect one server per vLLM DP rank.
    base_urls = vllm_generation.dp_openai_server_base_urls
    assert len(base_urls) == cluster.num_gpus_per_node

    body = dict(
        model=generation_config["model_name"],
        messages=[
            {"role": "user", "content": "count to 5"},
        ],
        temperature=generation_config["temperature"],
        top_p=generation_config["top_p"],
        # We want to test the actual train flow and how this is used. So we need to get logprobs here.
        logprobs=True,
        # As NeMo-Gym sends it: the chosen token's logprob only.
        top_logprobs=0,
        max_tokens=1,
    )

    _wait_for_vllm_http_server_spinup(base_urls[0])

    # Generate and check result
    response = requests.post(url=f"{base_urls[0]}/chat/completions", json=body)
    actual_result = response.json()

    expected_prompt_token_ids = [
        151644,
        872,
        198,
        1830,
        311,
        220,
        20,
        151645,
        198,
        151644,
        77091,
        198,
    ]

    # This result assumes this exact model. The expected result here is what the full result looks like before we standardize.
    expected_result = {
        "id": "chatcmpl-7b8c0cdeeab34fd58ad260cf44b1a408",
        "object": "chat.completion",
        "created": 1756421711,
        "model": "Qwen/Qwen3-0.6B",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "<think>",
                    "refusal": None,
                    "annotations": None,
                    "audio": None,
                    "function_call": None,
                    # vLLM 0.25 omits tool_calls when empty and dropped
                    # reasoning_content in favor of reasoning.
                    "reasoning": None,
                    "prompt_token_ids": expected_prompt_token_ids,
                    "generation_token_ids": [151667],
                },
                "logprobs": {
                    "content": [
                        {
                            "token": "token_id:151667",
                            "logprob": -0.00023779425828251988,
                            "bytes": [60, 116, 104, 105, 110, 107, 62],
                            "top_logprobs": [],
                        }
                    ]
                },
                "finish_reason": "length",
                "stop_reason": None,
                "token_ids": None,
                "routed_experts": None,
                # Added in vLLM 0.33.
                "weight_versions": None,
            }
        ],
        "service_tier": None,
        "system_fingerprint": None,
        "usage": {
            "prompt_tokens": 12,
            "total_tokens": 13,
            "completion_tokens": 1,
            "prompt_tokens_details": None,
        },
        "prompt_logprobs": None,
        "prompt_token_ids": None,
        "prompt_text": None,
        "kv_transfer_params": None,
        "metrics": None,
    }

    def _standardize(d: dict) -> dict:
        d = deepcopy(d)
        d.pop("id")
        d.pop("created")
        # vLLM 0.25 populates system_fingerprint with the version + build hash
        # (e.g. "vllm-0.25.1-<hash>"), which is wheel-specific.
        d.pop("system_fingerprint", None)
        # We don't want to implicate log prob accuracy in this test.
        d["choices"][0]["logprobs"]["content"][0].pop("logprob")

        # Remove version-dependent fields that vLLM may or may not include
        d.pop("ec_transfer_params", None)
        # vLLM 0.29 added `completion_tokens_details` to UsageInfo.
        d.get("usage", {}).pop("completion_tokens_details", None)
        # Since vLLM 0.34, `prompt_tokens_details` and `annotations` are omitted
        # when they are None.
        d.get("usage", {}).pop("prompt_tokens_details", None)
        message = d["choices"][0]["message"]
        for key in ("reasoning", "reasoning_content", "annotations"):
            message.pop(key, None)
        message.pop("generation_log_probs", None)

        return d

    assert actual_result["choices"][0]["message"]["generation_log_probs"] == [
        actual_result["choices"][0]["logprobs"]["content"][0]["logprob"]
    ]
    assert _standardize(expected_result) == _standardize(actual_result)

    # vLLM 0.33 treats top_logprobs=None like 0, so the response still carries the
    # log probabilities the training response contract needs.
    response = requests.post(
        url=f"{base_urls[0]}/chat/completions",
        json=body | {"top_logprobs": None},
    )
    assert response.status_code == 200
    assert response.json()["choices"][0]["logprobs"]["content"]

    # Check that tokenization route works
    response = requests.post(url=f"{base_urls[0]}/../tokenize", json=body)
    actual_result = response.json()
    expected_result = {
        "count": 12,
        "max_model_len": 1024,
        "tokens": expected_prompt_token_ids,
        "token_strs": None,
    }
    assert expected_result == actual_result

    # Clean up
    vllm_generation.shutdown()

    # We should not be able to connect after shutdown
    with pytest.raises(requests.ConnectionError):
        requests.post(
            url=f"{base_urls[0]}/chat/completions",
            json=dict(
                messages=[
                    {"role": "user", "content": "count to 5"},
                ],
                temperature=0.0,
                logprobs=True,
                return_tokens_as_token_ids=True,
                max_tokens=1,
            ),
        )


def test_vllm_http_server_tito_interface(cluster, tokenizer):
    """The chat adapter and the token-only route feed the engine the same tokens."""
    generation_config = configure_http_server_config(tokenizer)
    generation_config["vllm_cfg"]["tito_interface"] = True
    # Greedy, so the chat path and the token-only route can be compared.
    generation_config["temperature"] = 0.0
    vllm_generation = VllmGeneration(cluster, generation_config)
    base_url = vllm_generation.dp_openai_server_base_urls[0]
    _wait_for_vllm_http_server_spinup(base_url)
    sampling = dict(
        temperature=generation_config["temperature"],
        top_p=generation_config["top_p"],
        max_tokens=8,
    )

    def chat(messages: list[dict], **extra) -> dict:
        response = requests.post(
            url=f"{base_url}/chat/completions",
            json=dict(
                model=generation_config["model_name"],
                messages=messages,
                logprobs=True,
                **sampling,
                **extra,
            ),
        )
        assert response.status_code == 200, response.text
        return response.json()["choices"][0]["message"]

    history = [{"role": "user", "content": "count to 5"}]
    first = chat(history)
    parent = first["prompt_token_ids"] + first["generation_token_ids"]
    # The eight-token reply is cut short, so its text does not re-tokenize into
    # the sampled tokens and only the bridge keeps them in the next prompt.
    history += [
        {"role": "assistant", "content": first["content"]},
        {"role": "user", "content": "now count to 10"},
    ]
    second = chat(history, required_prefix_token_ids=parent)

    prompt = second["prompt_token_ids"]
    assert prompt[: len(parent)] == parent
    assert tokenizer.decode(prompt[len(parent) :]) == (
        "<|im_end|>\n<|im_start|>user\nnow count to 10<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    response = requests.post(
        url=f"{base_url}/tito/generate", json=dict(token_ids=prompt, **sampling)
    )
    assert response.status_code == 200, response.text
    generated = response.json()
    assert generated["prompt_token_count"] == len(prompt)
    assert generated["token_ids"] == second["generation_token_ids"]
    assert generated["logprobs"] == pytest.approx(
        second["generation_log_probs"], abs=1e-3
    )
    assert generated["call_id"] is None

    # Incremental tokenization hands vLLM its finished prompt in this field.
    reused = chat(
        [{"role": "user", "content": "not rendered"}],
        kv_transfer_params={"prompt_token_ids": prompt},
    )
    assert reused["prompt_token_ids"] == prompt
    assert reused["generation_token_ids"] == second["generation_token_ids"]

    response = requests.post(
        url=f"{base_url}/tito/generate",
        json=dict(token_ids=[1] * 1024, **sampling),
    )
    assert response.status_code == 400
    assert "maximum context length" in response.json()["error"]["message"]

    vllm_generation.shutdown()


def test_vllm_deferred_model_load(cluster, tokenizer):
    """Test deferred model loading for overlapped initialization.

    Verifies:
    1. defer_model_load=True returns URLs immediately without loading the model
    2. Reserved URLs are valid (non-None for each DP rank)
    3. load_and_start() loads model and starts HTTP server on the reserved port
    4. Final reported URLs match the reserved URLs (same port)
    5. HTTP server is functional after load_and_start()
    """
    generation_config = configure_http_server_config(tokenizer)
    generation_config["temperature"] = 0.0

    # Phase 1: Deferred init — only reserve ports, no model loading
    vllm_generation = VllmGeneration(cluster, generation_config, defer_model_load=True)

    # URLs should be available immediately from reserved ports
    reserved_urls = vllm_generation.dp_openai_server_base_urls
    assert len(reserved_urls) == cluster.num_gpus_per_node, (
        f"Expected {cluster.num_gpus_per_node} URLs, got {len(reserved_urls)}"
    )
    for url in reserved_urls:
        assert url is not None, "Reserved URL should not be None for async engine"
        assert url.startswith("http://"), f"URL should start with http://, got {url}"
        assert url.endswith("/v1"), f"URL should end with /v1, got {url}"

    # Model should NOT be loaded yet — device_uuids should be None
    assert vllm_generation.device_uuids is None, (
        "device_uuids should be None before load_and_start()"
    )

    # HTTP server should NOT be running yet
    try:
        requests.get(reserved_urls[0], timeout=1)
        # If we somehow get a response, something is wrong
        assert False, "HTTP server should not be running before load_and_start()"
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
        pass  # Expected — server is not running yet

    # Phase 2: Load model and start HTTP server
    vllm_generation.load_and_start()

    # Final URLs should match reserved URLs (same port was used)
    final_urls = vllm_generation.dp_openai_server_base_urls
    assert len(final_urls) == len(reserved_urls)
    for reserved, final in zip(reserved_urls, final_urls):
        # Extract port from URLs and verify they match
        reserved_port = reserved.split(":")[-1].split("/")[0]
        final_port = final.split(":")[-1].split("/")[0]
        assert reserved_port == final_port, (
            f"Port mismatch: reserved {reserved_port} != final {final_port}. "
            f"Reserved URL: {reserved}, Final URL: {final}"
        )

    # device_uuids should be populated now
    assert vllm_generation.device_uuids is not None, (
        "device_uuids should be populated after load_and_start()"
    )

    # HTTP server should be functional
    _wait_for_vllm_http_server_spinup(final_urls[0])

    body = dict(
        model=generation_config["model_name"],
        messages=[
            {"role": "user", "content": "count to 5"},
        ],
        temperature=generation_config["temperature"],
        top_p=generation_config["top_p"],
        logprobs=True,
        top_logprobs=0,
        return_tokens_as_token_ids=True,
        max_tokens=1,
    )
    response = requests.post(url=f"{final_urls[0]}/chat/completions", json=body)
    assert response.status_code == 200, (
        f"HTTP server returned {response.status_code} after load_and_start()"
    )
    result = response.json()
    assert "choices" in result, "Response should contain choices"
    assert len(result["choices"]) > 0, "Response should have at least one choice"

    # Clean up
    vllm_generation.shutdown()


def test_VllmAsyncGenerationWorker_replace_prefix_tokens(tokenizer):
    # This test assumes the tokenizer model is for the Qwen 3 family
    eos_token_id = tokenizer.eos_token_id
    assert eos_token_id == 151645

    data_fpath = Path(__file__).with_name(
        "test_vllmasyncgenerationworker_replace_prefix_worker.json"
    )
    with data_fpath.open() as f:
        data = json.load(f)

    og_model_token_ids = data["og_model_token_ids"]
    model_token_ids = data["model_token_ids"]
    template_token_ids = data["template_token_ids"]

    og_model_str = tokenizer.decode(og_model_token_ids)
    model_str = tokenizer.decode(model_token_ids)
    template_str = tokenizer.decode(template_token_ids)
    assert og_model_str == template_str
    assert model_str != template_str

    model_prefix_token_ids = og_model_token_ids[:-16]
    assert model_prefix_token_ids[-1] == eos_token_id
    template_prefix_token_ids = template_token_ids[:-16]
    assert template_prefix_token_ids[-1] == eos_token_id
    result = replace_prefix_tokens(
        tokenizer=tokenizer,
        model_prefix_token_ids=model_prefix_token_ids,
        template_prefix_token_ids=template_prefix_token_ids,
        template_token_ids=template_token_ids,
        eos_token_id=tokenizer.eos_token_id,
    )
    assert result == og_model_token_ids

    # no EOS
    model_prefix_token_ids = og_model_token_ids[:-17]
    assert model_prefix_token_ids[-1] != eos_token_id
    template_prefix_token_ids = template_token_ids[:-16]
    assert template_prefix_token_ids[-1] == eos_token_id
    result = replace_prefix_tokens(
        tokenizer=tokenizer,
        model_prefix_token_ids=model_prefix_token_ids,
        template_prefix_token_ids=template_prefix_token_ids,
        template_token_ids=template_token_ids,
        eos_token_id=tokenizer.eos_token_id,
    )
    assert result == og_model_token_ids

    model_prefix_token_ids = og_model_token_ids[:-16]
    assert model_prefix_token_ids[-1] == eos_token_id
    # newline after EOS
    template_prefix_token_ids = template_token_ids[:-15]
    assert template_prefix_token_ids[-2] == eos_token_id
    assert template_prefix_token_ids[-1] != eos_token_id
    result = replace_prefix_tokens(
        tokenizer=tokenizer,
        model_prefix_token_ids=model_prefix_token_ids,
        template_prefix_token_ids=template_prefix_token_ids,
        template_token_ids=template_token_ids,
        eos_token_id=tokenizer.eos_token_id,
    )
    assert result == og_model_token_ids

    # no EOS
    model_prefix_token_ids = og_model_token_ids[:-17]
    assert model_prefix_token_ids[-1] != eos_token_id
    # newline after EOS
    template_prefix_token_ids = template_token_ids[:-15]
    assert template_prefix_token_ids[-2] == eos_token_id
    assert template_prefix_token_ids[-1] != eos_token_id
    result = replace_prefix_tokens(
        tokenizer=tokenizer,
        model_prefix_token_ids=model_prefix_token_ids,
        template_prefix_token_ids=template_prefix_token_ids,
        template_token_ids=template_token_ids,
        eos_token_id=tokenizer.eos_token_id,
    )
    assert result == og_model_token_ids

    model_prefix_token_ids = model_token_ids[:-16]
    assert model_prefix_token_ids[-1] == eos_token_id
    template_prefix_token_ids = template_token_ids[:-16]
    assert template_prefix_token_ids[-1] == eos_token_id
    result = replace_prefix_tokens(
        tokenizer=tokenizer,
        model_prefix_token_ids=model_prefix_token_ids,
        template_prefix_token_ids=template_prefix_token_ids,
        template_token_ids=template_token_ids,
        eos_token_id=tokenizer.eos_token_id,
    )
    assert result == model_token_ids

    # no EOS
    model_prefix_token_ids = model_token_ids[:-17]
    assert model_prefix_token_ids[-1] != eos_token_id
    template_prefix_token_ids = template_token_ids[:-16]
    assert template_prefix_token_ids[-1] == eos_token_id
    result = replace_prefix_tokens(
        tokenizer=tokenizer,
        model_prefix_token_ids=model_prefix_token_ids,
        template_prefix_token_ids=template_prefix_token_ids,
        template_token_ids=template_token_ids,
        eos_token_id=tokenizer.eos_token_id,
    )
    assert result == model_token_ids


@pytest.mark.asyncio
@pytest.mark.parametrize("tito_interface", [False, True])
async def test_vllm_http_server_correct_merged_tokens_matches_baseline(
    cluster, tokenizer, tito_interface
):
    """Test that vLLM http server works."""

    generation_config = configure_http_server_config(tokenizer)
    generation_config["vllm_cfg"]["tito_interface"] = tito_interface

    # Ensure we can get same output
    assert generation_config["model_name"] == "Qwen/Qwen3-0.6B", (
        "Model name should be Qwen/Qwen3-0.6B to get expected output"
    )
    assert generation_config["vllm_cfg"]["tensor_parallel_size"] == 1, (
        "Tensor parallel size should be 1 to get expected output"
    )

    # Set to greedy for test reproducibility.
    generation_config["temperature"] = 0.0

    # Create vLLM generation
    vllm_generation = VllmGeneration(cluster, generation_config)

    # We expect one server per vLLM DP rank.
    base_urls = vllm_generation.dp_openai_server_base_urls
    assert len(base_urls) == cluster.num_gpus_per_node

    detokenized_str = " Skinny"
    initial_tokenized_ids = [26951, 3834]
    re_tokenized_ids = [94224]

    body = dict(
        messages=[
            {"role": "user", "content": detokenized_str},
        ],
        temperature=generation_config["temperature"],
        top_p=generation_config["top_p"],
        # We want to test the actual train flow and how this is used. So we need to get logprobs here.
        logprobs=True,
        top_logprobs=0,
        return_tokens_as_token_ids=True,
        max_tokens=1,
    )

    _wait_for_vllm_http_server_spinup(base_urls[0])

    # Check that the re-tokenized ids are the same with the reference and different without the reference.
    # WITHOUT reference token IDs
    response = requests.post(url=f"{base_urls[0]}/../tokenize", json=body)
    actual_result = response.json()
    expected_result = {
        "count": 9,
        "max_model_len": 1024,
        "tokens": [
            151644,
            872,
            198,
            *re_tokenized_ids,
            151645,
            198,
            151644,
            77091,
            198,
        ],
        "token_strs": None,
    }
    assert expected_result == actual_result

    # WITH reference token IDs
    initial_tokenized_query_ids_prefix = [151644, 872, 198, *initial_tokenized_ids]
    initial_tokenized_query_ids = [
        *initial_tokenized_query_ids_prefix,
        151645,
        198,
        151644,
        77091,
        198,
    ]
    body_with_reference_token_ids = body | {
        "required_prefix_token_ids": initial_tokenized_query_ids_prefix
    }
    response = requests.post(
        url=f"{base_urls[0]}/../tokenize", json=body_with_reference_token_ids
    )
    actual_result = response.json()
    expected_result = {
        "count": 10,
        "max_model_len": 1024,
        "tokens": initial_tokenized_query_ids,
        "token_strs": None,
    }
    assert expected_result == actual_result

    # Generate and check result
    response = requests.post(
        url=f"{base_urls[0]}/chat/completions", json=body_with_reference_token_ids
    )
    vllm_http_server_result = response.json()
    assert (
        vllm_http_server_result["choices"][0]["message"]["prompt_token_ids"]
        == initial_tokenized_query_ids
    )
    vllm_http_server_generated_token = vllm_http_server_result["choices"][0][
        "logprobs"
    ]["content"][0]
    vllm_http_server_generated_token_id = int(
        vllm_http_server_generated_token["token"].removeprefix("token_id:")
    )

    async for _, generate_result in vllm_generation.generate_async(
        BatchedDataDict[GenerationDatumSpec](
            {
                "input_ids": torch.tensor([initial_tokenized_query_ids]),
                "input_lengths": torch.tensor([len(initial_tokenized_query_ids)]),
            }
        )
    ):
        pass

    generate_generated_token_id = generate_result["output_ids"][0][
        len(initial_tokenized_query_ids)
    ].item()

    # We just check the first token here to check the alignment
    assert vllm_http_server_generated_token_id == generate_generated_token_id

    # Clean up
    vllm_generation.shutdown()


@pytest.mark.timeout(900)
@pytest.mark.parametrize("tensor_parallel_size", [1, 2])
@pytest.mark.parametrize("vllm_precision", ["bfloat16", "fp8"])
def test_vllm_weight_update_and_prefix_cache_reset(
    cluster, tokenizer, tensor_parallel_size, vllm_precision
):
    """Test that the vLLM prefix cache is correctly reset when weights change."""
    if vllm_precision == "fp8":
        skip_fp8_known_failures()

    from nemo_rl.models.policy.lm_policy import Policy

    # Create configs
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config = configure_generation_config(vllm_config, tokenizer, is_eval=True)
    vllm_config["vllm_cfg"]["tensor_parallel_size"] = tensor_parallel_size
    vllm_config["vllm_cfg"]["precision"] = vllm_precision

    if tensor_parallel_size > 1:
        vllm_config["vllm_kwargs"] = {"distributed_executor_backend": "ray"}

    automodel_config = basic_automodel_test_config

    # Create policies
    vllm_policy = None
    lm_policy = None
    try:
        print(f"Creating Automodel policy for TP={tensor_parallel_size}...")
        lm_policy = Policy(cluster, automodel_config, tokenizer)

        print(f"Creating vLLM policy for TP={tensor_parallel_size}...")
        vllm_policy = VllmGeneration(cluster, vllm_config)

        print("preparing refit info...")
        state_dict_info = lm_policy.prepare_refit_info()
        vllm_policy.prepare_refit_info(state_dict_info)

        # Prepare input data (batch size 2)
        text = """Answer the question based on the context below. Keep the answer short and concise. Respond "Unsure about answer" if not sure about the answer. Context: Teplizumab traces its roots to a New Jersey drug company called Ortho Pharmaceutical. There, scientists generated an early version of the antibody, dubbed OKT3. Originally sourced from mice, the molecule was able to bind to the surface of T cells and limit their cell-killing potential. In 1986, it was approved to help prevent organ rejection after kidney transplants, making it the first therapeutic antibody allowed for human use.Question: What was OKT3 originally sourced from?Answer:"""
        test_prompt = [text, text]  # Use batch size 2
        encodings = tokenizer(
            test_prompt,
            padding=True,
            return_tensors="pt",
            padding_side="right",
        )
        input_ids = encodings["input_ids"]
        input_lengths = encodings["attention_mask"].sum(dim=1).to(torch.int32)
        test_input_data = BatchedDataDict(
            {"input_ids": input_ids, "input_lengths": input_lengths}
        )

        print("Running Generation 1 (Initial)...")
        vllm_policy.prepare_for_generation()
        outputs1 = vllm_policy.generate(test_input_data, greedy=True)
        generated_text = tokenizer.decode(
            outputs1["output_ids"][0], skip_special_tokens=True
        )
        print(f"Generated text (Run 1): {generated_text}")
        logprob1 = outputs1["logprobs"][0, input_lengths[0]].item()
        print(f"Logprob of first generated token (Run 1): {logprob1}")

        print("Adding noise to weights in HF policy...")
        ray.get(
            [
                worker._add_noise_to_weights.remote()
                for worker in lm_policy.worker_group.workers
            ]
        )

        print("Updating vLLM weights from HF policy...")

        buffer_size_bytes = int(lm_policy.get_free_memory_bytes() * 0.3)
        lm_policy.stream_weights_via_ipc_zmq(buffer_size_bytes=buffer_size_bytes)
        update_success = vllm_policy.update_weights_via_ipc_zmq()
        assert update_success, "Weight update should succeed"
        print("vLLM weights successfully updated.")

        print("Running Generation 2 (Weights Updated, Cache Still Active)...")
        # Generate again *without* resetting the cache
        outputs2 = vllm_policy.generate(test_input_data, greedy=True)
        logprob2 = outputs2["logprobs"][0, input_lengths[0]].item()
        print(f"Logprob of first generated token (Run 2): {logprob2}")
        assert logprob2 != logprob1, "Logprobs should be different after weight update."

        print("Resetting vLLM prefix cache (via finish/prepare cycle)...")
        vllm_policy.finish_generation()  # Calls sleep() which resets cache
        vllm_policy.prepare_for_generation()  # Calls wake_up()

        print("Running Generation 3 (Weights updated, Cache Reset)...")
        outputs3 = vllm_policy.generate(test_input_data, greedy=True)
        logprob3 = outputs3["logprobs"][0, input_lengths[0]].item()
        print(f"Logprob of first generated token (Run 3): {logprob3}")
        assert logprob2 != logprob3, (
            "Logprobs should be different after cache reset and weight update."
        )

        print("Prefix cache reset verified successfully.")

    finally:
        # --- Cleanup ---
        print("Cleaning up resources...")
        if vllm_policy:
            vllm_policy.shutdown()
        if lm_policy:
            lm_policy.shutdown()
        # Force garbage collection to help release resources
        import gc

        gc.collect()
        torch.cuda.empty_cache()


# megatron still holds little memory after refit, so we only test automodel now
@pytest.mark.automodel
@pytest.mark.parametrize("train_backend", ["automodel"])
def test_vllm_weight_update_memory(cluster, tokenizer, train_backend):
    """Test that vLLM streaming weight update and can save memory."""
    from nemo_rl.models.policy.lm_policy import Policy

    if cluster.num_gpus_per_node < 2:
        pytest.skip("Need at least 2 GPUs per node for this test")

    # Create separate configs for each policy
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config = configure_generation_config(vllm_config, tokenizer, is_eval=False)

    # Ensure we can get same peak memory
    assert vllm_config["model_name"] == "Qwen/Qwen3-0.6B", (
        "Model name should be Qwen/Qwen3-0.6B to get expected peak memory"
    )

    # Create policies
    print("Creating vLLM policy...")
    vllm_policy = VllmGeneration(cluster, vllm_config)
    vllm_policy.finish_generation()

    print("Creating Training Policy...")
    if train_backend == "automodel":
        train_config = deepcopy(basic_automodel_test_config)
    elif train_backend == "megatron":
        train_config = get_basic_megatron_test_config(tp=1, pp=1, precision="float32")
    else:
        raise ValueError(f"Invalid train backend: {train_backend}")
    lm_policy = Policy(cluster, train_config, tokenizer)

    print("preparing refit info...")
    state_dict_info = lm_policy.prepare_refit_info()
    vllm_policy.prepare_refit_info(state_dict_info)

    print("refitting vllm policy...")
    # take it outside statistics to get clean peak memory during refit
    lm_policy.offload_before_refit()
    # reset peak memory stats before refit
    workers = lm_policy.worker_group.workers
    ray.get([w.reset_peak_memory_stats.remote() for w in workers])
    refit_policy_generation(
        lm_policy,
        vllm_policy,
        vllm_config["colocated"]["enabled"],
        _refit_buffer_size_gb=1.5,
    )
    gpu_infos = ray.get([w.get_gpu_info.remote() for w in workers])

    # Gather memory stats
    current_allocated = 0.0
    current_reserved = 0.0
    peak_allocated = 0.0
    peak_reserved = 0.0
    for status in gpu_infos:
        current_allocated = max(current_allocated, status["memory_allocated_mb"])
        current_reserved = max(current_reserved, status["memory_reserved_mb"])
        peak_allocated = max(peak_allocated, status["peak_memory_allocated_mb"])
        peak_reserved = max(peak_reserved, status["peak_memory_reserved_mb"])

    # Check memory stats
    assert current_allocated == 0.0, "Memory should be 0 after refit completed"
    assert current_reserved == 0.0, "Memory should be 0 after refit completed"
    # memory threshold: memory during non-streaming weight update on 0.6B model on 2 GPUs
    # memory during streaming weight update should less than this baseline threshold
    assert peak_allocated < 4005, "Peak allocated memory should < 4005 MB"
    assert peak_reserved < 4016, "Peak reserved memory should < 4016 MB"

    # Clean up
    vllm_policy.shutdown()
    lm_policy.shutdown()


@pytest.mark.parametrize("is_eval", [True, False])
def test_vllm_generation_with_stop(cluster, test_input_data, tokenizer, is_eval):
    """Test vLLM generation with stop."""
    from nemo_rl.models.policy.lm_policy import Policy

    # Create separate configs for each policy
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config["stop_token_ids"] = [6722]  # 'Ġcapital'
    vllm_config["stop_strings"] = ["I'm"]
    vllm_config = configure_generation_config(vllm_config, tokenizer, is_eval=is_eval)

    # Ensure we can get same output
    assert vllm_config["model_name"] == "Qwen/Qwen3-0.6B", (
        "Model name should be Qwen/Qwen3-0.6B to get expected output"
    )
    assert vllm_config["vllm_cfg"]["tensor_parallel_size"] == 1, (
        "Tensor parallel size should be 1 to get expected output"
    )

    # Create policies
    print("Creating vLLM policy...")
    vllm_generation = VllmGeneration(cluster, vllm_config)

    # Get weights from HF policy if not in eval mode
    if not is_eval:
        # set to sleep first if not in eval mode
        vllm_generation.finish_generation()

        print("Creating Automodel policy...")
        automodel_config = basic_automodel_test_config
        lm_policy = Policy(cluster, automodel_config, tokenizer)

        print("preparing refit info...")
        state_dict_info = lm_policy.prepare_refit_info()
        vllm_generation.prepare_refit_info(state_dict_info)

        print("refitting vllm policy...")
        refit_policy_generation(
            lm_policy, vllm_generation, vllm_config["colocated"]["enabled"]
        )

    # test generate
    outputs = vllm_generation.generate(test_input_data, greedy=True)
    output_ids = outputs["output_ids"]
    generated_texts = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
    assert generated_texts == [
        "Hello, my name is Lina. I'm",
        "The capital of France is Paris. The capital",
    ], "Output should be the same as the expected output"

    # test generate_text
    test_prompts = [
        "Hello, my name is",
        "The capital of France is",
    ]
    test_prompts = BatchedDataDict({"prompts": test_prompts})
    output = vllm_generation.generate_text(test_prompts, greedy=True)
    assert output["texts"] == [
        " Lina. I'm",
        " Paris. The capital",
    ], "Output should be the same as the expected output"

    # Clean up
    vllm_generation.shutdown()
    if not is_eval:
        lm_policy.shutdown()


def test_vllm_non_divisible_batch_handling(policy):
    """Test that VLLM generation handles non divisible input batches correctly."""
    # This test runs on 2 GPUs but has a batch size of 1. The first GPU will run a batch
    # and the second will run a batch of size 0.

    # Create and run with non divisible batch
    empty_batch = BatchedDataDict(
        {
            "input_ids": torch.zeros((1, 1), dtype=torch.long),
            "input_lengths": torch.ones(1, dtype=torch.long),
        }
    )

    outputs = policy.generate(empty_batch)

    # Verify output structure and dimensions
    required_keys = [
        "output_ids",
        "logprobs",
        "generation_lengths",
        "unpadded_sequence_lengths",
    ]
    assert all(key in outputs for key in required_keys), (
        "Missing required output fields"
    )
    assert all(outputs[key].shape[0] == 1 for key in required_keys), (
        "Output tensors should have a batch dimension of 1"
    )


def test_sync_vllm_dp_empty_shards_enter_engine_loop():
    class EngineEntered(Exception):
        pass

    batch_size = 17
    dp_size = 16
    max_new_tokens = 5
    batch = BatchedDataDict(
        {
            "input_ids": torch.ones((batch_size, 1), dtype=torch.long),
            "input_lengths": torch.ones(batch_size, dtype=torch.long),
        }
    )
    shards = batch.shard_by_batch_size(dp_size, allow_uneven_shards=True)
    empty_ranks = 0
    for data in shards:
        row_count = len(data["input_ids"])
        empty_ranks += row_count == 0
        worker = object.__new__(VllmGenerationWorkerImpl)
        worker.cfg = {
            "vllm_cfg": {"async_engine": False},
            "_pad_token_id": 0,
            "top_k": None,
            "temperature": 1.0,
            "top_p": 1.0,
            "max_new_tokens": max_new_tokens,
            "stop_token_ids": None,
        }
        worker.tensor_parallel_size = 1
        worker.expert_parallel_size = dp_size
        worker._native_lora_request = None
        worker.llm = MagicMock()
        worker.llm.generate.side_effect = EngineEntered
        worker.SamplingParams = MagicMock()
        with pytest.raises(EngineEntered):
            worker.generate(data)

        if row_count == 0:
            args, kwargs = worker.llm.generate.call_args
            assert args[0] == [{"prompt_token_ids": [0]}]
            assert kwargs == {"use_tqdm": False}
            worker.SamplingParams.assert_called_once_with(
                temperature=0.0, max_tokens=max_new_tokens, ignore_eos=True
            )
        else:
            worker.llm.generate.assert_called_once()
    assert empty_ranks == 7


def test_sync_vllm_dp_empty_text_shards_enter_engine_loop():
    class EngineEntered(Exception):
        pass

    batch_size = 17
    dp_size = 16
    max_new_tokens = 5
    batch = BatchedDataDict({"prompts": ["prompt"] * batch_size})
    shards = batch.shard_by_batch_size(dp_size, allow_uneven_shards=True)
    empty_ranks = 0
    for data in shards:
        row_count = len(data["prompts"])
        empty_ranks += row_count == 0
        worker = object.__new__(VllmGenerationWorkerImpl)
        worker.cfg = {
            "vllm_cfg": {"async_engine": False},
            "_pad_token_id": 0,
            "top_k": None,
            "temperature": 1.0,
            "top_p": 1.0,
            "max_new_tokens": max_new_tokens,
            "stop_token_ids": None,
        }
        worker.tensor_parallel_size = 1
        worker.expert_parallel_size = dp_size
        worker._native_lora_request = None
        worker.llm = MagicMock()
        worker.llm.generate.side_effect = EngineEntered
        worker.SamplingParams = MagicMock()
        worker._tokenize_prompt_with_bos = lambda prompt: prompt
        with pytest.raises(EngineEntered):
            worker.generate_text(data)

        if row_count == 0:
            args, kwargs = worker.llm.generate.call_args
            assert args[0] == [{"prompt_token_ids": [0]}]
            assert kwargs == {"use_tqdm": False}
            worker.SamplingParams.assert_called_once_with(
                temperature=0.0, max_tokens=max_new_tokens, ignore_eos=True
            )
        else:
            worker.llm.generate.assert_called_once()
    assert empty_ranks == 7


@pytest.mark.asyncio
@pytest.mark.parametrize("async_engine", [True, False])
@pytest.mark.parametrize("tensor_parallel_size", [1, 2])
@pytest.mark.parametrize(
    "policy_type", ["automodel", pytest.param("megatron", marks=[pytest.mark.mcore])]
)
async def test_vllm_refit_non_colocated_update_weights(
    policy_cluster_separate,
    tokenizer,
    test_input_data,
    async_engine,
    tensor_parallel_size,
    policy_type,
):
    # Skip tensor_parallel_size == 2 until we have resources in CI
    if tensor_parallel_size == 2:
        pytest.skip(
            "Test requires at least three GPUs to run with tensor_parallel_size == 2 on separate clusters."
        )

    generation_cluster_separate = get_generation_cluster_separate(tensor_parallel_size)

    if (
        policy_cluster_separate.num_gpus_per_node < 1
        or generation_cluster_separate.num_gpus_per_node < 1
    ):
        pytest.skip(
            "Test requires at least two GPUs to run policies on separate clusters."
        )

    # Get policy config
    if policy_type == "automodel":
        lm_config = deepcopy(basic_automodel_test_config)
    else:
        assert policy_type == "megatron"
        lm_config = get_basic_megatron_test_config(tp=1, pp=1, precision="float32")
    lm_config["generation"]["colocated"]["enabled"] = False

    # Get vllm config
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config = configure_generation_config(vllm_config, tokenizer, is_eval=True)
    vllm_config["vllm_cfg"]["async_engine"] = async_engine
    vllm_config["vllm_cfg"]["tensor_parallel_size"] = tensor_parallel_size
    vllm_config["colocated"]["enabled"] = False

    # Megatron config with Qwen2.5-0.5B
    if policy_type == "megatron":
        model_name = "Qwen/Qwen2.5-0.5B"
        tokenizer = get_tokenizer({"name": model_name})

        lm_config["model_name"] = model_name
        lm_config["tokenizer"]["name"] = model_name

        vllm_config["model_name"] = model_name
        vllm_config["tokenizer"]["name"] = model_name

    # Create Policy and VllmGeneration
    lm_policy = Policy(policy_cluster_separate, lm_config, tokenizer)
    vllm_generation = VllmGeneration(generation_cluster_separate, vllm_config)

    # initialize collective communication for update weights
    ip, port = policy_cluster_separate.get_master_address_and_port()
    train_world_size = policy_cluster_separate.world_size()
    inference_world_size = generation_cluster_separate.world_size()
    world_size = train_world_size + inference_world_size
    futures_train = lm_policy.init_collective(
        ip, port, world_size=world_size, train_world_size=train_world_size
    )
    futures_inference = vllm_generation.init_collective(
        ip, port, world_size=world_size, train_world_size=train_world_size
    )
    ray.get(futures_train + futures_inference)

    # prepare refit info
    state_dict_info = lm_policy.prepare_refit_info()
    vllm_generation.prepare_refit_info(state_dict_info)

    print("refitting vllm policy...")
    refit_policy_generation(lm_policy, vllm_generation, False)

    # test generate
    if async_engine:
        outputs = await _generate_async(
            vllm_generation, tokenizer, test_input_data, greedy=True
        )
    else:
        outputs = vllm_generation.generate(test_input_data, greedy=True)

    output_ids = outputs["output_ids"]
    generated_texts = tokenizer.batch_decode(output_ids, skip_special_tokens=True)

    if policy_type == "automodel":
        expected_texts = [
            "Hello, my name is Lina. I'm",
            "The capital of France is Paris. The capital of",
        ]
    else:
        expected_texts = [
            "Hello, my name is Kaitlin and I",
            "The capital of France is Paris. It is the",
        ]
    assert generated_texts == expected_texts, (
        "Output should be the same as the expected output"
    )

    # Clean up
    vllm_generation.shutdown()
    lm_policy.shutdown()
    try:
        generation_cluster_separate.shutdown()
    except Exception as e:
        print(f"Error during generation_cluster_separate shutdown: {e}")


@pytest.mark.mcore
@pytest.mark.timeout(600)
@pytest.mark.parametrize("tensor_parallel_size", [1, 2])
@pytest.mark.parametrize("vllm_precision", ["bfloat16", "fp8"])
@pytest.mark.parametrize("kv_cache_dtype", [None, "fp8", "fp8_per_token_head"])
def test_vllm_generation_with_megatron_training(
    cluster, tokenizer, tensor_parallel_size, vllm_precision, kv_cache_dtype
):
    """Test that uses vLLM for generation and Megatron policy for training and logprob computation.

    This test validates that vLLM and Megatron policies can work together.
    """
    if vllm_precision == "fp8" and kv_cache_dtype != "fp8_per_token_head":
        # The per-token-head case uses Triton instead of the default backend.
        skip_fp8_known_failures()

    if kv_cache_dtype in ("fp8", "fp8_per_token_head") and vllm_precision != "fp8":
        pytest.skip("FP8 KV cache requires precision='fp8'")

    if cluster.num_gpus_per_node < tensor_parallel_size:
        pytest.skip(f"Need at least {tensor_parallel_size} GPUs for this test")

    # Both policies must use the same model (Qwen2.5-0.5B) for weight transfer compatibility
    model_name = "Qwen/Qwen2.5-0.5B"

    # Create tokenizer for both policies
    test_tokenizer = get_tokenizer({"name": model_name})

    # vLLM config with Qwen2.5-0.5B
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config["model_name"] = model_name
    vllm_config["tokenizer"]["name"] = model_name
    vllm_config["vllm_cfg"]["async_engine"] = False
    vllm_config["vllm_cfg"]["precision"] = vllm_precision
    if kv_cache_dtype is not None:
        vllm_config["vllm_cfg"]["kv_cache_dtype"] = kv_cache_dtype
    if kv_cache_dtype == "fp8_per_token_head":
        vllm_config["max_new_tokens"] = 8
        vllm_config["ignore_eos"] = True
        vllm_config["vllm_kwargs"].update(
            attention_backend="TRITON_ATTN",
            max_num_batched_tokens=256,
            max_num_seqs=4,
            kv_cache_memory_bytes=64 * 1024 * 1024,
        )
    vllm_config = configure_generation_config(vllm_config, test_tokenizer)

    # Megatron config with same model
    megatron_config = get_basic_megatron_test_config(
        tp=tensor_parallel_size, pp=1, precision="float32"
    )
    megatron_config["model_name"] = model_name
    megatron_config["tokenizer"]["name"] = model_name

    vllm_policy = None
    megatron_policy = None

    try:
        prompts = [
            "Hello, how are you?",
            "The capital of France is",
            "Write a short story about",
            "Explain quantum physics in simple terms:",
        ]

        # Tokenize the prompts with the shared tokenizer
        tokenized = test_tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=32,  # Smaller for faster testing
            return_tensors="pt",
            padding_side="right",
        )
        input_lengths = tokenized["attention_mask"].sum(dim=1).to(torch.int32)

        test_input_data = BatchedDataDict(
            {
                "input_ids": tokenized["input_ids"],
                "input_lengths": input_lengths,
            }
        )

        # Create both policies
        print("Creating vLLM policy...")
        vllm_policy = VllmGeneration(cluster, vllm_config)
        vllm_policy.finish_generation()

        print("Creating Megatron policy...")
        megatron_policy = Policy(cluster, megatron_config, test_tokenizer)

        print("preparing refit info...")
        state_dict_info = megatron_policy.prepare_refit_info()
        vllm_policy.prepare_refit_info(state_dict_info)

        print("Refitting vLLM policy with Megatron weights...")
        refit_policy_generation(
            megatron_policy, vllm_policy, vllm_config["colocated"]["enabled"]
        )

        # Step 1: Use vLLM for generation
        print("Using vLLM policy for fast generation...")
        generation_results = vllm_policy.generate(test_input_data, greedy=True)
        vllm_policy.finish_generation()

        # Validate generation outputs
        assert "output_ids" in generation_results, (
            "output_ids not found in vLLM generation output"
        )
        assert "logprobs" in generation_results, (
            "logprobs not found in vLLM generation output"
        )

        # Decode generations
        generated_texts = test_tokenizer.batch_decode(
            generation_results["output_ids"], skip_special_tokens=True
        )
        print(f"vLLM generated texts: {generated_texts}")

        # Step 2: Prepare training data for Megatron (convert tokens to Megatron tokenizer space)
        # Re-tokenize with Megatron tokenizer for training
        megatron_tokenized = test_tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=32,
            return_tensors="pt",
            padding_side="right",
        )

        max_seq_len = min(32, megatron_tokenized["input_ids"].shape[1])
        train_input_ids = megatron_tokenized["input_ids"][:, :max_seq_len]
        token_loss_mask = torch.ones_like(train_input_ids)

        # Only compute loss on generated tokens, not input
        input_len = megatron_tokenized["input_ids"].size(1)
        token_loss_mask[:, :input_len] = 0

        train_data = BatchedDataDict(
            {
                "input_ids": train_input_ids,
                "input_lengths": megatron_tokenized["attention_mask"]
                .sum(dim=1)
                .to(torch.int32),
                "token_mask": token_loss_mask,
                "sample_mask": torch.ones(train_input_ids.shape[0]),
            }
        )

        # Step 3: Train with Megatron policy
        print("Training with Megatron policy...")
        megatron_policy.prepare_for_training()

        # Do one training step to verify it works
        results = megatron_policy.train(train_data, NLLLossFn())
        print(f"Training loss: {results['loss']}")

        megatron_policy.finish_training()
        megatron_policy.offload_after_refit()

        # Step 4: Use vLLM for generation again
        print("Using vLLM for generation again...")
        vllm_policy.prepare_for_generation()
        final_generation = vllm_policy.generate(test_input_data)

        assert "output_ids" in final_generation, (
            "Final generation should contain output_ids"
        )

        if kv_cache_dtype == "fp8_per_token_head":
            assert not vllm_policy.requires_kv_scale_sync
            # Both generations must write the cache and read it in subsequent decode steps.
            for output in (generation_results, final_generation):
                assert output["generation_lengths"].tolist() == [8] * len(prompts)
                for index, input_length in enumerate(input_lengths.tolist()):
                    generated_logprobs = output["logprobs"][
                        index, input_length : input_length + 8
                    ]
                    assert generated_logprobs.numel() == 8
                    assert torch.isfinite(generated_logprobs).all(), generated_logprobs

        print("Successfully demonstrated vLLM generation + Megatron training workflow!")

    finally:
        # Clean up resources
        print("Cleaning up resources...")
        if vllm_policy:
            vllm_policy.shutdown()
        if megatron_policy and hasattr(megatron_policy, "shutdown"):
            megatron_policy.shutdown()


@pytest.mark.mcore
@pytest.mark.timeout(360)
@pytest.mark.parametrize("vllm_precision", ["bfloat16", "fp8"])
def test_vllm_generation_with_megatron_training_moe_model(
    moe_cluster, tokenizer, vllm_precision
):
    """Test that uses vLLM for generation and Megatron policy for training and logprob computation for a MoE model.

    This test validates that vLLM and Megatron policies can work together.
    """
    if vllm_precision == "fp8":
        skip_fp8_known_failures()

    model_name = "moonshotai/Moonlight-16B-A3B-Instruct"
    expert_parallel_size = 8

    if moe_cluster.num_gpus_per_node < expert_parallel_size:
        pytest.skip(f"Need at least {expert_parallel_size} GPUs for this test")

    # Create tokenizer for both policies
    test_tokenizer = get_tokenizer({"name": model_name})

    # vLLM config with MoE model
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config["model_name"] = model_name
    vllm_config["tokenizer"]["name"] = model_name
    vllm_config["vllm_cfg"]["precision"] = vllm_precision
    vllm_config["vllm_cfg"]["expert_parallel_size"] = expert_parallel_size
    vllm_config = configure_generation_config(vllm_config, test_tokenizer)

    # Megatron config with same model
    megatron_config = get_basic_megatron_test_config(tp=1, pp=1, precision="bfloat16")
    megatron_config["model_name"] = model_name
    megatron_config["tokenizer"]["name"] = model_name
    megatron_config["expert_model_parallel_size"] = expert_parallel_size

    vllm_policy = None
    megatron_policy = None

    try:
        prompts = [
            "Hello, how are you?",
            "The capital of France is",
            "Write a short story about",
            "Explain quantum physics in simple terms:",
        ]

        # Tokenize the prompts with the shared tokenizer
        tokenized = test_tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=32,  # Smaller for faster testing
            return_tensors="pt",
            padding_side="right",
        )
        input_lengths = tokenized["attention_mask"].sum(dim=1).to(torch.int32)

        test_input_data = BatchedDataDict(
            {
                "input_ids": tokenized["input_ids"],
                "input_lengths": input_lengths,
            }
        )

        # Create both policies
        print("Creating vLLM policy...")
        vllm_policy = VllmGeneration(moe_cluster, vllm_config)
        vllm_policy.finish_generation()

        print("Creating Megatron policy...")
        megatron_policy = Policy(moe_cluster, megatron_config, test_tokenizer)

        print("preparing refit info...")
        state_dict_info = megatron_policy.prepare_refit_info()
        vllm_policy.prepare_refit_info(state_dict_info)

        print("Refitting vLLM policy with Megatron weights...")
        refit_policy_generation(
            megatron_policy, vllm_policy, vllm_config["colocated"]["enabled"]
        )

        # Step 1: Use vLLM for generation
        print("Using vLLM policy for fast generation...")
        generation_results = vllm_policy.generate(test_input_data, greedy=True)
        vllm_policy.finish_generation()

        # Validate generation outputs
        assert "output_ids" in generation_results, (
            "output_ids not found in vLLM generation output"
        )
        assert "logprobs" in generation_results, (
            "logprobs not found in vLLM generation output"
        )

        # Decode generations
        generated_texts = test_tokenizer.batch_decode(
            generation_results["output_ids"], skip_special_tokens=True
        )
        print(f"vLLM generated texts: {generated_texts}")

        # Step 2: Prepare training data for Megatron (convert tokens to Megatron tokenizer space)
        # Re-tokenize with Megatron tokenizer for training
        megatron_tokenized = test_tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=32,
            return_tensors="pt",
            padding_side="right",
        )

        max_seq_len = min(32, megatron_tokenized["input_ids"].shape[1])
        train_input_ids = megatron_tokenized["input_ids"][:, :max_seq_len]
        token_loss_mask = torch.ones_like(train_input_ids)

        # Only compute loss on generated tokens, not input
        input_len = megatron_tokenized["input_ids"].size(1)
        token_loss_mask[:, :input_len] = 0

        train_data = BatchedDataDict(
            {
                "input_ids": train_input_ids,
                "input_lengths": megatron_tokenized["attention_mask"]
                .sum(dim=1)
                .to(torch.int32),
                "token_mask": token_loss_mask,
                "sample_mask": torch.ones(train_input_ids.shape[0]),
            }
        )

        # Step 3: Train with Megatron policy
        print("Training with Megatron policy...")
        megatron_policy.prepare_for_training()

        # Do one training step to verify it works
        results = megatron_policy.train(train_data, NLLLossFn())
        print(f"Training loss: {results['loss']}")

        megatron_policy.finish_training()
        megatron_policy.offload_after_refit()

        # Step 4: Use vLLM for generation again
        print("Using vLLM for generation again...")
        vllm_policy.prepare_for_generation()
        final_generation = vllm_policy.generate(test_input_data)

        assert "output_ids" in final_generation, (
            "Final generation should contain output_ids"
        )

        print("Successfully demonstrated vLLM generation + Megatron training workflow!")

    finally:
        # Clean up resources
        print("Cleaning up resources...")
        if vllm_policy:
            vllm_policy.shutdown()
        if megatron_policy and hasattr(megatron_policy, "shutdown"):
            megatron_policy.shutdown()


@pytest.mark.mcore
@pytest.mark.timeout(180)
def test_vllm_megatron_weight_update_memory(cluster, tokenizer):
    """Test that vLLM streaming weight update with Megatron can save memory."""

    if cluster.num_gpus_per_node < 2:
        pytest.skip("Need at least 2 GPUs per node for this test")

    # Both policies must use the same model (Qwen2.5-0.5B) for weight transfer compatibility
    model_name = "Qwen/Qwen2.5-0.5B"

    # Create tokenizer for both policies
    test_tokenizer = get_tokenizer({"name": model_name})

    # vLLM config with Qwen2.5-0.5B
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config["model_name"] = model_name
    vllm_config["tokenizer"]["name"] = model_name
    vllm_config = configure_generation_config(
        vllm_config, test_tokenizer, is_eval=False
    )

    # Megatron config with same model
    megatron_config = get_basic_megatron_test_config(
        tp=1, pp=1, precision="float32", empty_unused_memory_level=1
    )
    megatron_config["model_name"] = model_name
    megatron_config["tokenizer"]["name"] = model_name

    # Create policies
    print("Creating vLLM policy...")
    vllm_policy = VllmGeneration(cluster, vllm_config)
    vllm_policy.finish_generation()

    print("Creating Megatron policy...")
    megatron_policy = Policy(cluster, megatron_config, test_tokenizer)

    print("preparing refit info...")
    state_dict_info = megatron_policy.prepare_refit_info()
    vllm_policy.prepare_refit_info(state_dict_info)

    print("Refitting vLLM policy with Megatron...")
    # Take it outside statistics to get clean peak memory during refit
    megatron_policy.offload_before_refit()
    # Reset peak memory stats before refit
    workers = megatron_policy.worker_group.workers
    ray.get([w.reset_peak_memory_stats.remote() for w in workers])

    refit_policy_generation(
        megatron_policy,
        vllm_policy,
        vllm_config["colocated"]["enabled"],
        _refit_buffer_size_gb=1.5,
    )

    gpu_infos = ray.get([w.get_gpu_info.remote() for w in workers])

    # Gather memory stats
    current_allocated = 0.0
    current_reserved = 0.0
    peak_allocated = 0.0
    peak_reserved = 0.0
    for status in gpu_infos:
        current_allocated = max(current_allocated, status["memory_allocated_mb"])
        current_reserved = max(current_reserved, status["memory_reserved_mb"])
        peak_allocated = max(peak_allocated, status["peak_memory_allocated_mb"])
        peak_reserved = max(peak_reserved, status["peak_memory_reserved_mb"])

    # Check memory stats - should be minimal after refit. Transformer Engine 2.22+
    # keeps one cuBLAS workspace (32 MiB + 1 KiB on Hopper and newer) allocated for
    # the life of the process, so allow that much. The allocator reserves it as a
    # 34 MiB segment (large blocks round up to 2 MiB).
    te_cublas_workspace_mb = (32 * 1024 * 1024 + 1024) / (1024 * 1024)
    te_cublas_workspace_reserved_mb = 34
    assert current_allocated <= te_cublas_workspace_mb + 0.1, (
        f"Memory should be minimal after refit completed, got {current_allocated} MB"
    )
    assert current_reserved <= te_cublas_workspace_reserved_mb + 2.1, (
        f"Memory should be minimal after refit completed, got {current_reserved} MB"
    )

    # Memory thresholds for Qwen2.5-0.5B model on 2 GPUs with Megatron
    assert peak_allocated < 6000, (
        f"Peak allocated memory should < 6000 MB, got {peak_allocated}"
    )
    assert peak_reserved < 6000, (
        f"Peak reserved memory should < 6000 MB, got {peak_reserved}"
    )

    print(
        f"Peak memory usage: {peak_allocated:.1f}MB allocated, {peak_reserved:.1f}MB reserved"
    )

    # Clean up
    vllm_policy.shutdown()
    megatron_policy.shutdown()


@pytest.mark.mcore
# Raised 120 -> 240 for vLLM 0.25. Measured call time for this test: 103.80s on
# 0.20 (PR #3308, job 90163013717) and 113.10s on 0.25 (this branch, job
# 89878378208) -- ~9s / +9% slower, which cut the headroom under the old 120s
# budget from 16.2s to 6.9s. That is less than normal run-to-run variance on a
# shared runner, so the test began failing intermittently on wall clock rather
# than on any assertion. The budget was already marginal before this bump; 240s
# restores a real margin instead of tracking the regression down to the second.
@pytest.mark.timeout(240)
def test_vllm_megatron_pipeline_parallel(cluster, tokenizer):
    """Test vLLM generation with Megatron pipeline parallel training."""

    if cluster.num_gpus_per_node < 2:
        pytest.skip("Need at least 2 GPUs for pipeline parallel test")

    # Both policies must use the same model (Qwen2.5-0.5B) for weight transfer compatibility
    model_name = "Qwen/Qwen2.5-0.5B"

    # Create tokenizer for both policies
    test_tokenizer = get_tokenizer({"name": model_name})

    # vLLM config with Qwen2.5-0.5B
    vllm_config = deepcopy(basic_vllm_test_config)
    vllm_config["model_name"] = model_name
    vllm_config["tokenizer"]["name"] = model_name
    vllm_config = configure_generation_config(vllm_config, test_tokenizer)
    vllm_config["vllm_cfg"]["max_model_len"] = 128

    megatron_config = get_basic_megatron_test_config(
        tp=1,
        pp=2,  # Pipeline parallel
        precision="float32",
    )
    megatron_config["model_name"] = model_name
    megatron_config["tokenizer"]["name"] = model_name

    vllm_policy = None
    megatron_policy = None

    try:
        # Create simple test data
        prompts = ["Hello, world!", "How are you?"]
        tokenized = test_tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=16,
            return_tensors="pt",
            padding_side="right",
        )
        test_input_data = BatchedDataDict(
            {
                "input_ids": tokenized["input_ids"],
                "input_lengths": tokenized["attention_mask"].sum(dim=1).to(torch.int32),
            }
        )

        print("Creating vLLM policy...")
        vllm_policy = VllmGeneration(cluster, vllm_config)
        vllm_policy.finish_generation()

        print("Creating Megatron policy with PP=2...")
        megatron_policy = Policy(cluster, megatron_config, test_tokenizer)

        print("preparing refit info...")
        state_dict_info = megatron_policy.prepare_refit_info()
        vllm_policy.prepare_refit_info(state_dict_info)

        print("Refitting vLLM with Megatron PP=2 weights...")
        refit_policy_generation(
            megatron_policy, vllm_policy, vllm_config["colocated"]["enabled"]
        )

        # Test generation
        print("Testing generation with PP=2 Megatron weights...")
        outputs = vllm_policy.generate(test_input_data, greedy=True)

        # Validate outputs
        assert "output_ids" in outputs, "output_ids not found in generation output"
        assert outputs["output_ids"].shape[0] == len(prompts), "Wrong batch size"

        generated_texts = test_tokenizer.batch_decode(
            outputs["output_ids"], skip_special_tokens=True
        )
        print(f"Generated texts with PP=2: {generated_texts}")

        # All texts should be non-empty
        assert all(len(text) > 0 for text in generated_texts), (
            "Some generated texts are empty"
        )

        print("Pipeline parallel test successful!")

    finally:
        if vllm_policy:
            vllm_policy.shutdown()
        if megatron_policy:
            megatron_policy.shutdown()


@pytest.mark.mcore
def test_vllm_megatron_weight_update_with_packing(cluster, test_input_data):
    megatron_policy = None
    vllm_generation = None

    try:
        # Enable packing during test
        os.environ["NEMO_RL_MEGATRON_IPC_TENSOR_PACKING_THRESHOLD"] = "1"

        # Both policies must use the same model for weight transfer compatibility
        # NOTE: We have tried using Qwen/Qwen2.5-0.5B, but some small models exhibit variance depending
        #  on which hardware it is run on.
        model_name = "Qwen/Qwen3-0.6B"
        tokenizer = get_tokenizer({"name": model_name})

        # Create Policy
        megatron_config = get_basic_megatron_test_config(
            tp=1, pp=1, precision="bfloat16"
        )
        megatron_config["model_name"] = model_name
        megatron_config["tokenizer"]["name"] = model_name
        megatron_policy = Policy(cluster, megatron_config, tokenizer)

        # Create VllmGeneration
        vllm_config = deepcopy(basic_vllm_test_config)
        vllm_config = configure_generation_config(vllm_config, tokenizer, is_eval=True)
        vllm_config["model_name"] = model_name
        vllm_config["tokenizer"]["name"] = model_name
        vllm_generation = VllmGeneration(cluster, vllm_config)

        # prepare refit info
        state_dict_info = megatron_policy.prepare_refit_info()
        vllm_generation.prepare_refit_info(state_dict_info)

        print("refitting vllm policy...")
        refit_policy_generation(
            megatron_policy, vllm_generation, vllm_config["colocated"]["enabled"]
        )

        # test generate
        outputs = vllm_generation.generate(test_input_data, greedy=True)
        output_ids = outputs["output_ids"]
        generated_texts = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        assert generated_texts == [
            "Hello, my name is Lina. I'm",
            "The capital of France is Paris. The capital of",
        ], "Output should be the same as the expected output"

    finally:
        # Restore the original value
        os.environ.pop("NEMO_RL_MEGATRON_IPC_TENSOR_PACKING_THRESHOLD", None)
        # Clean up
        if megatron_policy:
            megatron_policy.shutdown()
        if vllm_generation:
            vllm_generation.shutdown()


def test_async_vllm_http_client_forwards_admission_checks() -> None:
    """vLLM 0.29's serving layer calls check_admission before every response."""
    calls = []

    class Overflow(RuntimeError):
        pass

    class FakeEngine:
        model_config = renderer = input_processor = vllm_config = None

        def check_admission(self, n=1, request_id=None):
            calls.append((n, request_id))
            if n > 2:
                raise Overflow("queue full")

    client = _AsyncLLMHTTPClient(
        FakeEngine(), asyncio.new_event_loop(), flat_logprobs=False
    )

    client.check_admission(1)
    client.check_admission(2, request_id="req-2")
    with pytest.raises(Overflow):
        client.check_admission(3, request_id="req-3")

    assert calls == [(1, None), (2, "req-2"), (3, "req-3")]


_WORKER_MODULE = "nemo_rl.models.generation.vllm.vllm_worker_async"


def _setup_tito_interface(monkeypatch, *, reject_root_reasons=(), vllm_cfg=None):
    """Build the HTTP server with the token-in/token-out interface enabled.

    Args:
        monkeypatch: The pytest fixture used to install the fake module tree.
        reject_root_reasons: The worker's ``tito_reject_root_reasons``.
        vllm_cfg: Further ``vllm_cfg`` keys.

    Returns:
        The worker, its online renderer, and the qualification and route
        registration mocks the server setup called.
    """
    qualify = MagicMock()
    register = MagicMock()
    monkeypatch.setattr("nemo_rl.models.generation.tito.qualify_bridge", qualify)
    monkeypatch.setattr(f"{_WORKER_MODULE}.register_tito_route", register)
    worker, serving_chat, _ = _setup_fake_vllm_app(
        monkeypatch,
        vllm_cfg={
            "tito_interface": True,
            "tito_reject_root_reasons": list(reject_root_reasons),
            **(vllm_cfg or {}),
        },
        hf_tokenizer=types.SimpleNamespace(eos_token_id=9),
    )
    worker._capture_media = False
    worker._begin_request_capture = MagicMock()
    serving_chat.kwargs["online_renderer"].model_config = types.SimpleNamespace(
        max_model_len=64
    )
    return worker, serving_chat.kwargs["online_renderer"], qualify, register


def _tito_preprocess(monkeypatch, online, request, engine_prompt, *, history=None):
    """Run the chat preprocessing over a stubbed full-history rendering."""
    request.build_chat_params = MagicMock(
        return_value=types.SimpleNamespace(
            with_defaults=MagicMock(
                return_value=types.SimpleNamespace(chat_template_kwargs={})
            )
        )
    )
    monkeypatch.setattr(
        sys.modules["vllm.renderers.online_renderer"].OnlineRenderer,
        "preprocess_chat",
        AsyncMock(
            side_effect=[
                ([{"role": "user", "content": "new"}], [engine_prompt]),
                ([], [{"prompt_token_ids": history}]),
            ]
        ),
        raising=False,
    )
    request.model_copy = MagicMock(return_value=request)
    return asyncio.run(
        online.preprocess_chat(
            request,
            [
                {"role": "assistant", "content": "old"},
                {"role": "user", "content": "new"},
            ],
            None,
            "string",
            None,
        )
    )


def test_tito_interface_qualifies_the_template_and_serves_the_core_route(monkeypatch):
    worker, _, qualify, register = _setup_tito_interface(monkeypatch)

    without_tools, with_tools = qualify.call_args_list
    assert without_tools.kwargs["template_kwargs"]["tools"] is None
    assert (
        with_tools.kwargs["template_kwargs"]["tools"][0]["function"]["name"] == "bash"
    )
    assert qualify.call_args.kwargs["turn_close_token_ids"] == {9}
    assert qualify.call_args.kwargs["chat_template"] == "chat-template"
    assert register.call_args.kwargs["worker"] is worker


def test_tito_interface_rejects_routed_experts_at_server_setup(monkeypatch):
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl,
        "_return_routed_experts_enabled",
        lambda self: True,
    )

    with pytest.raises(ValueError, match="does not support returning routed experts"):
        _setup_tito_interface(monkeypatch)


def test_tito_interface_rejects_unsupported_renderer_at_server_setup(monkeypatch):
    monkeypatch.setattr(
        VllmAsyncGenerationWorkerImpl,
        "_return_routed_experts_enabled",
        lambda self: False,
    )
    with pytest.raises(ValueError, match="requires vLLM's Hugging Face renderer"):
        _setup_fake_vllm_app(monkeypatch, vllm_cfg={"tito_interface": True})


@pytest.mark.parametrize(
    "unsupported",
    [
        {"capture_media": True},
        {"top_logprobs": 4},
        {"generation_prefix_cuts_enabled": True},
    ],
)
def test_tito_interface_rejects_capture_features_it_does_not_carry(unsupported):
    worker = VllmAsyncGenerationWorkerImpl.__new__(VllmAsyncGenerationWorkerImpl)
    worker._init_token_capture_state()
    worker.is_model_owner = True
    worker._api_server_pool = None
    worker.cfg = {"vllm_cfg": {"tito_interface": True}}

    with pytest.raises(ValueError, match="tito_interface does not support"):
        asyncio.run(
            worker.setup_token_capture(
                {},
                "staging",
                prefix_write_max_rows=1,
                prefix_write_max_tokens=1024,
                prefix_writers=None,
                prefix_read_max_rows=1,
                **unsupported,
            )
        )


def test_tito_generation_cannot_claim_measurement_exemption(monkeypatch):
    _, _, handler = _setup_fake_vllm_chat_handler(monkeypatch)
    request_type = handler.__annotations__["request"]
    messages = [{"role": "user", "content": "hello"}]
    request_type(messages=messages)
    with pytest.raises(ValidationError, match="ng_measure_only"):
        request_type(messages=messages, ng_measure_only=True)


@pytest.mark.parametrize("captured", [True, False])
def test_tito_rejects_truncation_before_reading_parent(monkeypatch, captured):
    worker, online, _, _ = _setup_tito_interface(monkeypatch)
    admission = types.SimpleNamespace(
        mode="token_in", request_replay=None, root_reason=None
    )
    worker._capture_admission = MagicMock(return_value=admission if captured else None)
    worker._resolve_admission_prefix = MagicMock()
    request = types.SimpleNamespace(
        required_prefix_token_ids=None if captured else [1, 9],
        truncate_prompt_tokens=11,
    )
    with pytest.raises(
        sys.modules["vllm.exceptions"].VLLMValidationError,
        match="truncate_prompt_tokens",
    ):
        _tito_preprocess(
            monkeypatch,
            online,
            request,
            {"prompt_token_ids": [1, 9, 7, 9]},
            history=[1, 9],
        )
    worker._resolve_admission_prefix.assert_not_called()
    worker._begin_request_capture.assert_not_called()


def test_tito_chat_root_submits_the_full_rendering(monkeypatch):
    worker, online, _, _ = _setup_tito_interface(monkeypatch)
    worker._capture_admission = MagicMock(return_value=None)
    request = types.SimpleNamespace(
        required_prefix_token_ids=None,
        parallel_tool_calls=None,
        truncate_prompt_tokens=11,
    )
    engine_prompt = {"prompt_token_ids": [1, 5, 9, 7, 8]}

    _tito_preprocess(monkeypatch, online, request, engine_prompt)

    assert engine_prompt["prompt_token_ids"] == [1, 5, 9, 7, 8]
    worker._begin_request_capture.assert_called_once_with(
        request,
        [1, 5, 9, 7, 8],
        admission=None,
        prefix_token_ids=None,
        rewritten_history=False,
        media=None,
        generation_cut=None,
        generation_cut_routed_experts=None,
        generation_cut_sampler_topk=None,
        resumed_generation_token_ids=None,
    )


@pytest.mark.parametrize("captured", [True, False])
def test_tito_chat_continuation_bridges_onto_the_parent_tokens(monkeypatch, captured):
    """Captured and inline parents both replace the re-rendered history."""
    worker, online, _, _ = _setup_tito_interface(monkeypatch)
    admission = types.SimpleNamespace(
        mode="token_in",
        request_replay=None,
        root_reason=None,
        parent_call_id="call-1",
        prev_len=3,
        generation_cut=None,
    )
    worker._capture_admission = MagicMock(return_value=admission if captured else None)
    worker._resolve_admission_prefix = MagicMock(return_value=[1, 2, 9])
    request = types.SimpleNamespace(
        required_prefix_token_ids=None if captured else [1, 2, 9],
        parallel_tool_calls=None,
    )
    engine_prompt = {"prompt_token_ids": [1, 5, 6, 9, 7, 8]}

    _tito_preprocess(monkeypatch, online, request, engine_prompt, history=[1, 5, 6, 9])

    assert engine_prompt["prompt_token_ids"] == [1, 2, 9, 7, 8]
    worker._begin_request_capture.assert_called_once_with(
        request,
        [1, 2, 9, 7, 8],
        admission=admission if captured else None,
        prefix_token_ids=[1, 2, 9] if captured else None,
        rewritten_history=False,
        media=None,
        generation_cut=None,
        generation_cut_routed_experts=None,
        generation_cut_sampler_topk=None,
        resumed_generation_token_ids=None,
    )


@pytest.mark.parametrize(
    "parent,history",
    [
        ([1, 9, 2, 9, 3, 9], [2, 9, 3, 9]),
        ([2, 9, 3, 9], [1, 9, 2, 9, 3, 9]),
    ],
)
@pytest.mark.parametrize("captured", [True, False])
def test_tito_splices_at_current_history_when_tools_change(
    monkeypatch, parent, history, captured
):
    worker, online, _, _ = _setup_tito_interface(monkeypatch)
    admission = types.SimpleNamespace(
        mode="token_in",
        request_replay=None,
        root_reason=None,
        parent_call_id="call-1",
        prev_len=len(parent),
        generation_cut=None,
    )
    worker._capture_admission = MagicMock(return_value=admission if captured else None)
    worker._resolve_admission_prefix = MagicMock(return_value=parent)
    request = types.SimpleNamespace(
        required_prefix_token_ids=None if captured else parent
    )
    prompt = {"prompt_token_ids": history + [7, 9, 8]}
    _tito_preprocess(monkeypatch, online, request, prompt, history=history)
    assert prompt["prompt_token_ids"] == parent + [7, 9, 8]


@pytest.mark.parametrize("separator", [[], [6]])
def test_tito_capture_preserves_only_adjacent_thinking_close(monkeypatch, separator):
    from nemo_rl.models.generation.openai_server_utils import ThinkTagIds

    worker, online, _, _ = _setup_tito_interface(monkeypatch)
    online._thinking_markers = ThinkTagIds(open=3, close=5, turn_end=9)
    parent = [1, 9, 3, 4]
    admission = types.SimpleNamespace(
        mode="token_in",
        request_replay=None,
        root_reason=None,
        parent_call_id="call-1",
        prev_len=len(parent),
        generation_cut=None,
    )
    worker._capture_admission = MagicMock(return_value=admission)
    worker._resolve_admission_prefix = MagicMock(return_value=parent)
    request = types.SimpleNamespace(required_prefix_token_ids=None)
    history = parent + [5, *separator, 9]
    prompt = {"prompt_token_ids": history + [7, 8]}
    _tito_preprocess(monkeypatch, online, request, prompt, history=history)
    assert prompt["prompt_token_ids"] == parent + ([] if separator else [5]) + [9, 7, 8]


def test_tito_chat_rejects_a_history_that_does_not_reach_the_parent(monkeypatch):
    worker, online, _, _ = _setup_tito_interface(monkeypatch)
    worker._capture_admission = MagicMock(return_value=None)
    request = types.SimpleNamespace(
        required_prefix_token_ids=[1, 9, 2, 9], parallel_tool_calls=None
    )

    with pytest.raises(
        sys.modules["vllm.exceptions"].VLLMValidationError, match="inline parent"
    ):
        _tito_preprocess(
            monkeypatch,
            online,
            request,
            {"prompt_token_ids": [1, 9, 7]},
            history=[1, 9],
        )

    worker._begin_request_capture.assert_not_called()


@pytest.mark.nemo_gym
@pytest.mark.parametrize("measure_only", [False, True])
def test_tito_chat_refuses_a_configured_root_reason(monkeypatch, measure_only):
    from nemo_rl.models.generation.tito import TitoRootRejected

    worker, online, _, _ = _setup_tito_interface(
        monkeypatch, reject_root_reasons=["no_prefix_match"]
    )
    worker._capture_admission = MagicMock(
        return_value=types.SimpleNamespace(
            mode="text",
            request_replay=None,
            root_reason="no_prefix_match",
            generation_cut=None,
        )
    )
    request = types.SimpleNamespace(
        required_prefix_token_ids=None,
        parallel_tool_calls=None,
        ng_measure_only=measure_only,
    )
    engine_prompt = {"prompt_token_ids": [1, 9]}

    if measure_only:
        _tito_preprocess(monkeypatch, online, request, engine_prompt)
        assert engine_prompt["prompt_token_ids"] == [1, 9]
    else:
        with pytest.raises(TitoRootRejected, match="no_prefix_match"):
            _tito_preprocess(monkeypatch, online, request, engine_prompt)
        worker._begin_request_capture.assert_not_called()


@pytest.mark.nemo_gym
def test_tito_interface_rejects_unknown_root_reasons_at_server_setup(monkeypatch):
    with pytest.raises(ValueError, match="unknown Gym root reasons"):
        _setup_tito_interface(monkeypatch, reject_root_reasons=["compacted"])


def test_chat_route_answers_a_refused_root_with_a_stable_code(monkeypatch):
    from nemo_rl.models.generation.tito import TitoRootRejected

    _, serving_chat, chat_handler = _setup_fake_vllm_chat_handler(monkeypatch)
    serving_chat.create_chat_completion = AsyncMock(
        side_effect=TitoRootRejected("no_prefix_match")
    )

    response = asyncio.run(chat_handler(_fake_chat_request(), MagicMock()))

    assert response.status_code == 400
    assert json.loads(response.body)["error"]["code"] == "tito_root_rejected"


def test_tito_chat_rejects_multimodal_prompts(monkeypatch):
    worker, online, _, _ = _setup_tito_interface(monkeypatch)
    worker._capture_admission = MagicMock(return_value=None)
    request = types.SimpleNamespace(
        required_prefix_token_ids=None, parallel_tool_calls=None
    )
    engine_prompt = {"prompt_token_ids": [1, 9], "mm_placeholders": {"image": [0]}}

    with pytest.raises(
        sys.modules["vllm.exceptions"].VLLMValidationError,
        match="does not support multimodal prompts",
    ):
        _tito_preprocess(monkeypatch, online, request, engine_prompt)


def test_tito_model_qualifies_the_incremental_tokenizer_at_server_setup(monkeypatch):
    qualify = MagicMock()
    monkeypatch.setattr(
        "nemo_rl.models.generation.tito.qualify_incremental_tokenizer", qualify
    )

    _setup_tito_interface(monkeypatch, vllm_cfg={"tito_model": "qwen3"})

    assert qualify.call_args.args == ("qwen3",)
    assert qualify.call_args.kwargs["chat_template"] == "chat-template"


def test_tito_model_rejects_a_template_that_takes_content_parts(monkeypatch):
    monkeypatch.setattr(
        "nemo_rl.models.generation.tito.qualify_incremental_tokenizer", MagicMock()
    )

    with pytest.raises(ValueError, match="message content as a string"):
        _setup_tito_interface(
            monkeypatch,
            vllm_cfg={
                "tito_model": "qwen3",
                "http_server_serving_chat_kwargs": {
                    "chat_template_content_format": "openai"
                },
            },
        )


def _setup_tito_model(monkeypatch, continuation):
    """Build the server with an incremental tokenizer that plans ``continuation``."""
    monkeypatch.setattr(
        "nemo_rl.models.generation.tito.qualify_incremental_tokenizer", MagicMock()
    )
    plan = AsyncMock(return_value=continuation)
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.tito.plan_incremental_continuation", plan
    )
    worker, online, _, _ = _setup_tito_interface(
        monkeypatch, vllm_cfg={"tito_model": "qwen3"}
    )
    return worker, online, plan


def _incremental_continuation(admission):
    from nemo_rl.models.generation.vllm.tito import IncrementalContinuation

    decided = types.SimpleNamespace(
        **{**vars(admission), "mode": "token_in", "prev_len": 3, "generation_cut": None}
    )
    return IncrementalContinuation(
        decision=types.SimpleNamespace(
            storage=decided,
            serving=decided,
            verify_retained_media=True,
            rewritten_history=False,
        ),
        parent_token_ids=[1, 2, 9],
        suffix_token_ids=[7, 8],
    )


@pytest.mark.parametrize("parallel_tool_calls", [None, False, True])
def test_tito_model_submits_incremental_tokens_without_a_render(
    monkeypatch, parallel_tool_calls
):
    admission = types.SimpleNamespace(
        mode="candidate", request_replay=object(), root_reason=None
    )
    worker, online, plan = _setup_tito_model(
        monkeypatch, _incremental_continuation(admission)
    )
    worker._capture_admission = MagicMock(return_value=admission)
    online.model_config = types.SimpleNamespace(max_model_len=64)
    effective_kwargs = {"enable_thinking": False}
    chat_params = types.SimpleNamespace(
        with_defaults=MagicMock(
            return_value=types.SimpleNamespace(chat_template_kwargs=effective_kwargs)
        )
    )
    request = types.SimpleNamespace(
        required_prefix_token_ids=None,
        parallel_tool_calls=parallel_tool_calls,
        kv_transfer_params=None,
        build_chat_params=MagicMock(return_value=chat_params),
    )
    forwarded = []

    async def native(self, *, request, **kwargs):
        assert request.parallel_tool_calls is not False
        forwarded.append(request.kv_transfer_params.pop("prompt_token_ids"))
        return [], [{"prompt_token_ids": forwarded[-1]}]

    monkeypatch.setattr(
        sys.modules["vllm.renderers.online_renderer"].OnlineRenderer,
        "preprocess_chat",
        native,
        raising=False,
    )

    _, (engine_prompt,) = asyncio.run(
        online.preprocess_chat(
            request, [{"role": "user", "content": "new"}], None, "string", None
        )
    )

    assert forwarded == [[1, 2, 9, 7, 8]]
    assert engine_prompt["prompt_token_ids"] == [1, 2, 9, 7, 8]
    assert request.kv_transfer_params is None
    assert request.parallel_tool_calls is parallel_tool_calls
    assert plan.call_args.kwargs["messages"] == [{"role": "user", "content": "new"}]
    request.build_chat_params.assert_called_once_with(None, "string")
    chat_params.with_defaults.assert_called_once_with(None)
    assert plan.call_args.kwargs["template_kwargs"] is effective_kwargs
    read_pool = plan.call_args.kwargs["run_blocking"]
    assert read_pool.func == worker._run_capture_io
    assert read_pool.args == (worker._capture_read_executor,)
    worker._begin_request_capture.assert_called_once()
    capture = worker._begin_request_capture.call_args
    assert capture.args == (request, [1, 2, 9, 7, 8])
    assert capture.kwargs["admission"].mode == "token_in"
    assert capture.kwargs["prefix_token_ids"] == [1, 2, 9]
    assert capture.kwargs["rewritten_history"] is False


def test_tito_model_fails_when_vllm_renders_instead_of_reusing_tokens(monkeypatch):
    admission = types.SimpleNamespace(
        mode="candidate", request_replay=object(), root_reason=None
    )
    worker, online, _ = _setup_tito_model(
        monkeypatch, _incremental_continuation(admission)
    )
    worker._capture_admission = MagicMock(return_value=admission)
    request = types.SimpleNamespace(
        required_prefix_token_ids=None,
        parallel_tool_calls=None,
        kv_transfer_params=None,
    )

    with pytest.raises(RuntimeError, match="rendered a chat request"):
        _tito_preprocess(
            monkeypatch, online, request, {"prompt_token_ids": [1, 5, 6, 9, 7, 8]}
        )

    worker._begin_request_capture.assert_not_called()


def test_tito_model_rejects_an_incremental_prompt_that_fills_the_context(monkeypatch):
    admission = types.SimpleNamespace(
        mode="candidate", request_replay=object(), root_reason=None
    )
    worker, online, _ = _setup_tito_model(
        monkeypatch, _incremental_continuation(admission)
    )
    worker._capture_admission = MagicMock(return_value=admission)
    online.model_config = types.SimpleNamespace(max_model_len=5)
    request = sys.modules[
        "nemo_rl.models.generation.vllm.chat_server"
    ].NeMoRLChatCompletionRequest(
        messages=[{"role": "user", "content": "new"}],
        max_tokens=None,
        max_completion_tokens=None,
        required_prefix_token_ids=None,
        parallel_tool_calls=None,
        kv_transfer_params=None,
    )

    with pytest.raises(
        sys.modules["vllm.exceptions"].VLLMValidationError,
        match="maximum context length",
    ):
        _tito_preprocess(
            monkeypatch, online, request, {"prompt_token_ids": [1, 2, 9, 7, 8]}
        )

    worker._begin_request_capture.assert_not_called()


def test_tito_model_bridges_a_continuation_it_cannot_build(monkeypatch):
    worker, online, plan = _setup_tito_model(monkeypatch, None)
    worker._capture_admission = MagicMock(return_value=None)
    request = types.SimpleNamespace(
        required_prefix_token_ids=[1, 2, 9], parallel_tool_calls=None
    )
    engine_prompt = {"prompt_token_ids": [1, 5, 6, 9, 7, 8]}

    _tito_preprocess(monkeypatch, online, request, engine_prompt, history=[1, 5, 6, 9])

    plan.assert_awaited_once()
    assert engine_prompt["prompt_token_ids"] == [1, 2, 9, 7, 8]
    worker._begin_request_capture.assert_called_once_with(
        request,
        [1, 2, 9, 7, 8],
        admission=None,
        prefix_token_ids=None,
        rewritten_history=False,
        media=None,
        generation_cut=None,
        generation_cut_routed_experts=None,
        generation_cut_sampler_topk=None,
        resumed_generation_token_ids=None,
    )


def test_tito_model_reasoning_state_uses_only_the_new_turn(monkeypatch):
    admission = types.SimpleNamespace(
        mode="candidate", request_replay=object(), root_reason=None
    )
    worker, online, _ = _setup_tito_model(
        monkeypatch, _incremental_continuation(admission)
    )
    worker._capture_admission = MagicMock(return_value=admission)
    request = sys.modules[
        "nemo_rl.models.generation.vllm.chat_server"
    ].NeMoRLChatCompletionRequest(
        messages=[{"role": "user", "content": "new"}],
        max_tokens=16,
        max_completion_tokens=None,
        required_prefix_token_ids=None,
        parallel_tool_calls=None,
        kv_transfer_params=None,
    )
    parser = types.SimpleNamespace(
        reasoning_parser=object(), is_reasoning_end=MagicMock(return_value=False)
    )
    monkeypatch.setattr(online, "_request_parser", lambda request, kwargs: parser)

    _tito_preprocess(
        monkeypatch, online, request, {"prompt_token_ids": [1, 2, 9, 7, 8]}
    )

    parser.is_reasoning_end.assert_called_once_with([7, 8])
    assert request._template_reasoning_ended is False
    assert request.max_tokens == 16


def test_tito_model_measure_only_counts_an_overflowing_prompt(monkeypatch):
    admission = types.SimpleNamespace(
        mode="candidate", request_replay=object(), root_reason=None
    )
    worker, online, _ = _setup_tito_model(
        monkeypatch, _incremental_continuation(admission)
    )
    worker._capture_admission = MagicMock(return_value=admission)
    online.model_config = types.SimpleNamespace(max_model_len=5)
    request = types.SimpleNamespace(
        required_prefix_token_ids=None,
        parallel_tool_calls=None,
        kv_transfer_params=None,
        ng_measure_only=True,
    )

    result = _tito_preprocess(
        monkeypatch, online, request, {"prompt_token_ids": [1, 2, 9, 7, 8]}
    )

    assert result[1][0]["prompt_token_ids"] == [1, 2, 9, 7, 8]


def test_sync_worker_finishes_queued_batches_before_resetting_the_prefix_cache():
    events = []

    class EngineCore:
        def __init__(self):
            self.batch_queue = ["batch left by generate()"]

    class EngineClient:
        def __init__(self):
            self.engine_core = EngineCore()

        def get_output(self):
            events.append("step")
            self.engine_core.batch_queue.pop()

    class Engine:
        def __init__(self):
            self.engine_core = EngineClient()

        def reset_prefix_cache(self):
            events.append(
                f"reset with {len(self.engine_core.engine_core.batch_queue)} queued"
            )

    worker = VllmGenerationWorkerImpl.__new__(VllmGenerationWorkerImpl)
    worker.llm = types.SimpleNamespace(llm_engine=Engine())
    worker.cfg = {"vllm_cfg": {"async_engine": False}}

    worker.reset_prefix_cache()

    assert events == ["step", "reset with 0 queued"]
