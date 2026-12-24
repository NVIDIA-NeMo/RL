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

from copy import deepcopy
from typing import cast

import pytest

from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.validation.incompatible_checks.generation import check_generation
from nemo_rl.config.validation.unsupported_checks.generation import (
    check_generation as check_generation_support,
)
from nemo_rl.models.generation.interfaces import GenerationConfig
from nemo_rl.models.generation.vllm.config import (
    VllmConfig,
    aged_turn_priority,
    enable_vllm_turn_priority,
    merge_vllm_hf_overrides,
)
from tests.unit.models.generation.config_validation import (
    GenerationTestConfig,
    check_vllm,
)


@pytest.mark.parametrize(
    "cache_dtype", ["auto", "fp8", "fp8_e4m3", "fp8_ds_mla", "fp8_per_token_head"]
)
def test_supported_kv_cache_dtype_is_accepted(cache_dtype: str) -> None:
    cfg = {"precision": "fp8", "kv_cache_dtype": cache_dtype}
    if cache_dtype in ("fp8", "fp8_e4m3"):
        cfg["calibrate_kv_cache_scales"] = False
    check_vllm({"vllm_cfg": cfg})


@pytest.mark.parametrize(
    ("cache_dtype", "settings"),
    [
        ("fp8", {}),
        ("fp8_e4m3", {}),
        ("fp8", {"calibrate_kv_cache_scales": None}),
        ("fp8", {"calibrate_kv_cache_scales": "false"}),
        ("fp8", {"calibrate_kv_cache_scales": 1}),
    ],
)
def test_fp8_kv_cache_requires_explicit_calibration_mode(
    cache_dtype: str, settings: dict
) -> None:
    cfg = {"precision": "fp8", "kv_cache_dtype": cache_dtype, **settings}
    with pytest.raises(
        ValueError,
        match="requires policy.generation.vllm_cfg.calibrate_kv_cache_scales",
    ):
        check_vllm({"vllm_cfg": cfg})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"attention_backend": "FLASHINFER"},
        {"attention_config": {"backend": "flashinfer"}},
    ],
)
def test_fp8_kv_cache_flashinfer_requires_fixed_scales(kwargs: dict) -> None:
    cfg = {
        "precision": "fp8",
        "kv_cache_dtype": "fp8_e4m3",
        "calibrate_kv_cache_scales": True,
    }
    with pytest.raises(ValueError, match="FlashInfer.*calibrate_kv_cache_scales=false"):
        check_vllm({"vllm_cfg": cfg, "vllm_kwargs": kwargs})

    cfg["calibrate_kv_cache_scales"] = False
    check_vllm({"vllm_cfg": cfg, "vllm_kwargs": kwargs})


@pytest.mark.parametrize(
    "cache_dtype", ["fp8", "fp8_e4m3", "fp8_ds_mla", "fp8_per_token_head"]
)
@pytest.mark.parametrize(
    "entrypoint",
    [
        EntryPoint.GRPO,
        EntryPoint.PPO,
        EntryPoint.SINGLE_CONTROLLER,
        EntryPoint.DISTILLATION,
        EntryPoint.EVAL,
    ],
)
def test_fp8_kv_cache_requires_fp8_precision(cache_dtype, entrypoint):
    generation = {
        "backend": "vllm",
        "vllm_cfg": {"precision": "bfloat16", "kv_cache_dtype": cache_dtype},
    }
    if entrypoint == EntryPoint.EVAL:
        config = GenerationTestConfig(generation=generation)
    else:
        config = GenerationTestConfig(policy={"generation": generation})
    with pytest.raises(ValueError, match="requires precision='fp8'"):
        check_generation(config, entrypoint=entrypoint)


def test_fp8_per_token_head_rejects_real_quant() -> None:
    generation = {
        "backend": "vllm",
        "real_quant": True,
        "real_quant_export_cpu_offload": True,
        "vllm_cfg": {
            "precision": "fp8",
            "kv_cache_dtype": "fp8_per_token_head",
        },
    }
    config = GenerationTestConfig(policy={"generation": generation})
    check_generation(config, entrypoint=EntryPoint.NONE)

    with pytest.raises(
        ValueError, match="fp8_per_token_head is not supported.*real_quant"
    ):
        check_generation_support(config, entrypoint=EntryPoint.NONE)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"attention_backend": "FLASH_ATTN"},
        {"attention_config": {"backend": "FLASH_ATTN"}},
        {
            "attention_backend": "TRITON_ATTN",
            "attention_config": {"backend": "FLASH_ATTN"},
        },
        {
            "attention_backend": "FLASH_ATTN",
            "attention_config": {"backend": "TRITON_ATTN"},
        },
    ],
)
def test_fp8_per_token_head_rejects_incompatible_backend(kwargs: dict) -> None:
    with pytest.raises(ValueError, match="requires TRITON_ATTN"):
        check_vllm(
            {
                "vllm_cfg": {
                    "precision": "fp8",
                    "kv_cache_dtype": "fp8_per_token_head",
                },
                "vllm_kwargs": kwargs,
            }
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"attention_backend": "TRITON_ATTN"},
        {"attention_config": {"backend": "TRITON_ATTN"}},
    ],
)
def test_fp8_per_token_head_preserves_backend(kwargs: dict) -> None:
    config = {
        "vllm_cfg": {"precision": "fp8", "kv_cache_dtype": "fp8_per_token_head"},
        "vllm_kwargs": kwargs,
    }
    original = deepcopy(config)
    check_vllm(config)
    assert config == original


@pytest.mark.parametrize(
    "generation_config",
    [
        {
            "vllm_cfg": {
                "precision": "fp8",
                "is_mx": False,
                "refit_prequantize": True,
            }
        },
        {
            "vllm_cfg": {
                "precision": "fp8",
                "refit_prequantize": True,
            }
        },
        {
            "vllm_cfg": {
                "precision": "bfloat16",
                "refit_prequantize": True,
            },
            "quant_cfg": "examples/modelopt/quant_configs/nvfp4_a16.yaml",
            "real_quant": True,
        },
    ],
)
def test_refit_prequantize_requires_mxfp8(generation_config: dict) -> None:
    with pytest.raises(
        ValueError,
        match="refit_prequantize requires precision='fp8' and is_mx=true",
    ):
        check_vllm(cast(VllmConfig, generation_config))


def test_refit_prequantize_must_be_boolean() -> None:
    generation_config = cast(
        VllmConfig,
        {
            "vllm_cfg": {
                "precision": "fp8",
                "is_mx": True,
                "refit_prequantize": "false",
            }
        },
    )

    with pytest.raises(ValueError, match="refit_prequantize must be a boolean"):
        check_vllm(generation_config)


def test_refit_prequantize_accepts_mxfp8() -> None:
    generation_config = cast(
        VllmConfig,
        {
            "vllm_cfg": {
                "precision": "fp8",
                "is_mx": True,
                "refit_prequantize": True,
            }
        },
    )

    check_vllm(generation_config)


def test_refit_prequantize_rejects_nccl_reshard() -> None:
    generation = {
        "backend": "vllm",
        "refit_transport": "nccl_reshard",
        "vllm_cfg": {
            "precision": "fp8",
            "is_mx": True,
            "refit_prequantize": True,
        },
    }
    config = GenerationTestConfig(policy={"generation": generation})
    check_generation(config, entrypoint=EntryPoint.NONE)

    with pytest.raises(
        ValueError,
        match="refit_prequantize is not supported.*refit_transport=nccl_reshard",
    ):
        check_generation_support(config, entrypoint=EntryPoint.NONE)


def test_refit_prequantize_rejects_native_reload() -> None:
    generation = {
        "backend": "vllm",
        "vllm_cfg": {
            "precision": "fp8",
            "is_mx": True,
            "refit_prequantize": True,
            "refit_with_reload_api": True,
        },
    }
    config = GenerationTestConfig(policy={"generation": generation})
    check_generation(config, entrypoint=EntryPoint.NONE)

    with pytest.raises(
        ValueError,
        match="refit_prequantize is not supported.*refit_with_reload_api=true",
    ):
        check_generation_support(config, entrypoint=EntryPoint.NONE)


def test_vllm_requires_backend_settings() -> None:
    with pytest.raises(ValueError, match="requires generation.vllm_cfg"):
        check_vllm({})


def test_generation_validates_refit_prequantize() -> None:
    generation_config = cast(
        GenerationConfig,
        {
            "backend": "vllm",
            "stop_token_ids": None,
            "stop_strings": None,
            "vllm_cfg": {
                "precision": "bfloat16",
                "refit_prequantize": True,
            },
        },
    )

    with pytest.raises(ValueError, match="requires precision='fp8' and is_mx=true"):
        check_vllm(generation_config)


@pytest.mark.parametrize(
    ("vllm_cfg", "match"),
    [
        (
            {"flat_logprobs": True, "async_engine": False, "expose_http_server": True},
            "flat_logprobs only applies",
        ),
        (
            {"flat_logprobs": True, "async_engine": True, "expose_http_server": False},
            "flat_logprobs only applies",
        ),
        (
            {"output_loop_yield_budget_ms": 20, "async_engine": False},
            "output_loop_yield_budget_ms requires async_engine",
        ),
        (
            {"output_loop_yield_budget_ms": 0, "async_engine": True},
            "output_loop_yield_budget_ms must be positive",
        ),
        (
            {"actor_gil_switch_interval_ms": 0.5, "async_engine": False},
            "actor_gil_switch_interval_ms requires async_engine",
        ),
        (
            {"actor_gc_freeze": True, "async_engine": False},
            "actor_gc_freeze requires async_engine",
        ),
        (
            {"actor_gc_threshold": [50000, 50, 100], "async_engine": False},
            "actor_gc_threshold requires async_engine",
        ),
        (
            {"actor_gil_switch_interval_ms": 0, "async_engine": True},
            "actor_gil_switch_interval_ms must be positive",
        ),
        (
            {"actor_gc_threshold": [50000, 50], "async_engine": True},
            "actor_gc_threshold must be three",
        ),
        (
            {"actor_gc_threshold": [50000, 50, -1], "async_engine": True},
            "actor_gc_threshold must be three",
        ),
    ],
)
def test_async_actor_settings_reject_ignored_options(
    vllm_cfg: dict, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        check_vllm(cast(VllmConfig, {"vllm_cfg": vllm_cfg}))


@pytest.mark.parametrize("count", [0, -1])
def test_async_actor_settings_reject_invalid_api_server_count(count: int) -> None:
    with pytest.raises(
        ValueError, match="http_api_server_count must be a positive integer"
    ):
        check_vllm(cast(VllmConfig, {"vllm_cfg": {"http_api_server_count": count}}))


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"async_engine": False, "expose_http_server": True},
        {"async_engine": True, "expose_http_server": False},
    ],
)
def test_async_actor_settings_require_async_http_for_multiple_frontends(
    settings: dict,
) -> None:
    with pytest.raises(ValueError, match="Multiple API servers require"):
        check_vllm(
            cast(VllmConfig, {"vllm_cfg": {"http_api_server_count": 8, **settings}})
        )


@pytest.mark.parametrize(
    "vllm_cfg",
    [
        {},
        {"http_api_server_count": 1},
        {
            "http_api_server_count": 8,
            "async_engine": True,
            "expose_http_server": True,
        },
        {"flat_logprobs": False, "output_loop_yield_budget_ms": None},
        {
            "flat_logprobs": True,
            "output_loop_yield_budget_ms": 20,
            "async_engine": True,
            "expose_http_server": True,
        },
        {
            "actor_gil_switch_interval_ms": None,
            "actor_gc_freeze": False,
            "actor_gc_threshold": None,
        },
        {
            "actor_gil_switch_interval_ms": 0.5,
            "actor_gc_freeze": True,
            "actor_gc_threshold": [50000, 50, 100],
            "async_engine": True,
        },
    ],
)
def test_async_actor_settings_accept_supported_options(vllm_cfg: dict) -> None:
    check_vllm(cast(VllmConfig, {"vllm_cfg": vllm_cfg}))


def test_packed_capture_requires_flat_logprobs() -> None:
    settings = {
        "packed_capture_logprobs": True,
        "flat_logprobs": False,
        "async_engine": True,
        "expose_http_server": True,
    }
    with pytest.raises(ValueError, match="packed_capture_logprobs requires"):
        check_vllm(cast(VllmConfig, {"vllm_cfg": settings}))


@pytest.mark.parametrize("api_server_count", [1, 2])
def test_packed_capture_accepts_async_http_frontends(api_server_count: int) -> None:
    check_vllm(
        cast(
            VllmConfig,
            {
                "vllm_cfg": {
                    "packed_capture_logprobs": True,
                    "flat_logprobs": True,
                    "async_engine": True,
                    "expose_http_server": True,
                    "http_api_server_count": api_server_count,
                }
            },
        )
    )


@pytest.mark.parametrize(
    "vllm_kwargs",
    [
        {},
        {"scheduling_policy": "priority"},
        {"scheduling_policy": "priority", "seed": 3},
    ],
)
def test_turn_priority_serves_the_priority_scheduling_policy(vllm_kwargs: dict) -> None:
    config = cast(
        VllmConfig,
        {"vllm_cfg": {"prioritize_later_turns": True}, "vllm_kwargs": vllm_kwargs},
    )

    enable_vllm_turn_priority(config)

    assert config["vllm_kwargs"] == {**vllm_kwargs, "scheduling_policy": "priority"}
    check_vllm(config)


def test_turn_priority_creates_the_vllm_kwargs_block() -> None:
    config = cast(VllmConfig, {"vllm_cfg": {"prioritize_later_turns": True}})

    enable_vllm_turn_priority(config)

    assert config["vllm_kwargs"] == {"scheduling_policy": "priority"}


def test_gym_enables_async_http_and_turn_priority_without_mutating_settings():
    vllm = {
        "async_engine": False,
        "expose_http_server": False,
        "flat_logprobs": True,
        "prioritize_later_turns": True,
    }
    generation = {"backend": "vllm", "vllm_cfg": vllm}
    config = GenerationTestConfig(
        policy={"generation": generation}, env={"should_use_nemo_gym": True}
    )
    original = deepcopy(config)
    check_generation(config, entrypoint=EntryPoint.NONE)
    assert config == original


def test_turn_priority_rejects_another_scheduling_policy() -> None:
    config = cast(
        VllmConfig,
        {
            "vllm_cfg": {"prioritize_later_turns": True},
            "vllm_kwargs": {"scheduling_policy": "fcfs"},
        },
    )

    with pytest.raises(ValueError, match="scheduling_policy=.*got 'fcfs'"):
        check_vllm(config)
    assert config["vllm_kwargs"] == {"scheduling_policy": "fcfs"}


def test_turn_priority_serves_dynamos_engines_the_priority_scheduling_policy() -> None:
    config = cast(
        VllmConfig, {"dynamo": True, "vllm_cfg": {"prioritize_later_turns": True}}
    )

    enable_vllm_turn_priority(config)

    assert config["vllm_kwargs"] == {"scheduling_policy": "priority"}
    check_vllm(config)


@pytest.mark.parametrize(
    "vllm_kwargs, found",
    [(None, "None"), ({}, "None"), ({"scheduling_policy": "fcfs"}, "'fcfs'")],
)
def test_turn_priority_without_the_priority_policy_is_rejected(
    vllm_kwargs: dict | None, found: str
) -> None:
    config: dict = {"vllm_cfg": {"prioritize_later_turns": True}}
    if vllm_kwargs is not None:
        config["vllm_kwargs"] = vllm_kwargs

    with pytest.raises(ValueError, match=f"scheduling_policy='priority'.*got {found}"):
        check_vllm(cast(VllmConfig, config))


def test_turn_priority_off_leaves_the_scheduling_policy_alone() -> None:
    check_vllm(
        cast(
            VllmConfig,
            {
                "vllm_cfg": {"prioritize_later_turns": False},
                "vllm_kwargs": {"scheduling_policy": "fcfs"},
            },
        )
    )


@pytest.mark.parametrize(
    "policy_overrides", [{}, {"rope_theta": 10000, "shared": "generation"}]
)
def test_hf_overrides_keep_generation_only_keys(
    policy_overrides: dict,
) -> None:
    generation_only = {"output_dir": "/job/refit"}
    vllm_kwargs = {
        "skip_mm_profiling": True,
        "hf_overrides": {"generation_only": generation_only, "shared": "generation"},
    }
    policy = {"hf_config_overrides": deepcopy(policy_overrides)}

    merge_vllm_hf_overrides(vllm_kwargs, policy)

    overrides = vllm_kwargs["hf_overrides"]
    assert overrides["generation_only"] == generation_only
    assert overrides["shared"] == "generation"
    if policy_overrides:
        assert overrides["rope_theta"] == 10000
    assert vllm_kwargs["skip_mm_profiling"] is True
    assert policy["hf_config_overrides"] == policy_overrides


@pytest.mark.parametrize(
    "policy_overrides,generation_overrides,expected",
    [
        (None, {"a": 1}, {"a": 1}),
        ({"rope_theta": 10000}, None, {"rope_theta": 10000}),
        (None, None, {}),
    ],
)
def test_missing_hf_overrides_are_empty(
    policy_overrides: dict | None, generation_overrides: dict | None, expected: dict
) -> None:
    vllm_kwargs = {"hf_overrides": generation_overrides}
    merge_vllm_hf_overrides(vllm_kwargs, {"hf_config_overrides": policy_overrides})
    assert vllm_kwargs["hf_overrides"] == expected


def test_hf_overrides_without_policy_key() -> None:
    vllm_kwargs = {}
    merge_vllm_hf_overrides(vllm_kwargs, {})
    assert vllm_kwargs == {"hf_overrides": {}}


def test_turn_priority_aging_is_validated_with_turn_priority() -> None:
    config = cast(
        VllmConfig,
        {
            "vllm_cfg": {
                "prioritize_later_turns": True,
                "turn_priority_aging_s": 2.0,
            },
            "vllm_kwargs": {"scheduling_policy": "priority"},
        },
    )

    check_vllm(config)


def test_turn_priority_aging_without_turn_priority_is_rejected() -> None:
    config = cast(VllmConfig, {"vllm_cfg": {"turn_priority_aging_s": 2.0}})

    with pytest.raises(ValueError, match="prioritize_later_turns, which is not set"):
        check_vllm(config)


@pytest.mark.parametrize("aging_s", [0, -1.0])
def test_turn_priority_aging_must_be_positive(aging_s: float) -> None:
    config = cast(
        VllmConfig,
        {
            "vllm_cfg": {
                "prioritize_later_turns": True,
                "turn_priority_aging_s": aging_s,
            },
            "vllm_kwargs": {"scheduling_policy": "priority"},
        },
    )

    with pytest.raises(ValueError, match="must be positive"):
        check_vllm(config)


def test_aged_turn_priority_orders_by_turns_then_time_waited() -> None:
    def key(turns: int, arrival_s: float) -> int:
        return aged_turn_priority(
            -turns, aging_s=2.0, arrival_ms=round((1_700_000_000 + arrival_s) * 1000)
        )

    # Arriving together, the later turn goes first.
    assert key(10, 0) < key(0, 0)
    # A first turn that has waited 2 s per turn of difference ties a later turn
    # arriving now; one that has waited longer goes first.
    assert key(0, 0) == key(10, 20)
    assert key(0, 0) < key(10, 21)
    assert key(10, 21) < key(0, 22)
    # It stays within vLLM's int64 priority bounds.
    assert -(2**63) <= key(1000, 0) < key(0, 10**6) <= 2**63 - 1


def test_hf_overrides_conflicting_values_raise() -> None:
    vllm_kwargs = {"hf_overrides": {"rope_theta": 1.0, "other": "keep"}}

    with pytest.raises(ValueError, match=r"\['rope_theta'\]"):
        merge_vllm_hf_overrides(
            vllm_kwargs, {"hf_config_overrides": {"rope_theta": 2.0}}
        )


def test_hf_overrides_disjoint_nested_sub_keys_merge() -> None:
    vllm_kwargs = {"hf_overrides": {"text_config": {"max_position_embeddings": 8192}}}

    merge_vllm_hf_overrides(
        vllm_kwargs,
        {"hf_config_overrides": {"text_config": {"router_aux_loss_coef": 0.0}}},
    )

    assert vllm_kwargs["hf_overrides"] == {
        "text_config": {"max_position_embeddings": 8192, "router_aux_loss_coef": 0.0}
    }


def test_hf_overrides_conflicting_nested_leaf_raises_with_full_path() -> None:
    vllm_kwargs = {"hf_overrides": {"text_config": {"rope_theta": 1.0, "other": 1}}}

    with pytest.raises(ValueError, match=r"\['text_config\.rope_theta'\]"):
        merge_vllm_hf_overrides(
            vllm_kwargs,
            {"hf_config_overrides": {"text_config": {"rope_theta": 2.0}}},
        )


def test_hf_overrides_policy_nested_mapping_is_not_aliased() -> None:
    policy_overrides = {"text_config": {"router_aux_loss_coef": 0.0}}
    vllm_kwargs = {}

    merge_vllm_hf_overrides(vllm_kwargs, {"hf_config_overrides": policy_overrides})
    vllm_kwargs["hf_overrides"]["text_config"]["extra"] = 1

    assert policy_overrides == {"text_config": {"router_aux_loss_coef": 0.0}}


def test_hf_overrides_non_mapping_generation_overrides_are_rejected() -> None:
    with pytest.raises(ValueError, match="must be a mapping"):
        merge_vllm_hf_overrides({"hf_overrides": "oops"}, {})


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"refit_transport": "vllm_zmq_sparse"}, "sparse refit"),
        ({"vllm_kwargs": {"data_parallel_size": 2}}, "local vLLM DP=1"),
        ({"vllm_kwargs": {"data_parallel_backend": "ray"}}, "local vLLM DP=1"),
    ],
)
def test_multiple_api_servers_reject_unsupported_refit_and_parallelism(
    settings, message
):
    vllm = {
        "http_api_server_count": 2,
        "async_engine": True,
        "expose_http_server": True,
    }
    with pytest.raises(ValueError, match=message):
        check_vllm({"vllm_cfg": vllm, **settings})
