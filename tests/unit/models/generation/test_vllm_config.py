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
from types import SimpleNamespace
from typing import cast

import pytest

from nemo_rl.models.generation import configure_generation_config
from nemo_rl.models.generation.interfaces import GenerationConfig
from nemo_rl.models.generation.vllm.config import (
    VllmConfig,
    merge_vllm_hf_overrides,
    resolve_vllm_kv_cache_dtype,
    validate_vllm_async_actor_settings,
    validate_vllm_quantization_config,
)


@pytest.mark.parametrize(
    "cache_dtype", ["auto", "fp8", "fp8_e4m3", "fp8_ds_mla", "fp8_per_token_head"]
)
def test_kv_cache_dtype_is_preserved(cache_dtype: str) -> None:
    cfg = {"precision": "fp8", "kv_cache_dtype": cache_dtype}
    assert resolve_vllm_kv_cache_dtype(cfg) == cache_dtype
    validate_vllm_quantization_config({"vllm_cfg": cfg})


def test_fp8_per_token_head_requires_fp8_precision() -> None:
    with pytest.raises(ValueError, match="requires precision"):
        validate_vllm_quantization_config(
            {
                "vllm_cfg": {
                    "precision": "bfloat16",
                    "kv_cache_dtype": "fp8_per_token_head",
                }
            }
        )


def test_fp8_per_token_head_rejects_real_quant() -> None:
    with pytest.raises(ValueError, match="does not support real_quant"):
        validate_vllm_quantization_config(
            {
                "real_quant": True,
                "vllm_cfg": {
                    "precision": "fp8",
                    "kv_cache_dtype": "fp8_per_token_head",
                },
            }
        )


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
        validate_vllm_quantization_config(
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
    validate_vllm_quantization_config(config)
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
        validate_vllm_quantization_config(cast(VllmConfig, generation_config))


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
        validate_vllm_quantization_config(generation_config)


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

    validate_vllm_quantization_config(generation_config)


def test_refit_prequantize_rejects_nccl_reshard() -> None:
    generation_config = cast(
        VllmConfig,
        {
            "refit_transport": "nccl_reshard",
            "vllm_cfg": {
                "precision": "fp8",
                "is_mx": True,
                "refit_prequantize": True,
            },
        },
    )

    with pytest.raises(ValueError, match="not supported with nccl_reshard"):
        validate_vllm_quantization_config(generation_config)


def test_refit_prequantize_rejects_native_reload() -> None:
    generation_config = cast(
        VllmConfig,
        {
            "vllm_cfg": {
                "precision": "fp8",
                "is_mx": True,
                "refit_prequantize": True,
                "refit_with_reload_api": True,
            },
        },
    )

    with pytest.raises(ValueError, match="not supported with refit_with_reload_api"):
        validate_vllm_quantization_config(generation_config)


def test_refit_prequantize_validation_allows_omitted_vllm_cfg() -> None:
    generation_config = cast(VllmConfig, {"quant_cfg": None})

    validate_vllm_quantization_config(generation_config)


def test_configure_generation_config_validates_refit_prequantize() -> None:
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
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=1)

    with pytest.raises(ValueError, match="requires precision='fp8' and is_mx=true"):
        configure_generation_config(generation_config, tokenizer)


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
        validate_vllm_async_actor_settings(cast(VllmConfig, {"vllm_cfg": vllm_cfg}))


@pytest.mark.parametrize("count", [0, -1])
def test_async_actor_settings_reject_invalid_api_server_count(count: int) -> None:
    with pytest.raises(
        ValueError, match="http_api_server_count must be a positive integer"
    ):
        validate_vllm_async_actor_settings(
            cast(VllmConfig, {"vllm_cfg": {"http_api_server_count": count}})
        )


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
        validate_vllm_async_actor_settings(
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
    validate_vllm_async_actor_settings(cast(VllmConfig, {"vllm_cfg": vllm_cfg}))


def test_async_actor_settings_allow_omitted_vllm_cfg() -> None:
    validate_vllm_async_actor_settings(cast(VllmConfig, {}))


def test_packed_capture_requires_flat_logprobs() -> None:
    settings = {
        "packed_capture_logprobs": True,
        "flat_logprobs": False,
        "async_engine": True,
        "expose_http_server": True,
    }
    with pytest.raises(ValueError, match="packed_capture_logprobs requires"):
        validate_vllm_async_actor_settings(cast(VllmConfig, {"vllm_cfg": settings}))


@pytest.mark.parametrize("api_server_count", [1, 2])
def test_packed_capture_accepts_async_http_frontends(api_server_count: int) -> None:
    validate_vllm_async_actor_settings(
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
