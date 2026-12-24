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

import pytest

from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.validation.config_overrides import apply_lora_refit_overrides
from nemo_rl.config.validation.incompatible_checks.cross_section import (
    check_cross_section,
)
from nemo_rl.config.validation.unsupported_checks.cross_section import (
    check_cross_section as check_cross_section_support,
)
from nemo_rl.models.generation.vllm.config import VllmConfig
from nemo_rl.models.generation.vllm.lora_utils import NATIVE_LORA_CONFIG_KEY
from tests.unit.models.generation.config_validation import GenerationTestConfig


def _native_policy_config() -> dict:
    return {
        "precision": "bfloat16",
        "automodel_cfg": {
            "enabled": True,
            "automodel_kwargs": {"force_hf": False},
            "lora_cfg": {
                "enabled": True,
                "target_modules": [],
                "exclude_modules": [],
                "match_all_linear": True,
                "dim": 16,
                "alpha": 64,
            },
        },
        "megatron_cfg": {"enabled": False},
        "generation": {
            "backend": "vllm",
            "lora_refit_mode": "native",
            "refit_transport": None,
            "vllm_cfg": {
                "async_engine": False,
                "load_format": "dummy",
                "precision": "bfloat16",
            },
            "vllm_kwargs": {"additional_config": {"preserved": True}},
        },
    }


def test_native_lora_refit_materializes_vllm_adapter_config() -> None:
    policy_config = _native_policy_config()

    apply_lora_refit_overrides({"policy": policy_config}, entrypoint=EntryPoint.GRPO)
    check_cross_section(
        GenerationTestConfig(policy=policy_config), entrypoint=EntryPoint.NONE
    )

    generation_config = policy_config["generation"]
    vllm_kwargs = generation_config["vllm_kwargs"]
    assert generation_config["vllm_cfg"]["load_format"] == "auto"
    assert vllm_kwargs["enable_lora"] is True
    assert vllm_kwargs["max_lora_rank"] == 16
    assert vllm_kwargs["max_loras"] == 1
    assert vllm_kwargs["max_cpu_loras"] == 1
    assert vllm_kwargs["lora_dtype"] == "bfloat16"
    # vLLM 0.35 drops lm_head/embedding LoRA unless this is on.
    assert vllm_kwargs["enable_lora_embedding_modules"] is True
    assert vllm_kwargs["additional_config"]["preserved"] is True
    assert vllm_kwargs["additional_config"][NATIVE_LORA_CONFIG_KEY] == {
        "rank": 16,
        "alpha": 64,
    }

    # Model-specific module support is checked against the constructed vLLM
    # runtime. Configuration must not drop a trainable module preemptively.
    lora_config = policy_config["automodel_cfg"]["lora_cfg"]
    assert lora_config["match_all_linear"] is True
    assert lora_config["exclude_modules"] == []


def test_native_lora_refit_keeps_explicit_embedding_module_setting() -> None:
    policy_config = _native_policy_config()
    policy_config["generation"]["vllm_kwargs"]["enable_lora_embedding_modules"] = False

    apply_lora_refit_overrides({"policy": policy_config}, entrypoint=EntryPoint.GRPO)
    check_cross_section(
        GenerationTestConfig(policy=policy_config), entrypoint=EntryPoint.NONE
    )

    vllm_kwargs = policy_config["generation"]["vllm_kwargs"]
    assert vllm_kwargs["enable_lora_embedding_modules"] is False


def test_native_lora_refit_preserves_explicit_target_modules() -> None:
    policy_config = _native_policy_config()
    lora_config = policy_config["automodel_cfg"]["lora_cfg"]
    lora_config["match_all_linear"] = False
    lora_config["target_modules"] = ["*_proj"]

    apply_lora_refit_overrides({"policy": policy_config}, entrypoint=EntryPoint.GRPO)
    check_cross_section(
        GenerationTestConfig(policy=policy_config), entrypoint=EntryPoint.NONE
    )

    assert lora_config["target_modules"] == ["*_proj"]
    assert lora_config["exclude_modules"] == []


def test_native_lora_refit_rejects_conflicting_match_all_config() -> None:
    policy_config = _native_policy_config()
    policy_config["automodel_cfg"]["lora_cfg"]["exclude_modules"] = ["*lm_head*"]

    with pytest.raises(ValueError, match="match_all_linear=true"):
        check_cross_section(
            GenerationTestConfig(policy=policy_config), entrypoint=EntryPoint.NONE
        )


def test_native_lora_refit_does_not_require_force_hf() -> None:
    policy_config = _native_policy_config()
    del policy_config["automodel_cfg"]["automodel_kwargs"]

    apply_lora_refit_overrides({"policy": policy_config}, entrypoint=EntryPoint.GRPO)
    check_cross_section(
        GenerationTestConfig(policy=policy_config), entrypoint=EntryPoint.NONE
    )

    assert policy_config["generation"]["vllm_kwargs"]["enable_lora"] is True


def test_lora_refit_mode_is_not_a_required_vllm_key() -> None:
    assert "lora_refit_mode" not in VllmConfig.__required_keys__


def test_native_lora_refit_allows_explicitly_disabled_speculative_decoding() -> None:
    policy_config = _native_policy_config()
    policy_config["generation"]["vllm_kwargs"]["speculative_config"] = {
        "num_speculative_tokens": 0,
        "method": "mtp",
    }

    apply_lora_refit_overrides({"policy": policy_config}, entrypoint=EntryPoint.GRPO)
    check_cross_section(
        GenerationTestConfig(policy=policy_config), entrypoint=EntryPoint.NONE
    )

    assert policy_config["generation"]["vllm_kwargs"]["enable_lora"] is True


def test_native_lora_refit_sizes_cpu_cache_for_configured_adapter_capacity() -> None:
    policy_config = _native_policy_config()
    policy_config["generation"]["vllm_kwargs"]["max_loras"] = 2

    apply_lora_refit_overrides({"policy": policy_config}, entrypoint=EntryPoint.GRPO)
    check_cross_section(
        GenerationTestConfig(policy=policy_config), entrypoint=EntryPoint.NONE
    )

    assert policy_config["generation"]["vllm_kwargs"]["max_cpu_loras"] == 2


def test_merged_lora_refit_is_an_explicit_unchanged_opt_in() -> None:
    policy_config = _native_policy_config()
    policy_config["generation"]["lora_refit_mode"] = "merged"
    original_policy_config = deepcopy(policy_config)

    apply_lora_refit_overrides({"policy": policy_config}, entrypoint=EntryPoint.GRPO)
    check_cross_section(
        GenerationTestConfig(policy=policy_config), entrypoint=EntryPoint.NONE
    )

    assert policy_config == original_policy_config


def test_lora_refit_rejects_missing_mode() -> None:
    policy_config = _native_policy_config()
    del policy_config["generation"]["lora_refit_mode"]

    with pytest.raises(ValueError, match="lora_refit_mode"):
        check_cross_section(
            GenerationTestConfig(policy=policy_config), entrypoint=EntryPoint.NONE
        )


def test_lora_refit_rejects_invalid_mode() -> None:
    policy_config = _native_policy_config()
    policy_config["generation"]["lora_refit_mode"] = "invalid"

    with pytest.raises(ValueError, match="lora_refit_mode"):
        check_cross_section(
            GenerationTestConfig(policy=policy_config), entrypoint=EntryPoint.NONE
        )


def test_native_default_is_a_noop_when_lora_is_disabled() -> None:
    policy_config = _native_policy_config()
    policy_config["automodel_cfg"]["lora_cfg"]["enabled"] = False
    original_policy_config = deepcopy(policy_config)

    apply_lora_refit_overrides({"policy": policy_config}, entrypoint=EntryPoint.GRPO)
    check_cross_section(
        GenerationTestConfig(policy=policy_config), entrypoint=EntryPoint.NONE
    )

    assert policy_config == original_policy_config


def test_lora_without_rollout_does_not_require_refit_mode() -> None:
    policy_config = _native_policy_config()
    del policy_config["generation"]

    apply_lora_refit_overrides({"policy": policy_config}, entrypoint=EntryPoint.GRPO)
    check_cross_section(
        GenerationTestConfig(policy=policy_config), entrypoint=EntryPoint.NONE
    )


def test_native_lora_refit_rejects_non_vllm_rollout() -> None:
    policy_config = _native_policy_config()
    policy_config["generation"]["backend"] = "sglang"

    with pytest.raises(ValueError, match="backend=vllm"):
        check_cross_section_support(
            GenerationTestConfig(policy=policy_config), entrypoint=EntryPoint.NONE
        )


def test_merged_lora_refit_allows_non_vllm_rollout() -> None:
    policy_config = _native_policy_config()
    policy_config["generation"]["backend"] = "sglang"
    policy_config["generation"]["lora_refit_mode"] = "merged"
    original_policy_config = deepcopy(policy_config)

    apply_lora_refit_overrides({"policy": policy_config}, entrypoint=EntryPoint.GRPO)
    check_cross_section(
        GenerationTestConfig(policy=policy_config), entrypoint=EntryPoint.NONE
    )

    assert policy_config == original_policy_config


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda cfg: cfg["generation"].update({"refit_transport": "nixl"}),
            "refit_transport=null",
        ),
        (
            lambda cfg: cfg["generation"]["vllm_cfg"].update({"async_engine": True}),
            "async rollouts",
        ),
        (
            lambda cfg: cfg["generation"]["vllm_cfg"].update(
                {"expose_http_server": True}
            ),
            "HTTP server",
        ),
        (
            lambda cfg: cfg["generation"]["vllm_cfg"].update(
                {"discard_weights_on_sleep": True}
            ),
            "discard_weights_on_sleep=true",
        ),
        (
            lambda cfg: cfg["generation"].update({"real_quant": True}),
            "quantized rollout",
        ),
        (
            lambda cfg: cfg["generation"].update({"quant_cfg": "nvfp4"}),
            "quantized rollout",
        ),
        (
            lambda cfg: cfg["generation"]["vllm_kwargs"].update(
                {"speculative_config": {"num_speculative_tokens": 1}}
            ),
            "speculative decoding",
        ),
        (
            lambda cfg: cfg["generation"]["vllm_kwargs"].update({"enable_lora": False}),
            "enable_lora=true",
        ),
        (
            lambda cfg: cfg["generation"]["vllm_kwargs"].update({"max_lora_rank": 8}),
            "smaller than",
        ),
        (
            lambda cfg: cfg["generation"]["vllm_kwargs"].update(
                {"max_loras": 2, "max_cpu_loras": 1}
            ),
            "max_cpu_loras",
        ),
        (
            lambda cfg: cfg["generation"]["vllm_cfg"].update({"precision": "float16"}),
            "matching policy and vLLM precision",
        ),
        (
            lambda cfg: cfg.update({"precision": "float32"}),
            "use bfloat16 or float16",
        ),
        (
            lambda cfg: cfg["generation"]["vllm_kwargs"].update(
                {"lora_dtype": "float16"}
            ),
            "does not match",
        ),
        (
            lambda cfg: cfg["automodel_cfg"]["lora_cfg"].update({"use_dora": True}),
            "use_dora=true",
        ),
        (
            lambda cfg: cfg["automodel_cfg"]["lora_cfg"].update(
                {"moe_rank_scaling": True}
            ),
            "moe_rank_scaling=true",
        ),
    ],
)
def test_native_lora_refit_rejects_unsupported_config(mutation, message) -> None:
    policy_config = _native_policy_config()
    mutation(policy_config)
    apply_lora_refit_overrides({"policy": policy_config}, entrypoint=EntryPoint.GRPO)

    config = GenerationTestConfig(policy=policy_config)
    with pytest.raises(ValueError, match=message):
        check_cross_section(config, entrypoint=EntryPoint.NONE)
        check_cross_section_support(config, entrypoint=EntryPoint.NONE)


def test_native_lora_refit_rejects_megatron_policy() -> None:
    policy_config = _native_policy_config()
    policy_config["automodel_cfg"] = {"enabled": False}
    policy_config["megatron_cfg"] = {
        "enabled": True,
        "peft": {"enabled": True, "dim": 16, "alpha": 64},
    }

    with pytest.raises(ValueError, match="Automodel"):
        check_cross_section_support(
            GenerationTestConfig(policy=policy_config), entrypoint=EntryPoint.NONE
        )
