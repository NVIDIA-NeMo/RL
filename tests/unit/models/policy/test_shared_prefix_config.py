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
"""Tests of ``policy.sequence_packing.share_prefixes``: its checks and its halo."""

import copy
import re
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest
from omegaconf import OmegaConf

from nemo_rl.algorithms.opd import (
    NonColocatedTeachersConfig,
    OnPolicyDistillationConfig,
    OnPolicyDistillationFullConfig,
)
from nemo_rl.algorithms.single_controller_utils.config import (
    ForestConfig,
    MasterConfig,
    TokenCaptureConfig,
)
from nemo_rl.config import EntryPoint
from nemo_rl.config.validation.unsupported_checks import check_unsupported_feature
from nemo_rl.models.policy.draft_config import Eagle3DraftConfig
from nemo_rl.models.policy.shared_prefix import (
    validate_shared_prefix_config,
    validate_shared_prefix_model,
)
from nemo_rl.utils.config import load_config, register_omegaconf_resolvers
from tests.unit.models.policy.test_policy_validation import (
    construct_policy_with_mocks,
    create_megatron_config,
)

_ABSENT = object()
_OPTION = "policy.sequence_packing.share_prefixes"
_RECIPE = (
    "examples/configs/recipes/llm/"
    "grpo-nano-v2-12b-1n8g-megatron-single-controller-token_capture-shared-prefix.yaml"
)


def _prerequisites_config(
    policy_changes: dict[str, Any] | None = None,
    *,
    token_capture: TokenCaptureConfig | None = None,
) -> MasterConfig:
    """Build the parts of a single-controller config that the prerequisite check reads.

    Without arguments the config has every prerequisite of the option.
    ``policy_changes`` maps a dotted policy key to its value, or to ``_ABSENT`` to
    remove the key.
    """
    policy_config: dict[str, Any] = {
        "sequence_packing": {"enabled": True, "share_prefixes": True},
        "megatron_cfg": {"enabled": True},
    }
    for dotted_key, new_value in (policy_changes or {}).items():
        *parents, key = dotted_key.split(".")
        block = policy_config
        for parent in parents:
            block = block[parent]
        if new_value is _ABSENT:
            del block[key]
        else:
            block[key] = new_value
    return MasterConfig.model_construct(
        policy=policy_config,
        token_capture=(
            TokenCaptureConfig(enabled=True) if token_capture is None else token_capture
        ),
    )


# The rows follow the rules of validate_shared_prefix_config, in the order of its code.
_MISSING_PREREQUISITE: dict[str, tuple[MasterConfig, str]] = {
    "sequence_packing.enabled": (
        _prerequisites_config({"sequence_packing.enabled": False}),
        "requires policy.sequence_packing.enabled=true.",
    ),
    "megatron_cfg.enabled": (
        _prerequisites_config({"megatron_cfg.enabled": False}),
        "requires policy.megatron_cfg.enabled=true.",
    ),
    "no megatron_cfg block": (
        _prerequisites_config({"megatron_cfg": _ABSENT}),
        "requires policy.megatron_cfg.enabled=true.",
    ),
    "token_capture.enabled": (
        _prerequisites_config(token_capture=TokenCaptureConfig(enabled=False)),
        "requires token_capture.enabled=true:",
    ),
}


@pytest.mark.parametrize(
    ("master_config", "message"),
    _MISSING_PREREQUISITE.values(),
    ids=_MISSING_PREREQUISITE,
)
def test_prerequisite_check_rejects(master_config: MasterConfig, message: str) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        validate_shared_prefix_config(master_config)


_PREREQUISITES_MET: dict[str, MasterConfig] = {
    "base config": _prerequisites_config(),
    # With the option off the check reads no other setting.
    "option off: no sequence_packing block": MasterConfig.model_construct(policy={}),
    "option off: key absent": MasterConfig.model_construct(
        policy={"sequence_packing": {"enabled": True}}
    ),
    "option off: key false": MasterConfig.model_construct(
        policy={"sequence_packing": {"enabled": True, "share_prefixes": False}}
    ),
}


@pytest.mark.parametrize(
    "master_config", _PREREQUISITES_MET.values(), ids=_PREREQUISITES_MET
)
def test_prerequisite_check_accepts(master_config: MasterConfig) -> None:
    validate_shared_prefix_config(master_config)


@pytest.fixture
def recipe() -> MasterConfig:
    """The shipped shared-prefix recipe, validated: it runs with the option on."""
    register_omegaconf_resolvers()
    repo_root = Path(__file__).resolve().parents[4]
    raw = OmegaConf.to_container(load_config(str(repo_root / _RECIPE)), resolve=True)
    return MasterConfig(**raw)


def _change(master_config: MasterConfig, changes: dict[str, Any]) -> MasterConfig:
    """Set dotted keys on the validated config. The new values skip validation."""
    for dotted_key, new_value in changes.items():
        *parents, key = dotted_key.split(".")
        block: Any = master_config
        for parent in parents:
            block = block[parent] if isinstance(block, dict) else getattr(block, parent)
        if isinstance(block, dict):
            block[key] = new_value
        else:
            setattr(block, key, new_value)
    return master_config


# One row per setting of the `# share prefixes` block of check_single_controller, in the
# order of its code: the changes to the recipe, then the name the error gives the setting.
_UNSUPPORTED: dict[str, tuple[dict[str, Any], str]] = {
    "is_vlm": ({"policy.is_vlm": True}, "policy.is_vlm"),
    "router_replay": (
        {"policy.router_replay": {"enabled": True}},
        "policy.router_replay.enabled",
    ),
    "on_policy_distillation.full": (
        {
            "on_policy_distillation": OnPolicyDistillationConfig(
                enabled=True,
                full=OnPolicyDistillationFullConfig(enabled=True),
                # An earlier rule of check_single_controller refuses distillation
                # without non-colocated teachers.
                non_colocated_teachers=NonColocatedTeachersConfig(enabled=True),
            )
        },
        "on_policy_distillation.full.enabled",
    ),
    "draft": (
        {"policy.draft": Eagle3DraftConfig(enabled=True)},
        "policy.draft.enabled",
    ),
    "quant_cfg": (
        {"policy.quant_cfg": "examples/modelopt/quant_configs/nvfp4_experts.yaml"},
        "policy.quant_cfg",
    ),
    "score_centering": ({"loss_fn.score_centering": True}, "loss_fn.score_centering"),
    "seq_logprob_error_in_loss": (
        {"loss_fn.seq_logprob_error_in_loss": True},
        "loss_fn.seq_logprob_error_in_loss",
    ),
    "positive_example_nll_weight": (
        {"loss_fn.positive_example_nll_weight": 0.1},
        "loss_fn.positive_example_nll_weight",
    ),
    "zero_train_gen_mismatch": (
        {"policy.megatron_cfg.zero_train_gen_mismatch": True},
        "policy.megatron_cfg.zero_train_gen_mismatch",
    ),
    "batch_invariant_mode": (
        {"policy.megatron_cfg.batch_invariant_mode": True},
        "policy.megatron_cfg.batch_invariant_mode",
    ),
    "global_aux_loss": (
        {
            "policy.megatron_cfg.moe_router_load_balancing_type": [
                "seq_aux_loss",
                "global_aux_loss",
            ]
        },
        "global_aux_loss in policy.megatron_cfg.moe_router_load_balancing_type",
    ),
    "peft": (
        {
            "policy.megatron_cfg.peft": {"enabled": True},
            # The common checks run before the checks of the single controller.
            # They refuse native LoRA refit for a policy with Megatron LoRA.
            "policy.generation.lora_refit_mode": "merged",
        },
        "policy.megatron_cfg.peft.enabled",
    ),
    "pipeline_model_parallel_size": (
        {"policy.megatron_cfg.pipeline_model_parallel_size": 2},
        "policy.megatron_cfg.pipeline_model_parallel_size > 1",
    ),
    "flex dispatcher with the hybridep backend": (
        {
            "policy.megatron_cfg.moe_token_dispatcher_type": "flex",
            "policy.megatron_cfg.moe_flex_dispatcher_backend": "hybridep",
        },
        "hybridep flex dispatch",
    ),
}


@pytest.mark.parametrize(
    ("changes", "setting"), _UNSUPPORTED.values(), ids=_UNSUPPORTED
)
def test_startup_check_rejects(
    recipe: MasterConfig, changes: dict[str, Any], setting: str
) -> None:
    message = f"Currently, {setting} is not supported when using {_OPTION}."
    with pytest.raises(ValueError, match=re.escape(message)):
        check_unsupported_feature(
            _change(recipe, changes), entrypoint=EntryPoint.SINGLE_CONTROLLER
        )


def test_startup_check_names_every_unsupported_setting(recipe: MasterConfig) -> None:
    changes = {"policy.is_vlm": True, "loss_fn.positive_example_nll_weight": 0.1}
    message = (
        "policy.is_vlm, loss_fn.positive_example_nll_weight is not supported when "
        f"using {_OPTION}."
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        check_unsupported_feature(
            _change(recipe, changes), entrypoint=EntryPoint.SINGLE_CONTROLLER
        )


def _value_block(recipe: MasterConfig, *, share_prefixes: bool) -> dict[str, Any]:
    """A value block that the other startup checks accept: the policy block of the recipe."""
    value = copy.deepcopy(recipe.policy)
    value["sequence_packing"]["share_prefixes"] = share_prefixes
    return value


def test_startup_check_rejects_fused_linear_logprobs(recipe: MasterConfig) -> None:
    """The option has no rule of its own: the rules of the fused path reject it."""
    changes = {"policy.megatron_cfg.use_fused_linear_logprobs": True}
    with pytest.raises(ValueError, match="fused linear logprobs"):
        check_unsupported_feature(
            _change(recipe, changes), entrypoint=EntryPoint.SINGLE_CONTROLLER
        )


@pytest.mark.parametrize("policy_option", [False, True], ids=["off", "on"])
def test_startup_check_rejects_the_key_on_the_value_model(
    recipe: MasterConfig, policy_option: bool
) -> None:
    changes = {
        "value": _value_block(recipe, share_prefixes=True),
        "policy.sequence_packing.share_prefixes": policy_option,
    }
    message = "value.sequence_packing.share_prefixes is not supported"
    with pytest.raises(ValueError, match=re.escape(message)):
        check_unsupported_feature(
            _change(recipe, changes), entrypoint=EntryPoint.SINGLE_CONTROLLER
        )


def test_startup_check_accepts_a_value_model_with_the_key_false(
    recipe: MasterConfig,
) -> None:
    changes = {"value": _value_block(recipe, share_prefixes=False)}
    check_unsupported_feature(
        _change(recipe, changes), entrypoint=EntryPoint.SINGLE_CONTROLLER
    )


# The startup check accepts each of these. A comment names the test that runs a setting
# with the option; the other rows pin the condition of a rule.
_SUPPORTED: dict[str, dict[str, Any]] = {
    # tests/unit/data/packing/test_shared_prefix_packing.py
    "max_sequences_per_bin": {"policy.sequence_packing.max_sequences_per_bin": 2},
    # tests/unit/models/megatron/test_shared_prefix_parity.py
    "top_k": {
        "policy.generation.top_k": 32,
        "policy.generation.val_top_k": 32,
        "policy.generation.top_p": 1.0,
        "policy.generation.val_top_p": 1.0,
    },
    # tests/unit/models/megatron/test_shared_prefix_parity.py
    "forest_training": {"token_capture.forest": ForestConfig(enabled=True)},
    # The dispatcher rule needs the flex dispatcher and the hybridep backend.
    "flex dispatcher with the deepep backend": {
        "policy.megatron_cfg.moe_token_dispatcher_type": "flex",
        "policy.megatron_cfg.moe_flex_dispatcher_backend": "deepep",
    },
    "flex dispatcher without a backend key": {
        "policy.megatron_cfg.moe_token_dispatcher_type": "flex",
    },
    "hybridep backend without the flex dispatcher": {
        "policy.megatron_cfg.moe_token_dispatcher_type": "alltoall",
        "policy.megatron_cfg.moe_flex_dispatcher_backend": "hybridep",
    },
    "option off: an unsupported setting": {
        "policy.sequence_packing.share_prefixes": False,
        "loss_fn.positive_example_nll_weight": 0.1,
    },
}


@pytest.mark.parametrize("changes", _SUPPORTED.values(), ids=_SUPPORTED)
def test_startup_check_accepts(recipe: MasterConfig, changes: dict[str, Any]) -> None:
    check_unsupported_feature(
        _change(recipe, changes), entrypoint=EntryPoint.SINGLE_CONTROLLER
    )


_MTP_FIX = "Set policy.megatron_cfg.mtp_num_layers="


# The megatron_cfg keys of the policy; of the built model: its MTP layers, whether it
# slices its own inputs and whether it is hybrid; the error with its message, or None.
@pytest.mark.parametrize(
    ("megatron_cfg", "layers", "slices", "hybrid", "error", "message"),
    [
        ({}, None, False, True, None, ""),
        ({}, 0, False, True, None, ""),
        ({"mtp_num_layers": 0}, None, False, True, None, ""),
        ({"mtp_num_layers": 2}, 2, False, True, None, ""),
        ({}, 0, True, True, NotImplementedError, "slices its own inputs"),
        ({}, 0, False, False, NotImplementedError, "HybridModelProvider"),
        ({}, 1, False, True, ValueError, f"{_MTP_FIX}1."),
        ({"mtp_num_layers": 2}, 1, False, True, ValueError, f"{_MTP_FIX}1."),
        ({"mtp_num_layers": 1}, None, False, True, ValueError, f"{_MTP_FIX}0."),
    ],
    ids=[
        "both unset",
        "key unset",
        "model unset",
        "two MTP layers",
        "model slices its own inputs",
        "model is not hybrid",
        "layers from the checkpoint",
        "fewer than configured",
        "none in the model",
    ],
)
def test_model_check(
    megatron_cfg: dict[str, Any],
    layers: int | None,
    slices: bool,
    hybrid: bool,
    error: type[Exception] | None,
    message: str,
) -> None:
    outcome = pytest.raises(error, match=re.escape(message)) if error else nullcontext()
    with outcome:
        validate_shared_prefix_model(
            {"megatron_cfg": {"enabled": True, **megatron_cfg}},
            model_mtp_num_layers=layers,
            model_slices_inputs=slices,
            model_is_hybrid=hybrid,
        )


@pytest.mark.parametrize(
    "share_prefixes, megatron_cfg, halo",
    [
        (False, {"mtp_num_layers": 2}, None),
        (True, {}, 1),
        (True, {"mtp_num_layers": None}, 1),
        (True, {"mtp_num_layers": 2}, 3),
    ],
    ids=["option_off", "no_mtp_key", "mtp_null", "mtp_depth_2"],
)
def test_policy_passes_a_halo_of_mtp_depth_plus_one_with_the_option(
    share_prefixes: bool, megatron_cfg: dict[str, Any], halo: int | None
) -> None:
    config = create_megatron_config("test-model", tp=1)
    config["megatron_cfg"].update(megatron_cfg)
    config["dynamic_batching"]["enabled"] = False
    config["make_sequence_length_divisible_by"] = 1
    config["sequence_packing"] = {
        "enabled": True,
        "algorithm": "modified_first_fit_decreasing",
        "train_mb_tokens": 256,
        "logprob_mb_tokens": 256,
        "share_prefixes": share_prefixes,
    }

    policy = construct_policy_with_mocks(config)

    assert policy.sequence_packing_args.get("shared_prefix_halo") == halo
