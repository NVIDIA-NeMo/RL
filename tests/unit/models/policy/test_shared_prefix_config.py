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
"""Tests of the setup checks of ``policy.sequence_packing.share_prefixes``."""

import re
from typing import Any

import pytest

from nemo_rl.algorithms.loss import ClippedPGLossConfig
from nemo_rl.algorithms.opd import (
    OnPolicyDistillationConfig,
    OnPolicyDistillationFullConfig,
)
from nemo_rl.algorithms.single_controller_utils.config import (
    ForestConfig,
    MasterConfig,
    TokenCaptureConfig,
)
from nemo_rl.models.policy.draft_config import Eagle3DraftConfig
from nemo_rl.models.policy.shared_prefix import (
    validate_shared_prefix_config,
    validate_shared_prefix_model,
)

_ABSENT = object()
_VALUE_WITH_THE_KEY = {"sequence_packing": {"enabled": True, "share_prefixes": True}}
_VALUE_KEY_MESSAGE = "value.sequence_packing.share_prefixes is not supported"


def _master_config(
    policy_changes: dict[str, Any] | None = None,
    *,
    loss_fn: ClippedPGLossConfig | None = None,
    token_capture: TokenCaptureConfig | None = None,
    on_policy_distillation: OnPolicyDistillationConfig | None = None,
    value: dict[str, Any] | None = None,
) -> MasterConfig:
    """Build the parts of a single-controller config that the driver check reads.

    Without arguments the config meets every requirement of the option.
    ``policy_changes`` maps a dotted policy key to its value, or to ``_ABSENT`` to
    remove the key.
    """
    policy_config: dict[str, Any] = {
        "sequence_packing": {
            "enabled": True,
            "train_mb_tokens": 64,
            "logprob_mb_tokens": 64,
            "algorithm": "modified_first_fit_decreasing",
            "share_prefixes": True,
        },
        "megatron_cfg": {
            "enabled": True,
            "pipeline_model_parallel_size": 1,
            "moe_token_dispatcher_type": "alltoall",
            "moe_router_load_balancing_type": "aux_loss",
        },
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
        loss_fn=ClippedPGLossConfig() if loss_fn is None else loss_fn,
        token_capture=(
            TokenCaptureConfig(enabled=True) if token_capture is None else token_capture
        ),
        on_policy_distillation=on_policy_distillation,
        value=value,
    )


# The rows follow the rules of validate_shared_prefix_config, in the order of its code.
_REJECTED: dict[str, tuple[MasterConfig, str]] = {
    "value key": (_master_config(value=_VALUE_WITH_THE_KEY), _VALUE_KEY_MESSAGE),
    "value key, policy option off": (
        _master_config(
            {"sequence_packing.share_prefixes": False}, value=_VALUE_WITH_THE_KEY
        ),
        _VALUE_KEY_MESSAGE,
    ),
    "sequence_packing.enabled": (
        _master_config({"sequence_packing.enabled": False}),
        "requires policy.sequence_packing.enabled=true.",
    ),
    "megatron_cfg.enabled": (
        _master_config({"megatron_cfg.enabled": False}),
        "requires policy.megatron_cfg.enabled=true.",
    ),
    "no megatron_cfg block": (
        _master_config({"megatron_cfg": _ABSENT}),
        "requires policy.megatron_cfg.enabled=true.",
    ),
    "token_capture.enabled": (
        _master_config(token_capture=TokenCaptureConfig(enabled=False)),
        "requires token_capture.enabled=true:",
    ),
    "is_vlm": (_master_config({"is_vlm": True}), "requires policy.is_vlm=false."),
    "router_replay": (
        _master_config({"router_replay": {"enabled": True}}),
        "requires policy.router_replay.enabled=false.",
    ),
    "on_policy_distillation.full": (
        _master_config(
            on_policy_distillation=OnPolicyDistillationConfig(
                enabled=True, full=OnPolicyDistillationFullConfig(enabled=True)
            )
        ),
        "requires on_policy_distillation.full.enabled=false.",
    ),
    "zero_train_gen_mismatch": (
        _master_config({"megatron_cfg.zero_train_gen_mismatch": True}),
        "requires policy.megatron_cfg.zero_train_gen_mismatch=false.",
    ),
    "use_fused_linear_logprobs": (
        _master_config({"megatron_cfg.use_fused_linear_logprobs": True}),
        "requires policy.megatron_cfg.use_fused_linear_logprobs=false.",
    ),
    "batch_invariant_mode": (
        _master_config({"megatron_cfg.batch_invariant_mode": True}),
        "requires policy.megatron_cfg.batch_invariant_mode=false.",
    ),
    "global_aux_loss": (
        _master_config(
            {
                "megatron_cfg.moe_router_load_balancing_type": [
                    "seq_aux_loss",
                    "global_aux_loss",
                ]
            }
        ),
        "moe_router_load_balancing_type without global_aux_loss.",
    ),
    # use_fused_linear_logprobs above and the rows from here to pipeline_model_parallel_size
    # have not run on a model with the option.
    "peft": (
        _master_config({"megatron_cfg.peft": {"enabled": True}}),
        "requires policy.megatron_cfg.peft.enabled=false.",
    ),
    "draft": (
        _master_config({"draft": Eagle3DraftConfig(enabled=True)}),
        "requires policy.draft.enabled=false.",
    ),
    "quant_cfg": (
        _master_config(
            {"quant_cfg": "examples/modelopt/quant_configs/nvfp4_experts.yaml"}
        ),
        "requires policy.quant_cfg=null.",
    ),
    "score_centering": (
        _master_config(loss_fn=ClippedPGLossConfig(score_centering=True)),
        "requires loss_fn.score_centering=false.",
    ),
    "seq_logprob_error_in_loss": (
        _master_config(loss_fn=ClippedPGLossConfig(seq_logprob_error_in_loss=True)),
        "requires loss_fn.seq_logprob_error_in_loss=false.",
    ),
    "positive_example_nll_weight": (
        _master_config(loss_fn=ClippedPGLossConfig(positive_example_nll_weight=0.1)),
        "requires loss_fn.positive_example_nll_weight=0.",
    ),
    "pipeline_model_parallel_size": (
        _master_config({"megatron_cfg.pipeline_model_parallel_size": 2}),
        "requires policy.megatron_cfg.pipeline_model_parallel_size=1.",
    ),
    # Rejected until the wrong gradients of a HybridEP check are explained (design doc).
    "flex dispatcher with the hybridep backend": (
        _master_config(
            {
                "megatron_cfg.moe_token_dispatcher_type": "flex",
                "megatron_cfg.moe_flex_dispatcher_backend": "hybridep",
            }
        ),
        "requires policy.megatron_cfg.moe_token_dispatcher_type other than flex,",
    ),
}


@pytest.mark.parametrize(
    ("master_config", "message"), _REJECTED.values(), ids=_REJECTED
)
def test_driver_check_rejects(master_config: MasterConfig, message: str) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        validate_shared_prefix_config(master_config)


# Pins the condition of the dispatcher rule. It does not state that any of these
# settings ran with the option.
@pytest.mark.parametrize(
    "policy_changes",
    [
        {
            "megatron_cfg.moe_token_dispatcher_type": "flex",
            "megatron_cfg.moe_flex_dispatcher_backend": "deepep",
        },
        {"megatron_cfg.moe_token_dispatcher_type": "flex"},
        {"megatron_cfg.moe_flex_dispatcher_backend": "hybridep"},
    ],
    ids=[
        "flex dispatcher with the deepep backend",
        "flex dispatcher without a backend key",
        "hybridep backend without the flex dispatcher",
    ],
)
def test_dispatcher_rule_needs_the_flex_dispatcher_and_the_hybridep_backend(
    policy_changes: dict[str, Any],
) -> None:
    validate_shared_prefix_config(_master_config(policy_changes))


# Settings that the option runs with. A comment names the test that runs each.
_ACCEPTED: dict[str, MasterConfig] = {
    "base config": _master_config(),
    # tests/unit/data/packing/test_shared_prefix_packing.py
    "max_sequences_per_bin": _master_config(
        {"sequence_packing.max_sequences_per_bin": 2}
    ),
    # tests/unit/models/megatron/test_shared_prefix_logprob_oracle.py
    "top_k": _master_config({"generation": {"top_k": 32, "top_p": 1.0}}),
    # tests/unit/experience/test_forest_shared_prefix.py
    "forest_training": _master_config(
        token_capture=TokenCaptureConfig(
            enabled=True, forest=ForestConfig(enabled=True)
        )
    ),
}


@pytest.mark.parametrize("master_config", _ACCEPTED.values(), ids=_ACCEPTED)
def test_driver_check_accepts(master_config: MasterConfig) -> None:
    validate_shared_prefix_config(master_config)


@pytest.mark.parametrize(
    "policy_config",
    [
        {},
        {"sequence_packing": {"enabled": True}},
        {"sequence_packing": {"enabled": True, "share_prefixes": False}},
    ],
    ids=["no sequence_packing block", "key absent", "key false"],
)
def test_driver_check_reads_no_other_setting_when_the_option_is_off(
    policy_config: dict[str, Any],
) -> None:
    validate_shared_prefix_config(MasterConfig.model_construct(policy=policy_config))


@pytest.mark.parametrize(
    "value",
    [{}, {"sequence_packing": {"enabled": True, "share_prefixes": False}}],
    ids=["no sequence_packing block", "key false"],
)
def test_driver_check_accepts_a_value_model_without_the_key(
    value: dict[str, Any],
) -> None:
    validate_shared_prefix_config(_master_config(value=value))


def _check_model(
    megatron_cfg: dict[str, Any],
    *,
    mtp_num_layers: int | None = 0,
    slices_inputs: bool = False,
    is_hybrid: bool = True,
) -> None:
    """Run the worker check on a policy config and the facts of a built model."""
    validate_shared_prefix_model(
        {"megatron_cfg": {"enabled": True, **megatron_cfg}},
        model_mtp_num_layers=mtp_num_layers,
        model_slices_inputs=slices_inputs,
        model_is_hybrid=is_hybrid,
    )


@pytest.mark.parametrize(
    ("megatron_cfg", "mtp_num_layers"),
    [({}, None), ({}, 0), ({"mtp_num_layers": 0}, None), ({"mtp_num_layers": 2}, 2)],
    ids=["both unset", "key unset", "model unset", "two MTP layers"],
)
def test_model_check_accepts_a_hybrid_model_with_the_configured_mtp_layers(
    megatron_cfg: dict[str, Any], mtp_num_layers: int | None
) -> None:
    _check_model(megatron_cfg, mtp_num_layers=mtp_num_layers)


def test_model_check_rejects_a_model_that_slices_its_own_inputs() -> None:
    with pytest.raises(NotImplementedError, match="slices its own inputs"):
        _check_model({}, slices_inputs=True)


def test_model_check_rejects_a_model_that_is_not_hybrid() -> None:
    with pytest.raises(NotImplementedError, match="HybridModelProvider"):
        _check_model({}, is_hybrid=False)


@pytest.mark.parametrize(
    ("megatron_cfg", "mtp_num_layers", "fix"),
    [
        ({}, 1, "mtp_num_layers=1."),
        ({"mtp_num_layers": 2}, 1, "mtp_num_layers=1."),
        ({"mtp_num_layers": 1}, None, "mtp_num_layers=0."),
    ],
    ids=["layers from the checkpoint", "fewer than configured", "none in the model"],
)
def test_model_check_rejects_mtp_layers_that_differ_from_the_config(
    megatron_cfg: dict[str, Any], mtp_num_layers: int | None, fix: str
) -> None:
    message = f"Set policy.megatron_cfg.{fix}"
    with pytest.raises(ValueError, match=re.escape(message)):
        _check_model(megatron_cfg, mtp_num_layers=mtp_num_layers)
