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

"""Driver-side validation of policy.automodel_cfg.reuse_logits_storage."""

from types import SimpleNamespace
from typing import Any

import pytest

from nemo_rl.algorithms.grpo import MasterConfig
from nemo_rl.config import EntryPoint
from nemo_rl.config.validation.incompatible_checks.policy import (
    check_policy as check_policy_settings,
)
from nemo_rl.config.validation.unsupported_checks.policy import check_policy


def _config(reuse: bool = True) -> dict[str, Any]:
    return {
        "model_name": "tiny-model",
        "logprob_chunk_size": 512,
        "automodel_cfg": {
            "enabled": True,
            "tensor_parallel_size": 1,
            "context_parallel_size": 1,
            "pipeline_parallel_size": 1,
            "sequence_parallel": False,
            "cpu_offload": False,
            "reuse_logits_storage": reuse,
        },
        "dynamic_batching": {"enabled": False},
        "sequence_packing": {"enabled": False},
        "generation": {
            "backend": "vllm",
            "top_k": None,
            "top_p": 1.0,
            "colocated": {"enabled": True},
        },
    }


def _validate(
    config: dict[str, Any], entrypoint: EntryPoint = EntryPoint.GRPO, **sections: Any
) -> None:
    master = MasterConfig.model_construct(policy=config, **sections)
    check_policy_settings(master, entrypoint=entrypoint)
    check_policy(master, entrypoint=entrypoint)


def test_accepts_chunked_unfiltered_logprobs():
    _validate(_config())


@pytest.mark.parametrize("chunk_size", [None, 0], ids=["unset", "zero"])
def test_requires_a_positive_logprob_chunk_size(chunk_size):
    config = _config()
    config["logprob_chunk_size"] = chunk_size
    with pytest.raises(ValueError, match="reuse_logits_storage=true requires"):
        _validate(config)


@pytest.mark.parametrize(
    "filters",
    [{"top_k": 10}, {"top_p": 0.9}],
    ids=["top-k", "top-p"],
)
def test_rejects_training_top_k_top_p_filtering(filters):
    config = _config()
    config["generation"].update(filters)
    with pytest.raises(ValueError, match="top-k/top-p filtering"):
        _validate(config)


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("automodel_cfg", "tensor_parallel_size", 2),
        ("automodel_cfg", "context_parallel_size", 2),
        ("sequence_packing", "enabled", True),
    ],
    ids=["tp", "cp", "packing"],
)
def test_rejects_layouts_without_the_chunked_local_logprob(section, key, value):
    config = _config()
    config[section][key] = value
    with pytest.raises(ValueError, match="reuse_logits_storage"):
        _validate(config)


def test_rejects_single_controller_score_centering():
    with pytest.raises(ValueError, match="score_centering"):
        _validate(
            _config(),
            EntryPoint.SINGLE_CONTROLLER,
            loss_fn=SimpleNamespace(score_centering=True),
        )


@pytest.mark.parametrize(
    "entrypoint",
    [EntryPoint.RM, EntryPoint.DISTILLATION, EntryPoint.XTOKEN_OFF_POLICY_DISTILLATION],
)
def test_rejects_losses_without_logprobs(entrypoint):
    with pytest.raises(ValueError, match="needs a log-prob training loss"):
        _validate(_config(), entrypoint)


def test_rejects_the_value_loss():
    value = _config()
    value["reward_model_cfg"] = {"enabled": True, "reward_model_type": "regression"}
    with pytest.raises(ValueError, match="value.automodel_cfg.reuse_logits_storage"):
        _validate(_config(reuse=False), EntryPoint.PPO, value=value)


def test_reuse_off_skips_its_checks():
    config = _config(reuse=False)
    config["logprob_chunk_size"] = None
    config["generation"]["top_k"] = 10
    config["automodel_cfg"]["tensor_parallel_size"] = 2
    _validate(config)
