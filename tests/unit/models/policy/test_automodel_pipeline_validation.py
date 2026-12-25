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

"""Driver-side validation of Automodel pipeline-parallel configs."""

from types import SimpleNamespace
from typing import Any

import pydantic
import pytest

from nemo_rl.algorithms.grpo import MasterConfig
from nemo_rl.config import EntryPoint
from nemo_rl.config.validation.incompatible_checks.policy import (
    check_policy as check_policy_settings,
)
from nemo_rl.config.validation.unsupported_checks.policy import check_policy
from nemo_rl.models.policy.draft_config import Eagle3DraftConfig
from nemo_rl.models.policy.utils import validate_automodel_pipeline_config


def _config(**automodel_overrides: Any) -> dict[str, Any]:
    automodel_cfg = {
        "enabled": True,
        "tensor_parallel_size": 1,
        "context_parallel_size": 1,
        "pipeline_parallel_size": 2,
        "pipeline": {"microbatches_per_step": 4},
        "defer_fsdp_grad_sync": False,
        "sequence_parallel": False,
        "cpu_offload": False,
        "lora_cfg": {"enabled": False},
    }
    automodel_cfg.update(automodel_overrides)
    return {
        "model_name": "tiny-model",
        "train_micro_batch_size": 2,
        "logprob_batch_size": 2,
        "automodel_cfg": automodel_cfg,
        "dynamic_batching": {"enabled": False},
        "sequence_packing": {"enabled": False},
        "generation": {"backend": "vllm", "colocated": {"enabled": True}},
    }


def _validate(config: dict[str, Any], *, is_vlm: bool = False, model_config=None):
    master = MasterConfig.model_construct(policy=config)
    check_policy_settings(master, entrypoint=EntryPoint.GRPO)
    check_policy(master, entrypoint=EntryPoint.GRPO)
    validate_automodel_pipeline_config(config, is_vlm=is_vlm, model_config=model_config)


def test_pp_size_one_needs_no_pipeline_block():
    config = _config(pipeline_parallel_size=1)
    del config["automodel_cfg"]["pipeline"]
    _validate(config)


def test_accepts_valid_config():
    _validate(_config(), model_config=SimpleNamespace(tie_word_embeddings=False))


def test_accepts_non_colocated_collective_generation():
    config = _config()
    config["generation"]["colocated"]["enabled"] = False
    _validate(config, model_config=SimpleNamespace(tie_word_embeddings=False))


@pytest.mark.parametrize("interval", [None, 0])
def test_pipeline_accepts_disabled_periodic_cache_clearing(interval):
    _validate(_config(clear_cache_every_n_steps=interval))


@pytest.mark.parametrize("interval", [1, 50])
def test_non_pipeline_accepts_periodic_cache_clearing(interval):
    _validate(_config(pipeline_parallel_size=1, clear_cache_every_n_steps=interval))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"pipeline_parallel_size": 0}, "must be >= 1"),
        ({"pipeline": None}, "pipeline.microbatches_per_step"),
        (
            {"pipeline": {"microbatches_per_step": 1}},
            "must be >= pipeline_parallel_size",
        ),
    ],
)
def test_rejects_invalid_pipeline_settings(overrides, message):
    with pytest.raises((ValueError, pydantic.ValidationError), match=message):
        _validate(_config(**overrides))


def test_pipeline_block_is_required():
    config = _config()
    del config["automodel_cfg"]["pipeline"]
    with pytest.raises(ValueError, match="pipeline.microbatches_per_step"):
        _validate(config)


def test_pipeline_block_rejects_unknown_keys():
    with pytest.raises(pydantic.ValidationError):
        _validate(
            _config(pipeline={"microbatches_per_step": 4, "pp_microbatch_size": 1})
        )


@pytest.mark.parametrize(
    "schedule_key", [{"pp_schedule": "interleaved_1f1b"}, {"layers_per_stage": 2}]
)
def test_pipeline_block_rejects_schedule_choices(schedule_key):
    """The schedule is always 1F1B, so schedule settings fail at startup."""
    with pytest.raises(pydantic.ValidationError, match="Extra inputs"):
        _validate(_config(pipeline={"microbatches_per_step": 4, **schedule_key}))


@pytest.mark.parametrize(
    "overrides", [{"expert_parallel_size": 8}, {"context_parallel_size": 2}]
)
def test_accepts_expert_and_context_parallelism(overrides):
    _validate(_config(**overrides))


def test_defer_fsdp_grad_sync_must_be_explicit():
    config = _config()
    del config["automodel_cfg"]["defer_fsdp_grad_sync"]
    with pytest.raises(ValueError, match="defer_fsdp_grad_sync"):
        _validate(config)


def test_logprob_batch_size_must_match_train_micro_batch_size():
    config = _config()
    config["logprob_batch_size"] = 4
    with pytest.raises(ValueError, match="logprob_batch_size"):
        _validate(config)


def test_reward_model_has_no_training_microbatch_size():
    reward_model = _config()
    del reward_model["train_micro_batch_size"]
    master = MasterConfig.model_construct(env={"reward_model": reward_model})

    check_policy_settings(master, entrypoint=EntryPoint.GRPO)


@pytest.mark.parametrize(
    ("mutate", "name"),
    [
        (
            lambda c: c["sequence_packing"].update(enabled=True),
            "sequence_packing.enabled",
        ),
        (
            lambda c: c["dynamic_batching"].update(enabled=True),
            "dynamic_batching",
        ),
        (
            lambda c: c["automodel_cfg"].update(sequence_parallel=True),
            "automodel_cfg.sequence_parallel",
        ),
        (lambda c: c["automodel_cfg"].update(cpu_offload=True), "cpu_offload"),
        (
            lambda c: c["automodel_cfg"].update(clear_cache_every_n_steps=1),
            "automodel_cfg.clear_cache_every_n_steps",
        ),
        (
            lambda c: c["automodel_cfg"]["lora_cfg"].update(enabled=True),
            "lora_cfg.enabled",
        ),
        (lambda c: c.update(draft=Eagle3DraftConfig(enabled=True)), "draft.enabled"),
        (lambda c: c.update(router_replay={"enabled": True}), "router_replay"),
        (
            lambda c: c.update(reward_model_cfg={"enabled": True}),
            "reward_model_cfg",
        ),
        (lambda c: c.update(quant_cfg="int4"), "quant_cfg"),
        (
            lambda c: c["generation"].update(refit_transport="nixl"),
            "refit_transport",
        ),
    ],
)
def test_rejects_unsupported_combinations(mutate, name):
    config = _config()
    mutate(config)
    with pytest.raises(ValueError, match="is not supported") as excinfo:
        check_policy(
            MasterConfig.model_construct(policy=config), entrypoint=EntryPoint.GRPO
        )
    assert name in str(excinfo.value)


def test_rejects_vlm():
    with pytest.raises(ValueError, match="multimodal"):
        _validate(_config(), is_vlm=True)


def test_rejects_tied_embeddings():
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        _validate(_config(), model_config=SimpleNamespace(tie_word_embeddings=True))
    # VLM-style configs keep the flag on the text config.
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        _validate(
            _config(),
            model_config=SimpleNamespace(
                text_config=SimpleNamespace(tie_word_embeddings=True)
            ),
        )


def test_rejects_mtp():
    with pytest.raises(
        ValueError, match="hf_config_overrides.num_nextn_predict_layers"
    ):
        _validate(_config(), model_config=SimpleNamespace(num_nextn_predict_layers=1))
    _validate(_config(), model_config=SimpleNamespace(num_nextn_predict_layers=0))


def test_rejects_qwen3_5_mtp():
    # Qwen3.5 has no num_nextn_predict_layers; Automodel falls back to mtp_num_hidden_layers.
    def qwen3_5(mtp_num_hidden_layers: int) -> SimpleNamespace:
        return SimpleNamespace(
            text_config=SimpleNamespace(mtp_num_hidden_layers=mtp_num_hidden_layers)
        )

    with pytest.raises(
        ValueError, match="hf_config_overrides.text_config.mtp_num_hidden_layers"
    ):
        _validate(_config(), model_config=qwen3_5(1))
    _validate(_config(), model_config=qwen3_5(0))
