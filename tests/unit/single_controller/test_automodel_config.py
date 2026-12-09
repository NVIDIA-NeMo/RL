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

"""Early guards for supported AutoModel single-controller configurations."""

from pathlib import Path
from typing import Any

import pytest
from omegaconf import OmegaConf

from nemo_rl.algorithms.ppo import PPOConfig
from nemo_rl.algorithms.single_controller_utils.config import (
    MasterConfig,
    _validate_automodel_single_controller_config,
    resolve_automodel_grpo_chunk_alignment,
    validate_automodel_dapo_layout,
    validate_single_controller_config,
)
from nemo_rl.utils.config import load_config, register_omegaconf_resolvers


@pytest.fixture
def config():
    register_omegaconf_resolvers()
    repo_root = Path(__file__).resolve().parents[3]
    raw = load_config(
        str(
            repo_root / "examples/configs/grpo_math_1B_automodel_single_controller.yaml"
        )
    )
    return OmegaConf.to_container(raw, resolve=True)


@pytest.mark.parametrize("lookahead", [0, 1, 2, 4])
@pytest.mark.parametrize("streaming", [False, True], ids=["full_batch", "streaming"])
def test_lookahead_supported(
    config: dict[str, Any], lookahead: int, streaming: bool
) -> None:
    prompts = config["grpo"]["num_prompts_per_step"]
    if streaming:
        config["async_rl"]["min_groups_for_streaming_train"] = 1
    config["async_rl"]["sampler"]["max_lookahead_versions"] = lookahead
    config["async_rl"]["max_inflight_prompts"] = (lookahead + 1) * prompts
    config["async_rl"]["max_buffered_rollouts"] = (lookahead + 1) * prompts
    config["loss_fn"]["use_importance_sampling_correction"] = True
    config["loss_fn"]["force_on_policy_ratio"] = False
    validate_single_controller_config(MasterConfig(**config))


@pytest.mark.parametrize(
    "path,value",
    [
        ("on_policy_distillation.enabled", True),
        ("token_capture.enabled", True),
        ("async_rl.sampler.name", "ready_first"),
        ("async_rl.min_groups_for_streaming_train", 0),
        ("async_rl.rollout_failure.max_skipped_prompts", 1),
        ("async_rl.rollout_failure.max_consecutive_dropped_prompts", 1),
        ("policy.generation.backend", "megatron"),
        ("policy.generation.colocated.enabled", True),
        ("policy.generation.vllm_cfg.async_engine", False),
        ("policy.sequence_packing.enabled", True),
        ("policy.dynamic_batching.enabled", True),
        ("policy.automodel_cfg.tensor_parallel_size", 2),
        ("policy.automodel_cfg.context_parallel_size", 2),
        ("policy.automodel_cfg.dp_replicate_size", 2),
        ("policy.automodel_cfg.cpu_offload", True),
        ("policy.automodel_cfg.custom_parallel_plan", "my.plan"),
        ("policy.automodel_cfg.sequence_parallel", True),
        ("policy.automodel_cfg.lora_cfg.enabled", True),
        ("policy.is_vlm", True),
        ("policy.tokenizer.use_processor", True),
        ("policy.draft.enabled", True),
        ("policy.quant_cfg", "fp8"),
        ("policy.precision", "float16"),
    ],
)
def test_unsupported(config, path, value):
    raw = OmegaConf.create(config)
    OmegaConf.update(raw, path, value, merge=False)
    with pytest.raises(ValueError, match=f"Unsupported: .*{path}"):
        _validate_automodel_single_controller_config(
            MasterConfig(**OmegaConf.to_container(raw, resolve=True))
        )


def test_ppo_unsupported(config):
    config.pop("grpo")
    config["ppo"] = PPOConfig()
    with pytest.raises(ValueError, match="Unsupported: ppo"):
        _validate_automodel_single_controller_config(MasterConfig(**config))


def test_disabled_opd_block_supported(config):
    config["on_policy_distillation"] = {"enabled": False}
    _validate_automodel_single_controller_config(MasterConfig(**config))


def test_megatron_unchanged(config):
    config["policy"]["automodel_cfg"]["enabled"] = False
    config["policy"]["sequence_packing"]["enabled"] = True
    _validate_automodel_single_controller_config(MasterConfig(**config))


@pytest.mark.parametrize(
    "prompts,generations,min_groups,error",
    [
        (8, 4, 1, None),
        (8, 4, 4, None),
        (6, 4, 4, "divisible by 4"),
        (8, 2, 4, "fills the entire step"),
        (8, 4, 6, "fills the entire step"),
    ],
)
def test_streaming_aligns_whole_prompt_groups(
    config: dict[str, Any],
    prompts: int,
    generations: int,
    min_groups: int,
    error: str | None,
) -> None:
    config["grpo"].update(
        num_prompts_per_step=prompts, num_generations_per_prompt=generations
    )
    config["policy"].update(train_micro_batch_size=1, logprob_batch_size=1)
    config["async_rl"]["min_groups_for_streaming_train"] = min_groups
    master = MasterConfig(**config)
    if error:
        with pytest.raises(ValueError, match=error):
            resolve_automodel_grpo_chunk_alignment(master, policy_dp=16)
    else:
        assert resolve_automodel_grpo_chunk_alignment(master, policy_dp=16) == 4


@pytest.mark.parametrize("option,value", [("positive_example_nll_weight", 0.1)])
def test_streaming_rejects_independent_loss_normalization(config, option, value):
    config["async_rl"]["min_groups_for_streaming_train"] = 1
    config["loss_fn"][option] = value
    with pytest.raises(ValueError, match=r"loss_fn\.positive_example_nll_weight"):
        _validate_automodel_single_controller_config(MasterConfig(**config))


@pytest.mark.parametrize("lookahead", [0, 1, 2])
@pytest.mark.parametrize("streaming", [False, True], ids=["full_batch", "streaming"])
def test_dapo_supported(
    config: dict[str, Any], lookahead: int, streaming: bool
) -> None:
    config["grpo"]["use_dynamic_sampling"] = True
    config["policy"].update(train_micro_batch_size=1, logprob_batch_size=1)
    prompts = config["grpo"]["num_prompts_per_step"]
    if streaming:
        config["async_rl"]["min_groups_for_streaming_train"] = 1
        config["async_rl"]["max_groups_for_streaming_train"] = 1
    config["async_rl"]["sampler"]["max_lookahead_versions"] = lookahead
    config["async_rl"]["max_inflight_prompts"] = (lookahead + 1) * prompts
    config["async_rl"]["max_buffered_rollouts"] = (lookahead + 1) * prompts
    config["loss_fn"].update(
        normalization="global_token_mean",
        ratio_clip_min=0.2,
        ratio_clip_max=0.28,
        use_importance_sampling_correction=True,
        force_on_policy_ratio=False,
    )
    master = MasterConfig(**config)
    validate_single_controller_config(master)
    validate_automodel_dapo_layout(master, policy_dp=2)
    assert resolve_automodel_grpo_chunk_alignment(master, policy_dp=2) == 1


@pytest.mark.parametrize("streaming", [False, True])
def test_dapo_rejects_independent_loss_normalization(
    config: dict[str, Any], streaming: bool
) -> None:
    config["grpo"]["use_dynamic_sampling"] = True
    config["loss_fn"]["positive_example_nll_weight"] = 0.1
    if streaming:
        config["async_rl"]["min_groups_for_streaming_train"] = 1
    with pytest.raises(ValueError, match=r"loss_fn\.positive_example_nll_weight"):
        _validate_automodel_single_controller_config(MasterConfig(**config))


@pytest.mark.parametrize("streaming", [False, True])
def test_dapo_dynamic_execution_requires_joint_qualification(
    config: dict[str, Any], streaming: bool
) -> None:
    config["grpo"]["use_dynamic_sampling"] = True
    if streaming:
        config["async_rl"]["min_groups_for_streaming_train"] = 1
    config["policy"]["dynamic_batching"]["enabled"] = True
    with pytest.raises(ValueError, match="policy.dynamic_batching.enabled"):
        _validate_automodel_single_controller_config(MasterConfig(**config))


def test_dapo_pipeline_parallelism_deferred(config: dict[str, Any]) -> None:
    config["grpo"]["use_dynamic_sampling"] = True
    config["policy"]["automodel_cfg"]["pipeline_parallel_size"] = 2
    with pytest.raises(ValueError, match="pipeline_parallel_size"):
        _validate_automodel_single_controller_config(MasterConfig(**config))


@pytest.mark.parametrize(
    "dynamic,dp,generations,train_mbs,logprob_mbs,aligned",
    [
        (False, 2, 4, 1, 1, True),
        (False, 2, 4, 2, 1, True),
        (False, 2, 4, 1, 3, False),
        (False, 2, 12, 2, 3, True),
        (False, 4, 2, 1, 1, False),
        (False, 2, 2, 1, 1, True),
        (True, 2, 2, 2, 3, True),
        (True, 4, 2, 1, 1, False),
    ],
)
def test_dapo_layout_aligns_every_group(
    config: dict[str, Any],
    dynamic: bool,
    dp: int,
    generations: int,
    train_mbs: int,
    logprob_mbs: int,
    aligned: bool,
) -> None:
    config["grpo"].update(
        use_dynamic_sampling=True,
        num_generations_per_prompt=generations,
        num_prompts_per_step=12,
    )
    config["policy"].update(
        train_global_batch_size=12 * generations,
        train_micro_batch_size=train_mbs,
        logprob_batch_size=logprob_mbs,
    )
    config["policy"]["dynamic_batching"]["enabled"] = dynamic
    master = MasterConfig(**config)
    if aligned:
        validate_automodel_dapo_layout(master, policy_dp=dp)
    else:
        with pytest.raises(ValueError, match="divisible by sample_multiple"):
            validate_automodel_dapo_layout(master, policy_dp=dp)


@pytest.mark.parametrize("automodel,dapo", [(False, True), (True, False)])
def test_dapo_layout_does_not_restrict_other_runs(
    config: dict[str, Any], automodel: bool, dapo: bool
) -> None:
    config["policy"]["automodel_cfg"]["enabled"] = automodel
    config["grpo"]["use_dynamic_sampling"] = dapo
    validate_automodel_dapo_layout(MasterConfig(**config), policy_dp=128)
