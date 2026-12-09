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
    resolve_grpo_chunk_alignment,
    validate_automodel_dapo_layout,
    validate_automodel_grpo_chunk_alignment,
    validate_single_controller_config,
)
from nemo_rl.config import EntryPoint
from nemo_rl.config.validation.unsupported_checks import check_unsupported_feature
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
    master = MasterConfig(**config)
    check_unsupported_feature(master, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    validate_single_controller_config(master)


def test_full_batch_training_time_validation_supported(config: dict[str, Any]) -> None:
    config["grpo"].update(val_at_start=True, val_period=10, val_at_end=True)
    config["checkpointing"].update(enabled=True, metric_name="val:accuracy")
    master = MasterConfig(**config)
    check_unsupported_feature(master, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    validate_single_controller_config(master)


def test_gym_allows_async_engine_to_be_enabled_during_setup(config):
    config["env"]["should_use_nemo_gym"] = True
    config["policy"]["generation"]["vllm_cfg"]["async_engine"] = False
    check_unsupported_feature(
        MasterConfig(**config), entrypoint=EntryPoint.SINGLE_CONTROLLER
    )


@pytest.mark.parametrize(
    "path,value",
    [
        ("on_policy_distillation.enabled", True),
        ("token_capture.enabled", True),
        ("async_rl.sampler.name", "ready_first"),
        ("async_rl.rollout_failure.max_skipped_prompts", 1),
        ("async_rl.rollout_failure.max_consecutive_dropped_prompts", 1),
        ("policy.generation.backend", "megatron"),
        ("policy.generation.colocated.enabled", True),
        ("policy.generation.vllm_cfg.async_engine", False),
        ("policy.sequence_packing.enabled", True),
        ("policy.automodel_cfg.tensor_parallel_size", 2),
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
    master = MasterConfig(**OmegaConf.to_container(raw, resolve=True))
    with pytest.raises(ValueError, match=path):
        check_unsupported_feature(master, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_invalid_streaming_minimum(config):
    config["async_rl"]["min_groups_for_streaming_train"] = 0
    with pytest.raises(ValueError, match="async_rl.min_groups_for_streaming_train"):
        validate_single_controller_config(MasterConfig(**config))


def test_ppo_unsupported(config):
    config.pop("grpo")
    config["ppo"] = PPOConfig()
    with pytest.raises(ValueError, match="ppo.*SingleController"):
        check_unsupported_feature(
            MasterConfig(**config), entrypoint=EntryPoint.SINGLE_CONTROLLER
        )


def test_disabled_opd_block_supported(config):
    config["on_policy_distillation"] = {"enabled": False}
    check_unsupported_feature(
        MasterConfig(**config), entrypoint=EntryPoint.SINGLE_CONTROLLER
    )


def test_sglang_disaggregated_supported_and_colocated_rejected(
    config: dict[str, Any],
) -> None:
    generation = config["policy"]["generation"]
    generation["backend"] = "sglang"
    del generation["vllm_cfg"]
    master = MasterConfig(**config)
    check_unsupported_feature(master, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    validate_single_controller_config(master)

    generation["colocated"]["enabled"] = True
    with pytest.raises(ValueError, match=r"policy\.generation\.colocated\.enabled"):
        check_unsupported_feature(
            MasterConfig(**config), entrypoint=EntryPoint.SINGLE_CONTROLLER
        )


def test_router_replay_requires_vllm(config: dict[str, Any]) -> None:
    config["policy"]["router_replay"] = {"enabled": True}
    check_unsupported_feature(
        MasterConfig(**config), entrypoint=EntryPoint.SINGLE_CONTROLLER
    )

    config["policy"]["generation"]["backend"] = "sglang"
    with pytest.raises(
        ValueError, match=r"policy\.router_replay\.enabled with non-vLLM generation"
    ):
        check_unsupported_feature(
            MasterConfig(**config), entrypoint=EntryPoint.SINGLE_CONTROLLER
        )

    config["policy"]["router_replay"]["enabled"] = False
    check_unsupported_feature(
        MasterConfig(**config), entrypoint=EntryPoint.SINGLE_CONTROLLER
    )


def test_megatron_unchanged(config):
    config["policy"]["automodel_cfg"]["enabled"] = False
    config["policy"]["megatron_cfg"]["enabled"] = True
    config["policy"]["sequence_packing"]["enabled"] = True
    check_unsupported_feature(
        MasterConfig(**config), entrypoint=EntryPoint.SINGLE_CONTROLLER
    )


@pytest.mark.parametrize("streaming", [False, True], ids=["full_batch", "streaming"])
@pytest.mark.parametrize("context_parallel_size", [1, 2], ids=["cp1", "cp2"])
def test_dynamic_batching_supported(config, streaming, context_parallel_size):
    alignment = 64 * context_parallel_size
    config["policy"]["automodel_cfg"]["context_parallel_size"] = context_parallel_size
    config["policy"]["make_sequence_length_divisible_by"] = alignment
    config["policy"]["dynamic_batching"].update(
        enabled=True,
        train_mb_tokens=1024,
        logprob_mb_tokens=2048,
        sequence_length_round=alignment,
    )
    if streaming:
        config["async_rl"].update(
            min_groups_for_streaming_train=1, max_groups_for_streaming_train=1
        )
    master = MasterConfig(**config)
    check_unsupported_feature(master, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    validate_single_controller_config(master)


@pytest.mark.parametrize(
    "path,value,error",
    [
        ("policy.dynamic_batching.sequence_length_round", 0, "sequence_length_round"),
        ("policy.make_sequence_length_divisible_by", 3, "divisible"),
        ("policy.make_sequence_length_divisible_by", 128, "divisible"),
        ("policy.dynamic_batching.train_mb_tokens", 1, "train_mb_tokens"),
        ("policy.dynamic_batching.logprob_mb_tokens", 1, "logprob_mb_tokens"),
        ("policy.max_total_sequence_length", 1025, "padded"),
        ("policy.sequence_packing.enabled", True, "sequence_packing"),
        ("grpo.use_dynamic_sampling", True, "use_dynamic_sampling"),
    ],
)
def test_dynamic_unsupported_combinations(config, path, value, error):
    config["policy"]["dynamic_batching"].update(
        enabled=True,
        train_mb_tokens=1024,
        logprob_mb_tokens=2048,
        sequence_length_round=64,
    )
    raw = OmegaConf.create(config)
    OmegaConf.update(raw, path, value, merge=False)
    master = MasterConfig(**OmegaConf.to_container(raw, resolve=True))
    with pytest.raises(ValueError, match=error):
        check_unsupported_feature(master, entrypoint=EntryPoint.SINGLE_CONTROLLER)
        validate_single_controller_config(master)


@pytest.mark.parametrize("logprob_budget", [None, 1])
def test_dynamic_skips_unused_logprob_budget(
    config: dict[str, Any], logprob_budget: int | None
) -> None:
    config["loss_fn"].update(force_on_policy_ratio=True, reference_policy_kl_penalty=0)
    config["grpo"]["seq_logprob_error_threshold"] = None
    dynamic = config["policy"]["dynamic_batching"]
    dynamic.update(enabled=True, train_mb_tokens=1024, sequence_length_round=64)
    if logprob_budget is None:
        dynamic.pop("logprob_mb_tokens", None)
    else:
        dynamic["logprob_mb_tokens"] = logprob_budget
    validate_single_controller_config(MasterConfig(**config))
    dynamic["train_mb_tokens"] = 1
    with pytest.raises(ValueError, match="train_mb_tokens"):
        validate_single_controller_config(MasterConfig(**config))


@pytest.mark.parametrize("reference_only", [False, True], ids=["policy", "reference"])
def test_dynamic_requires_logprob_budget_for_either_pass(
    config: dict[str, Any], reference_only: bool
) -> None:
    config["loss_fn"].update(
        force_on_policy_ratio=reference_only,
        reference_policy_kl_penalty=0.01 if reference_only else 0,
    )
    config["grpo"].update(
        seq_logprob_error_threshold=None,
        skip_reference_policy_logprobs_calculation=False,
    )
    dynamic = config["policy"]["dynamic_batching"]
    dynamic.update(enabled=True, train_mb_tokens=1024, sequence_length_round=64)
    dynamic.pop("logprob_mb_tokens", None)
    with pytest.raises(ValueError, match="logprob_mb_tokens"):
        validate_single_controller_config(MasterConfig(**config))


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
            resolve_grpo_chunk_alignment(master, policy_dp=16)
            validate_automodel_grpo_chunk_alignment(master, policy_dp=16)
    else:
        assert resolve_grpo_chunk_alignment(master, policy_dp=16) == 4
        validate_automodel_grpo_chunk_alignment(master, policy_dp=16)


@pytest.mark.parametrize("streaming", [False, True], ids=["full_batch", "streaming"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_automodel_sc_rejects_positive_example_nll(
    config: dict[str, Any], streaming: bool, dynamic: bool
) -> None:
    config["policy"]["dynamic_batching"]["enabled"] = dynamic
    if streaming:
        config["async_rl"]["min_groups_for_streaming_train"] = 1
    config["loss_fn"]["positive_example_nll_weight"] = 0.1
    with pytest.raises(ValueError, match=r"loss_fn\.positive_example_nll_weight"):
        check_unsupported_feature(
            MasterConfig(**config), entrypoint=EntryPoint.SINGLE_CONTROLLER
        )


@pytest.mark.parametrize("streaming", [False, True], ids=["full_batch", "streaming"])
@pytest.mark.parametrize("is_replay_enabled", [False, True])
def test_context_parallel_supported(
    config: dict[str, Any], streaming: bool, is_replay_enabled: bool
) -> None:
    config["policy"]["automodel_cfg"]["context_parallel_size"] = 2
    config["policy"]["router_replay"] = {"enabled": is_replay_enabled}
    if streaming:
        config["async_rl"]["min_groups_for_streaming_train"] = 1
    master = MasterConfig(**config)
    check_unsupported_feature(master, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    validate_single_controller_config(master)


@pytest.mark.parametrize(
    "is_replay_enabled,prefix_caching,error",
    [
        (True, False, "enable_prefix_caching=false"),
        (True, None, None),
        (False, False, None),
    ],
)
def test_router_replay_requires_prefix_caching(
    config: dict[str, Any],
    is_replay_enabled: bool,
    prefix_caching: bool | None,
    error: str | None,
) -> None:
    config["policy"]["router_replay"] = {"enabled": is_replay_enabled}
    config["policy"]["generation"]["vllm_cfg"]["enable_prefix_caching"] = prefix_caching
    master = MasterConfig(**config)
    if error:
        with pytest.raises(ValueError, match=error):
            check_unsupported_feature(master, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    else:
        check_unsupported_feature(master, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize("cp_size", [1, 2])
def test_pipeline_parallel_full_batch_supported_and_streaming_rejected(
    config: dict[str, Any], cp_size: int
) -> None:
    config["policy"]["automodel_cfg"]["context_parallel_size"] = cp_size
    config["policy"]["automodel_cfg"]["pipeline_parallel_size"] = 2
    config["policy"]["automodel_cfg"]["defer_fsdp_grad_sync"] = False
    config["policy"]["automodel_cfg"]["pipeline"] = {"microbatches_per_step": 2}
    master = MasterConfig(**config)
    check_unsupported_feature(master, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    validate_single_controller_config(master)

    config["async_rl"]["min_groups_for_streaming_train"] = 1
    with pytest.raises(ValueError, match=r"async_rl\.min_groups_for_streaming_train"):
        check_unsupported_feature(
            MasterConfig(**config), entrypoint=EntryPoint.SINGLE_CONTROLLER
        )


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (
            lambda c: c["policy"]["automodel_cfg"].update(pipeline_parallel_size=0),
            r"pipeline_parallel_size must be >= 1",
        ),
        (
            lambda c: c["policy"]["automodel_cfg"].pop("pipeline"),
            r"pipeline\.microbatches_per_step",
        ),
        (
            lambda c: c["policy"]["automodel_cfg"].update(
                pipeline={"microbatches_per_step": 1}
            ),
            r"microbatches_per_step=1 must be >= pipeline_parallel_size=2",
        ),
        (
            lambda c: c["policy"]["automodel_cfg"].pop("defer_fsdp_grad_sync"),
            r"defer_fsdp_grad_sync",
        ),
        (
            lambda c: c["policy"].update(logprob_batch_size=8),
            r"logprob_batch_size",
        ),
        (
            lambda c: c["policy"]["automodel_cfg"].update(clear_cache_every_n_steps=1),
            r"clear_cache_every_n_steps",
        ),
        (
            lambda c: c["policy"].update(router_replay={"enabled": True}),
            r"router_replay\.enabled",
        ),
        (
            lambda c: c["policy"]["generation"].update(
                refit_transport="checkpoint_engine"
            ),
            r"generation\.refit_transport",
        ),
    ],
)
def test_pipeline_parallel_preallocation_checks(config, mutate, match):
    config["policy"]["automodel_cfg"]["pipeline_parallel_size"] = 2
    config["policy"]["automodel_cfg"]["defer_fsdp_grad_sync"] = False
    config["policy"]["automodel_cfg"]["pipeline"] = {"microbatches_per_step": 2}
    mutate(config)
    master = MasterConfig(**config)
    with pytest.raises(ValueError, match=match):
        check_unsupported_feature(master, entrypoint=EntryPoint.SINGLE_CONTROLLER)
        validate_single_controller_config(master)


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
    check_unsupported_feature(master, entrypoint=EntryPoint.SINGLE_CONTROLLER)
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
        check_unsupported_feature(
            MasterConfig(**config), entrypoint=EntryPoint.SINGLE_CONTROLLER
        )


@pytest.mark.parametrize("streaming", [False, True])
def test_dapo_dynamic_execution_requires_joint_qualification(
    config: dict[str, Any], streaming: bool
) -> None:
    config["grpo"]["use_dynamic_sampling"] = True
    if streaming:
        config["async_rl"]["min_groups_for_streaming_train"] = 1
    config["policy"]["dynamic_batching"]["enabled"] = True
    with pytest.raises(ValueError, match="policy.dynamic_batching.enabled"):
        check_unsupported_feature(
            MasterConfig(**config), entrypoint=EntryPoint.SINGLE_CONTROLLER
        )


def test_dapo_pipeline_parallelism_deferred(config: dict[str, Any]) -> None:
    config["grpo"]["use_dynamic_sampling"] = True
    config["policy"]["automodel_cfg"]["pipeline_parallel_size"] = 2
    with pytest.raises(ValueError, match="pipeline_parallel_size"):
        check_unsupported_feature(
            MasterConfig(**config), entrypoint=EntryPoint.SINGLE_CONTROLLER
        )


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
