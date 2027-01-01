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

"""Tests for the SingleController resiliency config blocks.

Two things are pinned here. First, every default is inert: a config that does not
mention these fields must behave exactly as it did before they existed. Second, the
combinations that would silently do nothing are rejected at load time rather than at
hour three of a run.
"""

import warnings
from contextlib import AbstractContextManager, nullcontext
from typing import Any, get_args

import pytest
from pydantic import ValidationError

from nemo_rl.algorithms.advantage_estimator import GRPOAdvantageEstimator
from nemo_rl.algorithms.async_utils.staleness_sampler import (
    CustomSamplerConfig,
    QueueRecycleSampler,
    QueueRecycleSamplerConfig,
    SamplerConfig,
    WeightFifoSamplerConfig,
)
from nemo_rl.algorithms.grpo import GRPOConfig
from nemo_rl.algorithms.loss import ClippedPGLossConfig
from nemo_rl.algorithms.opd import OnPolicyDistillationConfig
from nemo_rl.algorithms.ppo import PPOConfig
from nemo_rl.algorithms.single_controller_utils.config import (
    AsyncRLConfig,
    FleetHealthConfig,
    ForestConfig,
    GenerationRouterConfig,
    MasterConfig,
    RefitActorConfig,
    RolloutFailureConfig,
    RolloutRecoveryConfig,
    TokenCaptureConfig,
    validate_single_controller_config,
)
from nemo_rl.algorithms.single_controller_utils.setup import (
    _build_retry_policy,
)
from nemo_rl.algorithms.single_controller_utils.watchdog import WatchdogConfig
from nemo_rl.config import EntryPoint
from nemo_rl.config.utils import skip_policy_logprob, skip_reference_logprob
from nemo_rl.config.validation.incompatible_checks.algo import (
    check_common,
    check_single_controller,
)
from nemo_rl.config.validation.incompatible_checks.cross_section import (
    check_cross_section,
)
from nemo_rl.config.validation.incompatible_checks.generation import check_generation
from nemo_rl.config.validation.incompatible_checks.other import check_other
from nemo_rl.config.validation.unsupported_checks.algo import (
    check_common as check_common_support,
)
from nemo_rl.config.validation.unsupported_checks.algo import (
    check_single_controller as check_single_controller_support,
)
from nemo_rl.config.validation.unsupported_checks.cross_section import (
    check_cross_section as check_cross_section_support,
)
from nemo_rl.config.validation.unsupported_checks.generation import (
    check_generation as check_generation_support,
)
from nemo_rl.config.validation.unsupported_checks.other import (
    check_other as check_other_support,
)
from nemo_rl.data_plane.interfaces import SimpleStorageConfig, SsdOffloadConfig
from nemo_rl.experience.rollout_recovery import RecoveryTargetLevel
from nemo_rl.utils.checkpoint import CheckpointingConfig
from nemo_rl.utils.logger import LoggerConfig


def _all_sampler_names() -> list[str]:
    """Every name the sampler union accepts, read off the union itself.

    ``SamplerConfig`` is ``Annotated[Union[...], Field(discriminator=...)]``, so the
    variants are one level in. Deriving the list rather than restating it is the point:
    a sampler added later shows up here on its own.
    """
    variants = get_args(get_args(SamplerConfig)[0])
    return [variant.model_fields["name"].default for variant in variants]


def _master_config(*, num_prompts_per_step: int = 8, **async_kwargs) -> MasterConfig:
    """A config the SC validator accepts, with the fields under test overridable."""
    return MasterConfig.model_construct(
        data={"max_input_seq_length": None, "shuffle": False, "train": []},
        data_plane={"enabled": True, "impl": "transfer_queue", "backend": "simple"},
        async_rl=AsyncRLConfig(
            min_groups_for_streaming_train=num_prompts_per_step,
            **async_kwargs,
        ),
        grpo=GRPOConfig.model_construct(
            async_grpo=None,
            val_period=0,
            num_prompts_per_step=num_prompts_per_step,
            num_generations_per_prompt=4,
            skip_reference_policy_logprobs_calculation=False,
        ),
        policy={
            "train_global_batch_size": num_prompts_per_step * 4,
            "generation": {
                "backend": "vllm",
                "vllm_cfg": {"http_api_server_count": 1},
                "colocated": {"enabled": False},
            },
        },
        loss_fn=ClippedPGLossConfig(
            reference_policy_kl_penalty=0,
            use_importance_sampling_correction=True,
            force_on_policy_ratio=False,
        ),
        env={"should_use_nemo_gym": True},
        checkpointing=CheckpointingConfig.model_construct(
            enabled=False, metric_name=None, checkpoint_dir="results/checkpoints"
        ),
    )


class InheritedQueueRecycleSampler(QueueRecycleSampler):
    """Custom sampler using the built-in FIFO selection and prefetch policy."""


@pytest.fixture(
    params=[
        QueueRecycleSamplerConfig(),
        CustomSamplerConfig(
            target="nemo_rl.algorithms.async_utils.staleness_sampler:QueueRecycleSampler",
            max_staleness_versions=8,
        ),
        CustomSamplerConfig(
            target=f"{__name__}:InheritedQueueRecycleSampler", max_staleness_versions=8
        ),
    ],
    ids=["built-in", "custom-target", "custom-subclass"],
)
def queue_sampler(request: pytest.FixtureRequest) -> SamplerConfig:
    return request.param


@pytest.fixture
def sglang_validation_config() -> MasterConfig:
    cfg = _master_config()
    cfg.grpo.val_at_end = True
    cfg.env["should_use_nemo_gym"] = False
    cfg.policy["generation"].update(
        backend="sglang",
        temperature=1.0,
        top_p=1.0,
        top_k=None,
        val_temperature=0.7,
        val_top_p=0.9,
        val_top_k=12,
    )
    return cfg


def test_sglang_validation_requires_native_noncolocated_rollouts(
    sglang_validation_config: MasterConfig,
) -> None:
    cfg = sglang_validation_config
    check_single_controller_support(cfg)
    check_cross_section_support(cfg, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    check_cross_section(cfg, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    generation = cfg.policy["generation"]
    generation["colocated"]["enabled"] = True
    with pytest.raises(ValueError, match="non-colocated SGLang"):
        check_single_controller_support(cfg)

    generation["colocated"]["enabled"] = False
    cfg.env["should_use_nemo_gym"] = True
    with pytest.raises(ValueError, match="native environments"):
        check_single_controller_support(cfg)


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("val_temperature", -0.1),
        ("val_temperature", float("nan")),
        ("val_temperature", float("inf")),
        ("val_top_p", 0.0),
        ("val_top_p", 1.1),
        ("val_top_p", float("nan")),
        ("val_top_k", 0),
        ("val_top_k", -2),
    ],
)
def test_sglang_validation_rejects_invalid_sampling_before_training(
    sglang_validation_config: MasterConfig, field: str, invalid: float
) -> None:
    cfg = sglang_validation_config
    cfg.policy["generation"][field] = invalid
    with pytest.raises(ValueError, match=field):
        check_cross_section(cfg, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize(
    ("temperature", "top_k"), [(0.0, 0), (1e-7, -2), (0.7, None), (0.7, -1)]
)
def test_sglang_validation_accepts_greedy_or_unrestricted_top_k(
    sglang_validation_config: MasterConfig, temperature: float, top_k: int | None
) -> None:
    cfg = sglang_validation_config
    cfg.policy["generation"].update(val_temperature=temperature, val_top_k=top_k)
    check_cross_section(cfg, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_sglang_checks_validation_sampling_without_overrides(
    sglang_validation_config: MasterConfig,
) -> None:
    cfg = sglang_validation_config
    generation = cfg.policy["generation"]
    generation.update(val_temperature=1.0, val_top_p=1.0, top_k=0, val_top_k=0)
    with pytest.raises(ValueError, match="val_top_k"):
        check_cross_section(cfg, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    cfg.grpo.val_at_end = False
    check_cross_section(cfg, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_async_checkpoint_rejects_ssd_offload() -> None:
    config = _master_config()
    config.data_plane["simple"] = SimpleStorageConfig(
        num_storage_units=2,
        async_checkpoint=True,
        ssd_offload=SsdOffloadConfig(enabled=True, path="/tmp/tq"),
    )
    with pytest.raises(ValueError, match="async checkpointing.*SSD offload"):
        check_other_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize("backend", ["wandb", "swanlab", "tensorboard", "mlflow"])
def test_enabled_logger_requires_settings(backend: str) -> None:
    config = _master_config()
    config.logger = LoggerConfig(log_dir="logs")
    setattr(config.logger, f"{backend}_enabled", True)
    with pytest.raises(ValueError, match=f"requires a logger.{backend} block"):
        check_other(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_queue_recycle_rejects_dynamic_filtering(queue_sampler: SamplerConfig) -> None:
    cfg = _master_config(sampler=queue_sampler)
    cfg.grpo.max_num_epochs = None
    cfg.grpo.use_dynamic_sampling = True
    with pytest.raises(ValueError, match="queue_recycle.*use_dynamic_sampling"):
        validate_single_controller_config(cfg)


@pytest.mark.parametrize(("val_period", "val_at_end"), [(1, False), (0, True)])
def test_queue_recycle_rejects_validation_that_drains_training(
    queue_sampler: SamplerConfig, val_period: int, val_at_end: bool
) -> None:
    cfg = _master_config(sampler=queue_sampler)
    cfg.grpo.max_num_epochs = None
    cfg.grpo.val_period = val_period
    cfg.grpo.val_at_end = val_at_end
    with pytest.raises(ValueError, match="queue_recycle.*periodic or final validation"):
        validate_single_controller_config(cfg)


def test_queue_recycle_requires_cycling_and_full_batches(
    queue_sampler: SamplerConfig,
) -> None:
    cfg = _master_config(sampler=queue_sampler)
    cfg.grpo.max_num_epochs = 1
    with pytest.raises(ValueError, match="queue_recycle uses a cycling dataset"):
        validate_single_controller_config(cfg)
    cfg.grpo.max_num_epochs = None
    validate_single_controller_config(cfg)
    cfg.async_rl.min_groups_for_streaming_train = 1
    with pytest.raises(
        ValueError, match="queue_recycle requires complete prompt batches"
    ):
        validate_single_controller_config(cfg)


def test_queue_recycle_requires_space_for_one_waiting_group(
    queue_sampler: SamplerConfig,
) -> None:
    cfg = _master_config(sampler=queue_sampler, max_buffered_rollouts=0)
    cfg.grpo.max_num_epochs = None
    with pytest.raises(ValueError, match="max_buffered_rollouts.*required capacity"):
        check_single_controller(cfg)
        validate_single_controller_config(cfg)


def test_queue_recycle_rejects_colocated_megatron(queue_sampler: SamplerConfig) -> None:
    cfg = _master_config(sampler=queue_sampler)
    cfg.grpo.max_num_epochs = None
    cfg.policy["generation"] = {"backend": "megatron", "colocated": {"enabled": True}}
    with pytest.raises(
        ValueError, match="queue_recycle prefetch requires non-colocated"
    ):
        validate_single_controller_config(cfg)


@pytest.mark.parametrize(
    ("groups_per_step", "inflight_prompts", "expectation"),
    [
        (4, 8, nullcontext()),
        (3, 8, nullcontext()),  # Exactly 25% excess is accepted silently.
        (4, 12, pytest.warns(UserWarning, match="max_inflight_prompts")),
        (4, 16, pytest.warns(UserWarning, match="max_inflight_prompts")),  # 50%
        (4, 20, pytest.raises(ValueError, match="max_inflight_prompts")),
    ],
)
@pytest.mark.filterwarnings("error:.*max_inflight_prompts:UserWarning")
def test_queue_recycle_inflight_limits(
    groups_per_step: int,
    inflight_prompts: int,
    expectation: AbstractContextManager,
) -> None:
    cfg = _master_config(
        sampler=QueueRecycleSamplerConfig(max_staleness_versions=2),
        num_prompts_per_step=groups_per_step,
        max_inflight_prompts=inflight_prompts,
    )
    cfg.grpo.max_num_epochs = None
    with expectation:
        check_single_controller(cfg)


@pytest.mark.parametrize(
    "groups,minimum,lookahead,inflight,colocated,expectation",
    [
        (2, 2, 0, 1, False, nullcontext()),
        (1, 1, 2, 1, False, nullcontext()),
        (2, 2, 1, 1, False, pytest.raises(ValueError, match="weight_fifo.*at least 2")),
        (2, 2, 1, 2, False, nullcontext()),
        (2, 2, 2, 3, False, pytest.raises(ValueError, match="weight_fifo.*at least 4")),
        (2, 2, 2, 4, False, nullcontext()),
        (4, 1, 1, 1, False, nullcontext()),
        (4, 2, 1, 3, False, pytest.raises(ValueError, match="weight_fifo.*at least 4")),
        (4, 2, 1, 4, False, nullcontext()),
        (2, 2, 0, 1, True, nullcontext()),
        (2, 2, 1, 2, True, pytest.raises(ValueError, match="weight_fifo.*at least 4")),
        (2, 2, 1, 3, True, pytest.raises(ValueError, match="weight_fifo.*at least 4")),
        (2, 2, 1, 4, True, nullcontext()),
    ],
)
def test_weight_fifo_inflight_limits(
    groups: int,
    minimum: int,
    lookahead: int,
    inflight: int,
    colocated: bool,
    expectation: AbstractContextManager,
) -> None:
    cfg = _master_config(
        sampler=WeightFifoSamplerConfig(max_staleness_versions=lookahead),
        num_prompts_per_step=groups,
        max_inflight_prompts=inflight,
        max_buffered_rollouts=groups * (lookahead + 1),
    )
    cfg.async_rl.min_groups_for_streaming_train = minimum
    if colocated:
        cfg.policy["generation"] = {
            "backend": "megatron",
            "colocated": {"enabled": True},
        }
    with expectation:
        check_single_controller(cfg)


def test_reinforce_k_requires_unfiltered_rollout_ratios() -> None:
    cfg = _master_config()
    cfg.loss_fn.reinforce_k_beta = 0.001
    cfg.loss_fn.force_on_policy_ratio = True
    cfg.grpo.seq_logprob_error_threshold = None
    cfg.policy["megatron_cfg"] = {"enabled": True}
    check_common(cfg, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    check_common_support(cfg, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    validate_single_controller_config(cfg)
    assert skip_policy_logprob(cfg.loss_fn, cfg.grpo)
    assert skip_reference_logprob(cfg.loss_fn, cfg.grpo)

    cfg.grpo.seq_logprob_error_threshold = 2.0
    with pytest.raises(ValueError, match="REINFORCE-K.*seq_logprob_error_threshold"):
        check_common(cfg, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize("mode", ["ppo", "opd"])
def test_reinforce_k_rejects_unsupported_objectives(mode: str) -> None:
    cfg = _master_config()
    cfg.loss_fn.reinforce_k_beta = 0.001
    cfg.loss_fn.force_on_policy_ratio = True
    if mode == "ppo":
        cfg.grpo = None
        cfg.ppo = PPOConfig.model_construct()
    else:
        cfg.on_policy_distillation = OnPolicyDistillationConfig.model_construct(
            enabled=True
        )
    with pytest.raises(ValueError, match="REINFORCE-K is not supported"):
        check_common_support(cfg, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_reinforce_k_forest_requires_full_step_token_reduction() -> None:
    cfg = _master_config()
    cfg.loss_fn.reinforce_k_beta = 0.001
    cfg.loss_fn.force_on_policy_ratio = True
    cfg.token_capture = TokenCaptureConfig.model_construct(
        enabled=True, forest=ForestConfig(enabled=True)
    )
    cfg.loss_fn.normalization = "sequence_mean"
    with pytest.raises(ValueError, match="REINFORCE-K.*global_token_mean"):
        check_single_controller(cfg)

    cfg.loss_fn.normalization = "global_token_mean"
    cfg.async_rl.min_groups_for_streaming_train = 1
    with pytest.raises(ValueError, match="REINFORCE-K.*min_groups_for_streaming_train"):
        check_single_controller(cfg)


@pytest.mark.parametrize(
    ("groups", "lookahead", "forest", "beta"),
    [(2, 0, True, 0.001), (1, 1, True, 0.001), (2, 1, False, 0.001), (2, 1, True, 0.0)],
    ids=["zero-lookahead", "single-group", "non-forest", "ordinary-grpo"],
)
def test_reinforce_k_forest_allows_safe_weight_fifo_cases(
    groups: int, lookahead: int, forest: bool, beta: float
) -> None:
    cfg = _master_config(
        num_prompts_per_step=groups,
        sampler=WeightFifoSamplerConfig(max_staleness_versions=lookahead),
    )
    cfg.loss_fn.reinforce_k_beta = beta
    cfg.loss_fn.force_on_policy_ratio = True
    if forest:
        cfg.token_capture = TokenCaptureConfig(
            enabled=True, forest=ForestConfig(enabled=True)
        )
    check_single_controller(cfg)


def _single_forward_config() -> MasterConfig:
    cfg = _master_config()
    cfg.loss_fn.seq_logprob_error_in_loss = True
    cfg.loss_fn.force_on_policy_ratio = True
    cfg.grpo.seq_logprob_error_threshold = 2.0
    cfg.policy["megatron_cfg"] = {"enabled": True}
    return cfg


def test_single_forward_threshold_accepted_and_skips_policy_logprobs() -> None:
    cfg = _single_forward_config()
    validate_single_controller_config(cfg)
    assert skip_policy_logprob(cfg.loss_fn, cfg.grpo)
    assert skip_reference_logprob(cfg.loss_fn, cfg.grpo)
    cfg.loss_fn.seq_logprob_error_in_loss = False
    assert not skip_policy_logprob(cfg.loss_fn, cfg.grpo)
    assert skip_reference_logprob(cfg.loss_fn, cfg.grpo)


def test_single_forward_threshold_rejected_for_forest_training() -> None:
    cfg = _single_forward_config()
    # enabled=True so the "forest.enabled requires token_capture.enabled"
    # check cannot stand in for the in-loss rejection.
    cfg.token_capture = TokenCaptureConfig.model_construct(
        enabled=True, forest=ForestConfig(enabled=True)
    )
    with pytest.raises(ValueError, match="seq_logprob_error_in_loss"):
        check_single_controller_support(cfg)


def test_single_forward_threshold_requires_a_threshold() -> None:
    cfg = _single_forward_config()
    cfg.grpo.seq_logprob_error_threshold = None
    with pytest.raises(ValueError, match="requires seq_logprob_error_threshold"):
        check_common(cfg, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize("min_groups", [1, 8])
def test_in_loss_filter_rejects_excluded_reward_statistics(min_groups: int) -> None:
    cfg = _single_forward_config()
    cfg.async_rl.min_groups_for_streaming_train = min_groups
    cfg.grpo.masked_reward_policy = "exclude"

    with pytest.raises(ValueError, match="masked_reward_policy.*exclude"):
        check_common(cfg, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize("masked_reward_policy", ["include", "exclude"])
def test_separate_filter_preserves_reward_policy(masked_reward_policy: str) -> None:
    cfg = _single_forward_config()
    cfg.loss_fn.seq_logprob_error_in_loss = False
    cfg.grpo.masked_reward_policy = masked_reward_policy

    validate_single_controller_config(cfg)
    assert not skip_policy_logprob(cfg.loss_fn, cfg.grpo)
    assert skip_reference_logprob(cfg.loss_fn, cfg.grpo)


def test_reinforce_plus_plus_requires_full_batch_statistics() -> None:
    cfg = _master_config()
    cfg.grpo.adv_estimator.name = "reinforce_plus_plus"
    cfg.async_rl.min_groups_for_streaming_train = 2

    with pytest.raises(ValueError, match="reinforce_plus_plus.*min_groups"):
        validate_single_controller_config(cfg)

    cfg.async_rl.min_groups_for_streaming_train = cfg.grpo.num_prompts_per_step
    validate_single_controller_config(cfg)


def test_streaming_uses_the_estimator_batch_requirement(monkeypatch) -> None:
    """Changing an estimator's requirement must not need a new name check."""
    monkeypatch.setattr(
        GRPOAdvantageEstimator,
        "requires_global_batch",
        property(lambda self: True),
        raising=False,
    )
    cfg = _master_config()
    cfg.async_rl.min_groups_for_streaming_train = 2
    with pytest.raises(ValueError, match="requires.*min_groups"):
        validate_single_controller_config(cfg)

    cfg.async_rl.min_groups_for_streaming_train = cfg.grpo.num_prompts_per_step
    validate_single_controller_config(cfg)


@pytest.mark.parametrize("backend", ["vllm", "trtllm"])
@pytest.mark.parametrize("transport", [None, "nccl_reshard"])
def test_refit_actor_accepts_non_colocated_nccl_refit(backend, transport) -> None:
    cfg = _master_config(refit_actor=RefitActorConfig(enabled=True))
    generation = cfg.policy["generation"]
    generation.update(backend=backend, refit_transport=transport)
    if backend == "trtllm":
        generation["trtllm_cfg"] = {"async_engine": True}
        cfg.async_rl.generation_fleet_health.refit_timeout_s = None
    check_generation(cfg, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    check_generation_support(cfg, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize("backend", ["megatron", "vllm"])
def test_refit_actor_rejects_colocated_generation(backend) -> None:
    cfg = _master_config(refit_actor=RefitActorConfig(enabled=True))
    generation = cfg.policy["generation"]
    generation["backend"] = backend
    generation["colocated"]["enabled"] = True
    if backend == "megatron":
        cfg.policy["megatron_cfg"] = {"enabled": True}
        generation["refit_transport"] = "mcore"
        generation["mcore_generation_config"] = {
            "kv_cache_management_mode": "recompute",
            "refit_backend": "gloo",
        }

    with pytest.raises(ValueError, match="refit_actor.enabled requires non-colocated"):
        check_generation(cfg, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize(
    ("backend", "transport"),
    [
        ("vllm", "nixl"),
        ("vllm", "vllm_zmq_sparse"),
        ("trtllm", "nixl"),
        ("megatron", None),
        ("megatron", "mcore"),
        ("sglang", None),
    ],
)
def test_refit_actor_rejects_non_nccl_refit(backend, transport) -> None:
    cfg = _master_config(refit_actor=RefitActorConfig(enabled=True))
    cfg.env["should_use_nemo_gym"] = False
    cfg.policy["generation"].update(backend=backend, refit_transport=transport)
    if backend == "trtllm":
        cfg.policy["generation"]["trtllm_cfg"] = {"async_engine": True}
        cfg.async_rl.generation_fleet_health.refit_timeout_s = None
    if backend == "sglang":
        cfg.policy["generation"]["sglang_cfg"] = {}
        cfg.async_rl.generation_fleet_health.refit_timeout_s = None

    with pytest.raises(ValueError, match="refit_actor.enabled"):
        check_generation_support(cfg, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_group_token_mean_requires_megatron_before_setup() -> None:
    cfg = _master_config()
    cfg.loss_fn.normalization = "group_token_mean"
    cfg.policy["megatron_cfg"] = {"enabled": True}
    check_common_support(cfg, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    cfg.policy["megatron_cfg"]["enabled"] = False
    with pytest.raises(ValueError, match="group_token_mean.*SingleController GRPO"):
        check_common_support(cfg, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def _check_async_rl(*, use_nemo_gym=True, **kwargs) -> AsyncRLConfig:
    config = _master_config()
    config.env["should_use_nemo_gym"] = use_nemo_gym
    kwargs.setdefault(
        "min_groups_for_streaming_train", config.grpo.num_prompts_per_step
    )
    config.async_rl = AsyncRLConfig(**kwargs)
    check_generation(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    check_other(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    check_single_controller(config)
    return config.async_rl


def test_recovery_overrides_may_only_make_the_target_coarser() -> None:
    config = _master_config()
    config.rollout_recovery = RolloutRecoveryConfig(
        target_level=RecoveryTargetLevel.SIBLING,
        agent_target_level_overrides={
            "too-fine": RecoveryTargetLevel.TURN,
        },
    )
    with pytest.raises(ValueError, match="may only force a coarser recovery level"):
        check_other(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize(
    "target_level", [RecoveryTargetLevel.TURN, RecoveryTargetLevel.PREFIX]
)
@pytest.mark.parametrize(
    "overrides",
    [
        {"task_source_target_level_overrides": {"genrm_compare": "prompt_group"}},
        {"agent_target_level_overrides": {"genrm_agent": "prompt_group"}},
        {"task_source_target_level_overrides": {"restart-call": "turn"}},
    ],
)
def test_gym_state_recovery_rejects_target_overrides(
    target_level: RecoveryTargetLevel, overrides: dict[str, Any]
) -> None:
    """A coarser route on a checkpointing Gym would fall outside the commit scope."""
    config = _master_config()
    config.rollout_recovery = RolloutRecoveryConfig(
        target_level=target_level, **overrides
    )
    with pytest.raises(
        ValueError,
        match=f"not supported when rollout_recovery.target_level='{target_level.value}'",
    ):
        check_other_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize(
    "target_level", [RecoveryTargetLevel.SIBLING, RecoveryTargetLevel.PROMPT_GROUP]
)
def test_restart_only_gym_servers_opt_in_requires_gym_checkpoints(
    target_level: RecoveryTargetLevel,
) -> None:
    """Below turn level every unfinished rollout starts over anyway."""
    config = _master_config()
    config.rollout_recovery = RolloutRecoveryConfig(
        target_level=target_level, allow_restart_only_gym_servers=True
    )
    with pytest.raises(ValueError, match="applies only to target_level='turn'"):
        check_other(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize(
    "target_level", [RecoveryTargetLevel.TURN, RecoveryTargetLevel.PREFIX]
)
def test_restart_only_gym_servers_opt_in_accepts_gym_checkpoint_levels(
    target_level: RecoveryTargetLevel,
) -> None:
    """Prefix checks Gym servers at startup too, so it must accept the opt-in."""
    config = _master_config()
    config.rollout_recovery = RolloutRecoveryConfig(
        target_level=target_level, allow_restart_only_gym_servers=True
    )

    config.token_capture.enabled = True
    config.checkpointing.enabled = True
    config.checkpointing.save_data_plane = True
    check_other(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


class TestRolloutFailureValidation:
    def test_backoff_ceiling_below_base_is_rejected(self):
        with pytest.raises(ValueError, match="max_backoff_s"):
            _check_async_rl(
                rollout_failure=RolloutFailureConfig(
                    backoff_base_s=10.0, max_backoff_s=1.0
                )
            )

    def test_equal_backoff_bounds_are_allowed(self):
        _check_async_rl(
            rollout_failure=RolloutFailureConfig(backoff_base_s=5.0, max_backoff_s=5.0)
        )

    def test_a_full_step_floor_is_allowed_and_forbids_shrinking(self):
        _check_async_rl(
            rollout_failure=RolloutFailureConfig(min_step_batch_fraction=1.0)
        )

    @pytest.mark.parametrize("policy", ["regenerate", "promote"])
    def test_an_unknown_drop_policy_is_rejected(self, policy):
        """Borrowing is an optimization inside "replace", not a mode to select.

        Both paths hold the batch size, so "please hold it the slower way" is not a
        choice worth offering; promoted_prompt_groups reports which one ran.
        """
        with pytest.raises(ValidationError):
            RolloutFailureConfig(on_dropped_prompt=policy)

    @pytest.mark.parametrize(
        ("attempts", "reserve", "message"),
        [
            (0, 1, "max_replacement_attempts"),
            (1, 0, "replacement_reserve_prompts"),
        ],
    )
    def test_replace_mode_that_could_never_replace_is_rejected(
        self, attempts, reserve, message
    ):
        """Either zero leaves "replace" configured but behaving as "shrink".

        Silently degrading is the failure worth catching: the only reason to ask for
        replacement is the batch-size guarantee, so losing it without a word defeats
        the point of setting the knob. The spare pool gates borrowing too, since a
        group is only taken from a later step when a spare can repay it.
        """
        with pytest.raises(ValueError, match=message):
            _check_async_rl(
                rollout_failure=RolloutFailureConfig(
                    on_dropped_prompt="replace",
                    max_replacement_attempts=attempts,
                    replacement_reserve_prompts=reserve,
                )
            )

    def test_the_same_zeros_are_fine_while_shrinking(self):
        """They are only read in replace mode, so shrink runs must not trip on them."""
        _check_async_rl(
            rollout_failure=RolloutFailureConfig(
                max_replacement_attempts=0, replacement_reserve_prompts=0
            )
        )

    def test_replace_mode_accepts_a_deeper_budget(self):
        _check_async_rl(
            rollout_failure=RolloutFailureConfig(
                on_dropped_prompt="replace",
                max_replacement_attempts=3,
                replacement_reserve_prompts=16,
            )
        )


class TestStreamingChunkBounds:
    def test_the_cap_is_unset_by_default(self):
        """None is the pre-existing unbounded behaviour, and stays the default."""
        assert AsyncRLConfig().max_groups_for_streaming_train is None

    def test_a_cap_at_or_above_the_floor_is_accepted(self):
        cfg = _check_async_rl(
            min_groups_for_streaming_train=8, max_groups_for_streaming_train=8
        )
        assert cfg.max_groups_for_streaming_train == 8

    def test_a_cap_below_the_floor_is_rejected_rather_than_silently_winning(self):
        """Below the floor the clamp fires on every chunk, not just the tail.

        The run would stream at the cap and the configured floor would never
        apply -- dead config that still reads as if it bounds something.
        """
        with pytest.raises(ValueError, match="no effect"):
            _check_async_rl(
                min_groups_for_streaming_train=32, max_groups_for_streaming_train=16
            )

    @pytest.mark.parametrize("cap", [0, -1])
    def test_a_non_positive_cap_is_rejected(self, cap):
        with pytest.raises(ValidationError, match="max_groups_for_streaming_train"):
            AsyncRLConfig(
                min_groups_for_streaming_train=1, max_groups_for_streaming_train=cap
            )


class TestWatchdogValidation:
    def test_stall_timeout_must_exceed_the_tick(self):
        with pytest.raises(ValueError, match="stall_timeout_s"):
            _check_async_rl(
                stall_watchdog=WatchdogConfig(interval_s=30.0, stall_timeout_s=30.0)
            )

    def test_stall_timeout_below_the_tick_is_rejected(self):
        with pytest.raises(ValueError, match="stall_timeout_s"):
            _check_async_rl(
                stall_watchdog=WatchdogConfig(interval_s=30.0, stall_timeout_s=5.0)
            )


class TestGenerationRouterValidation:
    @pytest.mark.parametrize("status", [429, 500, 502, 503, 504, 520])
    def test_a_status_gym_retries_is_rejected(self, status):
        """Returning one of these would make Gym retry forever.

        Gym retries 429/500/502/503/504/520, and for the rate-limit subset it raises its
        own retry ceiling on each attempt. Answering "no healthy backend" with one of
        them recreates the unbounded hang the router exists to prevent, so it is refused
        at config load rather than discovered in production.
        """
        with pytest.raises(ValueError, match="NeMo-Gym retries internally"):
            _check_async_rl(
                generation_router=GenerationRouterConfig(
                    no_healthy_backend_status=status
                )
            )

    @pytest.mark.parametrize("status", [400, 404, 409, 418, 422])
    def test_other_client_errors_are_allowed(self, status):
        _check_async_rl(
            generation_router=GenerationRouterConfig(no_healthy_backend_status=status)
        )


class TestFleetHealthValidation:
    def test_a_probe_timeout_that_outlasts_the_interval_is_rejected(self):
        """Otherwise probes overlap and a slow fleet reads as a dead one."""
        with pytest.raises(ValueError, match="probe_timeout_s"):
            _check_async_rl(
                generation_fleet_health=FleetHealthConfig(
                    probe_interval_s=2.0, probe_timeout_s=2.0
                )
            )

    def test_the_restart_budget_is_not_the_refit_deadline(self):
        """A refit moves bytes between live processes; a restart reloads a model from
        disk. Reusing refit_timeout_s here would abort healthy restarts."""
        cfg = FleetHealthConfig()
        assert cfg.restart_timeout_s > (cfg.refit_timeout_s or 0)


class TestTheRefitDeadlineIsArmedByDefault:
    """The deadline is a precondition for recovery, so it may not default to None.

    A shard dying mid-collective leaves every trainer blocked inside NCCL. A Ray actor
    runs one task at a time, so the rebuild's own ``init_collective`` queues behind that
    blocked task and never runs -- the recovery wedges and the run ends on the stall
    watchdog instead. Only the abort releases those ranks.

    With ``None`` as the default, turning fleet health on bought detection and quarantine
    but no refit recovery, and nothing said so. These tests exist so that reverting the
    default to None fails loudly rather than silently removing recovery.
    """

    def test_turning_fleet_health_on_does_not_have_to_ask_for_it(self):
        """The combination that used to be silently non-recovering."""
        cfg = FleetHealthConfig(enabled=True)
        assert cfg.refit_timeout_s is not None, (
            "enabled=True with no deadline is the configuration that advertises recovery "
            "and cannot perform it"
        )

    def test_it_clears_a_healthy_refit_by_a_wide_margin(self):
        """~1.9s measured for a 1.5B model on GB200, so it cannot fire on a slow one."""
        assert AsyncRLConfig().generation_fleet_health.refit_timeout_s >= 100 * 1.9


class TestWatchdogVersusRolloutTimeout:
    """The watchdog must outlast EVERY deadline, not just the NeMo-Gym one.

    This guard used to compare stall_timeout_s against rollout_timeout_s alone, so on
    the native path -- where generation_timeout_s and env_timeout_s are the deadlines --
    the invariant it advertises went unchecked, and a stall_timeout_s below either
    produced exactly the false stall reports it exists to prevent.
    """

    # (sub-block, key) for each deadline the watchdog has to outlast.
    DEADLINES = [
        ("nemo_gym", "rollout_timeout_s"),
        ("native", "generation_timeout_s"),
        ("native", "env_timeout_s"),
    ]

    @staticmethod
    def _cfg(block, key, deadline, stall_timeout_s):
        return _check_async_rl(
            use_nemo_gym=block == "nemo_gym",
            rollout_failure={block: {key: deadline}},
            stall_watchdog={"interval_s": 30.0, "stall_timeout_s": stall_timeout_s},
        )

    @pytest.mark.parametrize(("block", "key"), DEADLINES)
    def test_watchdog_must_outlast_every_deadline(self, block, key):
        with pytest.raises(ValueError, match="stall_timeout_s"):
            self._cfg(block, key, 900.0, 600.0)

    @pytest.mark.parametrize(("block", "key"), DEADLINES)
    def test_equal_deadlines_are_rejected(self, block, key):
        with pytest.raises(ValueError, match="stall_timeout_s"):
            self._cfg(block, key, 600.0, 600.0)

    @pytest.mark.parametrize(("block", "key"), DEADLINES)
    def test_a_longer_watchdog_is_accepted(self, block, key):
        assert (
            self._cfg(block, key, 900.0, 1200.0).stall_watchdog.stall_timeout_s
            == 1200.0
        )

    @pytest.mark.parametrize(("block", "key"), DEADLINES)
    def test_a_disabled_deadline_imposes_no_constraint(self, block, key):
        assert self._cfg(block, key, None, 60.0).stall_watchdog.stall_timeout_s == 60.0

    @pytest.mark.parametrize(("block", "key"), DEADLINES)
    @pytest.mark.parametrize("value", [0.0, -1.0])
    def test_non_positive_timeouts_are_rejected(self, block, key, value):
        with pytest.raises(ValidationError):
            AsyncRLConfig(rollout_failure={block: {key: value}})


class TestWrongPathFaultToleranceIsRejected:
    """Reject rollout failure settings for the inactive path."""

    @staticmethod
    def _master_config(*, use_nemo_gym: bool, rollout_failure: dict) -> MasterConfig:
        config = _master_config(rollout_failure=rollout_failure)
        config.env["should_use_nemo_gym"] = use_nemo_gym
        return config

    def test_gym_only_knobs_on_a_native_run_are_rejected(self):
        cfg = self._master_config(
            use_nemo_gym=False,
            rollout_failure={"nemo_gym": {"rollout_timeout_s": 60.0}},
        )
        with pytest.raises(ValueError, match="silently ignored"):
            check_other(cfg, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_native_only_knobs_on_a_gym_run_are_rejected(self):
        cfg = self._master_config(
            use_nemo_gym=True,
            rollout_failure={"native": {"generation_timeout_s": 60.0}},
        )
        with pytest.raises(ValueError, match="silently ignored"):
            check_other(cfg, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_the_row_attempt_budget_counts_as_gym_only(self):
        """It is not a deadline, but it is just as inert on the native path."""
        cfg = self._master_config(
            use_nemo_gym=False, rollout_failure={"nemo_gym": {"max_row_attempts": 7}}
        )
        with pytest.raises(ValueError, match="max_row_attempts"):
            check_other(cfg, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_the_applicable_block_is_accepted_on_each_path(self):
        check_other(
            self._master_config(
                use_nemo_gym=False,
                rollout_failure={"native": {"generation_timeout_s": 60.0}},
            ),
            entrypoint=EntryPoint.SINGLE_CONTROLLER,
        )
        check_other(
            self._master_config(
                use_nemo_gym=True,
                rollout_failure={"nemo_gym": {"rollout_timeout_s": 60.0}},
            ),
            entrypoint=EntryPoint.SINGLE_CONTROLLER,
        )

    @pytest.mark.parametrize("use_nemo_gym", [True, False])
    def test_defaults_are_accepted_on_both_paths(self, use_nemo_gym):
        """Inert by default: an untouched config must never trip this."""
        check_other(
            self._master_config(use_nemo_gym=use_nemo_gym, rollout_failure={}),
            entrypoint=EntryPoint.SINGLE_CONTROLLER,
        )

    def test_a_config_without_env_is_skipped_not_crashed(self):
        """`env` is required, so model_construct leaves it absent entirely.

        Reading it unguarded raised AttributeError from inside
        SingleControllerActor.__init__ and killed the actor -- for a check that only
        needs it to pick which half of the block is inert. Caught by an upstream
        vLLM test that builds its config this way, not by this suite.
        """
        cfg = self._master_config(use_nemo_gym=False, rollout_failure={})
        del cfg.env
        assert not hasattr(cfg, "env")
        check_other(cfg, entrypoint=EntryPoint.SINGLE_CONTROLLER)


class TestGenerationRouterPortAndTimeoutValidation:
    def test_a_transposed_port_range_is_rejected(self):
        """Otherwise it surfaces as 'empty range for randrange()' far from the typo."""
        with pytest.raises(ValueError, match="port_range_low"):
            _check_async_rl(
                generation_router=GenerationRouterConfig(
                    port_range_low=1300, port_range_high=1202
                )
            )

    def test_an_equal_port_range_is_rejected(self):
        with pytest.raises(ValueError, match="port_range_low"):
            _check_async_rl(
                generation_router=GenerationRouterConfig(
                    port_range_low=1202, port_range_high=1202
                )
            )

    def test_the_connect_timeout_defaults_well_below_the_backend_timeout(self):
        """A handshake to a local vLLM is ms-or-never; the generation is minutes."""
        cfg = GenerationRouterConfig()
        assert cfg.connect_timeout_s < cfg.backend_timeout_s

    def test_a_connect_timeout_beyond_the_total_is_rejected(self):
        with pytest.raises(ValueError, match="connect_timeout_s"):
            _check_async_rl(
                generation_router=GenerationRouterConfig(
                    connect_timeout_s=100.0, backend_timeout_s=10.0
                )
            )


def test_current_async_rl_blocks_are_accepted():
    cfg = _check_async_rl(
        stall_watchdog={"interval_s": 30.0, "stall_timeout_s": 600.0},
        generation_fleet_health={"enabled": True},
        generation_router={"enabled": True},
    )
    assert cfg.generation_fleet_health.enabled
    assert cfg.generation_router.enabled
    assert cfg.stall_watchdog.stall_timeout_s == 600.0


class TestRouterDeadlineFitsInsideTheRollout:
    """backend_timeout_s bounds one HTTP call; rollout_timeout_s bounds the whole stream."""

    def test_a_router_deadline_past_the_rollout_deadline_is_rejected(self):
        with pytest.raises(ValueError, match="backend_timeout_s"):
            _check_async_rl(
                generation_router={"enabled": True, "backend_timeout_s": 600.0},
                rollout_failure={"nemo_gym": {"rollout_timeout_s": 300.0}},
            )

    def test_a_router_deadline_inside_it_is_accepted(self):
        _check_async_rl(
            generation_router={"enabled": True, "backend_timeout_s": 120.0},
            rollout_failure={"nemo_gym": {"rollout_timeout_s": 300.0}},
        )

    def test_a_disabled_router_imposes_no_constraint(self):
        _check_async_rl(
            generation_router={"enabled": False, "backend_timeout_s": 600.0},
            rollout_failure={"nemo_gym": {"rollout_timeout_s": 60.0}},
        )


class TestTheDropBudgetsReachTheRolloutLayer:
    """A validated knob that no one reads is still a knob that does nothing.

    ``max_consecutive_dropped_prompts`` is enforced inside RolloutManager, which only
    ever sees ``RolloutRetryPolicy``. Nothing else in the suite crosses that seam, so a
    dropped assignment in `_build_retry_policy` would leave every config test green
    while the budget silently reverted to the default.
    """

    def test_the_configured_budgets_are_carried_across(self):
        policy = _build_retry_policy(
            _master_config(
                rollout_failure={
                    "max_consecutive_dropped_prompts": 8,
                    "max_skipped_prompts": 3,
                }
            )
        )
        assert policy.max_consecutive_dropped_prompts == 8
        assert policy.max_skipped_prompts == 3

    def test_the_default_still_fails_the_run_on_the_first_drop(self):
        policy = _build_retry_policy(_master_config())
        assert policy.max_consecutive_dropped_prompts == 0
        assert policy.max_skipped_prompts == 0


class TestCombinationsThatCannotDoWhatTheyWereSetFor:
    """Coherent configs whose knobs cancel out warn instead of failing.

    Each of these parses, and each is a defensible thing to ask for while debugging, so
    rejecting them would be wrong. What is not defensible is discovering hours in that
    the tolerance you configured could never have been exercised.
    """

    @staticmethod
    def _messages(cfg) -> list[str]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            validate_single_controller_config(cfg)
        return [str(w.message) for w in caught]

    def test_a_floor_that_rounds_up_to_the_full_batch_cancels_the_drop_budget(self):
        """8 prompts at the 0.9 default floor to 8: no step may ever run short."""
        cfg = _master_config(rollout_failure={"max_consecutive_dropped_prompts": 4})
        with pytest.warns(UserWarning, match="min_step_batch_fraction"):
            validate_single_controller_config(cfg)

    def test_replacing_keeps_the_full_batch_legitimately(self):
        """A full floor is the point of replace mode, not a contradiction with it."""
        cfg = _master_config(
            rollout_failure={
                "max_consecutive_dropped_prompts": 4,
                "min_step_batch_fraction": 1.0,
                "on_dropped_prompt": "replace",
            }
        )
        assert not any("min_step_batch_fraction" in m for m in self._messages(cfg))

    def test_a_floor_that_leaves_room_to_shrink_is_not_warned_about(self):
        cfg = _master_config(
            rollout_failure={
                "max_consecutive_dropped_prompts": 4,
                "min_step_batch_fraction": 0.5,
            }
        )
        assert not any("min_step_batch_fraction" in m for m in self._messages(cfg))

    def test_replacing_under_windowed_is_warned_about(self):
        """Its rollout keeps producing, so it never draws on a spare pool."""
        cfg = _master_config(
            sampler={"name": "windowed"},
            rollout_failure={"on_dropped_prompt": "replace"},
        )
        with pytest.warns(UserWarning, match="on_dropped_prompt"):
            validate_single_controller_config(cfg)

    def test_replacing_under_weight_fifo_is_warned_about(self):
        """A replacement lands in a newer weight bucket, so there is no spare pool."""
        cfg = _master_config(
            sampler={"name": "weight_fifo"},
            rollout_failure={"on_dropped_prompt": "replace"},
        )
        with pytest.warns(UserWarning, match="on_dropped_prompt"):
            validate_single_controller_config(cfg)

    @pytest.mark.parametrize("sampler_name", ["in_order", "ready_first"])
    def test_a_sampler_that_uses_the_pool_is_not_warned_about(self, sampler_name):
        cfg = _master_config(
            sampler={"name": sampler_name},
            rollout_failure={"on_dropped_prompt": "replace"},
        )
        assert not any("on_dropped_prompt" in m for m in self._messages(cfg))

    def test_a_reserve_larger_than_a_step_can_never_fill(self):
        """The reserve is skimmed from completed steps, so a step bounds it."""
        cfg = _master_config(
            rollout_failure={
                "on_dropped_prompt": "replace",
                "replacement_reserve_prompts": 100,
            }
        )
        with pytest.warns(UserWarning, match="replacement_reserve_prompts"):
            validate_single_controller_config(cfg)

    def test_an_untouched_config_warns_about_nothing(self):
        assert self._messages(_master_config()) == []


class TestADropBudgetIsAcceptedUnderEverySampler:
    """Each sampler but weight_fifo says where a lost group is charged.

    A drop budget used to be rejected under a sampler that stamps no target step,
    because the lost group was charged to no step and that step waited on a group
    nobody was generating. See ``charge_step_for_lost_group``.
    """

    @pytest.mark.parametrize("sampler_name", ["windowed", "ready_first"])
    @pytest.mark.parametrize(
        "budget",
        [{"max_skipped_prompts": 1}, {"max_consecutive_dropped_prompts": 1}],
    )
    def test_either_budget_is_accepted_under_a_sampler_that_stamps_nothing(
        self, sampler_name, budget
    ):
        cfg = _master_config(sampler={"name": sampler_name}, rollout_failure=budget)
        validate_single_controller_config(cfg)

    @pytest.mark.parametrize("on_dropped_prompt", ["shrink", "replace"])
    @pytest.mark.parametrize(
        "budget",
        [{"max_skipped_prompts": 1}, {"max_consecutive_dropped_prompts": 1}],
    )
    def test_weight_fifo_rejects_a_nonzero_budget(self, budget, on_dropped_prompt):
        """A lost group can neither be replaced nor charged to a weight bucket."""
        cfg = _master_config(
            sampler={"name": "weight_fifo"},
            rollout_failure={**budget, "on_dropped_prompt": on_dropped_prompt},
        )
        with pytest.raises(ValueError, match="weight_fifo.*drop budget"):
            validate_single_controller_config(cfg)

    @pytest.mark.parametrize(
        "target",
        [
            "nemo_rl.algorithms.async_utils.staleness_sampler:WeightFifoSampler",
            "tests.unit.single_controller.test_sampler_interface:InheritedWeightFifoSampler",
        ],
    )
    @pytest.mark.parametrize(
        "budget", ["max_skipped_prompts", "max_consecutive_dropped_prompts"]
    )
    def test_custom_fixed_weight_policy_rejects_a_nonzero_budget(self, target, budget):
        cfg = _master_config(
            sampler=CustomSamplerConfig(target=target, max_staleness_versions=0),
            rollout_failure={budget: 1},
        )

        with pytest.raises(ValueError, match="custom.*drop budget"):
            validate_single_controller_config(cfg)

    @pytest.mark.parametrize(
        "budget", ["max_skipped_prompts", "max_consecutive_dropped_prompts"]
    )
    def test_queue_recycle_requires_fail_fast_rollout_failures(
        self, budget, queue_sampler
    ):
        cfg = _master_config(sampler=queue_sampler, rollout_failure={budget: 1})
        cfg.grpo.max_num_epochs = None
        with pytest.raises(ValueError, match="queue_recycle requires fail-fast"):
            validate_single_controller_config(cfg)

    def test_every_remaining_built_in_accepts_the_budget(self):
        """Read off the union, so a sampler added later is covered by default."""
        built_ins = [
            n
            for n in _all_sampler_names()
            if n not in ("custom", "weight_fifo", "queue_recycle")
        ]
        assert built_ins, "the union should carry at least one built-in sampler"
        for sampler_name in built_ins:
            cfg = _master_config(
                sampler={"name": sampler_name},
                rollout_failure={"max_consecutive_dropped_prompts": 1},
            )
            validate_single_controller_config(cfg)

    def test_shrink_mode_is_accepted_too(self):
        cfg = _master_config(
            sampler={"name": "ready_first"},
            rollout_failure={
                "max_consecutive_dropped_prompts": 2,
                "on_dropped_prompt": "shrink",
            },
        )
        validate_single_controller_config(cfg)

    def test_a_stamping_sampler_carries_the_same_budget(self):
        cfg = _master_config(
            sampler={"name": "in_order"},
            rollout_failure={
                "max_consecutive_dropped_prompts": 2,
                "min_step_batch_fraction": 0.5,
            },
        )
        validate_single_controller_config(cfg)

    def test_a_zero_budget_is_left_to_the_warnings(self):
        """No drop is tolerated at all, so the shortfall path is unreachable anyway."""
        cfg = _master_config(
            sampler={"name": "windowed"},
            rollout_failure={"on_dropped_prompt": "replace"},
        )
        with pytest.warns(UserWarning, match="on_dropped_prompt"):
            validate_single_controller_config(cfg)

    def test_a_compatible_custom_sampler_accepts_a_nonzero_budget(self):
        cfg = _master_config(
            sampler=CustomSamplerConfig(
                target="nemo_rl.algorithms.async_utils.staleness_sampler:InOrderSampler"
            ),
            rollout_failure={"max_consecutive_dropped_prompts": 2},
        )
        validate_single_controller_config(cfg)

    def test_a_zero_budget_still_accepts_a_compliant_custom_sampler(self):
        """The interface check is unconditional, so the class is imported even with no
        drop tolerated."""
        cfg = _master_config(
            sampler=CustomSamplerConfig(
                target="nemo_rl.algorithms.async_utils.staleness_sampler:InOrderSampler"
            )
        )
        validate_single_controller_config(cfg)

    def test_a_zero_budget_rejects_a_custom_sampler_without_the_members(self):
        cfg = _master_config(
            sampler=CustomSamplerConfig(
                target="tests.unit.single_controller.test_sampler_interface:NoDropAccounting"
            )
        )
        with pytest.raises(ValueError, match="missing the required"):
            validate_single_controller_config(cfg)
