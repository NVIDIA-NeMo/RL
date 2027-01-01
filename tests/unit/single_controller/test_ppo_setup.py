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

"""Unit tests for the PPO half of the SingleController setup path.

Covers what selects the PPO path (`ppo:` present), what that selection then
requires of the rest of the config, and the products setup has to hand the
controller: a GAE estimator, an MSE value loss, and a critic built on the
training cluster after the policy has stepped off it.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import nemo_rl.algorithms.single_controller_utils.setup as sc_setup_mod
from nemo_rl.algorithms.advantage_estimator import (
    GAEConfig,
    GeneralizedAdvantageEstimator,
)
from nemo_rl.algorithms.async_utils.staleness_sampler import (
    CustomSamplerConfig,
    ReadyFirstSamplerConfig,
    WeightFifoSamplerConfig,
    WindowedSamplerConfig,
)
from nemo_rl.algorithms.grpo import GRPOConfig
from nemo_rl.algorithms.loss import ClippedPGLossConfig
from nemo_rl.algorithms.loss.loss_functions import MseValueLossConfig, MseValueLossFn
from nemo_rl.algorithms.ppo import PPOConfig
from nemo_rl.algorithms.reward_functions import RewardShapingConfig
from nemo_rl.algorithms.single_controller_utils import (
    AsyncRLConfig,
    MasterConfig,
    setup_single_controller,
)
from nemo_rl.algorithms.single_controller_utils.config import (
    ForestConfig,
    validate_single_controller_config,
)
from nemo_rl.config import EntryPoint
from nemo_rl.config.utils import (
    get_algo_config,
    is_ppo_run,
    skip_policy_logprob,
)
from nemo_rl.config.validation.incompatible_checks import check_incompatible_config
from nemo_rl.config.validation.incompatible_checks.algo import check_common
from nemo_rl.config.validation.incompatible_checks.algo import (
    check_single_controller as check_single_controller_compatibility,
)
from nemo_rl.config.validation.incompatible_checks.cross_section import (
    check_cross_section,
)
from nemo_rl.config.validation.incompatible_checks.generation import (
    check_generation as check_generation_compatibility,
)
from nemo_rl.config.validation.incompatible_checks.other import check_other
from nemo_rl.config.validation.unsupported_checks import check_unsupported_feature
from nemo_rl.config.validation.unsupported_checks.algo import check_single_controller
from nemo_rl.config.validation.unsupported_checks.generation import check_generation
from nemo_rl.distributed.virtual_cluster import ClusterConfig
from nemo_rl.models.value.config import (
    PrivilegedValueConfig,
    PrivilegedValueConfigDisabled,
    ValueResourcesConfig,
)
from nemo_rl.utils.checkpoint import CheckpointingConfig
from nemo_rl.utils.length_penalty import LengthPenaltyConfig
from nemo_rl.utils.logger import LoggerConfig

_NUM_PROMPTS_PER_STEP = 4
_NUM_GENERATIONS_PER_PROMPT = 2
_GLOBAL_BATCH_SIZE = _NUM_PROMPTS_PER_STEP * _NUM_GENERATIONS_PER_PROMPT


def _value_config(
    *,
    megatron_enabled: bool = True,
    train_global_batch_size: int = _GLOBAL_BATCH_SIZE,
) -> dict:
    return {
        "model_name": "Qwen/Qwen3-0.6B",
        "tokenizer": {"name": "Qwen/Qwen3-0.6B"},
        "train_global_batch_size": train_global_batch_size,
        "train_micro_batch_size": 1,
        "dynamic_batching": {"enabled": False},
        "max_total_sequence_length": 32,
        "megatron_cfg": {"enabled": megatron_enabled},
        "automodel_cfg": {"enabled": not megatron_enabled},
    }


_STEP_CONFIG = dict(
    seed=42,
    max_num_epochs=1,
    num_prompts_per_step=_NUM_PROMPTS_PER_STEP,
    num_generations_per_prompt=_NUM_GENERATIONS_PER_PROMPT,
    max_rollout_turns=1,
    val_period=0,
    val_at_start=False,
    val_at_end=False,
    skip_reference_policy_logprobs_calculation=True,
)


def _make_master_config(
    *,
    ppo: PPOConfig | None = None,
    value: dict | None = None,
    value_loss_fn: MseValueLossConfig | None = None,
    min_groups_for_streaming_train: int = _NUM_PROMPTS_PER_STEP,
    megatron_enabled: bool = False,
    max_num_steps: int = 100,
) -> MasterConfig:
    """An SC config; model_construct skips the fields setup never reads.

    ``grpo`` and ``ppo`` are alternatives, so the step config goes in whichever
    block is active and the other one stays None.
    """
    return MasterConfig.model_construct(
        data_plane={
            "enabled": True,
            "impl": "transfer_queue",
            "backend": "simple",
        },
        data={
            "use_multiple_dataloader": False,
            "shuffle": False,
            "num_workers": 0,
            "train": [{"env_name": "math"}],
        },
        grpo=None
        if ppo is not None
        else GRPOConfig.model_construct(
            async_grpo=None, max_num_steps=max_num_steps, **_STEP_CONFIG
        ),
        policy={
            "train_global_batch_size": _GLOBAL_BATCH_SIZE,
            "train_micro_batch_size": 1,
            "dynamic_batching": {"enabled": False},
            "max_total_sequence_length": 32,
            "tokenizer": {"use_fastokens": False},
            "megatron_cfg": {"enabled": megatron_enabled},
            "generation": {
                "backend": "vllm",
                "vllm_cfg": {"http_api_server_count": 1},
                "colocated": {
                    "enabled": False,
                    "resources": {"gpus_per_node": 8, "num_nodes": 1},
                },
            },
        },
        checkpointing=CheckpointingConfig(
            enabled=False,
            checkpoint_dir="results/_sc_ppo_setup_test_ckpt",
            metric_name=None,
            higher_is_better=False,
            keep_top_k=None,
            save_period=10,
            save_optimizer=False,
        ),
        logger=LoggerConfig.model_construct(),
        loss_fn=ClippedPGLossConfig(reference_policy_kl_penalty=0.0),
        env={},
        cluster=ClusterConfig(num_nodes=2, gpus_per_node=8),
        async_rl=AsyncRLConfig(
            min_groups_for_streaming_train=min_groups_for_streaming_train,
            max_buffered_rollouts=_NUM_PROMPTS_PER_STEP * 2,
        ),
        ppo=ppo,
        value=value,
        value_loss_fn=value_loss_fn,
    )


def _ppo_master_config(**kwargs) -> MasterConfig:
    kwargs.setdefault(
        "ppo",
        PPOConfig.model_construct(
            async_ppo=None,
            max_num_steps=kwargs.get("max_num_steps", 100),
            **_STEP_CONFIG,
        ),
    )
    kwargs.setdefault(
        "value", _value_config(megatron_enabled=kwargs.get("megatron_enabled", True))
    )
    kwargs.setdefault("value_loss_fn", MseValueLossConfig())
    return _make_master_config(**kwargs)


def _colocated_megatron_ppo_config(
    *, policy_training_start_step: int = 0
) -> MasterConfig:
    mc = _ppo_master_config(megatron_enabled=True)
    mc.ppo.policy_training_start_step = policy_training_start_step
    mc.policy["generation"]["backend"] = "megatron"
    mc.policy["generation"]["colocated"]["enabled"] = True
    return mc


class TestAlgorithmBlockValidator:
    def test_rejects_a_config_with_no_algorithm_block(self):
        config = _make_master_config(megatron_enabled=True)
        config.grpo = None

        with pytest.raises(ValueError, match="Exactly one of grpo or ppo must be set"):
            check_incompatible_config(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_rejects_a_config_with_both_blocks(self):
        config = _ppo_master_config(megatron_enabled=True)
        config.grpo = GRPOConfig()

        with pytest.raises(ValueError, match="Exactly one of grpo or ppo must be set"):
            check_incompatible_config(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


class TestIsPPORun:
    @pytest.mark.parametrize(
        ("make_config", "expected"),
        [
            (_make_master_config, False),
            (_ppo_master_config, True),
            # model_construct can omit defaulted fields entirely.
            (MasterConfig.model_construct, False),
        ],
        ids=["grpo_block", "ppo_block", "no_block_at_all"],
    )
    def test_the_ppo_block_is_what_selects_the_path(self, make_config, expected):
        assert is_ppo_run(make_config()) is expected


class TestAlgoConfigSelection:
    """grpo and ppo are alternatives; SC reads its step config off the live one."""

    def test_returns_the_ppo_block_on_a_ppo_run(self):
        mc = _ppo_master_config()

        assert get_algo_config(mc) is mc.ppo

    def test_returns_the_grpo_block_otherwise(self):
        mc = _make_master_config()

        assert get_algo_config(mc) is mc.grpo


@pytest.mark.parametrize("make_config", [_make_master_config, _ppo_master_config])
@pytest.mark.parametrize("real_quant", [False, True])
def test_single_controller_real_quant_support(make_config, real_quant: bool) -> None:
    mc = make_config(megatron_enabled=True)
    mc.policy["quant_cfg"] = "W4A16_NVFP4_CFG"
    mc.policy["generation"].update(
        quant_cfg=None, real_quant=real_quant, real_quant_export_cpu_offload=True
    )
    mc.policy["generation"]["vllm_cfg"].update(
        load_format="dummy", kv_cache_dtype="auto"
    )

    check_generation_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    check_generation(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize("make_config", [_make_master_config, _ppo_master_config])
def test_single_controller_real_quant_uses_shared_validation(make_config) -> None:
    mc = make_config(megatron_enabled=True)
    mc.policy["quant_cfg"] = "W4A16_NVFP4_CFG"
    mc.policy["generation"].update(
        quant_cfg=None, real_quant=True, refit_transport="nixl"
    )
    mc.policy["generation"]["vllm_cfg"].update(
        load_format="dummy", kv_cache_dtype="auto"
    )

    with pytest.raises(ValueError, match="refit_transport must be null"):
        check_generation_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


class TestPPOValidation:
    def test_rejects_legacy_async_ppo(self):
        mc = _ppo_master_config()
        mc.ppo.async_ppo = PPOConfig().async_ppo
        with pytest.raises(ValueError, match="ppo.async_ppo: null"):
            check_single_controller_compatibility(mc)

    def test_megatron_critic_requires_sequence_packing(self):
        mc = _ppo_master_config(megatron_enabled=True)
        mc.value["megatron_cfg"]["context_parallel_size"] = 2
        mc.value["sequence_packing"] = {"enabled": False}

        with pytest.raises(ValueError, match="value.sequence_packing.enabled=true"):
            check_incompatible_config(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

        mc.value["sequence_packing"]["enabled"] = True
        check_incompatible_config(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize(
        ("invalid_setting", "message"),
        [
            ("policy_backend", "policy.megatron_cfg.enabled=true"),
            ("colocated", "non-colocated generation"),
            ("missing_value_nodes", "value.resources.num_nodes >= 1"),
            ("missing_resources", "value.resources.num_nodes >= 1"),
            ("partial_generation_node", "generation to use full nodes"),
            ("no_policy_node", "at least one full policy node"),
            ("reward_model_node", "at least one full policy node"),
        ],
    )
    def test_rejects_invalid_dedicated_value_layout(
        self, invalid_setting: str, message: str
    ) -> None:
        mc = _ppo_master_config()
        mc.cluster = ClusterConfig(num_nodes=3, gpus_per_node=8)
        mc.policy["megatron_cfg"]["enabled"] = True
        mc.policy["generation"]["colocated"]["resources"] = {
            "gpus_per_node": 8,
            "num_nodes": 1,
        }
        mc.value["dedicated"] = True
        mc.value["resources"] = ValueResourcesConfig(num_nodes=1)

        if invalid_setting == "policy_backend":
            mc.policy["megatron_cfg"]["enabled"] = False
            mc.policy["automodel_cfg"] = {"enabled": True}
        elif invalid_setting == "colocated":
            mc.policy["generation"]["colocated"]["enabled"] = True
        elif invalid_setting == "missing_value_nodes":
            mc.value["resources"].num_nodes = None
        elif invalid_setting == "missing_resources":
            del mc.value["resources"]
        elif invalid_setting == "partial_generation_node":
            mc.policy["generation"]["colocated"]["resources"]["gpus_per_node"] = 4
        elif invalid_setting == "reward_model_node":
            mc.data["train"] = [{"env_name": "reward_model"}]
            mc.env["reward_model"] = {
                "resources": {"num_nodes": 1, "gpus_per_node": 8},
                "automodel_cfg": {"tensor_parallel_size": 8},
            }
        else:
            mc.cluster = ClusterConfig(num_nodes=2, gpus_per_node=8)

        with pytest.raises(ValueError, match=message):
            check_cross_section(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)
            check_single_controller(mc)

    @pytest.mark.parametrize(
        "make_config",
        [
            _ppo_master_config,
            _colocated_megatron_ppo_config,
            # Warmup steps wake the stood-down engine through the
            # (frozen-weight) sync, so the combination is legal.
            lambda: _colocated_megatron_ppo_config(policy_training_start_step=2),
        ],
        ids=["base", "colocated_megatron", "colocated_megatron_warmup"],
    )
    def test_accepts_a_well_formed_ppo_config(self, make_config):
        mc = make_config()
        check_single_controller_compatibility(mc)
        validate_single_controller_config(mc)

    def test_ppo_validation_accepts_sampling_overrides_only_when_enabled(self) -> None:
        mc = _ppo_master_config(megatron_enabled=True)
        mc.policy["megatron_cfg"]["pipeline_model_parallel_size"] = 1
        mc.value["megatron_cfg"]["pipeline_model_parallel_size"] = 1
        mc.policy["generation"].update(
            temperature=1.0,
            val_temperature=0.7,
            top_p=1.0,
            val_top_p=0.9,
            top_k=None,
            val_top_k=17,
        )
        with pytest.raises(ValueError, match="set them equal to"):
            check_incompatible_config(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)
        mc.ppo.val_period = 2
        check_incompatible_config(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize(
        ("field", "value"),
        [("val_temperature", 2.1), ("val_top_p", 0.0), ("val_top_k", -2)],
    )
    def test_ppo_rejects_invalid_validation_sampling(
        self, field: str, value: float
    ) -> None:
        mc = _ppo_master_config(megatron_enabled=True)
        mc.ppo.val_period = 2
        generation = mc.policy["generation"]
        generation.update(val_temperature=0.7, val_top_p=1.0, val_top_k=None)
        generation[field] = value
        with pytest.raises(ValueError, match=field):
            check_cross_section(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize(
        ("field", "message"),
        [
            ("val_batch_size", "Validation batch size"),
            ("max_val_samples", "max_val_samples"),
        ],
    )
    def test_ppo_rejects_zero_validation_size(self, field: str, message: str) -> None:
        mc = _ppo_master_config(megatron_enabled=True)
        mc.ppo.val_period = 2
        setattr(mc.ppo, field, 0)
        with pytest.raises(ValueError, match=message):
            check_single_controller_compatibility(mc)

    def test_ppo_validation_allows_only_reported_checkpoint_metrics(self) -> None:
        mc = _ppo_master_config(megatron_enabled=True)
        mc.ppo.val_period = 10
        mc.checkpointing.enabled = True
        mc.checkpointing.metric_name = "val:accuracy"
        check_other(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

        mc.checkpointing.metric_name = "val:pass_k"
        with pytest.raises(ValueError, match="pass_k"):
            check_other(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

        mc.ppo.val_num_generations_per_prompt = 2
        mc.ppo.stop_at_validation_metric = "pass_k"
        mc.ppo.stop_at_validation_threshold = 0.5
        check_single_controller(mc)
        check_other(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize(
        ("val_period", "metric", "threshold", "match"),
        [
            (10, "accuracy", None, "Set both stop_at_validation_metric"),
            (10, None, 0.5, "Set both stop_at_validation_metric"),
            (0, "accuracy", 0.5, "require validation to be enabled"),
            (10, "pass_k", 0.5, "pass_k"),
        ],
    )
    def test_ppo_validation_rejects_invalid_early_stop_config(
        self, val_period: int, metric: str | None, threshold: float | None, match: str
    ) -> None:
        mc = _ppo_master_config(megatron_enabled=True)
        mc.ppo.val_period = val_period
        mc.ppo.stop_at_validation_metric = metric
        mc.ppo.stop_at_validation_threshold = threshold
        with pytest.raises(ValueError, match=match):
            check_other(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize("mode", ["megatron", "sglang", "dynamo", "gym"])
    def test_ppo_validation_requires_native_direct_vllm(self, mode: str) -> None:
        mc = _ppo_master_config(megatron_enabled=True)
        mc.ppo.val_at_end = True
        if mode == "gym":
            mc.policy["generation"]["vllm_cfg"].update(
                async_engine=True, expose_http_server=True
            )
            mc.env["should_use_nemo_gym"] = True
        elif mode in ("megatron", "sglang"):
            mc.policy["generation"]["backend"] = mode
        else:
            mc.policy["generation"]["dynamo"] = True

        with pytest.raises(ValueError, match="SingleController validation"):
            check_single_controller(mc)

    def test_rejects_message_penalties_without_nemo_gym(self):
        mc = _ppo_master_config()
        assert mc.ppo is not None
        mc.ppo.invalid_tool_call_advantage = -5.0

        with pytest.raises(
            ValueError, match="ppo.invalid_tool_call_advantage.*NeMo-Gym"
        ):
            check_common(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize("missing", ["value", "value_loss_fn"])
    def test_rejects_ppo_without_its_critic_blocks(self, missing):
        mc = _ppo_master_config(**{missing: None})

        with pytest.raises(ValueError, match=f"needs `{missing}`"):
            check_single_controller_compatibility(mc)

    def test_rejects_value_block_without_ppo_block(self):
        """A value model nothing builds is a silently-downgraded PPO run."""
        mc = _make_master_config(value=_value_config())

        with pytest.raises(ValueError, match="the `ppo` block is absent"):
            check_single_controller_compatibility(mc)

    def test_vlm_architecture_signature_uses_media_structure(self):
        from nemo_rl.algorithms.single_controller_utils.config import (
            _vlm_architecture_signature,
        )

        config = SimpleNamespace(
            model_type="qwen2_5_vl",
            architectures=["Qwen2_5_VLForConditionalGeneration"],
            get_text_config=lambda: SimpleNamespace(model_type="qwen2"),
            vision_config=SimpleNamespace(model_type="qwen2_5_vl_vision"),
            image_token_id=151655,
            video_token_id=151656,
            vision_start_token_id=151652,
            vision_end_token_id=151653,
        )
        with patch(
            "transformers.AutoConfig.from_pretrained", return_value=config
        ) as load:
            signature = _vlm_architecture_signature(
                "/models/policy", {"revision": "validated"}
            )

        load.assert_called_once_with(
            "/models/policy", trust_remote_code=True, revision="validated"
        )
        assert signature == (
            "qwen2_5_vl",
            ("Qwen2_5_VLForConditionalGeneration",),
            "qwen2",
            "qwen2_5_vl_vision",
            (
                ("image_token_id", 151655),
                ("video_token_id", 151656),
                ("vision_start_token_id", 151652),
                ("vision_end_token_id", 151653),
            ),
        )

    def test_vlm_tokenizer_signature_uses_vocab_and_special_tokens(self):
        from nemo_rl.algorithms.single_controller_utils.config import (
            _vlm_tokenizer_signature,
        )

        tokenizer = SimpleNamespace(
            get_vocab=lambda: {"<image>": 2, "answer": 1},
            bos_token_id=10,
            eos_token_id=11,
            pad_token_id=12,
            unk_token_id=13,
            sep_token_id=None,
            cls_token_id=None,
            mask_token_id=None,
        )
        with patch(
            "transformers.AutoTokenizer.from_pretrained", return_value=tokenizer
        ) as load:
            signature = _vlm_tokenizer_signature(
                {
                    "name": "/tokenizers/policy",
                    "tokenizer_kwargs": {"use_fast": False},
                },
                "/models/fallback",
            )

        load.assert_called_once_with(
            "/tokenizers/policy", trust_remote_code=True, use_fast=False
        )
        assert signature[0] == 2
        assert len(signature[1]) == 64
        assert signature[2] == (10, 11, 12, 13, None, None, None)

    def test_rejects_vlm_ppo_without_both_model_names(self):
        mc = _ppo_master_config()
        mc.policy["is_vlm"] = True
        assert mc.value is not None
        mc.value["model_name"] = ""

        with pytest.raises(
            ValueError, match="requires model_name for both the policy and critic"
        ):
            check_single_controller_compatibility(mc)

    def test_rejects_vlm_policy_with_a_different_critic_model(self):
        mc = _ppo_master_config()
        mc.policy["is_vlm"] = True
        mc.policy["model_name"] = "Qwen/Qwen2.5-VL-3B-Instruct"

        with (
            patch(
                "nemo_rl.algorithms.single_controller_utils.config._vlm_architecture_signature",
                side_effect=[("qwen2_5_vl",), ("qwen3",)],
            ),
            pytest.raises(ValueError, match="compatible policy and critic VLM"),
        ):
            validate_single_controller_config(mc)

    def test_accepts_vlm_policy_with_the_same_vlm_critic(self):
        mc = _ppo_master_config()
        mc.policy["is_vlm"] = True
        mc.policy["model_name"] = "Qwen/Qwen2.5-VL-3B-Instruct"
        mc.policy["tokenizer"]["name"] = mc.policy["model_name"]
        assert mc.value is not None
        mc.value["model_name"] = mc.policy["model_name"]
        mc.value["tokenizer"]["name"] = mc.policy["model_name"]

        validate_single_controller_config(mc)

    def test_accepts_compatible_vlm_checkpoints_at_different_paths(self):
        mc = _ppo_master_config()
        mc.policy["is_vlm"] = True
        mc.policy["model_name"] = "/checkpoints/policy-vlm"
        mc.policy["tokenizer"]["name"] = "/tokenizers/policy"
        assert mc.value is not None
        mc.value["model_name"] = "/checkpoints/value-vlm"
        mc.value["tokenizer"]["name"] = "/tokenizers/value"

        with (
            patch(
                "nemo_rl.algorithms.single_controller_utils.config._vlm_architecture_signature",
                side_effect=[("qwen2_5_vl",), ("qwen2_5_vl",)],
            ),
            patch(
                "nemo_rl.algorithms.single_controller_utils.config._vlm_tokenizer_signature",
                side_effect=[("same-vocab",), ("same-vocab",)],
            ),
        ):
            validate_single_controller_config(mc)

    def test_rejects_vlm_critic_with_an_incompatible_tokenizer(self):
        mc = _ppo_master_config()
        mc.policy["is_vlm"] = True
        mc.policy["model_name"] = "/checkpoints/policy-vlm"
        mc.policy["tokenizer"]["name"] = "/tokenizers/policy"
        assert mc.value is not None
        mc.value["model_name"] = "/checkpoints/value-vlm"
        mc.value["tokenizer"]["name"] = "/tokenizers/value"

        with (
            patch(
                "nemo_rl.algorithms.single_controller_utils.config._vlm_architecture_signature",
                side_effect=[("qwen2_5_vl",), ("qwen2_5_vl",)],
            ),
            patch(
                "nemo_rl.algorithms.single_controller_utils.config._vlm_tokenizer_signature",
                side_effect=[("policy-vocab",), ("value-vocab",)],
            ),
            pytest.raises(ValueError, match="compatible policy and critic tokenizers"),
        ):
            validate_single_controller_config(mc)

    @pytest.mark.parametrize("critic_epochs", [1, 2])
    def test_accepts_streaming_with_one_policy_epoch(self, critic_epochs):
        mc = _ppo_master_config(min_groups_for_streaming_train=1, megatron_enabled=True)
        mc.ppo.ppo_epochs = 1
        mc.ppo.critic_ppo_epochs = critic_epochs
        mc.ppo.adv_estimator.normalize_advantages = False

        check_single_controller_compatibility(mc)

    def test_rejects_streaming_with_multiple_policy_epochs(self):
        mc = _ppo_master_config(min_groups_for_streaming_train=1, megatron_enabled=True)
        mc.ppo.ppo_epochs = 2
        mc.ppo.adv_estimator.normalize_advantages = False

        with pytest.raises(ValueError, match=r"ppo\.ppo_epochs.*1"):
            check_single_controller_compatibility(mc)

    def test_full_batch_retains_multiple_policy_epochs(self):
        mc = _ppo_master_config()
        mc.ppo.ppo_epochs = 2

        check_single_controller_compatibility(mc)

    @pytest.mark.parametrize(
        ("min_groups", "normalize_advantages", "expect_error"),
        [(1, True, True), (1, False, False), (_NUM_PROMPTS_PER_STEP, True, False)],
        ids=["streaming-normalized", "streaming-unnormalized", "full-batch"],
    )
    def test_chunk_normalization_requires_full_batch(
        self, min_groups: int, normalize_advantages: bool, expect_error: bool
    ) -> None:
        mc = _ppo_master_config(
            min_groups_for_streaming_train=min_groups, megatron_enabled=True
        )
        mc.ppo.ppo_epochs = 1
        mc.ppo.adv_estimator.normalize_advantages = normalize_advantages

        if expect_error:
            with pytest.raises(ValueError, match="normalize_advantages.*min_groups"):
                validate_single_controller_config(mc)
        else:
            validate_single_controller_config(mc)

    def test_rejects_streaming_without_megatron_policy(self):
        mc = _ppo_master_config(min_groups_for_streaming_train=1)
        mc.ppo.ppo_epochs = 1
        mc.ppo.adv_estimator.normalize_advantages = False

        mc.policy["precision"] = "bfloat16"
        mc.policy["automodel_cfg"] = {
            "enabled": True,
            "tensor_parallel_size": 1,
            "cpu_offload": False,
        }
        with pytest.raises(ValueError, match="ppo.*Automodel"):
            check_single_controller(mc)

    @pytest.mark.parametrize("fsdp_key", ["use_custom_fsdp", "use_megatron_fsdp"])
    def test_rejects_streaming_with_megatron_fsdp(self, fsdp_key):
        mc = _ppo_master_config(min_groups_for_streaming_train=1, megatron_enabled=True)
        mc.ppo.ppo_epochs = 1
        mc.ppo.adv_estimator.normalize_advantages = False
        mc.policy["megatron_cfg"]["distributed_data_parallel_config"] = {fsdp_key: True}

        with pytest.raises(ValueError, match="classic Megatron DDP"):
            check_single_controller(mc)

    @pytest.mark.parametrize(
        ("use_distributed_optimizer", "overlap_param_gather", "fp8_param"),
        [
            (True, False, True),
            (True, True, True),
            (False, False, True),
            (True, True, False),
        ],
        ids=["shared", "shared-overlap", "unsharded", "compute-only"],
    )
    def test_streaming_mxfp8_guard_only_rejects_shared_gradient_buffers(
        self, use_distributed_optimizer, overlap_param_gather, fp8_param
    ):
        mc = _ppo_master_config(min_groups_for_streaming_train=1, megatron_enabled=True)
        mc.ppo.ppo_epochs = 1
        mc.ppo.adv_estimator.normalize_advantages = False
        mc.policy["megatron_cfg"]["distributed_data_parallel_config"] = {
            "overlap_param_gather": overlap_param_gather
        }
        mc.policy["megatron_cfg"]["optimizer"] = {
            "use_distributed_optimizer": use_distributed_optimizer
        }
        mc.policy["megatron_cfg"]["fp8_cfg"] = {
            "enabled": True,
            "fp8_param": fp8_param,
            "fp8_recipe": "mxfp8",
        }

        if use_distributed_optimizer and fp8_param:
            with pytest.raises(ValueError, match="MXFP8.*distributed optimizer"):
                check_single_controller(mc)
        else:
            check_single_controller(mc)

    def test_rejects_value_global_batch_size_mismatch(self):
        mc = _ppo_master_config(value=_value_config(train_global_batch_size=4))

        with pytest.raises(
            ValueError,
            match=r"must equal value.train_global_batch_size \(4\)",
        ):
            check_single_controller_compatibility(mc)

    @pytest.mark.parametrize(
        "sampler_config",
        [WindowedSamplerConfig(), WeightFifoSamplerConfig()],
        ids=lambda cfg: cfg.name,
    )
    def test_rejects_samplers_that_drop_rollouts_by_weight_version(
        self, sampler_config
    ):
        """Critic warmup advances the version while the policy is frozen, so a
        version-based sampler would evict rollouts that are not actually stale."""
        mc = _ppo_master_config()
        mc.async_rl.sampler = sampler_config

        with pytest.raises(
            ValueError,
            match=rf"async_rl.sampler.name='{sampler_config.name}'",
        ):
            check_single_controller(mc)

    @pytest.mark.parametrize("warmup_steps", [0, 2])
    def test_accepts_ready_first_with_importance_sampling(
        self, warmup_steps: int
    ) -> None:
        mc = _ppo_master_config()
        mc.ppo.policy_training_start_step = warmup_steps
        mc.async_rl.sampler = ReadyFirstSamplerConfig()
        mc.loss_fn.use_importance_sampling_correction = True
        mc.loss_fn.force_on_policy_ratio = False

        check_single_controller_compatibility(mc)

    def test_ready_first_requires_sampling_policy_correction(self) -> None:
        mc = _ppo_master_config()
        mc.async_rl.sampler = ReadyFirstSamplerConfig()
        mc.loss_fn.use_importance_sampling_correction = False
        mc.loss_fn.force_on_policy_ratio = False

        with pytest.raises(ValueError, match="use_importance_sampling_correction=true"):
            check_single_controller_compatibility(mc)

    @pytest.mark.parametrize("ready_first", [False, True])
    def test_forced_ratio_requires_one_policy_epoch(self, ready_first: bool) -> None:
        mc = _ppo_master_config()
        if ready_first:
            mc.async_rl.sampler = ReadyFirstSamplerConfig()
        mc.loss_fn.use_importance_sampling_correction = True
        mc.loss_fn.force_on_policy_ratio = True
        mc.ppo.ppo_epochs = 4

        with pytest.raises(ValueError, match="requires ppo.ppo_epochs=1"):
            check_common(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_reward_kl_requires_policy_logprobs(self) -> None:
        mc = _ppo_master_config()
        mc.ppo.ppo_epochs = 1
        mc.ppo.skip_reference_policy_logprobs_calculation = False
        mc.loss_fn.force_on_policy_ratio = True
        mc.loss_fn.use_kl_in_reward = True
        mc.loss_fn.reference_policy_kl_penalty = 0.01

        with pytest.raises(ValueError, match=r"ppo\.seq_logprob_error_threshold"):
            check_common(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

        mc.ppo.seq_logprob_error_threshold = 1.05
        check_common(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize("ready_first", [False, True])
    def test_accepts_forced_ratio_with_one_policy_epoch(
        self, ready_first: bool
    ) -> None:
        mc = _ppo_master_config()
        if ready_first:
            mc.async_rl.sampler = ReadyFirstSamplerConfig()
        mc.loss_fn.use_importance_sampling_correction = True
        mc.loss_fn.force_on_policy_ratio = True
        mc.ppo.ppo_epochs = 1

        check_common(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @staticmethod
    def _warmup_ckpt_config(*, constant_structure: bool) -> MasterConfig:
        mc = _ppo_master_config(megatron_enabled=True)
        mc.ppo.policy_training_start_step = 2
        mc.policy["megatron_cfg"]["checkpoint"] = {
            "ckpt_assume_constant_structure": constant_structure
        }
        mc.checkpointing.enabled = True
        mc.checkpointing.save_optimizer = True
        return mc

    def test_rejects_constant_ckpt_structure_with_warmup(self):
        """The policy optimizer first appears when warmup ends, so one cached
        layout cannot describe both states."""
        mc = self._warmup_ckpt_config(constant_structure=True)

        with pytest.raises(ValueError, match="ckpt_assume_constant_structure=true"):
            check_common(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_accepts_varying_ckpt_structure_with_warmup(self):
        check_common(
            self._warmup_ckpt_config(constant_structure=False),
            entrypoint=EntryPoint.SINGLE_CONTROLLER,
        )

    @staticmethod
    def _privileged_config(
        *,
        value_seq_len: int = 352,
        builder: str = "ground_truth_privilege_prefix",
    ) -> MasterConfig:
        mc = _ppo_master_config()
        mc.value["max_total_sequence_length"] = value_seq_len
        mc.value["privileged_value"] = PrivilegedValueConfig(
            enabled=True,
            max_total_tokens=64,
            prefix_builder_fqn=(
                f"nemo_rl.algorithms.ppo_utils.{builder}.build_privilege_prefix"
            ),
        )
        return mc

    def test_accepts_a_privileged_value_with_room_for_the_block(self):
        # policy 32 + budget (64 + 256 template slack)
        check_single_controller_compatibility(
            self._privileged_config(value_seq_len=352)
        )

    def test_rejects_a_privileged_value_without_room_for_the_block(self):
        mc = self._privileged_config(value_seq_len=351)

        with pytest.raises(ValueError, match="value.max_total_sequence_length"):
            check_single_controller_compatibility(mc)

    def test_rejects_a_privileged_value_packing_budget_without_room(self):
        mc = self._privileged_config(value_seq_len=352)
        mc.value["sequence_packing"] = {
            "enabled": True,
            "train_mb_tokens": 352,
            "logprob_mb_tokens": 351,
        }

        with pytest.raises(
            ValueError, match="value.sequence_packing.logprob_mb_tokens"
        ):
            check_single_controller_compatibility(mc)

    def test_rejects_a_privileged_value_with_split_value_training(self):
        mc = self._privileged_config(value_seq_len=352)
        mc.ppo.value_training_mode = "split"

        with pytest.raises(ValueError, match="value_training_mode=whole_batch"):
            check_single_controller_compatibility(mc)

    @pytest.mark.parametrize("value_seq_len", [351, 352])
    @pytest.mark.parametrize("training_mode", ["whole_batch", "split"])
    def test_forest_privileged_value_preserves_training_constraints(
        self, value_seq_len: int, training_mode: str
    ) -> None:
        mc = self._privileged_config(value_seq_len=value_seq_len)
        mc.token_capture.enabled = True
        mc.token_capture.forest = ForestConfig(enabled=True)
        mc.env["should_use_nemo_gym"] = True
        mc.ppo.value_training_mode = training_mode
        for model_config in (mc.policy, mc.value):
            model_config["megatron_cfg"]["enabled"] = True
            model_config["sequence_packing"] = {"enabled": False}
            model_config["logprob_batch_size"] = 1
        if training_mode == "split":
            with pytest.raises(ValueError, match="value_training_mode=whole_batch"):
                check_single_controller_compatibility(mc)
        elif value_seq_len < 352:
            with pytest.raises(ValueError, match="value.max_total_sequence_length"):
                check_single_controller_compatibility(mc)
        else:
            check_single_controller_compatibility(mc)

    def test_rejects_an_unloadable_privileged_value_prefix_builder(self):
        mc = self._privileged_config(builder="no_such_module")

        with pytest.raises(ImportError, match="no_such_module"):
            validate_single_controller_config(mc)

    def test_runs_the_prefix_builder_kwargs_startup_check(self):
        # The SWE builder's hook requires caps; the block carries none.
        mc = self._privileged_config(builder="swe_privilege_prefix")

        with pytest.raises(ValueError, match="caps"):
            validate_single_controller_config(mc)

    def test_disabled_privileged_value_needs_no_extra_room(self):
        mc = _ppo_master_config()
        mc.value["max_total_sequence_length"] = 32
        mc.value["privileged_value"] = PrivilegedValueConfigDisabled(enabled=False)

        check_single_controller_compatibility(mc)

    def test_accepts_dapo_reward_shaping_on_a_ppo_run(self) -> None:
        """SC setup accepts a validated PPO reward-shaping configuration."""
        mc = _ppo_master_config()
        mc.ppo.reward_shaping = RewardShapingConfig(
            enabled=True,
            overlong_buffer_length=512,
            overlong_buffer_penalty=1,
            max_response_length=4096,
        )

        validate_single_controller_config(mc)

    @pytest.mark.parametrize("use_gym", [False, True])
    def test_length_penalty_requires_gym(self, use_gym):
        mc = _make_master_config()
        mc.grpo.length_penalty = LengthPenaltyConfig()
        mc.env = {"should_use_nemo_gym": use_gym}
        if use_gym:
            check_common(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)
        else:
            with pytest.raises(ValueError, match="length_penalty requires"):
                check_common(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize("use_gym", [False, True])
    def test_prioritize_later_turns_requires_gym(self, use_gym):
        mc = _make_master_config()
        mc.env = {"should_use_nemo_gym": use_gym}
        mc.policy["generation"]["vllm_cfg"] = {
            "async_engine": True,
            "expose_http_server": True,
            "prioritize_later_turns": True,
        }
        mc.policy["generation"]["vllm_kwargs"] = {"scheduling_policy": "priority"}
        if use_gym:
            check_generation_compatibility(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)
        else:
            with pytest.raises(
                ValueError, match="prioritize_later_turns requires NeMo-Gym"
            ):
                check_generation_compatibility(
                    mc, entrypoint=EntryPoint.SINGLE_CONTROLLER
                )

    @pytest.mark.parametrize("algorithm", ["grpo", "ppo"])
    def test_accepts_absent_length_penalty(self, algorithm: str):
        # GRPO with length_penalty: null, and PPO (whose config has no such
        # field) both pass.
        mc = _make_master_config() if algorithm == "grpo" else _ppo_master_config()
        if algorithm == "grpo":
            mc.grpo.length_penalty = None

        validate_single_controller_config(mc)

    def test_ppo_rejects_length_penalty(self):
        mc = _ppo_master_config(megatron_enabled=True)
        mc.policy["megatron_cfg"]["pipeline_model_parallel_size"] = 1
        mc.value["megatron_cfg"]["pipeline_model_parallel_size"] = 1
        mc.policy["generation"].update(
            temperature=1.0,
            val_temperature=1.0,
            top_p=1.0,
            val_top_p=1.0,
            top_k=None,
            val_top_k=None,
        )
        mc.ppo = mc.ppo.model_copy(update={"length_penalty": LengthPenaltyConfig()})

        with pytest.raises(ValueError, match="ppo.length_penalty.*SingleController"):
            check_unsupported_feature(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_rejects_automodel_critic(self):
        mc = _ppo_master_config(
            megatron_enabled=True, value=_value_config(megatron_enabled=False)
        )
        mc.policy["megatron_cfg"]["pipeline_model_parallel_size"] = 1
        mc.value["automodel_cfg"]["context_parallel_size"] = 1

        with pytest.raises(ValueError, match="Automodel critic.*SingleController PPO"):
            check_unsupported_feature(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_forest_rejects_length_penalty(self):
        # Forest discards the scored response before length is measured.
        mc = _make_master_config()
        mc.grpo.length_penalty = LengthPenaltyConfig()
        mc.token_capture.enabled = True
        mc.token_capture.forest = ForestConfig(enabled=True)
        with pytest.raises(ValueError, match="grpo.length_penalty.*Forest training"):
            check_single_controller(mc)

    @pytest.mark.parametrize("algorithm", ["grpo", "ppo"])
    def test_accepts_overlong_filtering(self, algorithm: str):
        mc = _make_master_config() if algorithm == "grpo" else _ppo_master_config()
        getattr(mc, algorithm).overlong_filtering = True

        validate_single_controller_config(mc)

    @pytest.mark.parametrize(
        "field", ["max_skipped_prompts", "max_consecutive_dropped_prompts"]
    )
    def test_rejects_a_drop_budget_under_ppo(self, field):
        """A drop shortens the step; the critic shards against the configured size."""
        mc = _ppo_master_config()
        setattr(mc.async_rl.rollout_failure, field, 1)

        with pytest.raises(ValueError, match=r"max_skipped_prompts=0"):
            check_single_controller(mc)

    def test_warmup_window_below_the_steady_window_is_rejected(self):
        mc = _ppo_master_config()
        mc.ppo.policy_training_start_step = 1
        mc.async_rl.sampler.max_lookahead_versions = 2
        mc.async_rl.sampler.warmup_lookahead_versions = 1
        with pytest.raises(
            ValueError, match="greater than or equal to max_lookahead_versions"
        ):
            check_single_controller_compatibility(mc)

    def test_rejects_warmup_lookahead_on_a_grpo_run(self):
        """GRPO never widens the window, but capacity is still sized for it."""
        mc = _make_master_config()
        mc.async_rl.sampler.warmup_lookahead_versions = 2

        with pytest.raises(ValueError, match="PPO critic-warmup knob"):
            check_single_controller_compatibility(mc)

    def test_rejects_warmup_lookahead_without_critic_warmup_on_a_ppo_run(self):
        """With policy_training_start_step=0 there is no window to widen."""
        mc = _ppo_master_config()
        mc.async_rl.sampler.warmup_lookahead_versions = 2

        with pytest.raises(ValueError, match="no frozen-policy window to widen"):
            check_single_controller_compatibility(mc)

    def test_rejects_a_negative_reference_policy_kl_penalty(self):
        with pytest.raises(ValueError, match="reference_policy_kl_penalty"):
            ClippedPGLossConfig(reference_policy_kl_penalty=-0.1)

    @pytest.mark.parametrize(
        "make_config", [_ppo_master_config, _make_master_config], ids=["ppo", "grpo"]
    )
    def test_rejects_colocated_generation(self, make_config):
        """SC never sleeps generation, so the engine would hold GPUs all step."""
        mc = make_config()
        mc.policy["generation"]["colocated"]["enabled"] = True

        with pytest.raises(ValueError, match="colocated.enabled=false"):
            check_generation(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize(
        "make_config", [_ppo_master_config, _make_master_config], ids=["ppo", "grpo"]
    )
    @pytest.mark.parametrize("epochs", [-1, 0], ids=["negative", "zero"])
    def test_rejects_a_non_positive_max_num_epochs(self, make_config, epochs):
        """docs/guides/ppo.md tells async-PPO users to set -1; carried onto SC it
        makes the rollout pump's epoch gate unsatisfiable and the run exits 0."""
        mc = make_config()
        get_algo_config(mc).max_num_epochs = epochs

        with pytest.raises(ValueError, match="trains zero steps"):
            check_single_controller_compatibility(mc)

    @pytest.mark.parametrize(
        "make_config", [_ppo_master_config, _make_master_config], ids=["ppo", "grpo"]
    )
    def test_rejects_a_batch_multiplier_that_cannot_take_effect(self, make_config):
        """The SC dataloader batches num_prompts_per_step directly, so nothing
        over-generates. Checked with the filter off too, since the knob is inert
        either way and a user who sets it has sized their run around it."""
        mc = make_config()
        get_algo_config(mc).batch_multiplier = 1.5

        with pytest.raises(ValueError, match="batch_multiplier"):
            check_single_controller_compatibility(mc)

    def test_grpo_is_free_to_use_any_sampler(self):
        mc = _make_master_config()
        mc.async_rl.sampler = WindowedSamplerConfig()

        validate_single_controller_config(mc)


def _dynamic_sampling_config(
    *,
    on_dropped_prompt: str = "replace",
    sampler: str = "in_order",
    num_generations_per_prompt: int = _NUM_GENERATIONS_PER_PROMPT,
    max_gen_batches: int = 10,
    # This reserve controls rollout-failure replacements, not dynamic sampling.
    replacement_reserve_prompts: int = _NUM_PROMPTS_PER_STEP,
) -> MasterConfig:
    """A GRPO SC config with dynamic sampling on and the knobs it validates."""
    mc = _make_master_config()
    mc.grpo.use_dynamic_sampling = True
    mc.grpo.dynamic_sampling_max_gen_batches = max_gen_batches
    mc.grpo.num_generations_per_prompt = num_generations_per_prompt
    mc.policy["train_global_batch_size"] = (
        _NUM_PROMPTS_PER_STEP * num_generations_per_prompt
    )
    if sampler == "ready_first":
        # ready_first trains on groups from older policies, so it needs the correction.
        mc.loss_fn = ClippedPGLossConfig(
            reference_policy_kl_penalty=0.0, use_importance_sampling_correction=True
        )
    sampler_cfg = {"name": sampler}
    if sampler == "custom":
        sampler_cfg["target"] = (
            "nemo_rl.algorithms.async_utils.staleness_sampler:InOrderSampler"
        )
    mc.async_rl = AsyncRLConfig(
        min_groups_for_streaming_train=_NUM_PROMPTS_PER_STEP,
        max_buffered_rollouts=_NUM_PROMPTS_PER_STEP * 2,
        sampler=sampler_cfg,
        rollout_failure={
            "on_dropped_prompt": on_dropped_prompt,
            "replacement_reserve_prompts": replacement_reserve_prompts,
        },
    )
    return mc


class TestDynamicSamplingValidation:
    """Dynamic sampling needs a substitute for every filtered group, or steps shrink."""

    @pytest.mark.parametrize("estimator", ["reinforce_plus_plus", "opd"])
    def test_rejects_estimators_with_nonzero_constant_reward_advantages(
        self, estimator
    ):
        mc = _dynamic_sampling_config()
        mc.grpo.adv_estimator.name = estimator
        with pytest.raises(ValueError, match="requires grpo.adv_estimator.name='grpo'"):
            check_single_controller_compatibility(mc)

    @pytest.mark.parametrize(
        "key", ["invalid_tool_call_advantage", "malformed_thinking_advantage"]
    )
    @pytest.mark.parametrize("value", [-1.0, 1.0])
    def test_rejects_nonzero_message_advantage_overrides(self, key, value):
        mc = _dynamic_sampling_config()
        setattr(mc.grpo, key, value)
        with pytest.raises(ValueError, match=f"grpo.{key} to be 0 or null"):
            check_single_controller_compatibility(mc)

    @pytest.mark.parametrize("value", [0.0, None])
    def test_accepts_zero_or_absent_message_advantage_overrides(self, value):
        mc = _dynamic_sampling_config()
        mc.env["should_use_nemo_gym"] = True
        mc.policy["generation"]["vllm_cfg"] = {
            "async_engine": True,
            "expose_http_server": True,
        }
        mc.grpo.invalid_tool_call_advantage = value
        mc.grpo.malformed_thinking_advantage = value
        check_single_controller_compatibility(mc)

    def test_accepts_replace_with_a_stamping_sampler(self):
        validate_single_controller_config(_dynamic_sampling_config())

    def test_accepts_a_custom_sampler(self):
        validate_single_controller_config(_dynamic_sampling_config(sampler="custom"))

    @pytest.mark.parametrize(
        "target",
        [
            "nemo_rl.algorithms.async_utils.staleness_sampler:WeightFifoSampler",
            "tests.unit.single_controller.test_sampler_interface:InheritedWeightFifoSampler",
        ],
    )
    def test_rejects_custom_fixed_weight_selection(self, target):
        mc = _dynamic_sampling_config()
        mc.async_rl.sampler = CustomSamplerConfig(
            target=target, max_staleness_versions=0
        )

        with pytest.raises(
            ValueError, match="requires a complete batch from one weight"
        ):
            validate_single_controller_config(mc)

    def test_rejects_custom_without_selection_declaration(self):
        mc = _dynamic_sampling_config()
        mc.async_rl.sampler = CustomSamplerConfig(
            target="tests.unit.single_controller.test_sampler_interface:NoDropAccounting"
        )

        with pytest.raises(TypeError, match="requires_single_weight_batch"):
            validate_single_controller_config(mc)

    def test_rejects_custom_fixed_weight_policy_before_cluster_allocation(self):
        mc = _dynamic_sampling_config()
        mc.async_rl.sampler = CustomSamplerConfig(
            target="nemo_rl.algorithms.async_utils.staleness_sampler:WeightFifoSampler",
            max_staleness_versions=0,
        )

        with patch.object(sc_setup_mod, "_build_clusters") as build_clusters:
            with pytest.raises(
                ValueError, match="requires a complete batch from one weight"
            ):
                setup_single_controller(mc, MagicMock())

        build_clusters.assert_not_called()

    def test_accepts_shrink_because_filtering_replaces_regardless(self):
        # Filtering replaces uniform groups even when rollout failures shrink.
        validate_single_controller_config(
            _dynamic_sampling_config(on_dropped_prompt="shrink")
        )

    def test_accepts_token_capture(self):
        mc = _dynamic_sampling_config()
        mc.token_capture.enabled = True

        validate_single_controller_config(mc)

    def test_rejects_a_single_generation_per_prompt(self):
        mc = _dynamic_sampling_config(num_generations_per_prompt=1)
        with pytest.raises(ValueError, match="num_generations_per_prompt >= 2"):
            check_common(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_rejects_a_zero_generation_batch_allowance(self):
        mc = _dynamic_sampling_config(max_gen_batches=0)

        with pytest.raises(
            ValueError, match="dynamic_sampling_max_gen_batches must be >= 1"
        ):
            check_common(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    @pytest.mark.parametrize(
        ("mode", "reserve"),
        [
            ("shrink", 0),
            ("shrink", 1),
            ("replace", 1),
            ("replace", _NUM_PROMPTS_PER_STEP),
        ],
    )
    def test_filter_pool_is_independent_of_failure_reserve(
        self, mode: str, reserve: int
    ) -> None:
        mc = _dynamic_sampling_config(
            on_dropped_prompt=mode, replacement_reserve_prompts=reserve
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            validate_single_controller_config(mc)

    @pytest.mark.parametrize("sampler", ["windowed", "ready_first"])
    def test_accepts_the_samplers_that_stamp_no_target_step(self, sampler):
        validate_single_controller_config(_dynamic_sampling_config(sampler=sampler))

    def test_ppo_rejects_dynamic_sampling_outright(self):
        mc = _ppo_master_config()
        mc.ppo.use_dynamic_sampling = True

        with pytest.raises(ValueError, match="GRPO-only"):
            check_single_controller_compatibility(mc)

    def test_ppo_rejects_dynamic_sampling_even_when_grpo_requirements_are_met(self):
        # PPO advantages depend on the critic, so uniform rewards can still train.
        mc = _ppo_master_config()
        mc.ppo.use_dynamic_sampling = True
        mc.async_rl = AsyncRLConfig(
            min_groups_for_streaming_train=_NUM_PROMPTS_PER_STEP,
            max_buffered_rollouts=_NUM_PROMPTS_PER_STEP * 2,
            sampler={"name": "in_order"},
            rollout_failure={"on_dropped_prompt": "replace"},
        )

        with pytest.raises(ValueError, match="GRPO-only"):
            check_single_controller_compatibility(mc)


class TestAdvantageEstimatorSelection:
    def test_ppo_gets_gae_with_the_configured_lambdas(self):
        mc = _ppo_master_config(
            ppo=PPOConfig.model_construct(
                adv_estimator=GAEConfig(gae_lambda=0.9, gae_gamma=0.99),
                **_STEP_CONFIG,
            )
        )

        estimator = sc_setup_mod._build_advantage_estimator(mc)

        assert isinstance(estimator, GeneralizedAdvantageEstimator)
        assert estimator.gae_lambda == 0.9
        assert estimator.gae_gamma == 0.99

    def test_grpo_delegates_to_the_group_relative_factory(self):
        mc = _make_master_config()
        sentinel = MagicMock(name="grpo_estimator")

        with patch(
            "nemo_rl.algorithms.grpo._create_advantage_estimator",
            return_value=sentinel,
        ) as mock_factory:
            assert sc_setup_mod._build_advantage_estimator(mc) is sentinel

        mock_factory.assert_called_once_with(mc)


class TestMegatronTrainIters:
    @pytest.mark.parametrize(
        (
            "ppo_epochs",
            "policy_training_start_step",
            "expected_policy",
            "expected_value",
        ),
        [
            (1, 0, 7, 7),
            (3, 0, 21, 21),
            (3, 2, 15, 21),
            (3, 7, 1, 21),
        ],
    )
    def test_injects_into_both_policy_and_value(
        self,
        ppo_epochs,
        policy_training_start_step,
        expected_policy,
        expected_value,
    ):
        """Each scheduler budget matches its model's optimizer update count."""
        mc = _ppo_master_config(
            megatron_enabled=True,
            ppo=PPOConfig.model_construct(
                max_num_steps=7,
                ppo_epochs=ppo_epochs,
                critic_ppo_epochs=ppo_epochs,
                policy_training_start_step=policy_training_start_step,
                **_STEP_CONFIG,
            ),
        )

        sc_setup_mod._maybe_inject_megatron_train_iters(mc)

        assert mc.policy["megatron_cfg"]["train_iters"] == expected_policy
        assert mc.value["megatron_cfg"]["train_iters"] == expected_value

    def test_injects_distinct_policy_and_value_budgets(self):
        mc = _ppo_master_config(
            megatron_enabled=True,
            ppo=PPOConfig.model_construct(
                max_num_steps=7,
                ppo_epochs=1,
                critic_ppo_epochs=3,
                **_STEP_CONFIG,
            ),
        )

        sc_setup_mod._maybe_inject_megatron_train_iters(mc)

        assert mc.policy["megatron_cfg"]["train_iters"] == 7
        assert mc.value["megatron_cfg"]["train_iters"] == 21

    def test_skips_a_critic_on_a_non_megatron_backend(self):
        mc = _ppo_master_config(megatron_enabled=False, max_num_steps=7)

        sc_setup_mod._maybe_inject_megatron_train_iters(mc)

        assert "train_iters" not in mc.value["megatron_cfg"]


def test_build_value_forwards_algorithm_seed(monkeypatch):
    value = MagicMock(name="value")
    value_factory = MagicMock(return_value=value)
    times = iter((10.0, 12.5))
    monkeypatch.setattr(sc_setup_mod, "TQValue", value_factory)
    monkeypatch.setattr(sc_setup_mod.time, "perf_counter", lambda: next(times))

    cluster = MagicMock(name="train_cluster")
    tokenizer = MagicMock(name="tokenizer")
    master_config = _ppo_master_config()
    weights_path = Path("value/weights")
    optimizer_path = Path("value/optimizer")

    actual, elapsed = sc_setup_mod._build_value(
        cluster,
        master_config,
        tokenizer,
        seed=123,
        weights_path=weights_path,
        optimizer_path=optimizer_path,
    )

    assert actual is value
    assert elapsed == 2.5
    value_factory.assert_called_once_with(
        cluster=cluster,
        config=master_config.value,
        tokenizer=tokenizer,
        seed=123,
        name_prefix="lm_value",
        weights_path=weights_path,
        optimizer_path=optimizer_path,
        init_optimizer=True,
        dp_cfg=master_config.data_plane,
    )


@pytest.fixture
def patched_ppo_factories():
    """Patch every external factory the PPO setup path calls."""
    fake_dataloader = MagicMock(name="dataloader")
    fake_dataloader.__len__ = MagicMock(return_value=4)
    fake_policy = MagicMock(name="policy")
    fake_value = MagicMock(name="value")
    fake_policy.sharding_annotations.get_axis_size.return_value = 1
    fake_value.sharding_annotations.get_axis_size.return_value = 1

    with (
        patch.object(
            sc_setup_mod,
            "setup_response_data",
            return_value=(list(range(8)), None, {"math": MagicMock()}, {}),
        ),
        patch.object(sc_setup_mod, "StatefulDataLoader", return_value=fake_dataloader),
        patch.object(
            sc_setup_mod,
            "_build_clusters",
            return_value=(
                MagicMock(name="train"),
                MagicMock(name="inference"),
                None,
                None,
            ),
        ),
        patch.object(
            sc_setup_mod, "_build_generation", return_value=(MagicMock(), 0.0)
        ),
        patch.object(
            sc_setup_mod, "_build_trainer", return_value=(fake_policy, 1.0)
        ) as mock_trainer,
        patch.object(
            sc_setup_mod, "_build_value", return_value=(fake_value, 2.0)
        ) as mock_value,
        patch.object(sc_setup_mod, "build_data_plane_client", return_value=MagicMock()),
        patch.object(
            sc_setup_mod, "create_weight_synchronizer", return_value=MagicMock()
        ),
        patch.object(sc_setup_mod, "ClippedPGLossFn", return_value=MagicMock()),
        patch(
            "nemo_rl.algorithms.grpo._create_advantage_estimator",
            return_value=MagicMock(),
        ),
        patch.object(sc_setup_mod, "_generation_max_seq_len", return_value=32),
    ):
        yield {
            "_build_trainer": mock_trainer,
            "_build_value": mock_value,
            "policy": fake_policy,
            "value": fake_value,
        }


class TestSetupBuildsTheCritic:
    @pytest.mark.parametrize("shared_node", [False, True])
    def test_dedicated_value_claims_distinct_nodes_and_resident_worker(
        self, patched_ppo_factories, shared_node: bool
    ) -> None:
        mc = _ppo_master_config()
        mc.cluster = ClusterConfig(num_nodes=3, gpus_per_node=8)
        mc.policy["megatron_cfg"]["enabled"] = True
        mc.policy["generation"]["colocated"]["resources"] = {
            "gpus_per_node": 8,
            "num_nodes": 1,
        }
        mc.value["dedicated"] = True
        mc.value["resources"] = ValueResourcesConfig(num_nodes=1)
        train_cluster = MagicMock(name="train_cluster")
        inference_cluster = MagicMock(name="inference_cluster")
        value_cluster = MagicMock(name="value_cluster")
        train_cluster.node_count.return_value = 1
        value_cluster.node_count.return_value = 1
        train_cluster.get_available_addresses_and_ports_batch.return_value = [
            ("policy-node", 1000)
        ]
        value_cluster.get_available_addresses_and_ports_batch.return_value = [
            ("policy-node" if shared_node else "value-node", 1000)
        ]

        with (
            patch.object(
                sc_setup_mod,
                "_build_clusters",
                return_value=(train_cluster, inference_cluster, value_cluster, None),
            ),
            patch(
                "nemo_rl.data_plane.mooncake_storage_unit.plan_storage_unit_nodes",
                return_value=None,
            ) as plan_storage,
        ):
            if shared_node:
                with pytest.raises(RuntimeError, match="share physical nodes"):
                    setup_single_controller(mc, tokenizer=MagicMock(pad_token_id=0))
                patched_ppo_factories["_build_value"].assert_not_called()
                return
            setup_single_controller(mc, tokenizer=MagicMock(pad_token_id=0))

        assert patched_ppo_factories["_build_value"].call_args.args[0] is value_cluster
        patched_ppo_factories["value"].prepare_for_training.assert_called_once_with()
        patched_ppo_factories["policy"].offload_to_cpu.assert_not_called()
        assert plan_storage.call_args.args[1]["value"] is value_cluster

    def test_actor_args_carry_the_critic_and_its_loss(self, patched_ppo_factories):
        mc = _ppo_master_config()

        actor_args, timing = setup_single_controller(
            mc, tokenizer=MagicMock(pad_token_id=0)
        )

        assert actor_args.value_handle is patched_ppo_factories["value"]
        assert isinstance(actor_args.value_loss_fn, MseValueLossFn)
        assert timing.value_init_time_s == 2.0

    def test_policy_steps_off_the_gpu_while_the_critic_loads(
        self, patched_ppo_factories
    ):
        """Both worker groups sit on the training cluster; leaving the policy
        resident through the critic's init is what OOMs a tight fit."""
        calls: list[str] = []
        policy = patched_ppo_factories["policy"]
        value = patched_ppo_factories["value"]
        policy.offload_to_cpu.side_effect = lambda: calls.append("policy.offload")
        policy.prepare_for_training.side_effect = lambda: calls.append("policy.onload")
        value.finish_training.side_effect = lambda: calls.append("critic.finish")
        patched_ppo_factories["_build_value"].side_effect = lambda *a, **k: (
            calls.append("critic.build"),
            (value, 2.0),
        )[1]

        setup_single_controller(
            _ppo_master_config(), tokenizer=MagicMock(pad_token_id=0)
        )

        assert calls == [
            "policy.offload",
            "critic.build",
            "critic.finish",
            "policy.onload",
        ]

    def test_grpo_run_builds_no_critic(self, patched_ppo_factories):
        actor_args, timing = setup_single_controller(
            _make_master_config(), tokenizer=MagicMock(pad_token_id=0)
        )

        patched_ppo_factories["_build_value"].assert_not_called()
        assert actor_args.value_handle is None
        assert actor_args.value_loss_fn is None
        assert timing.value_init_time_s is None
        patched_ppo_factories["policy"].offload_to_cpu.assert_not_called()


class TestValueWarmStart:
    def test_fresh_run_takes_warm_start_weights_but_not_its_optimizer(
        self, patched_ppo_factories, tmp_path
    ):
        """The seed's Adam state and scheduler step count belong to the run that
        produced it, so a warm start rebuilds both and only the weights carry
        over."""
        seed = tmp_path / "critic_pretrain" / "step_370"
        (seed / "value" / "weights").mkdir(parents=True)
        (seed / "value" / "optimizer").mkdir()
        mc = _ppo_master_config(
            ppo=PPOConfig.model_construct(
                max_num_steps=100,
                warm_start_value_checkpoint=str(seed),
                **_STEP_CONFIG,
            )
        )
        mc.checkpointing.checkpoint_dir = str(tmp_path / "run")

        setup_single_controller(mc, tokenizer=MagicMock(pad_token_id=0))

        value_kwargs = patched_ppo_factories["_build_value"].call_args.kwargs
        assert value_kwargs["weights_path"] == seed / "value" / "weights"
        assert value_kwargs["optimizer_path"] is None
        # The policy is untouched by a warm start: pi_0 comes from the base model.
        trainer_kwargs = patched_ppo_factories["_build_trainer"].call_args.kwargs
        assert trainer_kwargs["weights_path"] is None

    def test_unset_leaves_the_critic_cold(self, patched_ppo_factories, tmp_path):
        mc = _ppo_master_config()
        mc.checkpointing.checkpoint_dir = str(tmp_path / "run")

        setup_single_controller(mc, tokenizer=MagicMock(pad_token_id=0))

        value_kwargs = patched_ppo_factories["_build_value"].call_args.kwargs
        assert value_kwargs["seed"] == 42
        assert value_kwargs["weights_path"] is None
        assert value_kwargs["optimizer_path"] is None

    @pytest.mark.parametrize(
        ("warm_start", "message"),
        [
            ("", "warm_start_value_checkpoint is empty"),
            ("{tmp}/typo", "would silently start cold"),
        ],
        ids=["empty_string", "typo"],
    )
    def test_rejects_a_warm_start_that_does_not_resolve(
        self, patched_ppo_factories, tmp_path, warm_start, message
    ):
        """get_resume_paths never stats the path, so an unresolvable one would
        train a cold critic behind the line claiming a warm start. A Hydra
        override written as `key=` with an unset variable arrives as ""."""
        mc = _ppo_master_config(
            ppo=PPOConfig.model_construct(
                max_num_steps=100,
                warm_start_value_checkpoint=warm_start.format(tmp=tmp_path),
                **_STEP_CONFIG,
            )
        )
        mc.checkpointing.checkpoint_dir = str(tmp_path / "run")

        with pytest.raises(ValueError, match=message):
            setup_single_controller(mc, tokenizer=MagicMock(pad_token_id=0))

        patched_ppo_factories["_build_value"].assert_not_called()

    def test_resume_ignores_the_warm_start(self, patched_ppo_factories, tmp_path):
        """Re-seeding a resumed run would discard the critic's own progress, so
        the run's checkpoint has to win over the key left in the config."""
        seed = tmp_path / "critic_pretrain" / "step_370"
        (seed / "value" / "weights").mkdir(parents=True)
        (seed / "value" / "optimizer").mkdir()
        step_5 = tmp_path / "run" / "step_5"
        for component in ("policy", "value"):
            (step_5 / component / "weights").mkdir(parents=True)
            (step_5 / component / "optimizer").mkdir()
        (step_5 / "training_info.json").write_text("{}")
        mc = _ppo_master_config(
            ppo=PPOConfig.model_construct(
                max_num_steps=100,
                warm_start_value_checkpoint=str(seed),
                **_STEP_CONFIG,
            )
        )
        mc.checkpointing.checkpoint_dir = str(tmp_path / "run")

        with patch.object(sc_setup_mod, "load_dataloader_state"):
            setup_single_controller(mc, tokenizer=MagicMock(pad_token_id=0))

        value_kwargs = patched_ppo_factories["_build_value"].call_args.kwargs
        assert value_kwargs["weights_path"] == step_5 / "value" / "weights"
        assert value_kwargs["optimizer_path"] == step_5 / "value" / "optimizer"


def _cluster_config(mc: MasterConfig, *, colocated: bool, backend: str) -> MasterConfig:
    """Fill in the cluster / generation keys _build_clusters reads."""
    mc.cluster = ClusterConfig(num_nodes=1, gpus_per_node=8)
    mc.policy["generation"] = {
        "backend": backend,
        "colocated": {
            "enabled": colocated,
            "resources": {"gpus_per_node": None if colocated else 2, "num_nodes": None},
        },
    }
    return mc


class TestTrainClusterSizesForTheCritic:
    """The critic shares the training GPUs, so it needs its own worker-group slot.

    The colocated cases call _build_clusters directly, bypassing the validator that
    rejects colocated.enabled=true; they pin its arithmetic, not a usable mode.
    """

    @pytest.fixture
    def fake_cluster(self):
        with patch.object(sc_setup_mod, "RayVirtualCluster") as cls:
            cls.side_effect = lambda **kwargs: MagicMock(kwargs=kwargs)
            yield cls

    def test_dedicated_value_uses_separate_cluster(self, fake_cluster):
        master_config = _cluster_config(
            _ppo_master_config(), colocated=False, backend="vllm"
        )
        master_config.cluster = ClusterConfig(num_nodes=5, gpus_per_node=8)
        master_config.policy["generation"]["colocated"]["resources"] = {
            "gpus_per_node": 8,
            "num_nodes": 1,
        }
        master_config.value["dedicated"] = True
        master_config.value["resources"] = ValueResourcesConfig(num_nodes=2)

        train, inference, value, _ = sc_setup_mod._build_clusters(master_config)

        assert train.kwargs["bundle_ct_per_node_list"] == [8, 8]
        assert inference.kwargs["bundle_ct_per_node_list"] == [8]
        assert value.kwargs["bundle_ct_per_node_list"] == [8, 8]
        assert train.kwargs["max_colocated_worker_groups"] == 1
        assert value.kwargs["max_colocated_worker_groups"] == 1

    @pytest.mark.parametrize(
        ("make_config", "colocated", "backend", "expected_train_groups"),
        [
            (_ppo_master_config, False, "vllm", 2),
            (_make_master_config, False, "vllm", 1),
            (_ppo_master_config, True, "vllm", 3),
            (_make_master_config, True, "vllm", 2),
            # The megatron backend generates from the policy's own workers.
            (_ppo_master_config, True, "megatron", 2),
        ],
        ids=[
            "noncolocated_ppo",
            "noncolocated_grpo",
            "colocated_ppo",
            "colocated_grpo",
            "colocated_ppo_megatron_generation",
        ],
    )
    def test_worker_group_slots(
        self, fake_cluster, make_config, colocated, backend, expected_train_groups
    ):
        mc = _cluster_config(make_config(), colocated=colocated, backend=backend)

        train, inference, value, _teacher_topology = sc_setup_mod._build_clusters(mc)

        assert train.kwargs["max_colocated_worker_groups"] == expected_train_groups
        assert value is None
        if colocated:
            assert train is inference
        else:
            # The critic never lands on the inference cluster.
            assert inference.kwargs["max_colocated_worker_groups"] == 1


def _in_loss_ppo_config(*, streaming: bool = False) -> MasterConfig:
    mc = _ppo_master_config(
        megatron_enabled=True,
        min_groups_for_streaming_train=1 if streaming else _NUM_PROMPTS_PER_STEP,
    )
    mc.ppo.ppo_epochs = 1
    mc.ppo.seq_logprob_error_threshold = 2.0
    mc.loss_fn.seq_logprob_error_in_loss = True
    mc.loss_fn.force_on_policy_ratio = True
    mc.loss_fn.normalization = "global_token_mean"
    mc.ppo.adv_estimator.normalize_advantages = False
    return mc


class TestInLossSeqFilterForPPO:
    def test_rejects_normalization_before_in_loss_filtering(self) -> None:
        mc = _in_loss_ppo_config()
        mc.ppo.adv_estimator.normalize_advantages = True

        with pytest.raises(ValueError, match="normalize_advantages"):
            check_common(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

        mc.loss_fn.seq_logprob_error_in_loss = False
        validate_single_controller_config(mc)
        assert not skip_policy_logprob(mc.loss_fn, mc.ppo)

    @pytest.mark.parametrize("streaming", [False, True])
    def test_accepts_one_policy_epoch_and_skips_policy_logprobs(
        self, streaming: bool
    ) -> None:
        mc = _in_loss_ppo_config(streaming=streaming)

        validate_single_controller_config(mc)
        assert skip_policy_logprob(mc.loss_fn, mc.ppo)

    def test_rejects_multiple_policy_epochs(self) -> None:
        mc = _in_loss_ppo_config()
        mc.ppo.ppo_epochs = 4

        with pytest.raises(ValueError, match="requires ppo.ppo_epochs=1"):
            check_common(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    def test_rejects_kl_in_reward(self) -> None:
        mc = _in_loss_ppo_config()
        mc.loss_fn.use_kl_in_reward = True

        with pytest.raises(ValueError, match="without use_kl_in_reward"):
            check_common(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_dynamic_sampling_rejects_weight_fifo():
    with pytest.raises(ValueError, match="cannot be combined with.*weight_fifo"):
        validate_single_controller_config(
            _dynamic_sampling_config(sampler="weight_fifo")
        )
