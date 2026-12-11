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

import runpy
import sys

import pytest
from omegaconf import OmegaConf

# Importing nemo_gym moves the repository root behind site-packages on sys.path,
# so the repository's examples package must be bound first.
from examples.nemo_gym.launch_osworld_v2_cc import (
    CONFIG_PATH,
    FLASHREINFORCE_CONFIG_PATH,
    MOLT_CHECKPOINT_CONFIG_PATH,
    MOLT_CONFIG_PATH,
    compose_and_validate_config,
    parse_args,
)
from nemo_rl.algorithms.grpo import MasterConfig as LegacyGRPOConfig
from nemo_rl.algorithms.single_controller_utils.config import (
    forest_execution_row_multiple,
)
from nemo_rl.utils.config import load_config, register_omegaconf_resolvers
from nemo_rl.utils.outdated_config_checks import check_outdated_config

pytestmark = pytest.mark.nemo_gym


@pytest.fixture(autouse=True)
def _osworld_gym_environment(monkeypatch):
    monkeypatch.setenv("OSWORLD_CACHE_ROOT", "/cache/osworld")
    monkeypatch.setenv("OPENSANDBOX_BASE_URL", "opensandbox.example")
    monkeypatch.setenv("OPENSANDBOX_API_KEY", "test-key")


def _resolve_gym_config(config):
    # Only cross-repo profile checks need Gym; RL schema tests must still run
    # when the optional Gym package isn't installed.
    gym_config = pytest.importorskip("nemo_gym.config.global_config")
    return gym_config.GlobalConfigDictParser().parse(
        gym_config.GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.create(
                config.env["nemo_gym"]
                | {
                    "policy_base_url": "http://unused.invalid/v1",
                    "policy_api_key": "test-key",
                    "policy_model_name": config.policy["model_name"],
                }
            ),
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            offline=True,
        )
    )


@pytest.mark.parametrize("external_harness", [False, True])
def test_flashreinforce_recipe_reads_harness_and_sampling_environment(
    monkeypatch, external_harness
):
    settings = {
        "OSWORLD_CANONICAL_HARNESS_ROOT": "/harness",
        "OSWORLD_CANONICAL_AGENT_SHA256": "1" * 64,
        "OSWORLD_CANONICAL_FEEDBACK_SHA256": "2" * 64,
        "OSWORLD_RLVR_FUNCTIONS_ROOT": "/rlvr/tmp_funcs",
        "OSWORLD_TOP_P": "0.95",
    }
    for name, value in settings.items():
        if external_harness:
            monkeypatch.setenv(name, value)
        else:
            monkeypatch.delenv(name, raising=False)

    register_omegaconf_resolvers()
    recipe = load_config(FLASHREINFORCE_CONFIG_PATH)
    agent = (
        recipe.env.nemo_gym.osworld_nano_omni_agent.responses_api_agents.osworld_agent
    )
    options = agent.agent_kwargs.canonical_harness
    assert recipe.policy.generation.top_p == (0.95 if external_harness else 1.0)
    assert agent.frozen_evaluator_root == (
        "/rlvr/tmp_funcs" if external_harness else None
    )
    assert OmegaConf.to_container(options, resolve=True) == {
        "root": "/harness" if external_harness else None,
        "agent_sha256": "1" * 64 if external_harness else None,
        "feedback_sha256": "2" * 64 if external_harness else None,
    }


def test_osworld_v2_recipe_composes_to_initial_cc_envelope(monkeypatch):
    monkeypatch.setenv("NANO_OMNI_MODEL_NAME", "/models/nemotron-omni")
    monkeypatch.setenv(
        "NANO_OMNI_CHAT_TEMPLATE",
        "/models/nemotron-omni/chat_template.jinja",
    )
    monkeypatch.setenv("OSWORLD_GRPO_TRAIN_DATA", "/data/osworld-train.jsonl")

    config = compose_and_validate_config([])

    assert config.grpo is not None
    assert config.ppo is None
    assert config.grpo.num_prompts_per_step == 1
    assert config.grpo.num_generations_per_prompt == 2
    assert config.grpo.max_rollout_turns == 1
    assert config.grpo.max_num_steps == 1
    assert config.policy["train_global_batch_size"] == 2
    assert config.policy["train_global_batch_size"] == (
        config.grpo.num_prompts_per_step * config.grpo.num_generations_per_prompt
    )

    assert config.data_plane["enabled"] is True
    assert config.data_plane["impl"] == "transfer_queue"
    assert config.data_plane["backend"] == "simple"
    assert config.token_capture.enabled is True
    assert config.token_capture.forest.enabled is True
    assert config.token_capture.forest.selection_policy == "returned_history"
    assert config.token_capture.defer_routed_experts_to_policy is False

    assert config.async_rl.sampler.name == "in_order"
    assert config.async_rl.sampler.max_lookahead_versions == 0
    assert config.async_rl.sampler.warmup_lookahead_versions is None
    assert config.async_rl.min_groups_for_streaming_train == 1
    assert config.async_rl.max_inflight_prompts == 1
    assert config.async_rl.max_buffered_rollouts == 1
    failure = config.async_rl.rollout_failure
    assert failure.max_infra_attempts_per_prompt == 1
    assert failure.max_data_attempts_per_prompt == 1
    assert failure.max_skipped_prompts == 0
    assert failure.max_consecutive_dropped_prompts == 0
    assert failure.min_step_batch_fraction == 1
    assert failure.on_dropped_prompt == "shrink"
    assert failure.nemo_gym.max_row_attempts == 1

    assert config.grpo.async_grpo is None
    assert config.grpo.adv_estimator.name == "grpo"
    assert config.grpo.advantage_clip_low is None
    assert config.grpo.advantage_clip_high is None
    assert config.grpo.seq_logprob_error_threshold is None
    assert config.grpo.use_dynamic_sampling is False
    assert config.grpo.reward_shaping.enabled is False
    assert config.grpo.reward_scaling.enabled is False
    assert config.loss_fn.resolved_normalization == "global_token_mean"
    assert config.loss_fn.sequence_level_importance_ratios is False
    assert config.loss_fn.truncated_importance_sampling_type is None
    assert config.loss_fn.disable_ppo_ratio is False
    assert config.loss_fn.use_kl_in_reward is False
    assert config.loss_fn.positive_example_nll_weight == 0
    assert config.on_policy_distillation is None

    assert config.checkpointing.enabled is False
    assert "pretrained_checkpoint" not in config.checkpointing
    assert config.rollout_checkpointing.snapshot_attempt_interval_s is None
    assert config.grpo.val_period == 0
    assert config.grpo.val_at_start is False
    assert config.grpo.val_at_end is False
    assert config.data["validation"] is None
    assert config.data["use_multiple_dataloader"] is False
    assert config.data["default"]["repeat"] == 1


@pytest.mark.parametrize("checkpoint", [False, True])
def test_osworld_eval_recipe_uses_current_grpo_config(monkeypatch, checkpoint):
    monkeypatch.setenv("NANO_OMNI_MODEL_NAME", "/models/omni")
    monkeypatch.setenv("NANO_OMNI_CHAT_TEMPLATE", "/models/omni/template")
    monkeypatch.setenv("OSWORLD_GRPO_VAL_DATA", "/data/eval.jsonl")
    monkeypatch.delenv("OSWORLD_GRPO_TRAIN_DATA", raising=False)
    monkeypatch.setenv("OSWORLD_EVAL_CHECKPOINT_DIR", "/checkpoints/eval")
    suffix = "checkpoint_inference_v1_parity" if checkpoint else "inference_v1_parity"
    path = CONFIG_PATH.with_name(f"grpo_nemotron_omni_30ba3b_osworld_v2_{suffix}.yaml")
    register_omegaconf_resolvers()
    raw = OmegaConf.to_container(load_config(path), resolve=True)
    check_outdated_config(raw)
    config = LegacyGRPOConfig.model_validate(raw)
    assert config.grpo.val_at_start
    assert config.grpo.val_at_resume is checkpoint
    assert not raw["token_capture"]["forest"]["enabled"]
    assert config.loss_fn.resolved_normalization == "global_token_mean"


@pytest.mark.parametrize("checkpoint", [False, True])
def test_osworld_eval_recipe_resolves_agent_profile(monkeypatch, checkpoint):
    monkeypatch.setenv("NANO_OMNI_MODEL_NAME", "/models/omni")
    monkeypatch.setenv("NANO_OMNI_CHAT_TEMPLATE", "/models/omni/template")
    monkeypatch.setenv("OSWORLD_GRPO_VAL_DATA", "/data/eval.jsonl")
    monkeypatch.delenv("OSWORLD_GRPO_TRAIN_DATA", raising=False)
    monkeypatch.setenv("OSWORLD_HISTORY_LAYOUT", "chat_compaction")
    monkeypatch.setenv("OSWORLD_REWARD_MODE", "raw")
    monkeypatch.setenv("OSWORLD_EVAL_CHECKPOINT_DIR", "/checkpoints/eval")
    suffix = "checkpoint_inference_v1_parity" if checkpoint else "inference_v1_parity"
    path = CONFIG_PATH.with_name(f"grpo_nemotron_omni_30ba3b_osworld_v2_{suffix}.yaml")
    register_omegaconf_resolvers()
    raw = OmegaConf.to_container(load_config(path), resolve=True)
    config = LegacyGRPOConfig.model_validate(raw)

    gym = _resolve_gym_config(config)
    agent = gym.osworld_nano_omni_agent.responses_api_agents.osworld_agent
    assert agent.asset_input_jsonl == "/data/eval.jsonl"
    assert agent.history_policy.name == "fixed"
    assert dict(agent.history_policy.params) == {"keep_images": 2}
    assert agent.agent_kwargs.history_layout == "osworld"
    gym_root = CONFIG_PATH.resolve().parents[2] / "3rdparty/Gym-workspace/Gym"
    reward_from_score = runpy.run_path(
        str(gym_root / "responses_api_agents/osworld_agent/reward_modes.py")
    )["reward_from_score"]
    assert reward_from_score(agent.reward_mode, 0.75, "DONE") == 0.0
    assert reward_from_score(agent.reward_mode, 1.0, "DONE") == 1.0


def test_osworld_v2_recipe_uses_expected_gym_context_management(monkeypatch):
    monkeypatch.setenv("NANO_OMNI_MODEL_NAME", "/models/nemotron-omni")
    monkeypatch.setenv(
        "NANO_OMNI_CHAT_TEMPLATE",
        "/models/nemotron-omni/chat_template.jinja",
    )
    monkeypatch.setenv("OSWORLD_GRPO_TRAIN_DATA", "/data/osworld-train.jsonl")

    config = compose_and_validate_config([])
    gym = config.env["nemo_gym"]

    assert gym["config_paths"] == [
        "benchmarks/osworld/configs/osworld_nemo_rl_opensandbox.yaml",
    ]
    assert all("vllm_model_for_training" not in path for path in gym["config_paths"])
    assert (
        gym["policy_model"]["responses_api_models"]["vllm_model"][
            "return_token_id_information"
        ]
        is False
    )

    resolved = _resolve_gym_config(config)
    agent = resolved.osworld_nano_omni_agent.responses_api_agents.osworld_agent
    assert agent.max_steps == 150
    assert agent.concurrency == 8
    assert agent.runner_name == "nemotron_v3_nano_omni_agent"
    assert agent.history_policy.name == "hysteresis"
    assert agent.history_policy.params.low_water == 3
    assert agent.history_policy.params.high_water == 10
    assert "keep_images" not in agent.history_policy.params
    assert agent.exact_trace_transport_version == 3
    assert agent.sandbox_provider == "osworld_opensandbox"
    assert agent.sandbox_spec.provider_options.extensions.poolRef == "osworld-kvm"

    generation = config.policy["generation"]
    assert generation["backend"] == "vllm"
    assert generation["colocated"]["enabled"] is False
    assert generation["vllm_cfg"]["logprobs_mode"] == "processed_logprobs"
    assert generation["vllm_kwargs"]["limit_mm_per_prompt"] == {"image": 9}


def test_osworld_v2_recipe_resolves_paired_gym_configs(monkeypatch):
    monkeypatch.setenv("NANO_OMNI_MODEL_NAME", "/models/nemotron-omni")
    monkeypatch.setenv(
        "NANO_OMNI_CHAT_TEMPLATE",
        "/models/nemotron-omni/chat_template.jinja",
    )
    monkeypatch.setenv("OSWORLD_GRPO_TRAIN_DATA", "/data/osworld-train.jsonl")

    config = compose_and_validate_config([])
    gym_config = _resolve_gym_config(config)

    agent = gym_config.osworld_nano_omni_agent.responses_api_agents.osworld_agent
    assert agent.entrypoint == "app.py"
    assert agent.runner_name == "nemotron_v3_nano_omni_agent"
    assert agent.exact_trace_transport_version == 3
    assert (
        gym_config.policy_model.responses_api_models.vllm_model.return_token_id_information
        is False
    )
    request_kwargs = (
        gym_config.policy_model.responses_api_models.vllm_model.chat_template_kwargs
    )
    server_kwargs = config.policy["generation"]["vllm_cfg"][
        "http_server_serving_chat_kwargs"
    ]["default_chat_template_kwargs"]
    assert request_kwargs.truncate_history_thinking is False
    assert (
        request_kwargs.truncate_history_thinking
        == server_kwargs["truncate_history_thinking"]
        == config.policy["tokenizer"]["chat_template_kwargs"][
            "truncate_history_thinking"
        ]
    )


def test_osworld_v2_molt_b8k8_recipe_composes_and_validates(monkeypatch):
    monkeypatch.setenv("NANO_OMNI_MODEL_NAME", "/models/nemotron-omni")
    monkeypatch.setenv(
        "NANO_OMNI_CHAT_TEMPLATE",
        "/models/nemotron-omni/chat_template.jinja",
    )
    monkeypatch.setenv("OSWORLD_GRPO_TRAIN_DATA", "/data/osworld-train.jsonl")
    monkeypatch.delenv("OSWORLD_MAX_PARALLEL_ROLLOUTS", raising=False)

    config = compose_and_validate_config(
        ["logger.log_dir=/logs/molt-override"], config_path=MOLT_CONFIG_PATH
    )

    assert config.logger.log_dir == "/logs/molt-override"
    assert config.grpo is not None
    assert config.policy["train_global_batch_size"] == (
        config.grpo.num_prompts_per_step * config.grpo.num_generations_per_prompt
    )
    assert config.grpo.adv_estimator.name == "reinforce_plus_plus"
    assert config.grpo.adv_estimator.minus_baseline is True
    assert config.grpo.masked_reward_policy == "include"
    scaling = config.grpo.reward_scaling
    assert scaling.enabled is True
    assert (scaling.source_min, scaling.source_max) == (0.0, 1.0)
    assert (scaling.target_min, scaling.target_max) == (0.0, 1.0)

    assert config.async_rl.sampler.name == "windowed"

    loss = config.loss_fn
    assert loss.use_importance_sampling_correction is True
    assert loss.truncated_importance_sampling_type == "seq-mask-tis"
    assert loss.sequence_level_importance_ratios is False
    assert loss.resolved_normalization == "global_token_mean"
    assert loss.force_on_policy_ratio is True

    assert config.policy["router_replay"]["enabled"] is True
    for dp_size in (1, 2):
        assert (
            forest_execution_row_multiple(config, config.grpo, policy_dp=dp_size)
            == dp_size
        )
    megatron = config.policy["megatron_cfg"]
    # Failed-owner placeholders must not change routing state.
    assert megatron["freeze_moe_router"] is True
    assert megatron["moe_router_bias_update_rate"] == 0.0

    assert config.checkpointing.enabled is False
    assert config.rollout_checkpointing.snapshot_attempt_interval_s is None

    gym_config = _resolve_gym_config(config)
    resolved_agent = (
        gym_config.osworld_nano_omni_agent.responses_api_agents.osworld_agent
    )
    assert resolved_agent.max_steps == 150
    assert resolved_agent.concurrency == 8
    assert resolved_agent.history_policy.name == "hysteresis"
    assert resolved_agent.exact_trace_transport_version == 3
    assert resolved_agent.reward_mode == "raw"
    assert resolved_agent.rollout_timeout_s == 1200
    assert dict(resolved_agent.agent_kwargs) == {
        "history_layout": "cc_chat",
        "cc_keep_last_groups": 2,
        "cc_max_active_images": 10,
        "cc_actions_per_chunk": 100,
        "cc_chunk_turns_as_generated": True,
        "cc_prompt_token_guard": 38000,
        "assistant_history_replay": "raw_full",
        "legacy_response_parser": True,
        "parse_retries": 1,
        "validate_python_syntax": False,
        "require_clean_finish": False,
        "train_invalid_terminal_call": True,
        "unterminated_episode_policy": "fail",
        "context_overflow_policy": "stop",
        "context_prompt_token_limit": None,
        "mask_context_limit": False,
    }

    monkeypatch.setenv("OSWORLD_MAX_STEPS", "20")
    monkeypatch.setenv("OSWORLD_HISTORY_LAYOUT", "osworld")
    monkeypatch.setenv("OSWORLD_MAX_PARALLEL_ROLLOUTS", "4")
    smoke_config = compose_and_validate_config([], config_path=MOLT_CONFIG_PATH)
    smoke_agent = _resolve_gym_config(
        smoke_config
    ).osworld_nano_omni_agent.responses_api_agents.osworld_agent
    assert smoke_agent.max_steps == 20
    assert smoke_agent.concurrency == 4
    assert smoke_agent.agent_kwargs.history_layout == "osworld"


def test_launcher_selects_molt_recipe_and_preserves_hydra_overrides(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "launch_osworld_v2_cc.py",
            "--molt-b8k8",
            "--validate-only",
            "logger.log_dir=/logs/molt",
        ],
    )

    args, overrides = parse_args()

    assert args.molt_b8k8 is True
    assert args.validate_only is True
    assert overrides == ["logger.log_dir=/logs/molt"]


def test_osworld_v2_molt_checkpoint_recipe_composes_and_validates(monkeypatch):
    monkeypatch.setenv("NANO_OMNI_MODEL_NAME", "/models/nemotron-omni")
    monkeypatch.setenv(
        "NANO_OMNI_CHAT_TEMPLATE",
        "/models/nemotron-omni/chat_template.jinja",
    )
    monkeypatch.setenv("OSWORLD_GRPO_TRAIN_DATA", "/data/osworld-train.jsonl")
    monkeypatch.setenv("OSWORLD_CHECKPOINT_DIR", "/checkpoints/osworld-v2")

    config = compose_and_validate_config([], config_path=MOLT_CHECKPOINT_CONFIG_PATH)

    assert config.checkpointing.enabled is True
    assert config.checkpointing.checkpoint_dir == "/checkpoints/osworld-v2"
    assert config.checkpointing.save_optimizer is True
    assert config.checkpointing.save_data_plane is True
    assert config.policy["megatron_cfg"]["checkpoint"]["async_save"] is False
    assert config.rollout_checkpointing.snapshot_attempt_interval_s is None
    assert config.rollout_checkpointing.restore_mode == "trainer_checkpoint"


def test_launcher_selects_molt_checkpoint_recipe(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "launch_osworld_v2_cc.py",
            "--molt-b8k8-checkpoint",
            "--validate-only",
        ],
    )

    args, overrides = parse_args()

    assert args.molt_b8k8 is False
    assert args.molt_b8k8_checkpoint is True
    assert args.validate_only is True
    assert overrides == []


def test_osworld_v2_flashreinforce_recipe_composes_and_validates(monkeypatch):
    monkeypatch.setenv("NANO_OMNI_MODEL_NAME", "/models/nemotron-omni")
    monkeypatch.setenv(
        "NANO_OMNI_CHAT_TEMPLATE",
        "/models/nemotron-omni/chat_template.jinja",
    )
    monkeypatch.setenv("OSWORLD_GRPO_TRAIN_DATA", "/data/osworld-train.jsonl")
    monkeypatch.setenv("OSWORLD_CHECKPOINT_DIR", "/checkpoints/osworld-fr")
    monkeypatch.delenv("OSWORLD_HISTORY_LAYOUT", raising=False)

    raw = load_config(FLASHREINFORCE_CONFIG_PATH)
    check_outdated_config(OmegaConf.to_container(raw, resolve=False))
    compose_and_validate_config([], config_path=FLASHREINFORCE_CONFIG_PATH)


@pytest.mark.parametrize(
    ("env_layout", "expected_layout"),
    [(None, "osworld"), ("custom_layout", "custom_layout")],
)
def test_flashreinforce_recipe_overrides_inherited_history_layout(
    monkeypatch, env_layout, expected_layout
):
    monkeypatch.setenv("NANO_OMNI_MODEL_NAME", "/models/nemotron-omni")
    monkeypatch.setenv(
        "NANO_OMNI_CHAT_TEMPLATE",
        "/models/nemotron-omni/chat_template.jinja",
    )
    monkeypatch.setenv("OSWORLD_GRPO_TRAIN_DATA", "/data/osworld-train.jsonl")
    monkeypatch.setenv("OSWORLD_CHECKPOINT_DIR", "/checkpoints/osworld-fr")
    if env_layout is None:
        monkeypatch.delenv("OSWORLD_HISTORY_LAYOUT", raising=False)
    else:
        monkeypatch.setenv("OSWORLD_HISTORY_LAYOUT", env_layout)

    config = compose_and_validate_config([], config_path=FLASHREINFORCE_CONFIG_PATH)
    agent_kwargs = config.env["nemo_gym"]["osworld_nano_omni_agent"][
        "responses_api_agents"
    ]["osworld_agent"]["agent_kwargs"]
    # The parent Molt recipe sets history_layout to cc_chat, which
    # CanonicalNemotronAgent rejects at construction time.
    assert agent_kwargs["history_layout"] == expected_layout
    assert agent_kwargs["assistant_history_replay"] == "raw_full"
    assert agent_kwargs["legacy_response_parser"] is True
    assert agent_kwargs["context_overflow_policy"] == "stop"


def test_launcher_selects_flashreinforce_recipe(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "launch_osworld_v2_cc.py",
            "--flashreinforce-b32n4",
            "--validate-only",
        ],
    )

    args, overrides = parse_args()

    assert args.molt_b8k8 is False
    assert args.molt_b8k8_checkpoint is False
    assert args.flashreinforce_b32n4 is True
    assert args.validate_only is True
    assert overrides == []
