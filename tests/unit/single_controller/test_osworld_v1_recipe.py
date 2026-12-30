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

import os
import runpy
from importlib import import_module
from pathlib import Path

import pytest
from omegaconf import OmegaConf
from omegaconf.errors import InterpolationResolutionError

from nemo_rl.algorithms.grpo import MasterConfig as LegacyGRPOConfig
from nemo_rl.algorithms.grpo import (
    _resolve_grpo_checkpoint,
    _validation_early_stop_message,
)
from nemo_rl.algorithms.single_controller_utils.config import (
    forest_execution_row_multiple,
    validate_single_controller_config,
)
from nemo_rl.algorithms.single_controller_utils.entrypoint_utils import _load_config
from nemo_rl.config import EntryPoint, validate_config
from nemo_rl.environments.nemo_gym import build_nemo_gym_config
from nemo_rl.models.megatron.router_replay import router_replay_enabled
from nemo_rl.utils.checkpoint import CheckpointManager
from nemo_rl.utils.checkpoint_storage import make_storage
from nemo_rl.utils.config import load_config, register_omegaconf_resolvers

pytestmark = pytest.mark.nemo_gym

RECIPES = Path(__file__).resolve().parents[3] / "examples/nemo_gym"
SMOKE_CONFIG = RECIPES / "osworld_nano_omni_30ba3b_opensandbox_smoke.yaml"
TRAIN_CONFIG = RECIPES / "osworld_nano_omni_30ba3b_opensandbox.yaml"
CHECKPOINT_CONFIG = RECIPES / "osworld_nano_omni_30ba3b_opensandbox_checkpoint.yaml"


def _load_training_recipe(overrides, *, config_path=SMOKE_CONFIG):
    register_omegaconf_resolvers()
    config = _load_config(str(config_path), overrides, simulator=None)
    validate_single_controller_config(config)
    return config


def test_smoke_recipe_requires_single_controller_data_plane(monkeypatch):
    monkeypatch.setenv("NANO_OMNI_MODEL_NAME", "/models/omni")
    monkeypatch.setenv("NANO_OMNI_CHAT_TEMPLATE", "/models/omni/template")
    monkeypatch.setenv("OSWORLD_GRPO_TRAIN_DATA", "/data/train.jsonl")
    with pytest.raises(ValueError, match=r"data_plane\.enabled"):
        _load_training_recipe(["data_plane.enabled=false"])


@pytest.fixture(autouse=True)
def _osworld_gym_environment(monkeypatch):
    for key in tuple(os.environ):
        if key.startswith("OSWORLD_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("OSWORLD_CACHE_ROOT", "/cache/osworld")
    monkeypatch.setenv("OPENSANDBOX_BASE_URL", "opensandbox.example")
    monkeypatch.setenv("OPENSANDBOX_API_KEY", "test-key")


def _resolve_gym_config(config):
    # With -m nemo_gym, schema checks can run without the optional Gym package.
    # Only cross-repo profile checks need this import.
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


def test_osworld_v1_recipe_composes_to_initial_cc_envelope(monkeypatch):
    monkeypatch.setenv("NANO_OMNI_MODEL_NAME", "/models/nemotron-omni")
    monkeypatch.setenv(
        "NANO_OMNI_CHAT_TEMPLATE",
        "/models/nemotron-omni/chat_template.jinja",
    )
    monkeypatch.setenv("OSWORLD_GRPO_TRAIN_DATA", "/data/osworld-train.jsonl")

    config = _load_training_recipe([])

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


@pytest.mark.parametrize("recipe", [SMOKE_CONFIG, TRAIN_CONFIG])
@pytest.mark.parametrize("layout", ["cc_chat", "osworld"])
def test_vllm_accepts_the_resolved_gym_image_window(
    monkeypatch: pytest.MonkeyPatch, recipe: Path, layout: str
) -> None:
    monkeypatch.setenv("NANO_OMNI_MODEL_NAME", "/models/omni")
    monkeypatch.setenv("NANO_OMNI_CHAT_TEMPLATE", "/models/omni/template")
    monkeypatch.setenv("OSWORLD_GRPO_TRAIN_DATA", "/data/train.jsonl")
    monkeypatch.setenv("OSWORLD_HISTORY_LAYOUT", layout)
    if layout == "cc_chat":
        monkeypatch.setenv("OSWORLD_CC_MAX_ACTIVE_IMAGES", "24")
    else:
        monkeypatch.setenv("OSWORLD_HISTORY_HIGH_WATER", "25")

    config = _load_training_recipe([], config_path=recipe)
    gym = _resolve_gym_config(config)
    agent = gym.osworld_nano_omni_agent.responses_api_agents.osworld_agent
    window = (
        agent.agent_kwargs.cc_max_active_images
        if agent.agent_kwargs.history_layout == "cc_chat"
        else agent.history_policy.params.high_water
    )
    limit = config.policy["generation"]["vllm_kwargs"]["limit_mm_per_prompt"]["image"]
    assert limit >= window > 20


@pytest.mark.parametrize("checkpoint", [False, True])
def test_osworld_eval_recipe_uses_current_grpo_config(
    monkeypatch, checkpoint, tmp_path
):
    monkeypatch.setenv("NANO_OMNI_MODEL_NAME", "/models/omni")
    monkeypatch.setenv("NANO_OMNI_CHAT_TEMPLATE", "/models/omni/template")
    monkeypatch.setenv("OSWORLD_GRPO_VAL_DATA", "/data/eval.jsonl")
    monkeypatch.delenv("OSWORLD_GRPO_TRAIN_DATA", raising=False)
    monkeypatch.setenv("OSWORLD_RESULTS_DIR", str(tmp_path))
    root = tmp_path / "checkpoints"
    monkeypatch.setenv("OSWORLD_EVAL_CHECKPOINT_DIR", str(root))
    suffix = "checkpoint" if checkpoint else "sft"
    path = RECIPES / f"osworld_nano_omni_30ba3b_opensandbox_eval_{suffix}.yaml"
    register_omegaconf_resolvers()
    raw = OmegaConf.to_container(load_config(path), resolve=True)
    config = validate_config(
        raw, entrypoint=EntryPoint.GRPO, config_type=LegacyGRPOConfig
    )
    assert config.grpo.val_at_start
    assert config.grpo.val_at_resume is checkpoint
    # Neither evaluator may enter training, even on an all-failed shard.
    assert _validation_early_stop_message(
        {"accuracy": 0.0},
        config.grpo.stop_at_validation_threshold,
        config.grpo.stop_at_validation_metric,
        initial=True,
    )
    if checkpoint:
        assert config.checkpointing.load_optimizer is False
    assert not raw["token_capture"]["forest"]["enabled"]
    assert config.loss_fn.resolved_normalization == "global_token_mean"

    # A shared results directory must never swap SFT and trained scores.
    manager = CheckpointManager(config.checkpointing)
    try:
        if checkpoint:
            with pytest.raises(ValueError, match="no published checkpoint"):
                _resolve_grpo_checkpoint(manager, config.grpo)
        path = manager.init_tmp_checkpoint(7, {"total_steps": 7})
        manager.finalize_checkpoint(path)
        selected = _resolve_grpo_checkpoint(manager, config.grpo)
        assert selected == (str(root / "step_7") if checkpoint else None)
    finally:
        manager.shutdown()

    # The legacy actor rejects prefix truncation with route replay or receipts.
    actor = build_nemo_gym_config(
        config.env,
        base_urls=["http://unused.invalid/v1"],
        model_name=config.policy["model_name"],
        enable_router_replay=router_replay_enabled(config.policy),
        use_fastokens=False,
        turn_checkpointing_enabled=False,
        token_capture=raw["token_capture"],
    )
    assert actor["truncate_noncontiguous_episodes"]
    assert not actor["require_routed_experts"]


@pytest.mark.parametrize("checkpoint", [False, True])
def test_osworld_eval_recipe_resolves_agent_profile(monkeypatch, checkpoint):
    monkeypatch.setenv("NANO_OMNI_MODEL_NAME", "/models/omni")
    monkeypatch.setenv("NANO_OMNI_CHAT_TEMPLATE", "/models/omni/template")
    monkeypatch.setenv("OSWORLD_GRPO_VAL_DATA", "/data/eval.jsonl")
    monkeypatch.delenv("OSWORLD_GRPO_TRAIN_DATA", raising=False)
    monkeypatch.setenv("OSWORLD_HISTORY_LAYOUT", "chat_compaction")
    monkeypatch.setenv("OSWORLD_REWARD_MODE", "raw")
    monkeypatch.setenv("OSWORLD_EVAL_CHECKPOINT_DIR", "/checkpoints/eval")
    suffix = "checkpoint" if checkpoint else "sft"
    path = RECIPES / f"osworld_nano_omni_30ba3b_opensandbox_eval_{suffix}.yaml"
    register_omegaconf_resolvers()
    raw = OmegaConf.to_container(load_config(path), resolve=True)
    config = validate_config(
        raw, entrypoint=EntryPoint.GRPO, config_type=LegacyGRPOConfig
    )

    gym = _resolve_gym_config(config)
    agent = gym.osworld_nano_omni_agent.responses_api_agents.osworld_agent
    assert agent.asset_input_jsonl == "/data/eval.jsonl"
    assert agent.max_steps == 100
    assert agent.max_tokens == config.policy["generation"]["max_new_tokens"] == 16384
    assert agent.temperature == config.policy["generation"]["val_temperature"] == 0.6
    assert agent.top_p == config.policy["generation"]["val_top_p"] == 1.0
    assert agent.history_policy.name == "fixed"
    assert dict(agent.history_policy.params) == {"keep_images": 2}
    assert agent.agent_kwargs.history_layout == "osworld"
    gym_root = RECIPES.parents[1] / "3rdparty/Gym-workspace/Gym"
    reward_from_score = runpy.run_path(
        str(gym_root / "responses_api_agents/osworld_agent/reward_modes.py")
    )["reward_from_score"]
    assert reward_from_score(agent.reward_mode, 0.75, "DONE") == 0.0
    assert reward_from_score(agent.reward_mode, 1.0, "DONE") == 1.0


@pytest.mark.parametrize("high_water", [None, 12])
def test_osworld_v1_recipe_uses_expected_gym_context_management(
    monkeypatch, high_water
):
    monkeypatch.setenv("NANO_OMNI_MODEL_NAME", "/models/nemotron-omni")
    monkeypatch.setenv(
        "NANO_OMNI_CHAT_TEMPLATE",
        "/models/nemotron-omni/chat_template.jinja",
    )
    monkeypatch.setenv("OSWORLD_GRPO_TRAIN_DATA", "/data/osworld-train.jsonl")
    if high_water is not None:
        monkeypatch.setenv("OSWORLD_HISTORY_HIGH_WATER", str(high_water))

    config = _load_training_recipe([])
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
    assert "keep_images" not in agent.history_policy.params
    assert agent.exact_trace_transport_version == 3
    assert agent.sandbox_provider == "osworld_opensandbox"
    assert agent.sandbox_spec.provider_options.extensions.poolRef == "osworld-kvm"

    generation = config.policy["generation"]
    assert generation["backend"] == "vllm"
    assert generation["colocated"]["enabled"] is False
    assert generation["vllm_cfg"]["logprobs_mode"] == "processed_logprobs"

    # Include the current observation. Gym compacts only after reaching high_water.
    monkeypatch.syspath_prepend(str(RECIPES.parents[1] / "3rdparty/Gym-workspace/Gym"))
    history = import_module("responses_api_agents.osworld_agent.history_policy")
    spec = history.HistoryPolicySpec.from_mapping(agent.history_policy)
    state = history.HistoryPolicyState()
    for turn in range(spec.high_water):
        plan = history.plan_history(spec, state, completed_turns=turn)
        assert (
            len(plan.image_turns)
            <= generation["vllm_kwargs"]["limit_mm_per_prompt"]["image"]
        )
        state = plan.next_state
    plan = history.plan_history(spec, state, completed_turns=spec.high_water)
    assert plan.compaction_triggered
    assert len(plan.image_turns) == spec.low_water


def test_smoke_returns_scored_call_after_parser_exhaustion(monkeypatch):
    monkeypatch.setenv("NANO_OMNI_MODEL_NAME", "/models/omni")
    monkeypatch.setenv("NANO_OMNI_CHAT_TEMPLATE", "/models/omni/template")
    monkeypatch.setenv("OSWORLD_GRPO_TRAIN_DATA", "/data/train.jsonl")
    gym = _resolve_gym_config(_load_training_recipe([]))
    settings = gym.osworld_nano_omni_agent.responses_api_agents.osworld_agent
    monkeypatch.syspath_prepend(str(RECIPES.parents[1] / "3rdparty/Gym-workspace/Gym"))
    agents = import_module("responses_api_agents.osworld_agent.adapter_agents")
    agent = agents.NemotronV3NanoOmniAgent(
        model="policy", max_steps=settings.max_steps, **settings.agent_kwargs
    )
    replies = iter(
        ["## Action:\nClick.\n## Code:\n```python\npyautogui.click(0.5, 0.5)\n```"]
        + ["no action"] * settings.agent_kwargs.parse_retries
    )

    def reply(*_args):
        content = next(replies)
        return {"content": content, "raw_content": content, "finish_reason": "stop"}

    monkeypatch.setattr(agent, "call_llm", reply)
    _, _, first = agent.predict("Click.", {"screenshot": b"first"})
    assert first["model_calls"][-1]["accepted"]
    _, actions, terminal = agent.predict("Click.", {"screenshot": b"next"})
    assert actions == ["FAIL"]
    calls = terminal["model_calls"]
    assert not any(call.get("loss_member") for call in calls[:-1])
    assert calls[-1]["loss_member"] is True


def test_osworld_v1_recipe_resolves_paired_gym_configs(monkeypatch):
    monkeypatch.setenv("NANO_OMNI_MODEL_NAME", "/models/nemotron-omni")
    monkeypatch.setenv(
        "NANO_OMNI_CHAT_TEMPLATE",
        "/models/nemotron-omni/chat_template.jinja",
    )
    monkeypatch.setenv("OSWORLD_GRPO_TRAIN_DATA", "/data/osworld-train.jsonl")

    config = _load_training_recipe([])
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


def test_full_training_does_not_resume_a_smoke_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OSWORLD_RESULTS_DIR", raising=False)
    register_omegaconf_resolvers()
    smoke_root = Path(load_config(SMOKE_CONFIG).checkpointing.checkpoint_dir)
    (smoke_root / "step_7").mkdir(parents=True)
    train = load_config(TRAIN_CONFIG)
    train.logger.log_dir = str(smoke_root.parent)

    assert make_storage(smoke_root).published_steps()
    assert not make_storage(train.checkpointing.checkpoint_dir).published_steps()


@pytest.mark.parametrize("recipe", [SMOKE_CONFIG, TRAIN_CONFIG])
def test_blank_results_dir_cannot_redirect_resume_to_root(
    monkeypatch: pytest.MonkeyPatch, recipe: Path
) -> None:
    monkeypatch.setenv("OSWORLD_RESULTS_DIR", "")
    register_omegaconf_resolvers()
    config = load_config(recipe)
    with pytest.raises(InterpolationResolutionError, match="nonempty path"):
        _ = config.checkpointing.checkpoint_dir
    with pytest.raises(InterpolationResolutionError, match="nonempty path"):
        _ = config.logger.log_dir


def test_opensandbox_training_recipe_composes_and_validates(monkeypatch):
    monkeypatch.setenv("NANO_OMNI_MODEL_NAME", "/models/nemotron-omni")
    monkeypatch.setenv(
        "NANO_OMNI_CHAT_TEMPLATE",
        "/models/nemotron-omni/chat_template.jinja",
    )
    monkeypatch.setenv("OSWORLD_GRPO_TRAIN_DATA", "/data/osworld-train.jsonl")
    monkeypatch.delenv("OSWORLD_MAX_PARALLEL_ROLLOUTS", raising=False)

    config = _load_training_recipe(
        ["logger.log_dir=/logs/molt-override"], config_path=TRAIN_CONFIG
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
    smoke_config = _load_training_recipe([], config_path=TRAIN_CONFIG)
    smoke_agent = _resolve_gym_config(
        smoke_config
    ).osworld_nano_omni_agent.responses_api_agents.osworld_agent
    assert smoke_agent.max_steps == 20
    assert smoke_agent.concurrency == 4
    assert smoke_agent.agent_kwargs.history_layout == "osworld"


def test_opensandbox_checkpoint_recipe_composes_and_validates(monkeypatch):
    monkeypatch.setenv("NANO_OMNI_MODEL_NAME", "/models/nemotron-omni")
    monkeypatch.setenv(
        "NANO_OMNI_CHAT_TEMPLATE",
        "/models/nemotron-omni/chat_template.jinja",
    )
    monkeypatch.setenv("OSWORLD_GRPO_TRAIN_DATA", "/data/osworld-train.jsonl")
    monkeypatch.setenv("OSWORLD_CHECKPOINT_DIR", "/checkpoints/osworld-v1")

    config = _load_training_recipe([], config_path=CHECKPOINT_CONFIG)

    assert config.checkpointing.enabled is True
    assert config.checkpointing.checkpoint_dir == "/checkpoints/osworld-v1"
    assert config.checkpointing.save_optimizer is True
    assert config.checkpointing.save_data_plane is True
    assert config.policy["megatron_cfg"]["checkpoint"]["async_save"] is False
    assert config.rollout_checkpointing.snapshot_attempt_interval_s is None
    assert config.rollout_checkpointing.restore_mode == "trainer_checkpoint"
