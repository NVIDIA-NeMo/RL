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

import ast
import glob
import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import yaml
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, ValidationError

from nemo_rl.algorithms.cross_tokenizer_distillation import (
    MasterConfig as XTokenOffPolicyDistillationMasterConfig,
)
from nemo_rl.algorithms.distillation import MasterConfig as DistillationMasterConfig
from nemo_rl.algorithms.dpo import MasterConfig as DPOMasterConfig
from nemo_rl.algorithms.grpo import (
    GRPOConfig,
    RewardPenaltyConfig,
)
from nemo_rl.algorithms.grpo import (
    MasterConfig as GRPOMasterConfig,
)
from nemo_rl.algorithms.loss.loss_functions import ClippedPGLossConfig, ClippedPGLossFn
from nemo_rl.algorithms.mpo import MasterConfig as MPOMasterConfig
from nemo_rl.algorithms.ppo import MasterConfig as PPOMasterConfig
from nemo_rl.algorithms.rm import MasterConfig as RMMasterConfig
from nemo_rl.algorithms.sft import MasterConfig as SFTMasterConfig
from nemo_rl.algorithms.sft_v2 import MasterConfig as SFTV2MasterConfig
from nemo_rl.algorithms.single_controller_utils.config import (
    MasterConfig as SingleControllerMasterConfig,
)
from nemo_rl.algorithms.single_controller_utils.config import (
    validate_single_controller_config,
)
from nemo_rl.algorithms.single_controller_utils.setup import _build_loss_fn
from nemo_rl.algorithms.single_controller_utils.simulator import SimulatorConfig
from nemo_rl.config import EntryPoint
from nemo_rl.config.validation.incompatible_checks import check_incompatible_config
from nemo_rl.config.validation.outdated_checks import check_outdated_config
from nemo_rl.config.validation.unsupported_checks import check_unsupported_feature
from nemo_rl.distributed.virtual_cluster import ClusterConfig
from nemo_rl.evals.eval import MasterConfig as EvalMasterConfig
from nemo_rl.experience.interfaces import DEFAULT_POLICY_FAILURE_KINDS
from nemo_rl.models.megatron.zero_train_gen_mismatch import (
    validate_zero_train_gen_kl,
)
from nemo_rl.utils.config import (
    load_config_with_inheritance,
    register_omegaconf_resolvers,
)

# All tests in this module should run first
pytestmark = pytest.mark.run_first

register_omegaconf_resolvers()


absolute_path = os.path.abspath(__file__)
configs_dir = Path(
    os.path.join(os.path.dirname(absolute_path), "../../examples/configs")
).resolve()
config_files = glob.glob(str(configs_dir / "**/*.yaml"), recursive=True)
assert len(config_files) > 0, "No config files found"

# Every shipped config tree. Training configs and MM-coding recipes get full
# schema checks. Other manifests and templates get local-path and outdated checks.
repo_root = Path(os.path.join(os.path.dirname(absolute_path), "../..")).resolve()
full_config_files = config_files + [
    path
    for extra in ("examples/nemo_gym", "research")
    for path in glob.glob(str(repo_root / extra / "**/*.yaml"), recursive=True)
]


def _validate_config_section(
    section_config: dict[str, Any],
    config_class: type[BaseModel],
    config_file: str,
) -> BaseModel:
    """Validate a config section and return its Pydantic model.

    Raises AssertionError with formatted error messages if validation fails.
    """
    if not isinstance(section_config, dict):
        raise TypeError("Config must be a dictionary")

    try:
        return config_class.model_validate(section_config)
    except ValidationError as e:
        # Format errors nicely with actual values
        error_messages = []
        for error in e.errors():
            path_parts = []
            if error["loc"]:
                path_parts.extend(str(loc) for loc in error["loc"])
            path = ".".join(path_parts) if path_parts else "root"

            # Only include the actual input value for non-missing fields
            # For missing fields, the 'input' is the parent dict which is confusing
            input_info = ""
            if "input" in error and error["type"] != "missing":
                input_value = error.get("input")
                # Truncate very long values for readability
                input_str = str(input_value)
                if len(input_str) > 100:
                    input_str = input_str[:97] + "..."
                input_info = f" (got: {input_str})"

            error_messages.append(
                f"  {path}: {error['msg']} (type={error['type']}){input_info}"
            )

        config_info = f"\n\nConfig file: {config_file}" if config_file else ""
        raise AssertionError(
            f"Config validation failed:{config_info}\n" + "\n".join(error_messages)
        ) from e


def _check_no_local_paths(path: str) -> None:
    text = Path(path).read_text().lower()
    for local_prefix in ("/lustre/", "/scratch/", "/home/"):
        assert local_prefix not in text, (
            f"{path} contains a local path ({local_prefix})"
        )


def _check_outdated_config(config_file: str, config: DictConfig) -> None:
    """Test that every shipped config passes the same checks the entrypoints run.

    Reusing check_outdated_config keeps this from drifting: a check added there is
    enforced on the shipped configs without a second implementation here.
    """
    # Eval configs have a different structure from training configs, so the entrypoint
    # checks do not apply to them. validate_config skips them for the same reason.
    if "/evals/" in config_file:
        pytest.skip("eval configs have a different structure from training configs")
    # Loaded next to a recipe by run_single_controller_simulator.py; the entrypoint
    # checks run on the recipe, not on the simulator config.
    if "/simulator/" in config_file:
        pytest.skip("simulator configs are not training configs")

    print(f"\nValidating config file: {config_file}")

    # resolve=False: the checked keys are never interpolations, and resolving would fail
    # on the configs that interpolate an env var CI does not set.
    config_dict = OmegaConf.to_container(config, resolve=False)
    assert isinstance(config_dict, dict)

    try:
        check_outdated_config(config_dict)
    except ValueError as e:
        raise AssertionError(f"Config file {config_file} is outdated: {e}") from e


def _check_required_keys(
    config_file: str, config: DictConfig
) -> tuple[BaseModel, EntryPoint | None]:
    """Return the validated model and its entrypoint, if the config has one."""

    print(f"\nValidating config file: {config_file}")

    config_dict = OmegaConf.to_container(config, resolve=True)

    if config_dict is None:
        raise AssertionError(f"Config file {config_file} is empty or invalid")

    # Determine which MasterConfig to use based on the config contents
    if "/evals/" in config_file:
        master_config_class = EvalMasterConfig
        entrypoint = EntryPoint.EVAL
    elif "/simulator/" in config_file:
        master_config_class = SimulatorConfig
        entrypoint = None
    elif "async_rl" in config_dict:
        # SingleController configs also carry a grpo or ppo block, so match them first.
        master_config_class = SingleControllerMasterConfig
        entrypoint = EntryPoint.SINGLE_CONTROLLER
    elif "teachers" in config_dict or (
        "loss_fn" in config_dict and "projection_matrix_path" in config_dict["loss_fn"]
    ):
        # Match xtoken first because its configs also have a distillation block.
        master_config_class = XTokenOffPolicyDistillationMasterConfig
        entrypoint = EntryPoint.XTOKEN_OFF_POLICY_DISTILLATION
    elif "distillation" in config_dict:
        master_config_class = DistillationMasterConfig
        entrypoint = EntryPoint.DISTILLATION
    elif "dpo" in config_dict:
        master_config_class = DPOMasterConfig
        entrypoint = EntryPoint.DPO
    elif "mpo" in config_dict:
        master_config_class = MPOMasterConfig
        entrypoint = EntryPoint.MPO
    elif "sft" in config_dict and OmegaConf.select(config, "data.backend") == "energon":
        master_config_class = SFTV2MasterConfig
        entrypoint = EntryPoint.SFT_V2
    elif "sft" in config_dict:
        master_config_class = SFTMasterConfig
        entrypoint = EntryPoint.SFT
    elif "grpo" in config_dict:
        master_config_class = GRPOMasterConfig
        entrypoint = EntryPoint.GRPO
    elif "ppo" in config_dict:
        master_config_class = PPOMasterConfig
        entrypoint = EntryPoint.PPO
    elif "rm" in config_dict:
        master_config_class = RMMasterConfig
        entrypoint = EntryPoint.RM
    else:
        raise AssertionError(
            f"Could not determine algorithm type for config {config_file}."
        )

    # Validate the entire config using the appropriate MasterConfig
    master_config = _validate_config_section(
        config_dict, master_config_class, config_file
    )
    return master_config, entrypoint


def _check_tp_size_accuracy(config_file: str, config: DictConfig) -> None:
    """Check that a config file in examples/configs has no TP size >= 4 accuracy issues.

    There is a known batch-variant accuracy issue with TP>=4 for both Automodel and Megatron backend.
    Related document: https://docs.nvidia.com/nemo/rl/latest/guides/automodel-tp-accuracy.html#root-cause.
    """

    skip_config_files = [
        "grpo-qwen3-30ba3b-4n8g-40K.yaml",
        "grpo-qwen3-30ba3b-8n8g-megatron.yaml",
        "grpo-qwen3-32b-4n8g.yaml",
        "grpo-qwen3-32b-8n8g-async-1off.yaml",
        "grpo-gemma3-27b-it-8n8g-automodel-tp8-actckpt-long.yaml",
        "grpo-gemma3-27b-it-8n4g-automodel-tp4-actckpt-long.yaml",
    ]
    if os.path.basename(config_file) in skip_config_files:
        pytest.skip(
            f"Skipping config file {config_file} because it sets NRL_IGNORE_TP_ACCURACY_CHECK=1"
        )

    print(f"\nValidating config file: {config_file}")

    config_dict = OmegaConf.to_container(config, resolve=True)

    # Skip if config does not have policy or logprob_batch_size
    if "policy" not in config_dict or "logprob_batch_size" not in config_dict["policy"]:
        return

    # Skip if config set force_on_policy_ratio to True
    if "loss_fn" in config_dict and config_dict["loss_fn"].get(
        "force_on_policy_ratio", False
    ):
        return

    # Check if TP size >= 4 and train_micro_batch_size != logprob_batch_size
    if config_dict["policy"]["megatron_cfg"]["enabled"]:
        tp_size = config_dict["policy"]["megatron_cfg"]["tensor_model_parallel_size"]
    else:
        tp_size = config_dict["policy"]["automodel_cfg"]["tensor_parallel_size"]

    train_micro_bs = config_dict["policy"]["train_micro_batch_size"]
    logprob_bs = config_dict["policy"]["logprob_batch_size"]

    if tp_size >= 4 and train_micro_bs != logprob_bs:
        raise AssertionError(
            f"Config file {config_file} has TP size >= 4 accuracy issues. "
            "Please set policy.train_micro_batch_size and policy.logprob_batch_size to be the same value."
        )


def _check_automodel_moe_dispatcher(config_file: str, config: DictConfig) -> None:
    skip_config_files = [
        "grpo-deepseek-v4-flash-0731-16n8g-automodel-cp8ep128.yaml",
    ]
    if os.path.basename(config_file) in skip_config_files:
        pytest.skip(
            f"Skipping config file {config_file} because DeepSeek-V4 pads each CP rank's slice in its own CP sharder"
        )

    automodel_cfg = OmegaConf.select(config, "policy.automodel_cfg")
    if (
        automodel_cfg is None
        or not automodel_cfg.enabled
        or automodel_cfg.get("expert_parallel_size", 1) <= 1
    ):
        pytest.skip("Not an AutoModel expert-parallel recipe")

    backend = automodel_cfg.automodel_kwargs.backend
    assert "enable_deepep" not in backend
    if backend.get("dispatcher") != "hybridep":
        return
    assert backend.get("experts") is not None, (
        f"{config_file}: HybridEP must explicitly select an experts backend"
    )

    # HybridEP's combine kernel asserts each rank's slice after the CP split is a
    # multiple of 64, so the global width must be a multiple of 64 * CP.
    alignment = 64 * automodel_cfg.get("context_parallel_size", 1)
    assert config.policy.make_sequence_length_divisible_by % alignment == 0, (
        f"{config_file}: make_sequence_length_divisible_by must be a multiple of {alignment}"
    )
    dynamic_batching = OmegaConf.select(config, "policy.dynamic_batching")
    if dynamic_batching is not None and dynamic_batching.enabled:
        assert dynamic_batching.sequence_length_round % alignment == 0, (
            f"{config_file}: dynamic_batching.sequence_length_round must be a multiple of {alignment}"
        )


def _check_single_controller_config(config: DictConfig) -> ClippedPGLossFn:
    """Validate a SingleController config and return its loss, built as setup builds it."""
    config_dict = OmegaConf.to_container(config, resolve=True)
    if "async_rl" not in config_dict:
        pytest.skip("Not a SingleController config")

    # Validate the SingleController config
    master_config = SingleControllerMasterConfig.model_validate(config_dict)
    validate_single_controller_config(master_config)

    # Build the loss as setup_single_controller does
    return _build_loss_fn(master_config)


def _check_zero_train_gen_kl(config: DictConfig) -> None:
    config_dict = OmegaConf.to_container(config, resolve=True)
    policy = config_dict.get("policy") or {}
    megatron_cfg = policy.get("megatron_cfg") or {}
    if not (
        megatron_cfg.get("zero_train_gen_mismatch")
        or megatron_cfg.get("batch_invariant_mode")
    ):
        pytest.skip(
            "Neither zero_train_gen_mismatch nor batch_invariant_mode is enabled"
        )
    validate_zero_train_gen_kl(policy, check_environment=False)


def _check_policy_failure_kinds(config: DictConfig) -> None:
    kinds = OmegaConf.select(config, "grpo.policy_failure_kinds")
    if kinds is None:
        pytest.skip("No grpo.policy_failure_kinds")
    missing = set(DEFAULT_POLICY_FAILURE_KINDS) - set(kinds)
    assert not missing, (
        f"grpo.policy_failure_kinds is missing default kinds {sorted(missing)}; "
        "a config that sets this list must also list the defaults"
    )


@pytest.mark.parametrize("config_file", full_config_files)
def test_shipped_config(config_file: str, subtests: pytest.Subtests) -> None:
    """Load each shipped config once and report each applicable check separately."""
    # Check for local paths first, before loading the config.
    with subtests.test(check="local_paths"):
        _check_no_local_paths(config_file)

    coding_recipe = Path(
        config_file
    ).parent == repo_root / "examples/nemo_gym/mm_coding" and Path(
        config_file
    ).name.startswith("mm_coding_")
    # Load the config
    config = load_config_with_inheritance(config_file)

    # Check each applicable check separately for all configs.
    with subtests.test(check="outdated_config"):
        _check_outdated_config(config_file, deepcopy(config))

    # Training configs and MM-coding overlays share the full schema checks.
    if config_file in config_files or coding_recipe:
        entrypoint = None
        with subtests.test(check="required_keys"):
            master_config, entrypoint = _check_required_keys(
                config_file, deepcopy(config)
            )
        if entrypoint is not None:
            with subtests.test(check="incompatible_config"):
                check_incompatible_config(master_config, entrypoint=entrypoint)
            with subtests.test(check="unsupported_feature"):
                check_unsupported_feature(master_config, entrypoint=entrypoint)
        with subtests.test(check="tp_size_accuracy"):
            _check_tp_size_accuracy(config_file, deepcopy(config))
        with subtests.test(check="automodel_moe_dispatcher"):
            _check_automodel_moe_dispatcher(config_file, deepcopy(config))
        with subtests.test(check="single_controller"):
            _check_single_controller_config(deepcopy(config))
        with subtests.test(check="zero_train_gen_kl"):
            _check_zero_train_gen_kl(deepcopy(config))
        with subtests.test(check="policy_failure_kinds"):
            _check_policy_failure_kinds(deepcopy(config))


@pytest.mark.parametrize(
    ("override", "error"),
    [
        (None, None),
        ("async_rl.min_groups_for_streaming_train=1", "min_groups_for_streaming_train"),
        ("async_rl.sampler.name=weight_fifo", "weight_fifo.*ready_first"),
        ("loss_fn.ratio_clip_c=3", r"loss_fn\.ratio_clip_c=null"),
    ],
)
def test_reinforce_k_forest_dispatch(override: str | None, error: str | None) -> None:
    raw = load_config_with_inheritance(
        configs_dir / "grpo_math_1B_megatron_single_controller.yaml"
    )
    raw.async_rl.sampler = {"name": "ready_first", "max_staleness_versions": 1}
    raw.merge_with_dotlist(
        [
            "token_capture.enabled=true",
            "token_capture.forest.enabled=true",
            "env.should_use_nemo_gym=true",
            "grpo.calculate_advantages_on_gpu=false",
            "loss_fn.reinforce_k_beta=0.001",
            "loss_fn.force_on_policy_ratio=true",
            "loss_fn.reference_policy_kl_penalty=0",
            "loss_fn.use_importance_sampling_correction=true",
        ]
    )
    if override is not None:
        raw.merge_with_dotlist([override])
    config = SingleControllerMasterConfig.model_validate(
        OmegaConf.to_container(raw, resolve=True)
    )
    if error is not None:
        with pytest.raises(ValueError, match=rf"REINFORCE-K.*{error}"):
            check_incompatible_config(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    else:
        check_incompatible_config(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
        check_unsupported_feature(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize(
    ("recipe", "overrides", "error"),
    [
        (
            "trtllm",
            ["top_k=1", "trtllm_cfg.logprobs_mode=processed_logprobs"],
            "top_k=1",
        ),
        ("trtllm", ["top_k=20", "trtllm_cfg.logprobs_mode=processed_logprobs"], None),
        ("sglang", ["temperature=1e-7"], "temperature >= 1e-6"),
        ("sglang", ["temperature=1e-6"], None),
    ],
)
def test_reinforce_k_greedy_sampling(
    recipe: str, overrides: list[str], error: str | None
) -> None:
    """Greedy requests on these backends return scores for a different distribution."""
    raw = load_config_with_inheritance(configs_dir / f"grpo_math_1B_{recipe}.yaml")
    raw.merge_with_dotlist([f"policy.generation.{item}" for item in overrides])
    raw.policy.train_global_batch_size = (
        raw.grpo.num_prompts_per_step * raw.grpo.num_generations_per_prompt
    )
    config = GRPOMasterConfig.model_validate(OmegaConf.to_container(raw, resolve=True))
    check_incompatible_config(config, entrypoint=EntryPoint.GRPO)

    config.loss_fn.reinforce_k_beta = 0.001
    config.loss_fn.force_on_policy_ratio = True
    config.loss_fn.use_importance_sampling_correction = True
    config.loss_fn.reference_policy_kl_penalty = 0.0
    if error:
        with pytest.raises(ValueError, match=f"REINFORCE-K.*{error}"):
            check_incompatible_config(config, entrypoint=EntryPoint.GRPO)
    else:
        check_incompatible_config(config, entrypoint=EntryPoint.GRPO)


@pytest.mark.parametrize(
    ("mode", "temperature", "top_k", "valid"),
    [
        ("raw_logprobs", 1.0, None, True),
        ("raw_logprobs", 0.5, None, False),
        ("raw_logprobs", 1.0, 20, False),
        ("processed_logprobs", 1.0, None, False),
    ],
)
def test_reinforce_k_megatron_speculation(
    mode: str, temperature: float, top_k: int | None, valid: bool
) -> None:
    raw = load_config_with_inheritance(
        configs_dir
        / "grpo_math_1B_megatron_generation_colocated_single_controller.yaml"
    )
    raw.policy.generation.temperature = temperature
    raw.policy.generation.top_k = top_k
    raw.policy.generation.mcore_generation_config.logprobs_mode = mode
    raw.policy.generation.mcore_generation_config.num_speculative_tokens = 1
    raw.policy.train_global_batch_size = (
        raw.grpo.num_prompts_per_step * raw.grpo.num_generations_per_prompt
    )
    config = SingleControllerMasterConfig.model_validate(
        OmegaConf.to_container(raw, resolve=True)
    )
    check_incompatible_config(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    config.loss_fn.reinforce_k_beta = 0.001
    config.loss_fn.force_on_policy_ratio = True
    config.loss_fn.use_importance_sampling_correction = True
    config.loss_fn.reference_policy_kl_penalty = 0.0
    if valid:
        check_incompatible_config(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    else:
        with pytest.raises(ValueError, match="REINFORCE-K.*num_speculative_tokens=0"):
            check_incompatible_config(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_single_controller_check_accepts_in_loss_filter():
    """The check passes the threshold to the loss, as training does.

    No shipped SingleController config filters in the loss, so derive one.
    """
    config = load_config_with_inheritance(
        configs_dir / "grpo_math_1B_megatron_single_controller.yaml"
    )
    config.merge_with_dotlist(
        [
            "grpo.seq_logprob_error_threshold=2.0",
            "loss_fn.seq_logprob_error_in_loss=true",
            "loss_fn.force_on_policy_ratio=true",
        ]
    )
    # Without async_rl the check skips the config instead of testing it.
    assert "async_rl" in config
    loss_fn = _check_single_controller_config(config)
    # The check built the loss, and both overrides reached it.
    assert loss_fn.seq_logprob_error_in_loss is True
    assert loss_fn.seq_logprob_error_threshold == 2.0


@pytest.mark.parametrize(
    "launcher_relpath",
    [
        "examples/run_vlm_grpo.py",
        "examples/nemo_gym/run_grpo_nemo_gym.py",
    ],
)
def test_multimodal_launchers_forward_processor_to_both_trainers(
    launcher_relpath: str,
):
    """Keep sync and async multimodal processing wired to the processor."""
    launcher = Path(__file__).parents[2] / launcher_relpath
    tree = ast.parse(launcher.read_text())
    dispatch_names = {"async_grpo_train": "async", "grpo_train": "sync"}
    trainer_calls = {
        dispatch_names[node.func.id]: node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in dispatch_names
    }

    assert trainer_calls.keys() == {"sync", "async"}
    for trainer_name, call in trainer_calls.items():
        processor_keywords = [
            keyword
            for keyword in call.keywords
            if keyword.arg == "processor"
            and isinstance(keyword.value, ast.Name)
            and keyword.value.id == "processor"
        ]
        assert len(processor_keywords) == 1, (
            f"{trainer_name} must receive processor=processor"
        )


def test_vlm_launcher_dispatches_on_async_grpo_enabled():
    """Keep the VLM async recipe from silently using the synchronous trainer."""
    launcher = Path(__file__).parents[2] / "examples/run_vlm_grpo.py"
    tree = ast.parse(launcher.read_text())

    async_branches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "config.grpo.async_grpo.enabled"
    ]
    assert len(async_branches) == 1

    async_branch = async_branches[0]
    async_calls = {
        node.func.id
        for statement in async_branch.body
        for node in ast.walk(statement)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    sync_calls = {
        node.func.id
        for statement in async_branch.orelse
        for node in ast.walk(statement)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }

    assert "async_grpo_train" in async_calls
    assert "grpo_train" in sync_calls


@pytest.mark.parametrize("token_ids", [None, {}, {"unwanted": []}])
def test_reward_penalty_config_requires_explicit_unwanted_token_ids(token_ids):
    config = GRPOMasterConfig.model_construct(
        grpo=GRPOConfig(),
        policy={
            "megatron_cfg": {"enabled": True},
            "generation": {
                "backend": "vllm",
                "vllm_cfg": {},
                "colocated": {"enabled": True},
            },
        },
        env={"should_use_nemo_gym": True},
        cluster=ClusterConfig(num_nodes=1, gpus_per_node=1),
        data={},
        loss_fn=ClippedPGLossConfig(),
        reward_penalties=RewardPenaltyConfig(
            penalize_unwanted_tokens=True, token_ids=token_ids
        ),
    )
    check_incompatible_config(config, entrypoint=EntryPoint.NONE)
    with pytest.raises(ValueError, match="reward_penalties.token_ids.unwanted"):
        check_incompatible_config(config, entrypoint=EntryPoint.GRPO)

    config.reward_penalties = RewardPenaltyConfig(
        penalize_unwanted_tokens=True, token_ids={"unwanted": [2]}
    )
    check_incompatible_config(config, entrypoint=EntryPoint.GRPO)


def test_base_exemplars_pin_flash_attention_to_fa2():
    # flash-attn-4 is installed in the mcore extra; without an explicit pin TE
    # would pick FA4 for every Megatron run. Only batch-invariant recipes use 4.
    for path in sorted(configs_dir.glob("*.yaml")):
        raw = yaml.safe_load(path.read_text())
        if not isinstance(raw, dict) or "defaults" in raw:
            continue
        for section in raw.values():
            megatron_cfg = (
                section.get("megatron_cfg") if isinstance(section, dict) else None
            )
            if isinstance(megatron_cfg, dict) and "apply_rope_fusion" in megatron_cfg:
                assert megatron_cfg.get("flash_attention_version") == 2, path.name
