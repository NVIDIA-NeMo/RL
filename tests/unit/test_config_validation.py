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
from types import SimpleNamespace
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
from nemo_rl.environments.nemo_gym_shards import parse_shard_plan
from nemo_rl.evals.eval import MasterConfig as EvalMasterConfig
from nemo_rl.experience.interfaces import DEFAULT_POLICY_FAILURE_KINDS
from nemo_rl.models.megatron.zero_train_gen_mismatch import (
    validate_zero_train_gen_kl,
)
from nemo_rl.utils.config import (
    load_config_with_inheritance,
    register_omegaconf_resolvers,
)
from nemo_rl.weight_sync.nccl_reshard_utils import check_nccl_reshard_refit_support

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


def _check_nccl_reshard_refit_support(config: DictConfig) -> None:
    config_dict = OmegaConf.to_container(config, resolve=True)
    generation = (config_dict.get("policy") or {}).get("generation") or {}
    if generation.get("refit_transport") != "nccl_reshard":
        pytest.skip("Not an nccl_reshard recipe")
    check_nccl_reshard_refit_support(SimpleNamespace(policy=config_dict["policy"]))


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


_MISSING_REF = object()


def _deep_merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dicts(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _coerce_gym_bool(value: Any, *, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"false", "0", "no"}:
            return False
        if lowered in {"true", "1", "yes"}:
            return True
    return bool(value)


def _discover_gym_configs(
    config_paths: list[str],
    gym_root: Path,
    label: str,
) -> list[dict[str, Any]]:
    """Load Gym YAMLs in post-order while preserving explicit root precedence."""

    def _resolve(raw_path: str) -> Path:
        path = Path(raw_path)
        return (path if path.is_absolute() else gym_root / path).resolve()

    discovered: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    children: list[list[int]] = []
    for entry in config_paths:
        if isinstance(entry, str):
            resolved = _resolve(entry)
            seen.add(resolved)
            discovered.append((entry, resolved))
            children.append([])

    root_count = len(discovered)
    configs: list[dict[str, Any]] = []
    for index, (raw_path, resolved) in enumerate(discovered):
        if not resolved.is_file():
            raise AssertionError(
                f"{label}: referenced NeMo Gym config_paths entry '{raw_path}' "
                f"does not exist at {resolved}"
            )
        loaded = yaml.safe_load(resolved.read_text())
        if not isinstance(loaded, dict):
            loaded = {}
        configs.append(loaded)
        nested = loaded.get("config_paths")
        if isinstance(nested, list):
            for child_path in nested:
                if isinstance(child_path, str):
                    child_resolved = _resolve(child_path)
                    if child_resolved not in seen:
                        seen.add(child_resolved)
                        discovered.append((child_path, child_resolved))
                        children.append([])
                        children[index].append(len(discovered) - 1)

    merge_order: list[int] = []
    pending: list[tuple[int, bool]] = [
        (root_idx, False) for root_idx in reversed(range(root_count))
    ]
    while pending:
        index, children_visited = pending.pop()
        if children_visited:
            merge_order.append(index)
            continue
        pending.append((index, True))
        pending.extend((child, False) for child in reversed(children[index]))
    return [configs[i] for i in merge_order]


def _lookup_dict_path(mapping: dict[str, Any], path: list[str]) -> Any:
    current: Any = mapping
    for part in path:
        if not isinstance(current, dict) or part not in current:
            return _MISSING_REF
        current = current[part]
        if current == "???":
            return _MISSING_REF
    return current


def _pop_delete_keys(mapping: dict[str, Any], context: str, label: str) -> set[str]:
    if "_delete_key" not in mapping:
        return set()
    raw_delete = mapping.pop("_delete_key")
    if not isinstance(raw_delete, str):
        raise AssertionError(
            f"{label}: _delete_key under '{context}' must be a string, "
            f"got {type(raw_delete).__name__}"
        )
    keys_to_delete = {part.strip() for part in raw_delete.split(",") if part.strip()}
    existing = {key for key in keys_to_delete if key in mapping}
    for key in existing:
        mapping.pop(key)
    return keys_to_delete - existing


def _apply_gym_directives(
    current: dict[str, Any],
    root: dict[str, Any],
    frozen: dict[str, Any],
    label: str,
    inherit_chain: tuple[str, ...] = (),
) -> dict[str, str]:
    """Apply Gym _delete_key, _inherit_from, and _copy directives in place.

    Returns unambiguous top-level _inherit_from renames (old_name -> new_name)
    when called on root.
    """
    top_level_destinations: dict[str, list[str]] = {}
    if current is root:
        for name, raw_val in frozen.items():
            source_name: Any = None
            if (
                isinstance(raw_val, str)
                and raw_val.startswith("${inherit_from:")
                and raw_val.endswith("}")
            ):
                source_name = raw_val.removeprefix("${inherit_from:").removesuffix("}")
            elif isinstance(raw_val, dict) and "_inherit_from" in raw_val:
                source_name = raw_val.get("_inherit_from")
            if (
                isinstance(source_name, str)
                and "." not in source_name
                and source_name in frozen
            ):
                top_level_destinations.setdefault(source_name, []).append(name)

    for key, value in list(current.items()):
        if key not in current:
            continue

        remaining_deletes = (
            _pop_delete_keys(value, key, label) if isinstance(value, dict) else set()
        )

        if isinstance(value, dict):
            _apply_gym_directives(value, root, frozen, label, inherit_chain)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    _apply_gym_directives(item, root, frozen, label, inherit_chain)

        is_swap_str = (
            isinstance(value, str)
            and value.startswith("${inherit_from:")
            and value.endswith("}")
        )
        is_swap_prop = isinstance(value, dict) and "_inherit_from" in value
        is_copy_str = (
            isinstance(value, str)
            and value.startswith("${copy:")
            and value.endswith("}")
        )
        is_copy_prop = isinstance(value, dict) and "_copy" in value
        if not (is_swap_str or is_swap_prop or is_copy_str or is_copy_prop):
            continue

        if is_swap_str:
            path_str = value.removeprefix("${inherit_from:").removesuffix("}")
        elif is_swap_prop:
            path_str = value.pop("_inherit_from")
        elif is_copy_str:
            path_str = value.removeprefix("${copy:").removesuffix("}")
        else:
            path_str = value.pop("_copy")

        if not isinstance(path_str, str):
            continue
        path_parts = path_str.split(".")

        if is_swap_str or is_swap_prop:
            parent = _lookup_dict_path(root, path_parts[:-1])
            if isinstance(parent, dict):
                parent.pop(path_parts[-1], None)

        source = _lookup_dict_path(frozen, path_parts)
        if source is _MISSING_REF:
            current[key] = "???"
            continue

        if isinstance(source, dict):
            source_path = ".".join(path_parts)
            if source_path in inherit_chain:
                cycle = " -> ".join((*inherit_chain, source_path))
                raise AssertionError(
                    f"{label}: NeMo Gym config inheritance forms a cycle: {cycle}"
                )
            holder = {path_parts[-1]: deepcopy(source)}
            _apply_gym_directives(
                holder, root, frozen, label, (*inherit_chain, source_path)
            )
            resolved_source: Any = holder[path_parts[-1]]
        else:
            resolved_source = deepcopy(source)

        if (
            (is_swap_prop or is_copy_prop)
            and isinstance(resolved_source, dict)
            and isinstance(value, dict)
        ):
            resolved_source = _deep_merge_dicts(resolved_source, value)

        current[key] = resolved_source

        if remaining_deletes and isinstance(current[key], dict):
            for del_key in remaining_deletes:
                current[key].pop(del_key, None)

    if current is not root:
        return {}
    renames: dict[str, str] = {}
    for source, targets in top_level_destinations.items():
        if source in root:
            continue
        surviving = [target for target in targets if target in root]
        if len(surviving) == 1:
            renames[source] = surviving[0]
    return renames


def _check_nemo_gym_legacy_agent_compatibility(
    config_file: str,
    config: DictConfig,
    *,
    gym_root: Path | None = None,
) -> None:
    """Verify legacy_agent env servers do not wrap incompatible simple_agent configs."""
    raw = OmegaConf.to_container(config, resolve=False)
    if not isinstance(raw, dict):
        return
    env_cfg = raw.get("env")
    if not isinstance(env_cfg, dict):
        return
    nemo_gym_cfg = env_cfg.get("nemo_gym")
    if not isinstance(nemo_gym_cfg, dict):
        return

    bundles: list[tuple[str, list[str], dict[str, Any]]] = []
    if nemo_gym_cfg.get("shards"):
        plan = parse_shard_plan(nemo_gym_cfg)
        if plan is None:
            return
        for shard in plan.shards:
            if not shard.config_paths:
                continue
            overlay: dict[str, Any] = {
                key: deepcopy(nemo_gym_cfg[key])
                for key in plan.common_inherited_overlays | shard.inherited_overlays
            }
            overlay = _deep_merge_dicts(overlay, plan.common_overrides)
            overlay = _deep_merge_dicts(overlay, shard.overrides)
            bundles.append(
                (
                    f"{config_file} [shard={shard.name}]",
                    list(shard.config_paths),
                    overlay,
                )
            )
    else:
        config_paths = nemo_gym_cfg.get("config_paths")
        if not isinstance(config_paths, list) or not config_paths:
            return
        overlay = {
            key: value for key, value in nemo_gym_cfg.items() if key != "config_paths"
        }
        bundles.append((config_file, config_paths, overlay))

    if not bundles:
        return

    if gym_root is None:
        gym_root = repo_root / "3rdparty/Gym-workspace/Gym"
        if not (gym_root / "resources_servers").is_dir():
            pytest.skip("NeMo Gym submodule is not checked out")

    violations: list[str] = []
    for label, config_paths, overlay in bundles:
        composed: dict[str, Any] = {}
        for gym_cfg in _discover_gym_configs(config_paths, gym_root, label):
            composed = _deep_merge_dicts(composed, gym_cfg)
        composed = _deep_merge_dicts(composed, overlay)

        _pop_delete_keys(composed, "<root>", label)
        top_level_renames = _apply_gym_directives(
            composed, composed, deepcopy(composed), label
        )

        for env_server_name, entry in composed.items():
            if not isinstance(entry, dict):
                continue
            env_servers = entry.get("environment_servers")
            if not isinstance(env_servers, dict):
                continue
            legacy_cfg = env_servers.get("legacy_agent")
            if not isinstance(legacy_cfg, dict):
                continue

            agent_server = legacy_cfg.get("agent_server")
            agent_name = (
                agent_server.get("name") if isinstance(agent_server, dict) else None
            )
            if not isinstance(agent_name, str):
                continue
            seen_agents: set[str] = set()
            while agent_name in top_level_renames and agent_name not in seen_agents:
                seen_agents.add(agent_name)
                agent_name = top_level_renames[agent_name]
            agent_entry = composed.get(agent_name)
            if not isinstance(agent_entry, dict):
                continue
            agents_block = agent_entry.get("responses_api_agents")
            if not isinstance(agents_block, dict):
                continue
            simple_cfg = agents_block.get("simple_agent")
            if not isinstance(simple_cfg, dict):
                continue

            if not _coerce_gym_bool(simple_cfg.get("execute_tools", True)):
                violations.append(
                    f"{label}: environment server '{env_server_name}' uses legacy_agent "
                    f"with simple_agent '{agent_name}' that sets execute_tools=False"
                )
            if simple_cfg.get("resources_server") is None:
                violations.append(
                    f"{label}: environment server '{env_server_name}' uses legacy_agent "
                    f"with simple_agent '{agent_name}' that omits resources_server"
                )

    if violations:
        raise AssertionError(
            "Incompatible NeMo Gym legacy_agent configuration(s):\n"
            + "\n".join(f"  - {item}" for item in violations)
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
    with subtests.test(check="nemo_gym_legacy_agent"):
        _check_nemo_gym_legacy_agent_compatibility(config_file, deepcopy(config))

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
        with subtests.test(check="nccl_reshard_refit_support"):
            _check_nccl_reshard_refit_support(deepcopy(config))
        with subtests.test(check="zero_train_gen_kl"):
            _check_zero_train_gen_kl(deepcopy(config))
        with subtests.test(check="policy_failure_kinds"):
            _check_policy_failure_kinds(deepcopy(config))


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


def _write_gym_yaml(gym_root: Path, relpath: str, payload: dict[str, Any]) -> str:
    path = gym_root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return relpath


@pytest.mark.parametrize("execute_tools", [False, "false"])
def test_nemo_gym_legacy_agent_rejects_simple_agent_with_execute_tools_false(
    tmp_path: Path, execute_tools: bool | str
) -> None:
    rel = _write_gym_yaml(
        tmp_path,
        "resources_servers/swe/configs/swe.yaml",
        {
            "swe_pivot_tool_simulation_agent": {
                "responses_api_agents": {
                    "simple_agent": {
                        "execute_tools": execute_tools,
                        "resources_server": {
                            "type": "resources_servers",
                            "name": "swe_resources",
                        },
                    }
                }
            },
            "swe_env_server": {
                "environment_servers": {
                    "legacy_agent": {
                        "agent_server": {
                            "type": "responses_api_agents",
                            "name": "swe_pivot_tool_simulation_agent",
                        }
                    }
                }
            },
        },
    )
    cfg = OmegaConf.create({"env": {"nemo_gym": {"config_paths": [rel]}}})
    with pytest.raises(
        AssertionError, match="swe_pivot_tool_simulation_agent.*execute_tools=False"
    ):
        _check_nemo_gym_legacy_agent_compatibility(
            "synthetic.yaml", cfg, gym_root=tmp_path
        )


@pytest.mark.parametrize("include_null", [True, False])
def test_nemo_gym_legacy_agent_rejects_simple_agent_missing_resources_server(
    tmp_path: Path, include_null: bool
) -> None:
    simple_cfg: dict[str, Any] = {"execute_tools": True}
    if include_null:
        simple_cfg["resources_server"] = None
    rel = _write_gym_yaml(
        tmp_path,
        "resources_servers/demo/configs/demo.yaml",
        {
            "demo_agent": {"responses_api_agents": {"simple_agent": simple_cfg}},
            "demo_env": {
                "environment_servers": {
                    "legacy_agent": {
                        "agent_server": {
                            "type": "responses_api_agents",
                            "name": "demo_agent",
                        }
                    }
                }
            },
        },
    )
    cfg = OmegaConf.create({"env": {"nemo_gym": {"config_paths": [rel]}}})
    with pytest.raises(AssertionError, match="demo_agent.*omits resources_server"):
        _check_nemo_gym_legacy_agent_compatibility(
            "synthetic.yaml", cfg, gym_root=tmp_path
        )


def test_nemo_gym_legacy_agent_rejects_delete_key_override_of_bundled_single_turn(
    tmp_path: Path,
) -> None:
    rel = _write_gym_yaml(
        tmp_path,
        "resources_servers/math/configs/math.yaml",
        {
            "math_simple_agent": {
                "responses_api_agents": {
                    "simple_agent": {
                        "execute_tools": False,
                        "resources_server": {
                            "type": "resources_servers",
                            "name": "math_resources",
                        },
                    }
                }
            },
            "math_env_server": {
                "environment_servers": {
                    "single_agent_turn_legacy": {
                        "agent_server": {
                            "type": "responses_api_agents",
                            "name": "math_simple_agent",
                        }
                    }
                }
            },
        },
    )
    cfg = OmegaConf.create(
        {
            "env": {
                "nemo_gym": {
                    "config_paths": [rel],
                    "math_env_server": {
                        "environment_servers": {
                            "_delete_key": "single_agent_turn_legacy",
                            "legacy_agent": {
                                "agent_server": {
                                    "type": "responses_api_agents",
                                    "name": "math_simple_agent",
                                }
                            },
                        }
                    },
                }
            }
        }
    )
    with pytest.raises(AssertionError, match="math_simple_agent.*execute_tools=False"):
        _check_nemo_gym_legacy_agent_compatibility(
            "synthetic.yaml", cfg, gym_root=tmp_path
        )


def test_nemo_gym_legacy_agent_rejects_sharded_common_override(
    tmp_path: Path,
) -> None:
    rel = _write_gym_yaml(
        tmp_path,
        "resources_servers/math/configs/math.yaml",
        {
            "math_simple_agent": {
                "responses_api_agents": {
                    "simple_agent": {
                        "execute_tools": False,
                        "resources_server": {
                            "type": "resources_servers",
                            "name": "math_resources",
                        },
                    }
                }
            },
            "math_env_server": {
                "environment_servers": {
                    "single_agent_turn_legacy": {
                        "agent_server": {
                            "type": "responses_api_agents",
                            "name": "math_simple_agent",
                        }
                    }
                }
            },
        },
    )
    cfg = OmegaConf.create(
        {
            "env": {
                "nemo_gym": {
                    "shards": [{"name": "math_shard", "config_paths": [rel]}],
                    "common_overrides": {
                        "math_env_server": {
                            "environment_servers": {
                                "_delete_key": "single_agent_turn_legacy",
                                "legacy_agent": {
                                    "agent_server": {
                                        "type": "responses_api_agents",
                                        "name": "math_simple_agent",
                                    }
                                },
                            }
                        }
                    },
                }
            }
        }
    )
    with pytest.raises(
        AssertionError,
        match=r"shard=math_shard.*math_simple_agent.*execute_tools=False",
    ):
        _check_nemo_gym_legacy_agent_compatibility(
            "synthetic.yaml", cfg, gym_root=tmp_path
        )


def test_nemo_gym_legacy_agent_accepts_compatible_configurations(
    tmp_path: Path,
) -> None:
    rel = _write_gym_yaml(
        tmp_path,
        "resources_servers/valid/configs/valid.yaml",
        {
            "tool_simple_agent": {
                "responses_api_agents": {
                    "simple_agent": {
                        "execute_tools": True,
                        "resources_server": {
                            "type": "resources_servers",
                            "name": "valid_resources",
                        },
                    }
                }
            },
            "sim_agent": {
                "responses_api_agents": {
                    "tool_simulation_agent": {"execute_tools": False}
                }
            },
            "single_turn_simple_agent": {
                "responses_api_agents": {
                    "simple_agent": {
                        "execute_tools": False,
                        "resources_server": None,
                    }
                }
            },
            "tool_env_server": {
                "environment_servers": {
                    "legacy_agent": {
                        "agent_server": {
                            "type": "responses_api_agents",
                            "name": "tool_simple_agent",
                        }
                    }
                }
            },
            "sim_env_server": {
                "environment_servers": {
                    "legacy_agent": {
                        "agent_server": {
                            "type": "responses_api_agents",
                            "name": "sim_agent",
                        }
                    }
                }
            },
            "single_turn_env_server": {
                "environment_servers": {
                    "single_agent_turn_legacy": {
                        "agent_server": {
                            "type": "responses_api_agents",
                            "name": "single_turn_simple_agent",
                        }
                    }
                }
            },
        },
    )
    cfg = OmegaConf.create({"env": {"nemo_gym": {"config_paths": [rel]}}})
    _check_nemo_gym_legacy_agent_compatibility("synthetic.yaml", cfg, gym_root=tmp_path)


def test_nemo_gym_legacy_agent_rejects_inherit_from_renamed_agent(
    tmp_path: Path,
) -> None:
    """Unambiguous top-level _inherit_from renames retarget legacy_agent references."""
    rel = _write_gym_yaml(
        tmp_path,
        "resources_servers/math/configs/math.yaml",
        {
            "math_simple_agent": {
                "responses_api_agents": {
                    "simple_agent": {
                        "execute_tools": False,
                        "resources_server": {
                            "type": "resources_servers",
                            "name": "math_resources",
                        },
                    }
                }
            },
            "math_env_server": {
                "environment_servers": {
                    "legacy_agent": {
                        "agent_server": {
                            "type": "responses_api_agents",
                            "name": "math_simple_agent",
                        }
                    }
                }
            },
        },
    )
    cfg = OmegaConf.create(
        {
            "env": {
                "nemo_gym": {
                    "config_paths": [rel],
                    "renamed_math_agent": {"_inherit_from": "math_simple_agent"},
                }
            }
        }
    )
    with pytest.raises(
        AssertionError, match=r"renamed_math_agent.*execute_tools=False"
    ):
        _check_nemo_gym_legacy_agent_compatibility(
            "synthetic.yaml", cfg, gym_root=tmp_path
        )


def test_nemo_gym_legacy_agent_copy_does_not_retarget(tmp_path: Path) -> None:
    """Top-level _copy leaves legacy_agent bound to the original compatible agent."""
    rel = _write_gym_yaml(
        tmp_path,
        "resources_servers/math/configs/math.yaml",
        {
            "math_simple_agent": {
                "responses_api_agents": {
                    "simple_agent": {
                        "execute_tools": False,
                        "resources_server": {
                            "type": "resources_servers",
                            "name": "math_resources",
                        },
                    }
                }
            },
            "math_env_server": {
                "environment_servers": {
                    "legacy_agent": {
                        "agent_server": {
                            "type": "responses_api_agents",
                            "name": "math_simple_agent",
                        }
                    }
                }
            },
        },
    )
    cfg = OmegaConf.create(
        {
            "env": {
                "nemo_gym": {
                    "config_paths": [rel],
                    "math_simple_agent": {
                        "responses_api_agents": {
                            "simple_agent": {"execute_tools": True}
                        }
                    },
                    "copied_math_agent": {
                        "_copy": "math_simple_agent",
                        "responses_api_agents": {
                            "simple_agent": {"execute_tools": False}
                        },
                    },
                }
            }
        }
    )
    _check_nemo_gym_legacy_agent_compatibility("synthetic.yaml", cfg, gym_root=tmp_path)


def test_nemo_gym_legacy_agent_rejects_chained_inherit_from_surviving_rename(
    tmp_path: Path,
) -> None:
    """Only surviving direct destinations count when retargeting _inherit_from renames."""
    rel = _write_gym_yaml(
        tmp_path,
        "resources_servers/math/configs/math.yaml",
        {
            "agent_a": {
                "responses_api_agents": {
                    "simple_agent": {
                        "execute_tools": True,
                        "resources_server": {
                            "type": "resources_servers",
                            "name": "math_resources",
                        },
                    }
                }
            },
            "math_env_server": {
                "environment_servers": {
                    "legacy_agent": {
                        "agent_server": {
                            "type": "responses_api_agents",
                            "name": "agent_a",
                        }
                    }
                }
            },
        },
    )
    cfg = OmegaConf.create(
        {
            "env": {
                "nemo_gym": {
                    "config_paths": [rel],
                    "agent_b": {"_inherit_from": "agent_a"},
                    "agent_c": {
                        "_inherit_from": "agent_a",
                        "responses_api_agents": {
                            "simple_agent": {"execute_tools": False}
                        },
                    },
                    "agent_d": {"_inherit_from": "agent_b"},
                }
            }
        }
    )
    with pytest.raises(AssertionError, match=r"agent_c.*execute_tools=False"):
        _check_nemo_gym_legacy_agent_compatibility(
            "synthetic.yaml", cfg, gym_root=tmp_path
        )


def test_nemo_gym_legacy_agent_preserves_explicit_root_precedence(
    tmp_path: Path,
) -> None:
    """A later explicit config_paths root overrides an earlier parent that includes it."""
    child_rel = _write_gym_yaml(
        tmp_path,
        "resources_servers/math/configs/child.yaml",
        {
            "math_simple_agent": {
                "responses_api_agents": {
                    "simple_agent": {
                        "execute_tools": False,
                        "resources_server": {
                            "type": "resources_servers",
                            "name": "math_resources",
                        },
                    }
                }
            },
            "math_env_server": {
                "environment_servers": {
                    "legacy_agent": {
                        "agent_server": {
                            "type": "responses_api_agents",
                            "name": "math_simple_agent",
                        }
                    }
                }
            },
        },
    )
    parent_rel = _write_gym_yaml(
        tmp_path,
        "resources_servers/math/configs/parent.yaml",
        {
            "config_paths": [child_rel],
            "math_simple_agent": {
                "responses_api_agents": {"simple_agent": {"execute_tools": True}}
            },
        },
    )
    cfg = OmegaConf.create(
        {"env": {"nemo_gym": {"config_paths": [parent_rel, child_rel]}}}
    )
    with pytest.raises(AssertionError, match=r"math_simple_agent.*execute_tools=False"):
        _check_nemo_gym_legacy_agent_compatibility(
            "synthetic.yaml", cfg, gym_root=tmp_path
        )


def test_nemo_gym_legacy_agent_preserves_repeated_explicit_root_precedence(
    tmp_path: Path,
) -> None:
    """A repeated explicit config_paths root [A, B, A] reapplies A over B."""
    a_rel = _write_gym_yaml(
        tmp_path,
        "resources_servers/math/configs/a.yaml",
        {
            "math_simple_agent": {
                "responses_api_agents": {
                    "simple_agent": {
                        "execute_tools": False,
                        "resources_server": {
                            "type": "resources_servers",
                            "name": "math_resources",
                        },
                    }
                }
            },
            "math_env_server": {
                "environment_servers": {
                    "legacy_agent": {
                        "agent_server": {
                            "type": "responses_api_agents",
                            "name": "math_simple_agent",
                        }
                    }
                }
            },
        },
    )
    b_rel = _write_gym_yaml(
        tmp_path,
        "resources_servers/math/configs/b.yaml",
        {
            "math_simple_agent": {
                "responses_api_agents": {"simple_agent": {"execute_tools": True}}
            }
        },
    )
    cfg = OmegaConf.create(
        {"env": {"nemo_gym": {"config_paths": [a_rel, b_rel, a_rel]}}}
    )
    with pytest.raises(AssertionError, match=r"math_simple_agent.*execute_tools=False"):
        _check_nemo_gym_legacy_agent_compatibility(
            "synthetic.yaml", cfg, gym_root=tmp_path
        )
