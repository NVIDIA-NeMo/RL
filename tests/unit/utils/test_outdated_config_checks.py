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
from pathlib import Path
from typing import Any

import pytest

from nemo_rl.utils.outdated_config_checks import check_outdated_config


@pytest.mark.parametrize(
    "old_key,new_key",
    [
        ("context_compaction", "enabled"),
        ("forest_training", "enabled"),
        ("selection_policy", "selection_policy"),
    ],
)
@pytest.mark.parametrize("value", [True, False, None, "returned_history"])
@pytest.mark.parametrize("forest", [{}, {"forest": {"enabled": True}}])
def test_moved_forest_keys_require_explicit_migration(old_key, new_key, value, forest):
    with pytest.raises(
        ValueError,
        match=rf"token_capture\.{old_key} -> token_capture\.forest\.{new_key}",
    ):
        check_outdated_config({"token_capture": {old_key: value, **forest}})


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"token_capture": {}},
        {"token_capture": {"forest": {"enabled": False}}},
        {
            "token_capture": {
                "forest": {"enabled": True, "selection_policy": "all_captured"}
            }
        },
    ],
)
def test_forest_block_has_no_moved_keys(config):
    check_outdated_config(config)


@pytest.mark.parametrize("legacy", [True, False, None])
def test_token_level_loss_requires_explicit_migration(legacy: bool | None) -> None:
    with pytest.raises(
        ValueError,
        match=r"loss_fn\.token_level_loss was removed.*global_token_mean.*sequence_mean",
    ):
        check_outdated_config(
            {
                "loss_fn": {
                    "token_level_loss": legacy,
                    "normalization": "global_token_mean",
                }
            }
        )


@pytest.mark.parametrize(
    "normalization", [None, "global_token_mean", "sequence_mean", "group_token_mean"]
)
def test_current_loss_normalization_is_accepted(normalization: str | None) -> None:
    check_outdated_config({"loss_fn": {"normalization": normalization}})


REPO_ROOT = Path(__file__).resolve().parents[3]

# The entrypoints under test are every file under ENTRYPOINTS_DIRS that imports
# MasterConfig, plus ENTRYPOINTS_EXTRA_FILES.
ENTRYPOINTS_DIRS = ["examples", "research"]
ENTRYPOINTS_EXTRA_FILES = [
    REPO_ROOT / "tools" / "refit_verifier.py",
    # The SingleController launchers under examples/ resolve their config here.
    REPO_ROOT / "nemo_rl/algorithms/single_controller_utils/entrypoint_utils.py",
]


def _entrypoints() -> list[Path]:
    """Every module under ENTRYPOINTS_DIRS that imports MasterConfig, plus the extras."""
    found = []
    for directory in ENTRYPOINTS_DIRS:
        for path in sorted((REPO_ROOT / directory).rglob("*.py")):
            if "tests" in path.parts:
                continue
            # Importing it, not defining it
            if any(
                alias.name == "MasterConfig"
                for node in ast.walk(ast.parse(path.read_text()))
                if isinstance(node, ast.ImportFrom)
                for alias in node.names
            ):
                found.append(path)
    assert found, "No entrypoints found"
    return found + ENTRYPOINTS_EXTRA_FILES


def _call_lines(tree: ast.AST, name: str) -> list[int]:
    """Lines calling name, as name(...) or name.anything(...)."""
    lines = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute):
            func = func.value
        if isinstance(func, ast.Name) and func.id == name:
            lines.append(node.lineno)
    return sorted(lines)


# ============================================================================
# Entrypoint wiring
# ============================================================================


@pytest.mark.parametrize(
    "entrypoint", _entrypoints(), ids=lambda p: str(p.relative_to(REPO_ROOT))
)
def test_every_entrypoint_checks_outdated_config(entrypoint):
    """An entrypoint that resolves a user config must reject outdated config first.

    Without this, a stale config gets as far as worker startup before failing.
    """
    if entrypoint == REPO_ROOT / "examples" / "run_eval.py":
        pytest.skip("eval configs have a different structure")

    tree = ast.parse(entrypoint.read_text())
    rel = entrypoint.relative_to(REPO_ROOT)

    check_lines = _call_lines(tree, "check_outdated_config")
    assert check_lines, (
        f"{rel} resolves a config but never calls check_outdated_config(). Add the "
        "call just after OmegaConf.to_container, before the config is used."
    )

    build_lines = _call_lines(tree, "MasterConfig")
    assert build_lines, (
        f"{rel} mentions MasterConfig but this test sees no call that builds one, so "
        "it cannot check the ordering. Build it by calling MasterConfig directly, or "
        "teach _call_lines the new form."
    )
    assert check_lines[0] < build_lines[0], (
        f"{rel} calls check_outdated_config() after building the MasterConfig. "
        "Validation rejects a missing required key first, so the migration message "
        "would never be reached; move the call before the build."
    )


@pytest.mark.parametrize(
    "entrypoint", _entrypoints(), ids=lambda p: str(p.relative_to(REPO_ROOT))
)
def test_every_entrypoint_checks_unsupported_features(entrypoint):
    """setup() no longer runs the moved checks, so every launcher must call this."""
    tree = ast.parse(entrypoint.read_text())
    rel = entrypoint.relative_to(REPO_ROOT)
    assert _call_lines(tree, "check_unsupported_feature"), (
        f"{rel} builds a MasterConfig but never calls check_unsupported_feature(); "
        "add it right after the MasterConfig is built."
    )


# ============================================================================
# reject_outdated_automodel_block
# ============================================================================


@pytest.mark.parametrize("section", ["policy", "value", "teacher"])
def test_outdated_dtensor_cfg_key_is_rejected(section):
    with pytest.raises(
        ValueError,
        match=rf"{section}\.dtensor_cfg has been renamed to {section}\.automodel_cfg\.",
    ):
        check_outdated_config({section: {"dtensor_cfg": {"enabled": True}}})


def test_each_teacher_dtensor_cfg_key_is_rejected():
    with pytest.raises(
        ValueError,
        match=r"teachers\.1\.dtensor_cfg has been renamed to teachers\.1\.automodel_cfg\.",
    ):
        check_outdated_config(
            {"teachers": [{"automodel_cfg": {}}, {"dtensor_cfg": {"enabled": True}}]}
        )


def test_renamed_key_passes():
    check_outdated_config({"policy": {"automodel_cfg": {"enabled": True}}})


def test_megatron_block_keeps_its_dtensor_cfg():
    """A Megatron run's block is inert, so the old name there is not its problem."""
    check_outdated_config(
        {
            "policy": {
                "megatron_cfg": {"enabled": True},
                "dtensor_cfg": {"enabled": False},
            }
        }
    )


def test_megatron_disabled_still_checks():
    with pytest.raises(
        ValueError,
        match=r"policy\.dtensor_cfg has been renamed to policy\.automodel_cfg\.",
    ):
        check_outdated_config(
            {
                "policy": {
                    "megatron_cfg": {"enabled": False},
                    "dtensor_cfg": {"enabled": True},
                }
            }
        )


def test_reward_model_env_is_checked():
    with pytest.raises(
        ValueError,
        match=r"env\.reward_model\.dtensor_cfg has been renamed to "
        r"env\.reward_model\.automodel_cfg\.",
    ):
        check_outdated_config(
            {"env": {"reward_model": {"dtensor_cfg": {"enabled": True}}}}
        )


@pytest.mark.parametrize("value", [True, False])
def test_outdated_v2_key_under_the_new_name_is_rejected(value):
    """Following the rename message must not carry _v2 across."""
    with pytest.raises(
        ValueError, match=r"policy\.automodel_cfg\._v2 has been removed"
    ):
        check_outdated_config({"policy": {"automodel_cfg": {"_v2": value}}})


@pytest.mark.parametrize("section", ["value", "teacher"])
def test_each_top_level_section_is_checked_for_v2(section):
    with pytest.raises(
        ValueError, match=rf"{section}\.automodel_cfg\._v2 has been removed"
    ):
        check_outdated_config({section: {"automodel_cfg": {"_v2": True}}})


def test_each_teacher_is_checked_for_v2():
    with pytest.raises(
        ValueError, match=r"teachers\.1\.automodel_cfg\._v2 has been removed"
    ):
        check_outdated_config(
            {"teachers": [{"automodel_cfg": {}}, {"automodel_cfg": {"_v2": False}}]}
        )


def test_megatron_block_keeps_its_v2():
    """A Megatron run reads neither key, so a stale _v2 there is not its problem."""
    check_outdated_config(
        {
            "policy": {
                "megatron_cfg": {"enabled": True},
                "automodel_cfg": {"enabled": False, "_v2": False},
            }
        }
    )


def test_the_rename_is_reported_before_the_v2_key():
    """A config still on the old block name is told to rename it, not about _v2."""
    with pytest.raises(ValueError, match="has been renamed"):
        check_outdated_config(
            {"policy": {"dtensor_cfg": {"_v2": False}, "automodel_cfg": {"_v2": False}}}
        )


# ============================================================================
# reject_outdated_teacher_projection_matrix_path
# ============================================================================


@pytest.mark.parametrize("legacy_path", [None, "/tmp/legacy.pt"])
@pytest.mark.parametrize(
    "aligner", [None, {}, {"projection_matrix_path": "/tmp/nested.pt"}]
)
@pytest.mark.parametrize("teacher_index", [0, 1])
def test_legacy_teacher_projection_path_is_rejected(
    legacy_path: str | None,
    aligner: dict[str, Any] | None,
    teacher_index: int,
) -> None:
    teacher: dict[str, Any] = {"projection_matrix_path": legacy_path}
    if aligner is not None:
        teacher["aligner"] = aligner
    with pytest.raises(
        ValueError,
        match=rf"teachers\.{teacher_index}\.projection_matrix_path is no longer "
        rf"supported; move it to teachers\.{teacher_index}\.aligner\.projection_matrix_path\.",
    ):
        check_outdated_config({"teachers": [{}] * teacher_index + [teacher]})


@pytest.mark.parametrize("projection_path", [None, "/tmp/projection.pt"])
def test_nested_teacher_projection_path_passes(projection_path: str | None) -> None:
    check_outdated_config(
        {"teachers": [{"aligner": {"projection_matrix_path": projection_path}}]}
    )


@pytest.mark.parametrize(
    "config",
    [{}, {"teachers": None}, {"teachers": []}, {"teachers": [{}, {"aligner": {}}]}],
)
def test_absent_teacher_projection_path_passes(config: dict[str, Any]) -> None:
    check_outdated_config(config)


@pytest.mark.parametrize("section", ["policy", "value", "teacher"])
def test_teacher_projection_rename_is_scoped_to_multi_teacher_configs(
    section: str,
) -> None:
    check_outdated_config({section: {"projection_matrix_path": "/tmp/projection.pt"}})


# ============================================================================
# reject_outdated_loss_fn_gold_loss
# ============================================================================


@pytest.mark.parametrize("value", [True, False])
@pytest.mark.parametrize("key", ["gold_loss", "xtoken_loss"])
def test_loss_fn_gold_loss_is_rejected(key: str, value: bool) -> None:
    with pytest.raises(
        ValueError,
        match=rf"loss_fn\.{key} is no longer supported; set {key} on each "
        rf"cross-tokenizer teacher instead \(teachers\.<i>\.{key}, default false\)\.",
    ):
        check_outdated_config({"teachers": [{}], "loss_fn": {key: value}})


@pytest.mark.parametrize("key", ["gold_loss", "xtoken_loss"])
@pytest.mark.parametrize("teacher_index", [0, 1])
def test_null_teacher_gold_loss_is_rejected(key: str, teacher_index: int) -> None:
    with pytest.raises(
        ValueError,
        match=rf"teachers\.{teacher_index}\.{key} must be true or false",
    ):
        check_outdated_config({"teachers": [{}] * teacher_index + [{key: None}]})


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"teachers": None, "loss_fn": None},
        {"teachers": [{}], "loss_fn": {"temperature": 1.0}},
        {"teachers": [{"gold_loss": True, "xtoken_loss": True}, {"gold_loss": False}]},
    ],
)
def test_per_teacher_gold_loss_passes(config: dict[str, Any]) -> None:
    check_outdated_config(config)


@pytest.mark.parametrize("section", ["policy", "teacher"])
def test_gold_loss_check_is_scoped_to_multi_teacher_configs(section: str) -> None:
    check_outdated_config(
        {section: {"gold_loss": None}, "loss_fn": {"gold_loss": True}}
    )


# ============================================================================
# reject_outdated_dataset_config
# ============================================================================


def test_flat_dataset_config_is_rejected():
    with pytest.raises(ValueError, match="data has no train section"):
        check_outdated_config({"data": {"dataset_name": "AIME2024"}})


def test_split_dataset_config_passes():
    check_outdated_config({"data": {"train": {}, "validation": {}}})


def test_absent_data_section_passes():
    check_outdated_config({"policy": {}})


# ============================================================================
# reject_outdated_metric_name_format
# ============================================================================


@pytest.mark.parametrize("metric_name", ["val:accuracy", "train:loss", None])
def test_current_metric_name_format_passes(metric_name):
    check_outdated_config({"checkpointing": {"metric_name": metric_name}})


@pytest.mark.parametrize("metric_name", ["val_loss", "accuracy", "reward"])
def test_bare_metric_name_is_rejected(metric_name):
    with pytest.raises(ValueError, match=r"must start with 'train:' or 'val:'"):
        check_outdated_config({"checkpointing": {"metric_name": metric_name}})


def test_absent_checkpointing_passes():
    check_outdated_config({"policy": {}})


# ============================================================================
# reject_outdated_mcore_generation_keys
# ============================================================================


@pytest.mark.parametrize(
    ("key", "value", "replacement"),
    [
        ("offload_policy_before_refit", True, r"policy\.offload_policy_before_refit"),
        ("offload_policy_before_refit", False, r"policy\.offload_policy_before_refit"),
        ("buffer_guaranteed_fraction", 0.1, "paused_buffer_size_gb"),
        ("unified_memory_level", 0, "kv_cache_management_mode"),
    ],
)
def test_removed_mcore_generation_key_is_rejected(key, value, replacement):
    with pytest.raises(
        ValueError,
        match=rf"policy\.generation\.mcore_generation_config\.{key}.*{replacement}",
    ):
        check_outdated_config(
            {"policy": {"generation": {"mcore_generation_config": {key: value}}}}
        )


def test_removed_mcore_generation_keys_report_the_first_and_current_keys_pass():
    with pytest.raises(ValueError, match="offload_policy_before_refit"):
        check_outdated_config(
            {
                "policy": {
                    "generation": {
                        "mcore_generation_config": {
                            "offload_policy_before_refit": True,
                            "buffer_guaranteed_fraction": 0.1,
                            "unified_memory_level": 0,
                        }
                    }
                }
            }
        )

    check_outdated_config(
        {
            "policy": {
                "offload_policy_before_refit": True,
                "generation": {
                    "mcore_generation_config": {
                        "buffer_size_gb": 10,
                        "kv_cache_management_mode": "persist",
                    }
                },
            }
        }
    )


# ============================================================================
# reject_outdated_real_quant_ignore
# ============================================================================


@pytest.mark.parametrize(
    ("ignore", "real_quant"), [(None, False), ([], True), (["*.layers.0.*"], True)]
)
def test_removed_real_quant_ignore_is_rejected(
    ignore: list[str] | None, real_quant: bool
) -> None:
    with pytest.raises(
        ValueError,
        match=r"policy\.generation\.real_quant_ignore was removed.*policy\.quant_cfg",
    ):
        check_outdated_config(
            {
                "policy": {
                    "quant_cfg": "W4A16_NVFP4_CFG",
                    "generation": {
                        "real_quant": real_quant,
                        "real_quant_ignore": ignore,
                    },
                }
            }
        )


@pytest.mark.parametrize(
    "config",
    [{"policy": None}, {"policy": {"generation": None}}],
)
def test_absent_real_quant_ignore_passes(config: dict[str, Any]) -> None:
    check_outdated_config(config)


def test_policy_quant_recipe_replaces_generation_ignore_list() -> None:
    check_outdated_config(
        {
            "policy": {
                "quant_cfg": "examples/modelopt/quant_configs/nvfp4_experts.yaml",
                "generation": {"real_quant": True},
            }
        }
    )


# ============================================================================
# reject_outdated_dynamo_router_reset_states
# ============================================================================


def _dynamo_frontend_config(frontend_args: dict) -> dict:
    return {"policy": {"generation": {"dynamo_cfg": {"frontend_args": frontend_args}}}}


@pytest.mark.parametrize("value", [True, False])
def test_dynamo_router_reset_states_is_rejected(value):
    with pytest.raises(
        ValueError,
        match=r"frontend_args\.router_reset_states was removed.*--router-reset-states",
    ):
        check_outdated_config(
            _dynamo_frontend_config({"router_mode": "kv", "router_reset_states": value})
        )


def test_dynamo_frontend_args_without_router_reset_states_pass():
    check_outdated_config(_dynamo_frontend_config({"router_mode": "kv"}))


# ============================================================================
# reject_outdated_dynamo_router_mode
# ============================================================================


def test_dynamo_power_of_two_router_is_rejected():
    with pytest.raises(
        ValueError, match=r"router_mode='power-of-two' was removed.*least-loaded"
    ):
        check_outdated_config(_dynamo_frontend_config({"router_mode": "power-of-two"}))


@pytest.mark.parametrize("frontend_args", [{"router_mode": "least-loaded"}, {}])
def test_dynamo_router_modes_that_still_exist_pass(frontend_args):
    check_outdated_config(_dynamo_frontend_config(frontend_args))


@pytest.mark.parametrize(
    "generation",
    [
        {"backend": "vllm"},
        {"backend": "vllm", "dynamo": True, "dynamo_cfg": {"frontend_args": {}}},
    ],
)
def test_generation_without_removed_dynamo_keys_passes(generation):
    check_outdated_config({"policy": {"generation": generation}})


# ============================================================================
# reject_outdated_dynamo_backend
# ============================================================================


def _generation_config(**generation) -> dict:
    return {"policy": {"generation": generation}}


@pytest.mark.parametrize(
    "generation, removed",
    [
        ({"backend": "dynamo"}, r"backend=vllm and policy\.generation\.dynamo=true"),
        ({"dynamo_cfg": {"engine": "vllm"}}, r"dynamo_cfg\.engine"),
        ({"dynamo_cfg": {"control_timeout_s": 600}}, r"dynamo_cfg\.control_timeout_s"),
        (
            {"dynamo_cfg": {"metrics_include_prefixes": None}},
            r"dynamo_cfg\.metrics_include_prefixes",
        ),
        (
            {"dynamo_cfg": {"metrics_exclude_prefixes": None}},
            r"dynamo_cfg\.metrics_exclude_prefixes",
        ),
        (
            {"dynamo_cfg": {"worker_args": {"tool_call_parser": "hermes"}}},
            r"dynamo_cfg\.worker_args was removed",
        ),
        (
            {"dynamo_cfg": {"frontend_args": {"tokenizer_cache": False}}},
            r"frontend_args\.tokenizer_cache was",
        ),
    ],
)
def test_removed_dynamo_config_is_rejected(generation, removed):
    with pytest.raises(ValueError, match=removed):
        check_outdated_config(
            _generation_config(**{"backend": "vllm", "dynamo": True, **generation})
        )


# ============================================================================
# reject_outdated_rollout_recovery_granularity
# ============================================================================


@pytest.mark.parametrize(
    "removed_key,replacement",
    [
        ("default_granularity", "rollout_recovery.target_level"),
        ("task_granularity_overrides", "task_source_target_level_overrides"),
        ("task_source_granularity_overrides", "task_source_target_level_overrides"),
        ("agent_granularity_overrides", "agent_target_level_overrides"),
    ],
)
def test_removed_rollout_recovery_granularity_key_is_rejected(removed_key, replacement):
    value = "prompt_group" if removed_key == "default_granularity" else {}
    with pytest.raises(
        ValueError, match=rf"rollout_recovery\.{removed_key} -> \S*{replacement}"
    ):
        check_outdated_config({"rollout_recovery": {removed_key: value}})


def test_task_name_override_names_the_new_key():
    with pytest.raises(ValueError, match="keyed by extra_env_info.task_source"):
        check_outdated_config(
            {"rollout_recovery": {"task_granularity_overrides": {"legacy": "sibling"}}}
        )


def test_current_rollout_recovery_keys_pass():
    check_outdated_config(
        {
            "rollout_recovery": {
                "target_level": "prompt_group",
                "task_source_target_level_overrides": {"genrm": "prompt_group"},
                "agent_target_level_overrides": {},
            }
        }
    )


def test_absent_rollout_recovery_passes():
    check_outdated_config({"policy": {}})


# ============================================================================
# reject_outdated_gdpo_reward_weights
# ============================================================================


def test_list_gdpo_reward_weights_is_rejected():
    with pytest.raises(ValueError, match=r"grpo\.adv_estimator\.reward_weights"):
        check_outdated_config(
            {"grpo": {"adv_estimator": {"name": "gdpo", "reward_weights": [1.0, 0.5]}}}
        )


@pytest.mark.parametrize(
    "adv_estimator",
    [
        {"name": "gdpo", "reward_weights": {"correctness": 1.0, "format": 0.5}},
        {"name": "gdpo", "reward_weights": None},
        {"name": "gdpo"},
    ],
    ids=["dict", "null", "absent"],
)
def test_dict_or_absent_gdpo_reward_weights_passes(adv_estimator):
    check_outdated_config({"grpo": {"adv_estimator": adv_estimator}})
