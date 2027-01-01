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
from unittest.mock import Mock, call

import pytest
from pydantic import BaseModel, ValidationError

from nemo_rl.config import EntryPoint, validate_config, validation
from nemo_rl.config.validation.incompatible_checks import check_incompatible_config

REPO_ROOT = Path(__file__).resolve().parents[4]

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


@pytest.mark.parametrize(
    "entrypoint", _entrypoints(), ids=lambda p: str(p.relative_to(REPO_ROOT))
)
def test_every_entrypoint_validates_config(entrypoint):
    tree = ast.parse(entrypoint.read_text())
    path = entrypoint.relative_to(REPO_ROOT)
    calls = {
        ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)
    }
    assert "validate_config" in calls, f"{path} must call validate_config"
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            assert ast.unparse(node.value.func).split(".")[-1] != "validate_config", (
                f"{path} must use the model returned by validate_config"
            )
    for name in calls:
        assert name not in {"MasterConfig", "MasterConfig.model_validate"}, (
            f"{path} must not call {name} directly"
        )
        assert name.split(".")[-1] not in {
            "check_outdated_config",
            "check_incompatible_config",
            "check_unsupported_feature",
        }, f"{path} must not call {name} directly"


def test_validation_order(monkeypatch):
    stages = Mock()
    monkeypatch.setattr(validation, "check_outdated_config", stages.outdated)
    monkeypatch.setattr(validation, "check_incompatible_config", stages.incompatible)
    monkeypatch.setattr(validation, "check_unsupported_feature", stages.unsupported)

    class Config(BaseModel):
        steps: int

        def model_post_init(self, context):
            stages.schema(self.steps)

    raw = {"steps": "3"}
    entrypoint = EntryPoint.GRPO
    model = validate_config(raw, entrypoint=entrypoint, config_type=Config)
    assert stages.mock_calls == [
        call.outdated(raw),
        call.schema(3),
        call.incompatible(model, entrypoint=entrypoint),
        call.unsupported(model, entrypoint=entrypoint),
    ]


def test_eval_skips_training_dataset_migration(monkeypatch):
    class Config(BaseModel):
        data: dict[str, str]

    check_incompatible = Mock()
    check_unsupported = Mock()
    monkeypatch.setattr(validation, "check_incompatible_config", check_incompatible)
    monkeypatch.setattr(validation, "check_unsupported_feature", check_unsupported)
    raw = {"data": {"dataset_name": "eval"}}
    model = validate_config(raw, entrypoint=EntryPoint.EVAL, config_type=Config)
    assert model == Config(data=raw["data"])
    check_incompatible.assert_called_once_with(model, entrypoint=EntryPoint.EVAL)
    check_unsupported.assert_called_once_with(model, entrypoint=EntryPoint.EVAL)

    with pytest.raises(ValueError, match="data has no train section"):
        validate_config(raw, entrypoint=EntryPoint.GRPO, config_type=Config)


def test_non_string_key_raises_validation_error():
    class Config(BaseModel, extra="forbid"):
        steps: int

    with pytest.raises(ValidationError, match="invalid_key"):
        validate_config(
            {"steps": 3, 1: "invalid"}, entrypoint=EntryPoint.EVAL, config_type=Config
        )


@pytest.mark.parametrize(
    "attn_implementation", ["te", "flash_attention_2", "flex_attention"]
)
def test_context_parallel_rejects_non_sdpa_attention(attn_implementation):
    class Config(BaseModel):
        policy: dict

    config = Config(
        policy={
            "automodel_cfg": {
                "enabled": True,
                "context_parallel_size": 4,
                "automodel_kwargs": {"attn_implementation": attn_implementation},
            },
            "sequence_packing": {"enabled": False},
        }
    )
    with pytest.raises(
        ValueError,
        match="context_parallel_size=4 requires .*attn_implementation='sdpa'",
    ):
        check_incompatible_config(config, entrypoint=EntryPoint.NONE)


@pytest.mark.parametrize(
    ("context_parallel_size", "automodel_kwargs"),
    [
        (4, {"attn_implementation": "sdpa"}),
        (4, {}),
        (1, {"attn_implementation": "te"}),
    ],
)
def test_context_parallel_allows_sdpa_or_no_override(
    context_parallel_size, automodel_kwargs
):
    class Config(BaseModel):
        policy: dict

    config = Config(
        policy={
            "automodel_cfg": {
                "enabled": True,
                "context_parallel_size": context_parallel_size,
                "automodel_kwargs": automodel_kwargs,
            },
            "sequence_packing": {"enabled": False},
        }
    )
    check_incompatible_config(config, entrypoint=EntryPoint.NONE)
