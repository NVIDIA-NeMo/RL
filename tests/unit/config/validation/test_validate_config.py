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
from pydantic import BaseModel

from nemo_rl.config import EntryPoint, validate_config, validation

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
    calls = [node.func for node in ast.walk(tree) if isinstance(node, ast.Call)]
    assert any(
        isinstance(func, ast.Name) and func.id == "validate_config" for func in calls
    )
    assert not any(
        isinstance(func, ast.Name)
        and func.id == "MasterConfig"
        or isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == "MasterConfig"
        and func.attr == "model_validate"
        for func in calls
    )


def test_validation_order(monkeypatch):
    stages = Mock()
    monkeypatch.setattr(validation, "check_outdated_config", stages.outdated)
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
        call.unsupported(model, entrypoint=entrypoint),
    ]


def test_eval_skips_training_dataset_migration(monkeypatch):
    class Config(BaseModel):
        data: dict[str, str]

    monkeypatch.setattr(validation, "check_unsupported_feature", Mock())
    raw = {"data": {"dataset_name": "eval"}}
    validate_config(raw, entrypoint=EntryPoint.EVAL, config_type=Config)
    with pytest.raises(ValueError, match="data has no train section"):
        validate_config(raw, entrypoint=EntryPoint.GRPO, config_type=Config)
