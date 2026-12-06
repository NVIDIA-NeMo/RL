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

"""Exercise OSWorld submission preflight without a cluster or real credentials."""

import os
import shlex
import subprocess
from pathlib import Path

import pytest

SUBMIT = Path(__file__).resolve().parents[2] / "examples/nemo_gym/osworld_v2/submit.sh"


def _submit(tmp_path, **settings):
    env_file = tmp_path / "submit.env"
    env_file.write_text(
        "".join(f"{name}={shlex.quote(value)}\n" for name, value in settings.items())
    )
    return subprocess.run(
        ["bash", str(SUBMIT), str(env_file)],
        env={"PATH": os.environ["PATH"]},
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


@pytest.mark.parametrize(
    "driver,expected",
    [
        ("driver.sh", "requires OSWORLD_SANDBOX_PROVIDER=opensandbox for training"),
        ("eval_driver.sh", "Required variable is unset: CONTAINER"),
    ],
)
def test_molt_provider_guard_only_applies_to_training(tmp_path, driver, expected):
    result = _submit(
        tmp_path,
        OSWORLD_DRIVER_SCRIPT=driver,
        OSWORLD_SANDBOX_PROVIDER="agentenv",
        OSWORLD_EVAL_MODE="sft",
    )
    assert result.returncode == 2
    assert expected in result.stderr


@pytest.mark.parametrize("provide_evaluator", [True, False])
def test_fr_submit_uses_bundled_harness_without_external_inputs(
    tmp_path, provide_evaluator
):
    container = str(tmp_path / "missing.sqsh")
    settings = {
        "OSWORLD_RECIPE": "flashreinforce-b32n4",
        "OSWORLD_SANDBOX_PROVIDER": "agentenv",
        "CONTAINER": container,
        "NANO_OMNI_MODEL_NAME": str(tmp_path),
        "NANO_OMNI_CHAT_TEMPLATE": str(tmp_path),
        "SLURM_ACCOUNT": "test",
        "SLURM_PARTITION": "test",
        "OSWORLD_RESULTS_ROOT": str(tmp_path),
        "AGENTENV_URL": "https://example.invalid",
        "AGENTENV_API_KEY": "placeholder",
        "AGENTENV_TEMPLATE": "placeholder",
        "OSWORLD_RLVR_FUNCTIONS_ROOT": str(tmp_path),
        "OSWORLD_GRPO_TRAIN_DATA": str(tmp_path),
    }
    if provide_evaluator:
        settings["OSWORLD_EVALUATOR_TOOLS_ROOT"] = str(tmp_path)
    result = _submit(tmp_path, **settings)
    assert result.returncode == 2
    expected = (
        f"Required file does not exist: {container}"
        if provide_evaluator
        else "Required variable is unset: OSWORLD_EVALUATOR_TOOLS_ROOT"
    )
    assert expected in result.stderr
