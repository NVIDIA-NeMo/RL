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
"""tools/install_gym_vllm_deps.sh installs the versions NeMo Gym's opt-in set lists."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

MANIFEST = """[project]
name = "gym-container-opt-in-codecs"
dependencies = [
    "torchcodec==0.16.0",
{dependencies}
    "torch==2.13.0",
]
"""

# Records what the script hands to uv.
FAKE_UV = """#!/bin/bash
printf '%s\\n' "$@" > "$UV_RECORD"
"""


def _run(
    tmp_path: Path, dependencies: list[str], torch_version: str = "2.13.0+cu130"
) -> tuple[subprocess.CompletedProcess, Path]:
    """Run the script against one stub environment that has vLLM and torch but neither package."""
    site = tmp_path / "site"
    (site / "vllm").mkdir(parents=True)
    (site / "vllm" / "__init__.py").touch()
    dist_info = site / f"torch-{torch_version}.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: torch\nVersion: {torch_version}\n"
    )

    bin_dir = (
        tmp_path
        / "venvs"
        / "responses_api_models"
        / "local_vllm_model"
        / ".venv"
        / "bin"
    )
    bin_dir.mkdir(parents=True)
    python = bin_dir / "python"
    # -S keeps this interpreter's own site-packages out, so only the stub packages are visible.
    python.write_text(
        f'#!/bin/bash\nPYTHONPATH="{site}" exec "{sys.executable}" -S "$@"\n'
    )
    python.chmod(0o755)

    manifest = tmp_path / "Gym" / "docker" / "excluded_deps" / "pyproject.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        MANIFEST.format(dependencies="\n".join(f'    "{d}",' for d in dependencies))
    )

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    (fake_bin / "uv").write_text(FAKE_UV)
    (fake_bin / "uv").chmod(0o755)

    record = tmp_path / "uv.args"
    result = subprocess.run(
        ["bash", str(ROOT / "tools" / "install_gym_vllm_deps.sh")],
        env={
            **os.environ,
            "PATH": f"{fake_bin}:{os.environ['PATH']}",
            "NEMO_GYM_VENV_DIR": str(tmp_path / "venvs"),
            "NEMO_GYM_DIR": str(tmp_path / "Gym"),
            "UV_RECORD": str(record),
        },
        capture_output=True,
        text=True,
    )
    return result, record


@pytest.mark.parametrize(
    "dependencies",
    [
        ["torchvision==0.28.0", "pycountry==26.2.16"],
        ["pycountry==27.1.1", "torchvision==0.29.0"],
    ],
)
def test_installs_the_versions_in_the_gym_manifest(
    tmp_path: Path, dependencies: list[str]
):
    result, record = _run(tmp_path, dependencies)

    assert result.returncode == 0, result.stderr
    args = record.read_text().splitlines()
    assert sorted(args[-2:]) == sorted(dependencies)
    index = args.index("--extra-index-url")
    assert args[index + 1] == "https://download.pytorch.org/whl/cu130"


def test_fails_when_the_gym_manifest_lacks_a_package(tmp_path: Path):
    result, record = _run(tmp_path, ["pycountry==26.2.16"])

    assert result.returncode != 0
    assert "torchvision" in result.stderr
    assert not record.exists()
