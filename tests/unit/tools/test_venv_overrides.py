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
"""Tests for docker/override_venv_packages.sh, run against a stub uv and fake venvs."""

import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "docker/override_venv_packages.sh"

# venv name -> extras column of the actor venvs tsv
VENVS = {
    "vllm_only": "--extra vllm",
    "lookalike": "--extra mcore --extra vllm_extra_lookalike",
    "mcore_vllm": "--extra mcore --extra vllm",
    # Built from the vLLM backend's own project, as the vLLM workers are.
    "vllm_project": "--directory packages/vllm --no-install-package nemo-rl --extra nemo_gym",
    "project_lookalike": "--directory packages/vllm_lookalike --no-install-package nemo-rl",
}


def _write_executable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


def _run(tmp_path: Path, requirement_files: dict[str, str]):
    """Run the script; return the result, the venv directory and the path of the uv call log."""
    venv_dir = tmp_path / "venvs"
    tsv = tmp_path / "actor_venvs.tsv"
    tsv.write_text(
        "".join(f"{name}\tphase\t{extras}\n" for name, extras in VENVS.items())
    )
    for name in VENVS:
        site = venv_dir / name / "site"
        site.mkdir(parents=True, exist_ok=True)
        # Answers the site-packages query; the import check is a no-op.
        _write_executable(
            venv_dir / name / "bin/python",
            f'#!/bin/bash\nif [[ "$2" == *sysconfig* ]]; then echo "{site}"; fi\n',
        )
    uv_log = tmp_path / "uv.log"
    _write_executable(tmp_path / "bin/uv", f'#!/bin/bash\necho "$*" >> "{uv_log}"\n')
    overrides_dir = tmp_path / "overrides"
    overrides_dir.mkdir()
    for file_name, text in requirement_files.items():
        (overrides_dir / file_name).write_text(text)
    result = subprocess.run(
        ["bash", str(SCRIPT), str(tsv), str(overrides_dir)],
        capture_output=True,
        text=True,
        env={
            "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
            "NEMO_RL_VENV_DIR": str(venv_dir),
        },
    )
    return result, venv_dir, uv_log


def test_installs_into_every_venv_with_the_extra_only(tmp_path):
    venv_dir = tmp_path / "venvs"
    # Only this venv's Triton wheel ships its own ptxas.
    ptxas = venv_dir / "vllm_only/site/triton/backends/nvidia/bin/ptxas-blackwell"
    _write_executable(ptxas, "#!/bin/bash\n")

    result, venv_dir, uv_log = _run(tmp_path, {"vllm.txt": "triton==3.9.0\n"})

    assert result.returncode == 0, result.stderr
    requirements_file = tmp_path / "overrides/vllm.txt"
    assert uv_log.read_text().splitlines() == [
        "pip install --no-config"
        f" --python {venv_dir / name / 'bin/python'}"
        " --default-index https://pypi.org/simple"
        " --index-strategy unsafe-best-match"
        f" --overrides {requirements_file} --requirement {requirements_file}"
        for name in ("vllm_only", "mcore_vllm", "vllm_project")
    ]
    pth_files = sorted(venv_dir.glob("*/site/nemo_rl_venv_override.pth"))
    assert pth_files == [venv_dir / "vllm_only/site/nemo_rl_venv_override.pth"]
    assert str(ptxas) in pth_files[0].read_text()


def test_empty_dir_fails(tmp_path):
    result, _, uv_log = _run(tmp_path, {})

    assert result.returncode != 0
    assert "has no <extra>.txt file" in result.stderr
    assert not uv_log.exists()


def test_file_for_missing_extra_fails(tmp_path):
    result, _, uv_log = _run(tmp_path, {"sglang.txt": "triton==3.9.0\n"})

    assert result.returncode != 0
    assert "no venv has the sglang extra or project" in result.stderr
    assert not uv_log.exists()
