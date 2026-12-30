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
"""tools/install_excluded_deps.sh installs the excluded packages where they are missing."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PACKAGES = ("easydict", "num2words", "pycountry", "soxr")

# Appends the environment each uv call targets and the packages it is asked to install.
FAKE_UV = """#!/bin/bash
echo "$@" >> "$UV_RECORD"
"""


def _make_env(env_dir: Path, installed: bool) -> Path:
    """Create a stub environment whose python sees the packages only if `installed`."""
    site = env_dir / "site"
    site.mkdir(parents=True)
    if installed:
        for package in PACKAGES:
            (site / f"{package}.py").touch()
    python = env_dir / "bin" / "python"
    python.parent.mkdir()
    # -S keeps this interpreter's own site-packages out, so only the stub packages are visible.
    python.write_text(
        f'#!/bin/bash\nPYTHONPATH="{site}" exec "{sys.executable}" -S "$@"\n'
    )
    python.chmod(0o755)
    return python


def test_installs_only_into_environments_that_miss_the_packages(tmp_path: Path):
    base = _make_env(tmp_path / "base", installed=False)
    worker = _make_env(tmp_path / "workers" / "vllm_worker", installed=False)
    _make_env(tmp_path / "workers" / "complete_worker", installed=True)

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    (fake_bin / "uv").write_text(FAKE_UV)
    (fake_bin / "uv").chmod(0o755)
    record = tmp_path / "uv.args"

    result = subprocess.run(
        ["bash", str(ROOT / "tools" / "install_excluded_deps.sh")],
        env={
            **os.environ,
            "PATH": f"{fake_bin}:{os.environ['PATH']}",
            "UV_PROJECT_ENVIRONMENT": str(tmp_path / "base"),
            "NEMO_RL_VENV_DIR": str(tmp_path / "workers"),
            "UV_RECORD": str(record),
        },
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    calls = record.read_text().splitlines()
    assert [call.split()[4] for call in calls] == [str(base), str(worker)]
    for call in calls:
        assert call.startswith("pip install --no-config --python ")
        assert {arg.split("==")[0] for arg in call.split()[5:]} == set(PACKAGES)
