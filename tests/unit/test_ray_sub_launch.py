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

"""Exercise ray.sub's generated Bash commands without Slurm, containers or Ray."""

import subprocess
from pathlib import Path

import pytest

RAY_SUB = (Path(__file__).resolve().parents[2] / "ray.sub").read_text()
# Render the real heredocs, redirecting session cleanup to the test directory.
RENDER = (
    RAY_SUB[: RAY_SUB.index("# Optional sandbox sidecar")]
    .replace("/tmp/ray/", "./ray/")
    .replace("/opt/nemo_rl_venv/", "./image-venv/")
)
LAUNCH = RAY_SUB[
    RAY_SUB.index("# Start the Ray head.") : RAY_SUB.index(
        "# Wait for the head container to report"
    )
]
ATTACH = RAY_SUB[RAY_SUB.index('  log_phase "generating attach helper') :]
RUN_ATTEMPT = r"""
# End the retry loop when the fake blocking worker returns.
sleep() { exit 0; }
export -f sleep
wrapper=${ROLE}_cmd
attempt=$(sed -n '/^export CC_RAY_BIN=/p; /^count=0$/,/^done$/p' <<< "${!wrapper}")
bash -c "$attempt"
"""
MOCKS = """
srun() { :; }
sinfo() { :; }
host() { echo "$1 has address 127.0.0.1"; }
scontrol() {
  case "$*" in
    "show hostnames nodes") echo "head worker" ;;
    "show job 42") touch queried_job; echo "JobId=42 WorkDir=/shared/run" ;;
    *) return 1 ;;
  esac
}
"""


def _run(tmp_path: Path, script: str, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-c", MOCKS + RENDER + "\nset +x\n" + script],
        cwd=tmp_path,
        env={
            "PATH": f"{tmp_path}/bin:/usr/bin:/bin",
            "SLURM_SUBMIT_DIR": str(tmp_path),
            "SLURM_JOB_ID": "42",
            "SLURM_JOB_NUM_NODES": "2",
            "SLURM_JOB_NODELIST": "nodes",
            "SLURM_JOB_PARTITION": "batch",
            "SLURM_JOB_ACCOUNT": "test",
            "CPUS_PER_WORKER": "8",
            "CONTAINER": "image",
            "MOUNTS": "",
            "NRL_NVME_DIR": str(tmp_path),
            **env,
        },
        text=True,
        capture_output=True,
        timeout=10,
    )


@pytest.mark.parametrize("role", ["head", "worker"])
@pytest.mark.parametrize(
    "options,hook,fatal",
    [
        ({}, "exit 17", False),
        ({"RAY_STRICT_SETUP": "0"}, "exit 17", False),
        ({"RAY_STRICT_SETUP": "1"}, "exit 17", True),
        ({"RAY_STRICT_SETUP": "1"}, "exit 0", False),
    ],
)
@pytest.mark.parametrize("override", [False, True])
def test_ray_commands(
    tmp_path: Path,
    role: str,
    options: dict[str, str],
    hook: str,
    fatal: bool,
    override: bool,
) -> None:
    # An out-of-PATH executable with shell metacharacters catches early expansion.
    custom = tmp_path / "custom $ray"
    (tmp_path / "bin").mkdir()
    for binary in (tmp_path / "bin/ray", custom):
        binary.write_text(
            '#!/bin/bash\necho "${0##*/}:$1${2:+ $2}" >> calls\n'
            'if [[ $1 == status ]]; then echo " 0.0/16.0 worker_units"; fi\n'
        )
        binary.chmod(0o755)
    result = _run(
        tmp_path,
        r"""
        # Slurm may drop the variable or the container image may replace it.
        if [[ $CC_RAY_BIN == ray ]]; then unset CC_RAY_BIN; else export CC_RAY_BIN=ray; fi
        """
        + RUN_ATTEMPT
        + r"""
        if [[ $ROLE == head ]]; then
          polls=$(grep -E '^(export CC_RAY_BIN=| *(units|worker_units)=)' <<< "$head_cmd")
          bash -o pipefail -c "$polls"$'\n[[ $units == 16 && $worker_units == 16 ]]'
        fi
        """,
        ROLE=role,
        SETUP_COMMAND=f"echo setup >> calls; {hook}",
        **options,
        **({"CC_RAY_BIN": str(custom)} if override else {}),
    )
    assert result.returncode == int(fatal), result.stderr
    assert (tmp_path / "42-logs/ENDED").exists() == fatal
    exe = custom.name if override else "ray"
    expected = [f"{exe}:stop", "setup"]
    if not fatal:
        if role == "head":
            expected += [f"{exe}:start --head", f"{exe}:status", f"{exe}:status"]
        else:
            expected += [f"{exe}:start --address"]
    assert (tmp_path / "calls").read_text().splitlines() == expected


def test_invalid_strict_setup(tmp_path: Path) -> None:
    result = _run(tmp_path, ":", RAY_STRICT_SETUP="yes")
    assert result.returncode == 1
    assert "RAY_STRICT_SETUP must be 0 or 1" in result.stderr


@pytest.mark.parametrize("role", ["head", "worker"])
def test_missing_strict_setup_stops_before_ray(tmp_path: Path, role: str) -> None:
    ray = tmp_path / "ray-cli"
    ray.write_text('#!/bin/bash\necho "$1" >> calls\n')
    ray.chmod(0o755)
    result = _run(
        tmp_path,
        'mv "$SETUP_COMMAND_FILE" setup-away\n' + RUN_ATTEMPT,
        CC_RAY_BIN=str(ray),
        ROLE=role,
        SETUP_COMMAND=":",
        RAY_STRICT_SETUP="1",
    )
    assert result.returncode == 1, result.stderr
    assert (tmp_path / "42-logs/ENDED").exists()
    assert (tmp_path / "calls").read_text().splitlines() == ["stop"]


@pytest.mark.parametrize("role", ["head", "worker"])
def test_nsight_patch_uses_ray_installed_by_setup(tmp_path: Path, role: str) -> None:
    env = tmp_path / "selected env"
    env.mkdir()
    ray = env / "ray"
    ray.write_text(
        '#!/bin/bash\nif [[ $1 == start ]]; then cp "selected env/nsight.py" seen; fi\n'
    )
    ray.chmod(0o755)
    # The selected interpreter reports a plugin that setup installs at launch.
    python = env / "python"
    python.write_text('#!/bin/bash\necho "$PWD/selected env/nsight.py"\n')
    python.chmod(0o755)
    (tmp_path / "original").write_text(
        'context.py_executable = " ".join(self.nsight_cmd) + " python"\n'
    )
    result = _run(
        tmp_path,
        RUN_ATTEMPT,
        ROLE=role,
        SETUP_COMMAND='cp original "selected env/nsight.py"',
        CC_RAY_BIN=str(ray),
    )
    assert result.returncode == 0, result.stderr
    assert 'f" {context.py_executable}"' in (tmp_path / "seen").read_text()


@pytest.mark.parametrize("override", [None, "/mounted/repo", "/mounted/$my repo"])
def test_launch_and_attach_directories(tmp_path: Path, override: str | None) -> None:
    script = """
    srun() {
      for arg in "$@"; do
        if [[ $arg == --container-workdir=* ]]; then echo "$arg" >> dirs; fi
      done
    }
    export -f srun
    """
    script += LAUNCH + "\nwait\n" + ATTACH[: ATTACH.index("  sleep infinity")]
    script += """
    bash 42-attach.sh
    bash 42-attach.sh 1
    COMMAND=true bash 42-attach.sh
    COMMAND=true bash 42-attach.sh 1
    """
    result = _run(
        tmp_path,
        script,
        **({"CONTAINER_WORKDIR": override} if override else {}),
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "queried_job").exists() == (override is None)
    assert (tmp_path / "dirs").read_text().splitlines() == [
        f"--container-workdir={override or tmp_path}"
    ] * 2 + [f"--container-workdir={override or '/shared/run'}"] * 4
