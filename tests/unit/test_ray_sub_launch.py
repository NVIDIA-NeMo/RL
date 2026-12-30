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

"""Exercise ray.sub's generated Bash commands without starting Slurm, containers or Ray."""

import shlex
import subprocess
import venv
from importlib.metadata import distribution
from pathlib import Path

import pytest

RAY_SUB = (Path(__file__).resolve().parents[2] / "ray.sub").read_text()
# Render the real heredocs, redirecting session cleanup to the test directory.
RENDER = (
    RAY_SUB[: RAY_SUB.index("# Optional sandbox sidecar")]
    .replace("/tmp/ray/", "./ray/")
    .replace("/opt/nemo_rl_venv/", "./image-venv/")
)
SANDBOX = RAY_SUB[
    RAY_SUB.index("# Optional sandbox sidecar") : RAY_SUB.index("# Start the Ray head.")
]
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
attempt=$(sed -n '1,/^export CC_RAY_BIN=/p; /^count=0$/,/^done$/p' <<< "${!wrapper}")
# A fresh shell for readiness would lose the command cache populated by stop.
if [[ $ROLE == head && ${POLL:-0} == 1 ]]; then
  attempt+=$'\n'$(grep -E '^ *(units|worker_units)=' <<< "$head_cmd")
  attempt+=$'\n[[ $units == 16 && $worker_units == 16 ]]'
fi
# Match srun: even a variable assignment can write a trace to stderr.
bash -x -o pipefail -c "$attempt"
"""
MOCKS = """
srun() { :; }
sinfo() { echo "${SINFO_GRES:-}"; }
host() { echo "$1 has address 127.0.0.1"; }
scontrol() {
  case "$*" in
    "show hostnames nodes") echo "head worker" ;;
    "show job 42")
      touch queried_job
      # A task can share its job ID with the array and return multiple records.
      printf 'JobId=42\\n   WorkDir=/shared/run with spaces\\nJobId=43\\n   WorkDir=/shared/other\\n' ;;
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
            "TMPDIR": str(tmp_path),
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
        # Only the nested startup should replace the wrapper's command and PATH.
        mkdir shadow
        ln -s /bin/false shadow/ray
        echo 'if [[ -n ${IN_WRAPPER:-} ]]; then
          export PATH="$PWD/shadow:$PATH" CC_RAY_BIN=/bin/false
        fi
        export IN_WRAPPER=1' > "$PWD/container-env"
        export BASH_ENV="$PWD/container-env"
        """
        + RUN_ATTEMPT,
        ROLE=role,
        POLL="1",
        SETUP_COMMAND=f"echo setup >> calls; {hook}",
        **options,
        **({"CC_RAY_BIN": str(custom)} if override else {}),
    )
    assert result.returncode == int(fatal), result.stderr
    assert (tmp_path / "42-logs/ENDED").exists() == fatal
    assert ("(exit 17); RAY_STRICT_SETUP=1." in result.stderr) == fatal
    exe = custom.name if override else "ray"
    expected = [f"{exe}:stop", "setup"]
    if not fatal:
        if role == "head":
            expected += [f"{exe}:start --head", f"{exe}:status", f"{exe}:status"]
        else:
            expected += [f"{exe}:start --address"]
    assert (tmp_path / "calls").read_text().splitlines() == expected


@pytest.mark.parametrize("role", ["head", "worker"])
@pytest.mark.parametrize("failure,status", [("exit 17", 17), ('kill -KILL "$$"', 137)])
def test_strict_setup_on_retry(
    tmp_path: Path, role: str, failure: str, status: int
) -> None:
    ray = tmp_path / "ray-cli"
    ray.write_text('#!/bin/bash\necho "$1" >> calls\n[[ $1 == stop ]]\n')
    ray.chmod(0o755)
    # The first start fails. Setup on the retry must run after cleanup and stop the launch.
    result = _run(
        tmp_path,
        r"""
        # Observe what the host can read if the worker stalls logging the error.
        echo() {
          if [[ $1 == "[ERROR] Setup command failed"* ]]; then
            cp "$LOG_DIR/SETUP_FAILED" failure-at-log
          fi
          builtin echo "$@"
        }
        export -f echo
        """
        + RUN_ATTEMPT.replace("sleep() { exit 0; }", "sleep() { :; }"),
        CC_RAY_BIN=str(ray),
        ROLE=role,
        SLURMD_NODENAME=role,
        SETUP_COMMAND=(
            "echo setup >> calls; "
            f"if [[ -f once ]]; then echo hook-failed >&2; {failure}; fi; touch once"
        ),
        RAY_STRICT_SETUP="1",
        BASE_LOG_DIR="runs $trial",
    )
    assert result.returncode == 1, result.stderr
    error = (
        f"[ERROR] Setup command failed on {role} (exit {status}); RAY_STRICT_SETUP=1."
    )
    # A trace or Bash signal diagnostic could block on the hook's full stderr.
    assert f"hook-failed\n{error}\n" in result.stderr
    assert (tmp_path / "failure-at-log").read_text().strip() == error
    assert (tmp_path / "runs $trial/42-logs/ENDED").exists()
    assert (tmp_path / "calls").read_text().splitlines() == [
        "stop",
        "setup",
        "start",
        "stop",
        "setup",
    ]


@pytest.mark.parametrize(
    "failure,driver_rc,expected",
    [("none", 0, 0), ("before", 0, 1), ("during", 0, 1), ("during", 19, 19)],
)
def test_strict_worker_retry_reaches_batch_exit(
    tmp_path: Path, failure: str, driver_rc: int, expected: int
) -> None:
    """A failed worker can still appear ready until the next Ray status poll."""
    ray = tmp_path / "ray-cli"
    ray.write_text(
        '#!/bin/bash\nif [[ $1 == status ]]; then echo " 0.0/16.0 worker_units"; fi\n'
        "[[ $1 != start ]]\n"
    )
    ray.chmod(0o755)
    script = r"""
    sleep() { :; }
    export -f sleep log_phase
    sed -n '1,/^export CC_RAY_BIN=/p; /^count=0$/,/^done$/p' <<< "$worker_cmd" > retry
    if [[ $FAILURE == before ]]; then bash retry || :; fi
    # Skip Slurm and the long-lived sidecars, but run the generated readiness
    # gate and driver. Both can finish between two submit-host polls.
    driver=$(sed -n '1,/^export CC_RAY_BIN=/p; /^# Signal workers and the submit host/,/^fi$/p' <<< "$head_cmd")
    bash -o pipefail -c "$driver" &
    SRUN_PIDS[ray-head]=$!
    kill() { return 1; }
    """
    result = _run(
        tmp_path,
        script + RAY_SUB[RAY_SUB.index('log_phase "Ray head GCS up') :],
        RAY_STRICT_SETUP="1",
        SETUP_COMMAND="if [[ -e once ]]; then exit 17; fi; touch once",
        BASE_LOG_DIR="runs $trial",
        CC_RAY_BIN=str(ray),
        FAILURE=failure,
        COMMAND=(
            "echo launched\n"
            "if [[ $FAILURE == during ]]; then bash retry; fi\n"
            f"exit {driver_rc}"
        ),
    )
    logs = tmp_path / "runs $trial/42-logs"
    assert result.returncode == expected, result.stderr
    assert (logs / "STARTED_RAY_HEAD").exists()
    assert (logs / "ENDED").exists() == (failure != "none")
    if failure == "before":
        assert not (logs / "ray-driver.log").exists()
    else:
        assert (logs / "ray-driver.log").read_text().startswith("launched\n")


@pytest.mark.parametrize("after_attach", [False, True])
def test_strict_worker_retry_releases_interactive_job(
    tmp_path: Path, after_attach: bool
) -> None:
    script = r"""
    echo 16 > "$LOG_DIR/ray_worker_units"
    # One worker fails but the batched srun is still alive.
    SRUN_PIDS[ray-workers]=$$
    echo 'sleep() { :; }' > retry
    sed -n '1,/^export CC_RAY_BIN=/p; /^count=0$/,/^done$/p' <<< "$worker_cmd" >> retry
    if [[ $WHEN == before ]]; then bash retry || :; fi
    sleep() {
      if [[ $1 == infinity || -f "$LOG_DIR/ENDED" ]]; then exit 99; fi
      bash retry || :
    }
    """
    result = _run(
        tmp_path,
        script + RAY_SUB[RAY_SUB.index('log_phase "Ray head GCS up') :],
        RAY_STRICT_SETUP="1",
        CC_RAY_BIN="/bin/false",
        SETUP_COMMAND="if [[ -e once ]]; then exit 17; fi; touch once",
        WHEN="after" if after_attach else "before",
    )
    assert result.returncode == 1, result.stderr
    assert "failed strict setup" in result.stderr
    assert (tmp_path / "42-attach.sh").exists() == after_attach
    assert (tmp_path / "42-logs/ENDED").exists()


def test_setup_installs_ray_earlier_on_path(tmp_path: Path) -> None:
    for version, units in (("old", 0), ("new", 16)):
        cli = tmp_path / version / "my-ray"
        cli.parent.mkdir()
        cli.write_text(
            f'#!/bin/bash\necho "{version}:$1" >> calls\n'
            f'if [[ $1 == status ]]; then echo " 0.0/{units}.0 worker_units"; fi\n'
        )
        cli.chmod(0o755)
    result = _run(
        tmp_path,
        r"""
        # The sidecar forks before setup. Release its first poll only after startup.
        mkfifo ready
        exec 9<>ready
        sleep() { read -r -t 4 <&9 || exit 1; }
        export -f sleep
        attempt=$'hash my-ray\n'
        attempt+=$(sed -n '
          1,/^export CC_RAY_BIN=/p
          /^ray-status-sidecar()/,/^ray-status-sidecar &$/p
          /^count=0$/,/^done$/p
          /^ *worker_units=/p' <<< "$head_cmd")
        attempt+=$'\ntouch "$LOG_DIR/ENDED"\necho ready >&9\nwait\n[[ $worker_units == 16 ]]'
        bash -o pipefail -c "$attempt"
        """,
        CC_RAY_BIN="my-ray",
        PATH=f"{tmp_path}/bin:{tmp_path}/old:/usr/bin:/bin",
        SETUP_COMMAND="mv new bin",
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "42-logs/ray_worker_units").read_text() == "16\n"
    assert (tmp_path / "calls").read_text().splitlines() == [
        "old:stop",
        "new:start",
        "new:status",
        "new:status",
    ]


def test_invalid_strict_setup(tmp_path: Path) -> None:
    result = _run(tmp_path, ":", RAY_STRICT_SETUP="yes")
    assert result.returncode == 1
    assert "RAY_STRICT_SETUP must be 0 or 1" in result.stderr


def test_invalid_patch_permission(tmp_path: Path) -> None:
    result = _run(tmp_path, ":", RAY_PATCH_CUSTOM_NSIGHT="yes")
    assert result.returncode == 1
    assert "RAY_PATCH_CUSTOM_NSIGHT must be 0 or 1" in result.stderr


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


def _ray_venv(root: Path) -> Path:
    """Provide a discoverable Ray package without installing or importing Ray."""
    venv.EnvBuilder(symlinks=True, with_pip=False).create(root)
    purelib = subprocess.check_output(
        [
            root / "bin/python",
            "-I",
            "-B",
            "-c",
            "import sysconfig; print(sysconfig.get_path('purelib'))",
        ],
        text=True,
    ).strip()
    package = Path(purelib) / "ray"
    assert package.resolve().is_relative_to(root.resolve())
    plugin = package / "_private/runtime_env/nsight.py"
    plugin.parent.mkdir(parents=True)
    (package / "__init__.py").touch()
    return plugin


@pytest.mark.parametrize("role", ["head", "worker"])
@pytest.mark.parametrize(
    "installation, opt_in",
    [
        ("custom", False),
        ("custom", True),
        ("image", False),
        ("wrapper", False),
        ("missing-plugin", True),
    ],
)
def test_nsight_patch_uses_ray_installed_by_setup(
    tmp_path: Path, role: str, installation: str, opt_in: bool
) -> None:
    # Test collection may already have patched Ray. Only undo that in scratch.
    source = distribution("ray").locate_file("ray/_private/runtime_env/nsight.py")
    old = 'context.py_executable = " ".join(self.nsight_cmd) + " python"'
    new = 'context.py_executable = " ".join(self.nsight_cmd) + f" {context.py_executable}"'
    text = source.read_text()
    assert text.count(old) + text.count(new) == 1
    original = text.replace(new, old)
    patched = original.replace(old, new)
    (tmp_path / "original").write_text(original)

    image_env = tmp_path / "image-venv"
    image = _ray_venv(image_env)
    image.write_text(original)
    env = tmp_path / "selected env"
    selected = image
    setup = ""
    if installation == "image":
        env = image_env
    elif installation == "wrapper":
        (env / "bin").mkdir(parents=True)
    else:
        custom = _ray_venv(env)
        if installation == "custom":
            # Python processes venv .pth files even in isolated mode.
            (custom.parents[3] / "startup.pth").write_text(
                'import sys; print("ready")\n'
            )
            selected = custom
            setup = 'cp original "$PLUGIN"'
    ray = env / "bin/ray"
    ray.write_text('#!/bin/bash\nif [[ $1 == start ]]; then cp "$PLUGIN" seen; fi\n')
    ray.chmod(0o755)
    result = _run(
        tmp_path,
        # The container's environment must not grant or revoke permission.
        "export RAY_PATCH_CUSTOM_NSIGHT=$((1 - RAY_PATCH_CUSTOM_NSIGHT))\n"
        + RUN_ATTEMPT,
        ROLE=role,
        SETUP_COMMAND=setup,
        PLUGIN=str(selected),
        # An unisolated lookup would pick the image package over a custom one.
        PYTHONPATH=str(image.parents[3]),
        CC_RAY_BIN=str(ray),
        **({"RAY_PATCH_CUSTOM_NSIGHT": "1"} if opt_in else {}),
    )
    assert result.returncode == 0, result.stderr
    expected = patched if opt_in or selected == image else original
    assert (tmp_path / "seen").read_text() == expected
    assert image.read_text() == (patched if selected == image else original)


@pytest.mark.parametrize("role", ["head", "worker"])
def test_relative_log_dir_survives_workdir_change(tmp_path: Path, role: str) -> None:
    workdir = tmp_path / "run"
    workdir.mkdir()
    logs = 'relative logs/net$trial "one"'
    result = _run(
        tmp_path,
        r"""
        cd "$LAUNCH_CWD"
        wrapper=${ROLE}_cmd
        canary=$(sed -n '1,/^export CC_RAY_BIN=/p; /^if .*\.shared_fs_canary/,/^fi$/p' <<< "${!wrapper}")
        [[ $canary == *".shared_fs_canary"* ]] && bash -c "$canary"
        """,
        ROLE=role,
        SLURM_SUBMIT_DIR=str(tmp_path / "submit"),
        CONTAINER_WORKDIR=str(workdir),
        BASE_LOG_DIR=logs,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / logs / "42-logs/.shared_fs_canary").read_text() == "42\n"


@pytest.mark.parametrize("directory", ["run-%j", r"run\A"])
def test_reject_slurm_patterns_in_resolved_log_dir(
    tmp_path: Path, directory: str
) -> None:
    batch_dir = tmp_path / directory
    batch_dir.mkdir()
    result = _run(batch_dir, "exit 0", BASE_LOG_DIR="logs")
    assert result.returncode != 0
    assert any(
        line.startswith("[ERROR] Use an absolute BASE_LOG_DIR")
        for line in result.stderr.splitlines()
    )
    assert not (batch_dir / "logs").exists()


@pytest.mark.parametrize("directory", ["batch,trial", "batch:trial"])
def test_sandbox_rejects_mount_separators_in_resolved_log_dir(
    tmp_path: Path, directory: str
) -> None:
    batch_dir = tmp_path / directory
    batch_dir.mkdir()
    result = _run(
        batch_dir,
        "exit 0",
        BASE_LOG_DIR="logs",
        SANDBOX_CONTAINER="sandbox",
        SANDBOX_COMMAND=":",
    )
    assert result.returncode != 0
    assert "sandbox mount" in result.stderr
    assert not (batch_dir / "logs").exists()
    assert _run(batch_dir, "exit 0", BASE_LOG_DIR="logs").returncode == 0


def test_sandbox_marker_uses_literal_log_path(tmp_path: Path) -> None:
    # Exercise the emitted marker command without opening the sandbox's TCP port.
    result = _run(
        tmp_path,
        r"""
        srun() {
          marker=$(grep -E '^ *touch .*SANDBOX_READY_' <<< "${!#}")
          [[ -n $marker ]] && bash -c "hostname() { echo node1; }; $marker"
        }
        """
        + SANDBOX
        + '\nwait "${SRUN_PIDS[sandbox]}"',
        BASE_LOG_DIR="logs $trial",
        SANDBOX_CONTAINER="sandbox",
        SANDBOX_COMMAND=":",
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "logs $trial/42-logs/sandbox/SANDBOX_READY_node1").is_file()


def test_sandbox_waits_for_each_marker_in_multiline_path(tmp_path: Path) -> None:
    ray = tmp_path / "ray-cli"
    ray.write_text('#!/bin/bash\necho " 0.0/16.0 worker_units"\n')
    ray.chmod(0o755)
    result = _run(
        tmp_path,
        r"""
        # Release one node per poll. A line count would treat node1 as two.
        sleep() {
          if [[ ! -f "$SANDBOX_PORTS_DIR/SANDBOX_READY_node1" ]]; then
            touch "$SANDBOX_PORTS_DIR/SANDBOX_READY_node1"
          elif [[ ! -f "$SANDBOX_PORTS_DIR/SANDBOX_READY_node2" ]]; then
            touch "$SANDBOX_PORTS_DIR/SANDBOX_READY_node2"
          else
            exit 99
          fi
        }
        export -f log_phase sleep
        export SANDBOX_PORTS_DIR
        driver=$(sed -n '1,/^export CC_RAY_BIN=/p; /^# Signal workers and the submit host/,/^fi$/p' <<< "$head_cmd")
        bash -o pipefail -c "$driver"
        """,
        BASE_LOG_DIR="logs\ntrial",
        CC_RAY_BIN=str(ray),
        SANDBOX_CONTAINER="sandbox",
        SANDBOX_COMMAND=":",
        COMMAND='test -f "$SANDBOX_PORTS_DIR/SANDBOX_READY_node2"',
    )
    assert result.returncode == 0, result.stderr
    for count in range(3):
        assert f"Sandbox ready on {count}/2 nodes" in result.stdout


@pytest.mark.parametrize("gres", ["", "gpu:4"])
def test_launch_gpu_request(tmp_path: Path, gres: str) -> None:
    script = r"""
    srun() {
      for arg in "$@"; do
        if [[ $arg == --container-name=* ]]; then
          printf '%s\0' "$@" > "${arg#*=}"
        fi
      done
    }
    """
    result = _run(
        tmp_path,
        script + LAUNCH + "\nwait",
        SINFO_GRES=f"{gres}\n{gres}",
        GPUS_PER_NODE="4",
    )
    assert result.returncode == 0, result.stderr
    expected = ["--gres=gpu:4"] if gres else []
    for role in ("ray-head", "ray-worker"):
        args = (tmp_path / role).read_text().split("\0")[:-1]
        assert "" not in args
        assert [arg for arg in args if arg.startswith("--gres")] == expected


@pytest.mark.parametrize("override", [None, "/mounted/repo", "/mounted/$my repo"])
def test_launch_and_attach_directories(tmp_path: Path, override: str | None) -> None:
    tmp_path = tmp_path / "submit $trial"
    tmp_path.mkdir()
    mount = f"/source path:{override or tmp_path}"
    script = """
    srun() {
      for arg in "$@"; do
        if [[ $arg == --container-workdir=* ]]; then echo "$arg" >> dirs; fi
        if [[ $arg == --container-mounts=* ]]; then echo "${arg#*=}" >> mounts; fi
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
        MOUNTS=mount,
        **({"CONTAINER_WORKDIR": override} if override else {}),
    )
    assert result.returncode == 0, result.stderr
    mounts = (tmp_path / "mounts").read_text().splitlines()
    assert len(mounts) == 2
    assert all(mount in value.split(",") for value in mounts)
    assert (tmp_path / "queried_job").exists() == (override is None)
    commands = [s for s in result.stdout.splitlines() if "42-attach.sh" in s]
    attach = str(tmp_path / "42-attach.sh")
    assert [shlex.split(command, comments=True) for command in commands] == [
        ["COMMAND=echo hello", "bash", attach],
        ["bash", attach],
        ["bash", attach, "1"],
    ]
    assert (tmp_path / "dirs").read_text().splitlines() == [
        f"--container-workdir={override or tmp_path}"
    ] * 2 + [f"--container-workdir={override or '/shared/run with spaces'}"] * 4
