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

import hashlib
import os
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = Path("examples/nemo_gym/osworld_v1")


def _executable(path: Path, script: str) -> None:
    path.write_text("#!/bin/bash\nset -eu\n" + script)
    path.chmod(0o755)


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    checkout = tmp_path / "checkout"
    scripts = checkout / SCRIPTS
    scripts.mkdir(parents=True)
    for script in (REPO_ROOT / SCRIPTS).glob("*.sh"):
        shutil.copy(script, scripts)
    runtime = scripts / "runtime_env.sh"
    runtime.write_text(runtime.read_text().replace("/opt/nemo-rl", str(checkout)))
    shutil.copyfile(REPO_ROOT / ".python-version", checkout / ".python-version")
    shutil.copyfile(REPO_ROOT / "ray.sub", checkout / "ray.sub")
    bridge = checkout / "3rdparty/Megatron-Bridge-workspace/Megatron-Bridge"
    for entry in (
        "src/megatron/bridge/__init__.py",
        "3rdparty/Megatron-LM/megatron/core/__init__.py",
    ):
        path = bridge / entry
        path.parent.mkdir(parents=True)
        path.touch()

    inputs = tmp_path / "inputs"
    model = inputs / "model"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}\n")
    (inputs / "template.jinja").touch()
    (inputs / "train.jsonl").write_text("{}\n")
    image = inputs / "container.sqsh"
    image.write_bytes(b"cluster NeMo RL snapshot")
    results_root = tmp_path / "results"
    runtime_libs = results_root / ".cache" / "runtime-libs"
    runtime_libs.mkdir(parents=True)
    for lib in (
        "libopenblas.so.0",
        "libgfortran.so.5",
        "libquadmath.so.0",
        "libgcc_s.so.1",
    ):
        (runtime_libs / lib).touch()

    values = {
        "CONTAINER": str(image),
        "OSWORLD_CONTAINER_SHA256": hashlib.sha256(image.read_bytes()).hexdigest(),
        "NANO_OMNI_MODEL_NAME": str(model),
        "NANO_OMNI_CHAT_TEMPLATE": str(inputs / "template.jinja"),
        "OSWORLD_GRPO_TRAIN_DATA": str(inputs / "train.jsonl"),
        "OPENSANDBOX_BASE_URL": "https://unused.invalid",
        "SLURM_ACCOUNT": "test",
        "SLURM_PARTITION": "test",
        "OSWORLD_RESULTS_ROOT": str(results_root),
    }
    env_file = tmp_path / "osworld.env"
    env_file.write_text(
        "".join(f"{key}={shlex.quote(value)}\n" for key, value in values.items())
    )
    _executable(tmp_path / "date", "echo 20261219T000000Z\n")
    _executable(
        tmp_path / "sbatch",
        """\
test "$RAY_STRICT_SETUP" = 1
test "$CC_RAY_BIN" = "$OSWORLD_DRIVER_VENV/bin/ray"
root=/opt/nemo-rl/examples/nemo_gym/osworld_v1
test "$SETUP_COMMAND" = "bash '$root/node_setup.sh'"
test "${OSWORLD_EVAL_MODE:-}" = "$TEST_EVAL_MODE"
driver=driver.sh
if [[ -n "$TEST_EVAL_MODE" ]]; then
  driver=eval_driver.sh
  echo "$OSWORLD_GRPO_VAL_DATA" >> shards
fi
test "$COMMAND" = "bash '$root/$driver'"
test "$OSWORLD_RESULTS_DIR" = "$OSWORLD_RUN_ROOT/exp_001"
test -d "$OSWORLD_RUN_ROOT"
echo "$OSWORLD_DRIVER_VENV" > driver_venv
echo "$OSWORLD_RESULTS_DIR $*" >> submissions
echo "${JOB_ID:-$((40 + $(wc -l < submissions)))};test"
""",
    )
    _executable(
        tmp_path / "squeue",
        """\
while [[ "$1" != -j ]]; do shift; done
while read -r job state; do
  if [[ ",$2," == *",$job,"* ]]; then echo "$job $state"; fi
done <<< "${JOB_STATES:-41 RUNNING}"
if [[ -n "${QUEUE_DIAGNOSTIC:-}" ]]; then echo "$QUEUE_DIAGNOSTIC" >&2; fi
exit "${QUEUE_EXIT:-0}"
""",
    )
    return checkout


def _submit(
    checkout: Path,
    shard: str | None = None,
    *,
    eval_mode: str | None = None,
    **env: str,
) -> subprocess.CompletedProcess[str]:
    root = checkout.parent
    args = ["submit.sh", str(root / "osworld.env")]
    if shard is not None or eval_mode is not None:
        eval_mode = eval_mode or "sft"
        args = ["submit_eval.sh", eval_mode, args[1]]
        if shard is not None:
            args.append(str(root / shard) if shard else "")
    path = f"{root}:{os.defpath}"
    for tool in ("sbatch", "squeue"):
        assert shutil.which(tool, path=path) == str(root / tool)
    return subprocess.run(
        ["bash", str(checkout / SCRIPTS / args[0]), *args[1:]],
        cwd=checkout,
        env={**env, "PATH": path, "TEST_EVAL_MODE": eval_mode or ""},
        capture_output=True,
        text=True,
        timeout=30,
    )


def _import_image(checkout: Path, image: Path) -> subprocess.CompletedProcess[str]:
    path = f"{checkout.parent}:{os.defpath}"
    assert shutil.which("enroot", path=path) == str(checkout.parent / "enroot")
    return subprocess.run(
        [
            "bash",
            str(checkout / SCRIPTS / "download_container.sh"),
            "docker://nvcr.io#nvidia/nemo-rl:test",
            str(image),
        ],
        cwd=checkout,
        env={"PATH": path},
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_enroot_snapshot_pins_training_and_eval(tmp_path: Path, checkout: Path) -> None:
    image = tmp_path / "shared/nemo-rl.sqsh"
    _executable(
        tmp_path / "enroot",
        """\
test "$1 $2 $4 $5" = 'import -o -- docker://nvcr.io#nvidia/nemo-rl:test'
printf snapshot > "$3"
""",
    )
    result = _import_image(checkout, image)
    assert result.returncode == 0, result.stderr
    digest = hashlib.sha256(b"snapshot").hexdigest()
    assert (
        result.stdout
        == f"CONTAINER={image.resolve()}\nOSWORLD_CONTAINER_SHA256={digest}\n"
    )
    with (tmp_path / "osworld.env").open("a") as env:
        env.write(result.stdout)
    for shard in (None, "inputs/train.jsonl"):
        dry_run = _submit(checkout, shard, OSWORLD_SUBMIT_DRY_RUN="1")
        assert dry_run.returncode == 0, dry_run.stderr
        assert (
            f"container={image.resolve()}\ncontainer_sha256={digest}\n"
            in dry_run.stdout
        )

    image.write_bytes(b"changed after import")
    assert _import_image(checkout, image).returncode != 0
    assert image.read_bytes() == b"changed after import"
    for shard in (None, "inputs/train.jsonl"):
        failed = _submit(checkout, shard)
        assert failed.returncode != 0
        assert "Container checksum mismatch" in failed.stderr
    assert not (checkout / "submissions").exists()


@pytest.mark.parametrize("command", ['printf partial > "$3"; exit 1', ': > "$3"'])
def test_incomplete_import_is_not_published(
    tmp_path: Path, checkout: Path, command: str
) -> None:
    _executable(tmp_path / "enroot", command)
    image = tmp_path / "shared/nemo-rl.sqsh"
    result = _import_image(checkout, image)
    assert result.returncode != 0
    assert not result.stdout
    assert not list(image.parent.iterdir())


@pytest.mark.parametrize("via_symlink", [False, True])
def test_image_parent_newline_never_redirects_import(
    tmp_path: Path, checkout: Path, via_symlink: bool
) -> None:
    _executable(tmp_path / "enroot", "touch attempted-import\n")
    parent = tmp_path / "out\n"
    parent.mkdir()
    if via_symlink:
        (tmp_path / "alias").symlink_to(parent)
        parent = tmp_path / "alias"
    result = _import_image(checkout, parent / "nightly.sqsh")
    assert result.returncode == 2
    assert "whitespace" in result.stderr
    assert not (checkout / "attempted-import").exists()
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "caller,setting,valid",
    [("1", "0", True), ("0", "1", True), ("yes", "0", False), ("1", "2", False)],
)
def test_dry_run_from_either_source_never_submits(
    tmp_path: Path, checkout: Path, caller: str, setting: str, valid: bool
) -> None:
    with (tmp_path / "osworld.env").open("a") as env:
        env.write(f"OSWORLD_SUBMIT_DRY_RUN={setting}\n")
    result = _submit(checkout, OSWORLD_SUBMIT_DRY_RUN=caller)
    if valid:
        assert result.returncode == 0, result.stderr
        assert "dry_run=ok" in result.stdout
    else:
        assert result.returncode == 2
        assert "OSWORLD_SUBMIT_DRY_RUN" in result.stderr
    assert not (checkout / "submissions").exists()


@pytest.mark.parametrize(
    "key,is_file,via_symlink",
    [
        ("OSWORLD_GRPO_VAL_DATA", True, False),
        ("OSWORLD_GRPO_VAL_DATA", True, True),
        ("OSWORLD_EVAL_CHECKPOINT_DIR", False, False),
        ("OSWORLD_EVAL_CHECKPOINT_DIR", False, True),
        ("NANO_OMNI_MODEL_NAME", False, True),
        ("OSWORLD_RESULTS_ROOT", False, False),
        ("OSWORLD_CACHE_ROOT", False, True),
        ("OSWORLD_HF_HOME", False, True),
    ],
)
def test_submission_rejects_newlines_before_path_substitution(
    tmp_path: Path, checkout: Path, key: str, is_file: bool, via_symlink: bool
) -> None:
    requested = tmp_path / "target\n"
    for path in (requested, tmp_path / "target"):
        if is_file:
            path.write_text("{}\n")
        else:
            path.mkdir()
    if via_symlink:
        (tmp_path / "alias").symlink_to(requested)
        requested = tmp_path / "alias"
    with (tmp_path / "osworld.env").open("a") as env:
        env.write(f"{key}={shlex.quote(str(requested))}\n")
    result = _submit(
        checkout,
        None if is_file else "inputs/train.jsonl",
        eval_mode="checkpoint",
        OSWORLD_EVAL_CHECKPOINT_DIR=str(tmp_path / "results"),
        OSWORLD_SUBMIT_DRY_RUN="1",
    )
    assert result.returncode == 2
    assert "whitespace" in result.stderr
    assert not (checkout / "submissions").exists()


@pytest.mark.parametrize(
    "relative",
    ["inputs/model/config.json", "inputs/train.jsonl", "ray.sub", "empty.jsonl"],
)
def test_dry_run_identifies_missing_or_empty_input(
    tmp_path: Path, checkout: Path, relative: str
) -> None:
    path = (checkout if relative == "ray.sub" else tmp_path) / relative
    if relative.endswith(".jsonl"):
        path.write_bytes(b"")
    else:
        path.unlink()
    shard = relative if relative == "empty.jsonl" else None
    result = _submit(checkout, shard, OSWORLD_SUBMIT_DRY_RUN="1")
    assert result.returncode == 2
    assert str(path) in result.stderr
    assert not (checkout / "submissions").exists()


def test_invalid_uv_override_and_unsafe_rebuild_fail_before_submission(
    tmp_path: Path, checkout: Path
) -> None:
    directory = tmp_path / "missing/bin"
    for _ in range(2):
        result = _submit(checkout, OSWORLD_UV_BIN_DIR=str(directory))
        assert result.returncode == 2
        assert str(directory) in result.stderr
        directory.mkdir(parents=True, exist_ok=True)
    result = _submit(checkout, NRL_FORCE_REBUILD_VENVS="True")
    assert result.returncode == 2
    assert "NRL_FORCE_REBUILD_VENVS" in result.stderr
    assert not (checkout / "submissions").exists()


@pytest.mark.parametrize("pin", ["", "not-a-sha256"])
def test_invalid_image_pin_prevents_submission(
    tmp_path: Path, checkout: Path, pin: str
) -> None:
    with (tmp_path / "osworld.env").open("a") as env:
        env.write(f"OSWORLD_CONTAINER_SHA256={pin}\n")
    result = _submit(checkout)
    assert result.returncode != 0
    assert "OSWORLD_CONTAINER_SHA256" in result.stderr
    assert not (checkout / "submissions").exists()


def test_failed_runtime_library_copy_is_not_cached(
    tmp_path: Path, checkout: Path
) -> None:
    cached = tmp_path / "results/.cache/runtime-libs/libopenblas.so.0"
    cached.unlink()
    source = tmp_path / "inputs" / cached.name
    source.write_bytes(b"complete library")
    _executable(tmp_path / "ldconfig", f"echo '{cached.name} => {source}'\n")
    _executable(tmp_path / "cp", 'printf partial > "${!#}"\nexit 1\n')
    failed = _submit(checkout)
    assert failed.returncode != 0
    assert not list(cached.parent.glob(f"{cached.name}*"))
    assert not (checkout / "submissions").exists()

    (tmp_path / "cp").unlink()
    retry = _submit(checkout)
    assert retry.returncode == 0, retry.stderr
    assert cached.read_bytes() == source.read_bytes()


def test_dry_run_rejects_unmountable_checkout(checkout: Path) -> None:
    checkout = checkout.rename(checkout.with_name("two words"))
    result = _submit(checkout, OSWORLD_SUBMIT_DRY_RUN="1")
    assert result.returncode == 2
    assert "Pyxis mount paths" in result.stderr
    assert str(checkout) in result.stderr


@pytest.mark.parametrize("external_series", [False, True], ids=["default", "external"])
def test_osworld_submit_mount_covers_segment_logs(
    tmp_path: Path, checkout: Path, external_series: bool
) -> None:
    results_root = tmp_path / "results"
    series_root = results_root / "test-series"
    env = {"OSWORLD_RUN_NAME": "test-series", "OSWORLD_SUBMIT_DRY_RUN": "1"}
    if external_series:
        series_root = tmp_path / "external-series"
        env["OSWORLD_SERIES_ROOT"] = str(series_root)
    completed = _submit(checkout, **env)
    assert completed.returncode == 0, completed.stderr
    assert not (checkout / "submissions").exists()
    output = dict(line.split("=", 1) for line in completed.stdout.splitlines())
    assert output["dry_run"] == "ok"
    assert Path(output["series_root"]) == series_root
    identity_mounts = {
        Path(source)
        for mount in output["mounts"].split(",")
        for source, target in [mount.split(":", 1)]
        if source == target
    }
    log_dir = series_root / "segments" / "segment-001"
    assert identity_mounts.intersection(log_dir.parents) == {
        series_root if external_series else results_root
    }
    assert Path(output["checkpoint_dir"]) not in identity_mounts


def test_eval_preflight_requires_published_checkpoint_after_dependency(
    tmp_path: Path, checkout: Path
) -> None:
    root = tmp_path / "checkpoints"
    root.mkdir()
    submitted = _submit(
        checkout,
        "inputs/train.jsonl",
        eval_mode="checkpoint",
        OSWORLD_EVAL_CHECKPOINT_DIR=str(root),
        OSWORLD_CHAIN_AFTER_JOB="17",
    )
    assert submitted.returncode == 0, submitted.stderr
    assert "--dependency=afterok:17" in (checkout / "submissions").read_text()

    # Stub the container probes and GRPO schema, keeping the real recipe loader
    # and checkpoint storage. Start outside the checkout as Pyxis can do.
    scripts = checkout / SCRIPTS
    (scripts / "runtime_env.sh").write_text(
        """\
CONFIG="$OSWORLD_EVAL_CONFIG"
OVERRIDES=("grpo.resume_mode=$RESUME_MODE")
python_version="$(<"$OSWORLD_RL_ROOT/.python-version")"
OSWORLD_COMPONENT_PYTHON=/opt/python
function /opt/python() { :; }
uv() { echo "$OSWORLD_COMPONENT_PYTHON"; }
OSWORLD_DRIVER_PYTHON=driver
driver() {
  if [[ "$1" == - && "${2:-}" == "$CONFIG" ]]; then "$PYTHON" -BP "$@"; fi
}
"""
    )
    package = checkout / "nemo_rl"
    (package / "algorithms").mkdir(parents=True)
    (package / "__init__.py").touch()
    (package / "utils").symlink_to(REPO_ROOT / "nemo_rl/utils")
    (package / "algorithms/grpo.py").write_text(
        "from omegaconf import DictConfig as MasterConfig\n"
        "class GRPOConfig: model_fields = {'resume_mode': None}\n"
    )
    (package / "config.py").write_text(
        "class EntryPoint: GRPO = 'grpo'\n"
        "def validate_config(config, *, entrypoint, config_type): return config_type(config)\n"
    )
    config = tmp_path / "eval.yaml"
    config.write_text(
        "grpo:\n  resume_mode: auto\n"
        "data:\n  use_multiple_dataloader: false\n"
        "checkpointing:\n  checkpoint_dir: ${oc.env:RECIPE_ROOT}\n"
    )

    def preflight(
        path: Path,
        mode: str = "checkpoint",
        *,
        resume: str | None = None,
        requested: Path | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(scripts / "node_setup.sh")],
            cwd=tmp_path,
            env={
                "PATH": os.defpath,
                "PYTHON": sys.executable,
                "PYTHONPATH": str(checkout),
                "OSWORLD_RL_ROOT": str(REPO_ROOT),
                "OSWORLD_GYM_ROOT": str(REPO_ROOT / "3rdparty/Gym-workspace/Gym"),
                "OSWORLD_EVAL_MODE": mode,
                "OSWORLD_EVAL_CONFIG": str(config),
                "OSWORLD_EVAL_CHECKPOINT_DIR": str(requested or path),
                "RESUME_MODE": resume or ("never" if mode == "sft" else "required"),
                "RECIPE_ROOT": str(path),
            },
            text=True,
            capture_output=True,
            timeout=30,
        )

    sft = preflight(root, mode="sft")
    assert sft.returncode == 0, sft.stderr
    assert "osworld-v1-eval-config-ok" in sft.stdout
    assert (
        "requires grpo.resume_mode=never"
        in preflight(root, "sft", resume="required").stderr
    )
    assert "requires grpo.resume_mode=required" in preflight(root, resume="auto").stderr
    assert "does not match" in preflight(root, requested=tmp_path / "other").stderr
    for path in (root / "missing", root):
        rejected = preflight(path)
        assert rejected.returncode != 0
        assert "No published step_N" in rejected.stderr
    staged = root / "tmp_step_7"
    weights = staged / "policy/weights"
    weights.mkdir(parents=True)
    (staged / "training_info.json").write_text('{"current_step":7}')
    (weights / "latest_checkpointed_iteration.txt").write_text("0")
    assert "No published step_N" in preflight(root).stderr
    published = staged.rename(root / "step_7")
    assert "train_dataloader.pt" in preflight(root).stderr
    (published / "train_dataloader.pt").write_bytes(b"cursor")
    ready = preflight(root)
    assert ready.returncode == 0, ready.stderr
    assert "No published step_N" in preflight(published).stderr
    (root / "step_10/policy/weights").mkdir(parents=True)
    (root / "step_10/training_info.json").write_text('{"current_step":10}')
    incomplete = preflight(root)
    assert incomplete.returncode != 0
    assert "Incomplete checkpoint" in incomplete.stderr


@pytest.mark.parametrize("eval_mode", ["sft", "checkpoint"])
def test_shared_template_preserves_eval_agent_settings(
    tmp_path: Path, checkout: Path, eval_mode: str
) -> None:
    env_file = tmp_path / "osworld.env"
    template = (REPO_ROOT / SCRIPTS / "env.example").read_text()
    env_file.write_text(template + "\n" + env_file.read_text())
    _executable(
        tmp_path / "sbatch",
        """\
for name in OSWORLD_PARSE_RETRIES OSWORLD_LEGACY_RESPONSE_PARSER OSWORLD_VALIDATE_PYTHON_SYNTAX \
    OSWORLD_REQUIRE_CLEAN_FINISH OSWORLD_TRAIN_INVALID_TERMINAL_CALL OSWORLD_ROLLOUT_TIMEOUT_S; do
  if [[ -v $name ]]; then echo "Unexpected override: $name" >&2; exit 1; fi
done
test "$OSWORLD_CC_PROMPT_TOKEN_GUARD" = 40000
echo 41
""",
    )
    result = _submit(
        checkout,
        "inputs/train.jsonl",
        eval_mode=eval_mode,
        OSWORLD_EVAL_CHECKPOINT_DIR=str(tmp_path / "results"),
        OSWORLD_CC_PROMPT_TOKEN_GUARD="40000",
    )
    assert result.returncode == 0, result.stderr


def test_eval_allocation_reserves_a_worker_beside_the_head(checkout: Path) -> None:
    shard = "inputs/train.jsonl"
    result = _submit(checkout, shard, eval_mode="sft", DEDICATED_RAY_HEAD="1")
    assert result.returncode == 2
    assert "DEDICATED_RAY_HEAD=1" in result.stderr
    assert not (checkout / "submissions").exists()

    result = _submit(
        checkout, shard, eval_mode="sft", DEDICATED_RAY_HEAD="1", OSWORLD_NUM_NODES="2"
    )
    assert result.returncode == 0, result.stderr
    assert "--nodes=2" in (checkout / "submissions").read_text().split()


@pytest.mark.parametrize("shared_series", [False, True])
@pytest.mark.parametrize("eval_mode", ["sft", "checkpoint"])
def test_parallel_eval_shards_have_distinct_jobs_and_outputs(
    tmp_path: Path, checkout: Path, shared_series: bool, eval_mode: str
) -> None:
    shards = ["a.jsonl", "b.jsonl"]
    for shard in shards:
        (tmp_path / shard).write_text("{}\n")
    env = {"OSWORLD_RUN_NAME": "shared"} if shared_series else {}
    if eval_mode == "checkpoint":
        env["OSWORLD_EVAL_CHECKPOINT_DIR"] = str(tmp_path / "results")
    with ThreadPoolExecutor(2) as pool:
        runs = [
            pool.submit(_submit, checkout, shard, eval_mode=eval_mode, **env)
            for shard in shards
        ]
        for run in runs:
            result = run.result()
            assert result.returncode == 0, result.stderr
    submissions = (checkout / "submissions").read_text().splitlines()
    names = {
        arg
        for line in submissions
        for arg in line.split()
        if arg.startswith("--job-name=")
    }
    assert len(names) == 2  # ray.sub requests singleton per job name.
    assert all("--nodes=1" in line.split() for line in submissions)
    logs = [Path(line.split()[0]) for line in submissions]
    assert len(set(logs)) == 2
    if shared_series:
        assert {log.parent.name for log in logs} == {"segment-001", "segment-002"}
        manifest = tmp_path / "results/shared/submissions.tsv"
        assert len(manifest.read_text().splitlines()) == 3
    else:
        assert len({log.parents[2] for log in logs}) == 2


def test_shared_series_only_tracks_writers_to_the_same_checkpoint_dir(
    checkout: Path, tmp_path: Path
) -> None:
    series = tmp_path / "series"
    env = {"OSWORLD_SERIES_ROOT": str(series), "QUEUE_EXIT": "1"}
    reader = _submit(checkout, "inputs/train.jsonl", JOB_ID="41", **env)
    assert reader.returncode == 0, reader.stderr
    train = _submit(checkout, JOB_ID="42", **env)
    assert train.returncode == 0, train.stderr
    other = _submit(
        checkout, OSWORLD_CHECKPOINT_DIR=str(tmp_path / "other"), JOB_ID="43", **env
    )
    assert other.returncode == 0, other.stderr

    writers = series / "checkpoints/.osworld-writers"
    writers.unlink()
    retry = _submit(checkout, OSWORLD_SERIES_ROOT=str(series), JOB_STATES="42 RUNNING")
    assert retry.returncode == 2
    assert "Checkpoint writer 42" in retry.stderr
    assert writers.read_text() == "42\n"


def test_legacy_series_is_treated_as_potential_writers(
    checkout: Path, tmp_path: Path
) -> None:
    series = tmp_path / "series"
    series.mkdir()
    (series / "submissions.tsv").write_text(
        "segment\tjob_id\tdependency\tlog_dir\nsegment-001\t41\t\t/old\n"
    )
    retry = _submit(checkout, OSWORLD_SERIES_ROOT=str(series))
    assert retry.returncode == 2
    assert "Checkpoint writer 41" in retry.stderr
    assert not (checkout / "submissions").exists()


@pytest.mark.parametrize(
    "nodes,head,valid", [("2", "0", False), ("4", "1", False), ("5", "1", True)]
)
def test_training_allocation_excludes_dedicated_head(
    checkout: Path, nodes: str, head: str, valid: bool
) -> None:
    result = _submit(checkout, OSWORLD_NUM_NODES=nodes, DEDICATED_RAY_HEAD=head)
    if valid:
        assert result.returncode == 0, result.stderr
        assert f"--nodes={nodes}" in (checkout / "submissions").read_text()
    else:
        assert result.returncode == 2
        assert "4 GPU nodes" in result.stderr
        assert not (checkout / "submissions").exists()


def test_training_requires_dependency_on_active_checkpoint_writer(
    checkout: Path, tmp_path: Path
) -> None:
    env = {"OSWORLD_SERIES_ROOT": str(tmp_path / "series")}
    with ThreadPoolExecutor(2) as pool:
        runs = list(pool.map(lambda _: _submit(checkout, **env), range(2)))
    assert sorted(run.returncode for run in runs) == [0, 2]
    assert "Checkpoint writer 41 is RUNNING" in "".join(r.stderr for r in runs)
    wrong = _submit(
        checkout,
        OSWORLD_CHECKPOINT_DIR=str(tmp_path / "series/checkpoints"),
        OSWORLD_CHAIN_AFTER_JOB="17",
    )
    assert wrong.returncode == 2
    assert "OSWORLD_CHAIN_AFTER_JOB=41" in wrong.stderr
    unavailable = _submit(checkout, QUEUE_EXIT="1", **env)
    assert unavailable.returncode == 2
    assert "Cannot determine checkpoint writer status" in unavailable.stderr
    chained = _submit(checkout, JOB_ID="42", OSWORLD_CHAIN_AFTER_JOB="41", **env)
    assert chained.returncode == 0, chained.stderr
    assert "segment-002\t42\tafterok:41" in chained.stdout
    cancelled = _submit(checkout, JOB_STATES="42 CANCELLED\n41 RUNNING", **env)
    assert cancelled.returncode == 2
    assert "Checkpoint writer 41" in cancelled.stderr
    resumed = _submit(checkout, JOB_ID="43", JOB_STATES="41 COMPLETED", **env)
    assert resumed.returncode == 0, resumed.stderr
    submissions = (checkout / "submissions").read_text().splitlines()
    assert len(submissions) == 3
    assert "--dependency=afterok:41" in submissions[1]
    assert "--dependency" not in submissions[2]


@pytest.mark.parametrize(
    "failure", [None, "sync", "probe", "install", "runtime", "parallel", "ray_mismatch"]
)
def test_osworld_prepare_reconciles_cached_components_before_marking_ready(
    tmp_path: Path, failure: str | None
) -> None:
    gym = tmp_path / "Gym checkout"
    venv_root = tmp_path / "venv cache"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "events"
    gym_source = REPO_ROOT / "3rdparty/Gym-workspace/Gym"
    setup_helper = Path("nemo_gym/utils/venv_setup.py")
    (gym / setup_helper).parent.mkdir(parents=True)
    shutil.copyfile(gym_source / setup_helper, gym / setup_helper)

    _executable(bin_dir / "uv", 'test "$1" = --version\n')
    (bin_dir / "ray.py").write_text(
        "import os\n"
        '__version__ = "2.59.1" if os.environ["TEST_FAILURE"] == "ray_mismatch" else "2.58.0"\n'
    )
    driver = bin_dir / "driver-python"
    _executable(
        driver,
        f"""\
if [[ "$1" != -c ]]; then exec {shlex.quote(sys.executable)} "$@"; fi
if [[ "$2" == *server_venv_requirements* ]]; then
  if [[ "$NEMO_LENS_ENABLED" == 1 ]]; then
    printf '%s\\n' "nemo-lens[sdk] @ file:///lens" "opentelemetry-api==1.40.0"
  fi
else
  echo 2.58.0
fi
""",
    )

    locked_env = gym / "nemo_gym/server_runtime/supervisor/_locked_env.py"
    locked_env.parent.mkdir(parents=True)
    locked_env.write_text(
        """\
import os
import sys
from pathlib import Path

args = dict(zip(sys.argv[1::2], sys.argv[2::2], strict=True))
project = Path(args["--project"])
relative = project.relative_to(os.environ["OSWORLD_GYM_ROOT"])
assert Path(args["--venv"]) == Path(os.environ["NEMO_GYM_VENV_DIR"]) / relative / ".venv"
assert args["--python"] == os.environ["OSWORLD_COMPONENT_PYTHON"]
assert args["--constraint"] == "ray==2.58.0"
requirements = [sys.argv[i + 1] for i, arg in enumerate(sys.argv) if arg == "--requirement"]
expected = ["nemo-lens[sdk] @ file:///lens", "opentelemetry-api==1.40.0"]
assert requirements == (expected if os.environ["NEMO_LENS_ENABLED"] == "1" else [])
with open(os.environ["TEST_LOG"], "a") as log:
    print("sync", project.name, (project / "uv.lock").read_text().strip(), file=log)
if project.name == "vllm_model" and os.environ["TEST_FAILURE"] == "sync":
    sys.exit(7)
"""
    )

    markers = {}
    for relative in (
        Path("responses_api_agents/osworld_agent"),
        Path("responses_api_models/vllm_model"),
        Path("environment_servers/legacy_agent"),
    ):
        component = gym / relative
        component.mkdir(parents=True)
        (component / "pyproject.toml").touch()
        (component / "uv.lock").write_text("current-lock\n")
        venv = venv_root / relative / ".venv"
        (venv / "bin").mkdir(parents=True)
        (venv / "bin/activate").touch()
        marker = venv / ".nemo-gym-setup-complete"
        marker.touch()
        markers[relative.name] = marker
        _executable(
            venv / "bin/python",
            f"""\
venv="$(dirname "$(dirname "$0")")"
test ! -e "$venv/.nemo-gym-setup-complete"
if flock -n "$venv.setup.lock" true; then exit 90; fi
if [[ "$1" == -c ]]; then
  echo "probe {relative.name}" >> "$TEST_LOG"
  if [[ {relative.name} == osworld_agent ]]; then
    PYTHONPATH={shlex.quote(str(bin_dir))} "$OSWORLD_COMPONENT_PYTHON" -S "$@"
  fi
  if [[ {relative.name} == vllm_model && "$TEST_FAILURE" == probe ]]; then exit 8; fi
else
  test "$1" = "$OSWORLD_GYM_ROOT/responses_api_agents/osworld_agent/runtime_dependencies.py"
  test "$2" = check
  echo "runtime osworld_agent" >> "$TEST_LOG"
  if [[ "$TEST_FAILURE" == runtime ]]; then exit 10; fi
fi
""",
        )
    agent = gym / "responses_api_agents/osworld_agent"
    (agent / "runtime_dependencies.py").touch()
    _executable(
        agent / "install_optional_runtime_deps.sh",
        """\
test ! -e "$1/.nemo-gym-setup-complete"
if flock -n "$1.setup.lock" true; then exit 91; fi
echo "install osworld_agent" >> "$TEST_LOG"
if [[ "$TEST_FAILURE" == install ]]; then exit 9; fi
""",
    )

    def run_setup(fail: str | None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                "bash",
                str(REPO_ROOT / "examples/nemo_gym/osworld_v1/prepare_gym_agent.sh"),
            ],
            env={
                "PATH": f"{bin_dir}:{os.defpath}",
                "OSWORLD_DRIVER_PYTHON": str(driver),
                "OSWORLD_COMPONENT_PYTHON": sys.executable,
                "OSWORLD_GYM_ROOT": str(gym),
                "NEMO_GYM_VENV_DIR": str(venv_root),
                "NEMO_LENS_ENABLED": "1" if failure is None else "0",
                "TEST_LOG": str(log),
                "TEST_FAILURE": fail or "",
            },
            capture_output=True,
            text=True,
            timeout=30,
        )

    expected_events = [
        "sync osworld_agent current-lock",
        "install osworld_agent",
        "probe osworld_agent",
        "runtime osworld_agent",
        "sync vllm_model current-lock",
        "probe vllm_model",
        "sync legacy_agent current-lock",
        "probe legacy_agent",
    ]
    if failure == "parallel":
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(run_setup, [None, None]))
        for result in results:
            assert result.returncode == 0, result.stderr
        events = log.read_text().splitlines()
        assert [e for e in events if "osworld_agent" in e] == expected_events[:4] * 2
        assert all(marker.is_file() for marker in markers.values())
        return
    first = run_setup(failure)
    if failure:
        code, count, component = {
            "install": (9, 2, "osworld_agent"),
            "ray_mismatch": (1, 3, "osworld_agent"),
            "runtime": (10, 4, "osworld_agent"),
            "sync": (7, 5, "vllm_model"),
            "probe": (8, 6, "vllm_model"),
        }[failure]
        assert first.returncode == code, first.stderr
        if failure == "ray_mismatch":
            assert "2.59.1 does not match cluster Ray 2.58.0" in first.stderr
        assert log.read_text().splitlines() == expected_events[:count]
        assert not markers[component].exists()
        if component == "vllm_model":
            assert markers["osworld_agent"].exists()
        log.unlink()
        first = run_setup(None)

    assert first.returncode == 0, first.stderr
    assert log.read_text().splitlines() == expected_events
    assert all(marker.is_file() for marker in markers.values())


@pytest.mark.parametrize(
    "driver,discard,wandb,setup_exit,placement,expected_placement",
    [
        ("driver.sh", "1", "", 42, "", ""),
        ("driver.sh", "1", "true", 0, "", ""),
        ("driver.sh", "0", "", 0, "", ""),
        ("eval_driver.sh", "0", "false", 0, "", ""),
        ("driver.sh", "0", "", 0, "all", "all"),
        ("driver.sh", "0", "", 0, "null", "null"),
        ("driver.sh", "0", "", 0, "train,inference", "[train,inference]"),
    ],
)
def test_driver_preserves_checkpoint_and_applies_overrides(
    checkout: Path,
    tmp_path: Path,
    driver: str,
    discard: str,
    wandb: str,
    setup_exit: int,
    placement: str,
    expected_placement: str,
) -> None:
    scripts = checkout / SCRIPTS
    runtime = scripts / "runtime_env.sh"
    runtime.write_text(runtime.read_text().replace("/opt/nemo-rl", str(checkout)))
    _executable(scripts / "prepare_gym_agent.sh", f"exit {setup_exit}\n")
    (tmp_path / "bin").mkdir()
    _executable(tmp_path / "bin/python", 'printf "%s\\n" "$@"\n')
    step = tmp_path / "checkpoints/step_7"
    step.mkdir(parents=True)
    (step.parent / "latest_checkpoint_status.json").write_text(
        '{"last_checkpoint_step": 7}'
    )
    sidecars = {
        "replay_buffer_metadata.pt": b"replay",
        "rollout_recovery.pt": b"recovery",
    }
    for name, content in sidecars.items():
        (step / name).write_bytes(content)
    cache = tmp_path / "results/.cache"
    result = subprocess.run(
        [
            "bash",
            "-c",
            'set -a; source osworld.env; set +a; exec bash "$1"',
            "test",
            str(scripts / driver),
        ],
        cwd=tmp_path,
        env={
            "PATH": os.defpath,
            "OSWORLD_RUN_ROOT": str(tmp_path / "run"),
            "OSWORLD_CACHE_ROOT": str(cache),
            "OSWORLD_RUNTIME_LIB_DIR": str(cache / "runtime-libs"),
            "OSWORLD_CHECKPOINT_DIR": str(step.parent),
            "OSWORLD_DRIVER_VENV": str(tmp_path),
            "OSWORLD_COMPONENT_PYTHON": sys.executable,
            "OSWORLD_DISCARD_REPLAY_ON_RESUME": discard,
            "OSWORLD_WANDB_ENABLED": wandb,
            "OSWORLD_STORAGE_UNIT_PLACEMENT": placement,
            "OSWORLD_EVAL_MODE": "sft" if driver == "eval_driver.sh" else "",
            "OSWORLD_GRPO_VAL_DATA": str(tmp_path / "inputs/train.jsonl"),
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == setup_exit, result.stderr
    assert {p.name: p.read_bytes() for p in step.iterdir()} == sidecars
    if setup_exit:
        assert not result.stdout
        return
    args = result.stdout.splitlines()
    if driver == "driver.sh":
        assert args[:3] == [
            "examples/run_single_controller.py",
            "--config",
            "examples/nemo_gym/osworld_nano_omni_30ba3b_opensandbox_checkpoint.yaml",
        ]
        assert not any(
            arg.startswith(
                (
                    "grpo.max_num_steps=",
                    "grpo.seed=",
                    "checkpointing.checkpoint_must_save_by=",
                )
            )
            for arg in args
        )
    else:
        assert args[:3] == [
            "examples/nemo_gym/run_grpo_nemo_gym.py",
            "--config",
            "examples/nemo_gym/osworld_nano_omni_30ba3b_opensandbox_eval_sft.yaml",
        ]
    assert ("++checkpointing.load_replay_buffer=false" in args) == (discard == "1")
    assert [arg for arg in args if arg.startswith("logger.wandb_enabled=")] == (
        [f"logger.wandb_enabled={wandb}"] if wandb else []
    )
    prefix = "+data_plane.simple.storage_unit_placement="
    assert [arg for arg in args if arg.startswith(prefix)] == (
        [prefix + expected_placement] if expected_placement else []
    )
