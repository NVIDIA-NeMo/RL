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

import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("external_series", [False, True], ids=["default", "external"])
def test_osworld_submit_mount_covers_segment_logs(
    tmp_path: Path, external_series: bool
) -> None:
    checkout = tmp_path / "checkout"
    scripts_path = Path("examples/nemo_gym/osworld_v2")
    scripts = checkout / scripts_path
    scripts.mkdir(parents=True)
    for name in (
        "submit.sh",
        "runtime_env.sh",
        "node_setup.sh",
        "prepare_gym_agent.sh",
        "driver.sh",
    ):
        shutil.copyfile(REPO_ROOT / scripts_path / name, scripts / name)
    shutil.copyfile(REPO_ROOT / "ray.sub", checkout / "ray.sub")
    # The dry run checks submodule files exist but never imports either package.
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
    (inputs / "container.sqsh").touch()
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
        "CONTAINER": str(inputs / "container.sqsh"),
        "NANO_OMNI_MODEL_NAME": str(model),
        "NANO_OMNI_CHAT_TEMPLATE": str(inputs / "template.jinja"),
        "OSWORLD_GRPO_TRAIN_DATA": str(inputs / "train.jsonl"),
        "OPENSANDBOX_BASE_URL": "https://unused.invalid",
        "SLURM_ACCOUNT": "test",
        "SLURM_PARTITION": "test",
        "OSWORLD_RESULTS_ROOT": str(results_root),
        "OSWORLD_RUN_NAME": "test-series",
        "OSWORLD_VERIFY_CONTAINER_SHA256": "0",
        "OSWORLD_SUBMIT_DRY_RUN": "1",
    }
    series_root = results_root / "test-series"
    if external_series:
        series_root = tmp_path / "external-series"
        values["OSWORLD_SERIES_ROOT"] = str(series_root)
    env_file = tmp_path / "osworld.env"
    env_file.write_text(
        "".join(f"{key}={shlex.quote(value)}\n" for key, value in values.items())
    )

    # Prevent accidental Slurm submission even if dry-run handling regresses.
    sbatch = tmp_path / "sbatch"
    sbatch.write_text("#!/bin/bash\nexit 99\n")
    sbatch.chmod(0o755)
    completed = subprocess.run(
        ["bash", str(scripts / "submit.sh"), str(env_file)],
        cwd=checkout,
        env={"PATH": f"{tmp_path}:{os.defpath}"},
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr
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
