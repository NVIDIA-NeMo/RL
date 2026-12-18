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

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
MEGATRON = "grpo_math_1B_megatron_single_controller.yaml"
SGLANG = "grpo_math_1B_sglang_single_controller.yaml"
PPO = "ppo_math_1B_megatron_single_controller.yaml"


def _run(tmp_path, recipe, *args, expected=0):
    env = os.environ.copy()
    for key in (
        "SLURM_JOB_NUM_NODES",
        "SLURM_NNODES",
        "GPUS_PER_NODE",
        "SLURM_GPUS_ON_NODE",
        "DEDICATED_RAY_HEAD",
        "NEMO_RL_MODEL_CACHE",
    ):
        env.pop(key, None)
    env["HF_HOME"] = str(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            "tools/dry_run_validate.py",
            "--config",
            str(ROOT / "examples/configs" / recipe),
            "--json",
            "--output-dir",
            str(tmp_path),
            *args,
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == expected, (result.stderr, result.stdout)
    report = json.loads(result.stdout)
    assert report == json.loads((tmp_path / "report.json").read_text())
    assert report["status"] in (tmp_path / "report.txt").read_text()
    return report


@pytest.mark.parametrize(("tp", "expected"), [(1, 0), (2, 1)])
def test_sglang_reports_and_overrides(tmp_path, tp, expected):
    report = _run(
        tmp_path,
        SGLANG,
        "--skip-tier2",
        f"policy.generation.sglang_cfg.tp_size={tp}",
        expected=expected,
    )
    expanded = yaml.safe_load((tmp_path / "expanded_config.yaml").read_text())
    assert expanded["policy"]["generation"]["sglang_cfg"]["tp_size"] == tp
    assert report["topology"]["gen_tp"] == tp
    assert [
        c["severity"] for c in report["checks"] if c["category"] == "gen_parallel"
    ] == [("FAIL" if expected else "PASS")]


@pytest.mark.parametrize(
    ("overrides", "category"),
    [
        (["policy.train_global_batch_size=bad"], "config_input"),
        (["policy.generation.colocated.resources.num_nodes=2"], "topology"),
        (["policy.generation.vllm_cfg.tensor_parallel_size=0"], "gen_parallel"),
        (["policy.logprob_chunk_size=128"], "policy_parallel"),
        (
            [
                "policy.sequence_packing.enabled=false",
                "policy.train_micro_batch_size=32",
                "async_rl.min_groups_for_streaming_train=1",
                "async_rl.max_groups_for_streaming_train=3",
            ],
            "batch_alignment",
        ),
    ],
)
def test_invalid_input_produces_failure_report(tmp_path, overrides, category):
    report = _run(tmp_path, MEGATRON, "--skip-tier2", *overrides, expected=1)
    assert any(
        c["category"] == category and c["severity"] == "FAIL" for c in report["checks"]
    )


def test_list_inheritance_and_packed_batch(tmp_path):
    recipe = tmp_path / "child.yaml"
    parent = ROOT / "examples/configs" / MEGATRON
    recipe.write_text(yaml.safe_dump({"defaults": [str(parent)]}))
    report = _run(tmp_path, recipe, "--skip-tier2", "policy.train_micro_batch_size=3")
    assert [Path(p).name for p in report["defaults_chain"]] == [
        recipe.name,
        MEGATRON,
        "grpo_math_1B.yaml",
    ]
    assert any(
        c["category"] == "batch_alignment" and c["severity"] == "PASS"
        for c in report["checks"]
    )


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            dict(
                num_hidden_layers=2,
                hidden_size=128,
                num_attention_heads=4,
                vocab_size=512,
            )
        )
    )
    return str(path)


@pytest.mark.parametrize(("budget", "expected"), [("80", 0), ("1", 1)])
def test_memory_budget(tmp_path, model, budget, expected):
    report = _run(
        tmp_path,
        MEGATRON,
        "--model-config",
        model,
        "--gpu-vram-gb",
        budget,
        expected=expected,
    )
    checks = {c["category"]: c["severity"] for c in report["checks"]}
    assert (
        checks["policy_vram"]
        == checks["rollout_vram"]
        == ("FAIL" if expected else "PASS")
    )


def test_colocated_critic_uses_peak_phase(tmp_path, model):
    report = _run(tmp_path, PPO, "--model-config", model, "--gpu-type", "h100")
    memory = next(
        c["details"] for c in report["checks"] if c["category"] == "policy_vram"
    )
    assert memory["colocated_critic_gb"] > 0
    peak = max(memory["policy_phase_gb"], memory["colocated_critic_gb"])
    assert memory["total_estimated_gb"] == pytest.approx(
        peak + memory["cuda_context_gb"], abs=0.02
    )


def test_missing_critic_is_unverified(tmp_path, model):
    report = _run(
        tmp_path, PPO, "--model-config", model, "value.model_name=missing/critic"
    )
    assert any(
        c["category"] == "critic_vram" and c["severity"] == "WARN"
        for c in report["checks"]
    )


def test_sglang_uses_server_allocation_without_vllm_estimate(tmp_path, model):
    report = _run(
        tmp_path,
        SGLANG,
        "--model-config",
        model,
        "--gpu-type",
        "h100",
        "cluster.gpus_per_node=4",
        "policy.generation.colocated.resources.gpus_per_node=2",
    )
    assert report["topology"]["gen_num_engines"] == 1
    rollout = next(c for c in report["checks"] if c["category"] == "rollout_vram")
    assert rollout["severity"] == "WARN"
    assert "max_concurrent_full_seqs_per_engine" not in rollout["details"]


def test_teacher_gpu_default_checked_against_cluster(tmp_path):
    report = _run(
        tmp_path,
        "recipes/llm/mopd-qwen3-1.7b-3n4g-megatron-pack-single-controller-fullvocab.yaml",
        "--skip-tier2",
        "~on_policy_distillation.non_colocated_teachers.default_teacher_cfg.gpus_per_node",
        expected=1,
    )
    assert any(
        c["category"] == "topology"
        and c["severity"] == "FAIL"
        and "teacher" in c["message"]
        for c in report["checks"]
    )
