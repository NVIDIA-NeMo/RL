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

from tools.dry_run_validate import (
    CheckResult,
    _training_verdict,
    _unmodeled_policy_memory_savers,
    expand_config,
    run_sc_compatibility_checks,
)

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
        # The schema accepts this temperature, but validation is disabled.
        (["policy.generation.val_temperature=0.6"], "sc_validator"),
        (["policy.train_global_batch_size=bad"], "sc_validator"),
        (["policy.generation.colocated.resources.num_nodes=2"], "topology"),
        (["policy.generation.vllm_cfg.tensor_parallel_size=0"], "gen_parallel"),
        (["policy.generation.vllm_cfg.gpu_memory_utilization=0"], "gen_parallel"),
        (["policy.generation.vllm_cfg.gpu_memory_utilization=1.2"], "gen_parallel"),
        (["policy.megatron_cfg.expert_tensor_parallel_size=2"], "policy_parallel"),
        (["+policy.generation.vllm_kwargs.kv_cache_memory_bytes=-1"], "gen_parallel"),
        (["policy.logprob_chunk_size=128"], "sc_validator"),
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


@pytest.mark.parametrize(("dedicated", "severity"), [(False, "PASS"), (True, "FAIL")])
def test_one_node_slurm_allocation(
    tmp_path: Path, dedicated: bool, severity: str
) -> None:
    report = _run(
        tmp_path,
        MEGATRON,
        "--skip-tier2",
        "--slurm-nodes",
        "1",
        *(["--dedicated-ray-head"] if dedicated else []),
        expected=int(dedicated),
    )
    assert [
        c["severity"] for c in report["checks"] if c["category"] == "slurm_alloc"
    ] == [severity]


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


@pytest.mark.parametrize(("budget", "expected"), [("80", "PASS"), ("1", "WARN")])
def test_memory_budget(tmp_path, model, budget, expected):
    report = _run(
        tmp_path,
        MEGATRON,
        "--model-config",
        model,
        "--gpu-vram-gb",
        budget,
    )
    checks = {c["category"]: c["severity"] for c in report["checks"]}
    assert checks["policy_vram"] == expected
    assert checks["rollout_vram"] == expected
    assert report["status"] == expected


@pytest.mark.parametrize(
    "override",
    [
        "policy.generation.vllm_cfg.gpu_memory_utilization=0.05",
        "+policy.generation.vllm_kwargs.kv_cache_memory_bytes=1024",
        "+policy.generation.vllm_kwargs.kv_cache_memory_bytes=107374182400",
    ],
)
def test_rollout_memory_risk_is_advisory(tmp_path, model, override):
    report = _run(
        tmp_path, MEGATRON, "--model-config", model, "--gpu-vram-gb", "16", override
    )
    checks = {c["category"]: c for c in report["checks"]}
    assert checks["policy_vram"]["severity"] == "PASS"
    assert checks["rollout_vram"]["severity"] == report["status"] == "WARN"
    assert "OOM risk" in checks["rollout_vram"]["message"]


def test_fp8_weights_keep_auto_cache_in_bf16(tmp_path, model):
    report = _run(
        tmp_path,
        MEGATRON,
        "--model-config",
        model,
        "policy.generation.vllm_cfg.precision=fp8",
        "policy.generation.vllm_cfg.kv_cache_dtype=auto",
        "policy.generation.vllm_cfg.max_model_len=4096",
        "+policy.generation.vllm_kwargs.kv_cache_memory_bytes=1048576",
    )
    rollout = next(c for c in report["checks"] if c["category"] == "rollout_vram")
    assert rollout["details"]["kv_mb_per_full_seq"] == 4
    assert rollout["details"]["max_concurrent_full_seqs_per_engine"] == 0
    assert rollout["severity"] == "WARN"


@pytest.mark.parametrize(
    ("length", "count", "severity"),
    [(8388608, 0, "WARN"), (2097152, 3, "WARN"), (1048576, 6, "PASS")],
)
def test_rollout_full_sequence_capacity(
    tmp_path: Path, model: str, length: int, count: int, severity: str
) -> None:
    report = _run(
        tmp_path,
        MEGATRON,
        "--model-config",
        model,
        "--gpu-vram-gb",
        "16",
        f"policy.generation.vllm_cfg.max_model_len={length}",
    )
    rollout = next(c for c in report["checks"] if c["category"] == "rollout_vram")
    # Two layers of BF16 keys and values at width 128 use 1 KiB per token.
    assert rollout["details"]["kv_mb_per_full_seq"] == length / 1024
    assert rollout["details"]["max_concurrent_full_seqs_per_engine"] == count
    assert rollout["severity"] == report["status"] == severity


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
        c["category"] == "sc_validator"
        and c["severity"] == "FAIL"
        and "teacher" in c["message"]
        for c in report["checks"]
    )


@pytest.fixture
def large_vocab_model(model):
    metadata = json.loads(Path(model).read_text())
    metadata["vocab_size"] = 128256
    Path(model).write_text(json.dumps(metadata))
    return model


@pytest.mark.parametrize(("tp", "cp", "severity"), [(1, 1, "WARN"), (2, 2, "PASS")])
def test_unfused_logits_cover_full_local_projection(
    tmp_path, large_vocab_model, tp, cp, severity
):
    report = _run(
        tmp_path,
        "grpo_math_1B_megatron.yaml",
        "--model-config",
        large_vocab_model,
        "--gpu-type",
        "h100",
        "policy.logprob_chunk_size=128",
        "policy.megatron_cfg.defer_fp32_logits=true",
        "policy.megatron_cfg.activation_checkpointing=true",
        "policy.max_total_sequence_length=131072",
        "policy.sequence_packing.train_mb_tokens=524288",
        f"cluster.gpus_per_node={tp * cp}",
        f"policy.megatron_cfg.tensor_model_parallel_size={tp}",
        f"policy.megatron_cfg.context_parallel_size={cp}",
    )
    check = next(c for c in report["checks"] if c["category"] == "policy_vram")
    # BF16 logits exist for the whole packed microbatch before loss chunking.
    local_gib = 524288 * 128256 * 2 / (cp * tp * 1024**3)
    assert check["details"]["logits_ce_gb"] == pytest.approx(local_gib, abs=0.01)
    assert check["severity"] == severity
    assert report["status"] == severity
    if severity == "WARN":
        assert any(
            c["category"] == "rollout_vram" and c["severity"] == "PASS"
            for c in report["checks"]
        )
        assert check["details"]["total_estimated_gb"] > 80
        assert check["details"]["headroom_gb"] < 0


def test_fused_projection_uses_its_own_chunk(tmp_path, large_vocab_model):
    def estimate(chunk):
        report = _run(
            tmp_path,
            "grpo_math_1B_megatron.yaml",
            "--model-config",
            large_vocab_model,
            "--gpu-type",
            "h100",
            "policy.sequence_packing.enabled=false",
            "policy.megatron_cfg.use_fused_linear_logprobs=true",
            "policy.megatron_cfg.distributed_data_parallel_config.overlap_param_gather=false",
            f"policy.megatron_cfg.fused_linear_logprobs_chunk_size={chunk}",
        )
        check = next(c for c in report["checks"] if c["category"] == "policy_vram")
        return check["details"]["logits_ce_gb"]

    assert estimate(128) < estimate(512)


@pytest.mark.parametrize(
    ("peak", "expected"),
    [(71.999, "PASS"), (72, "WARN"), (80, "WARN"), (80.001, "WARN")],
)
def test_training_verdict_boundaries(peak, expected):
    severity, _ = _training_verdict(peak, capacity_gb=80, budget_gb=72)
    assert severity == expected


def test_training_margin_changes_warning_without_failing_cli(tmp_path, model):
    for margin, expected in [("0.10", "PASS"), ("0.25", "WARN")]:
        report = _run(
            tmp_path,
            MEGATRON,
            "--model-config",
            model,
            "--gpu-vram-gb",
            "16",
            # The fixture peaks between 12 and 14.4 GiB, with ample rollout space.
            "policy.sequence_packing.train_mb_tokens=786432",
            "--safety-margin",
            margin,
        )
        policy = next(c for c in report["checks"] if c["category"] == "policy_vram")
        assert report["status"] == policy["severity"] == expected
        assert (policy["details"]["headroom_gb"] < 0) == (expected == "WARN")


@pytest.mark.parametrize("chunk", ["0", "0.5", "-1"])
def test_invalid_fused_chunk_blocks_estimation(tmp_path, model, chunk):
    report = _run(
        tmp_path,
        "grpo_math_1B_megatron.yaml",
        "--model-config",
        model,
        "policy.sequence_packing.enabled=false",
        "policy.megatron_cfg.distributed_data_parallel_config.overlap_param_gather=false",
        "policy.megatron_cfg.use_fused_linear_logprobs=true",
        f"policy.megatron_cfg.fused_linear_logprobs_chunk_size={chunk}",
        expected=1,
    )
    assert any(
        c["severity"] == "FAIL" and "fused_linear_logprobs_chunk_size" in c["message"]
        for c in report["checks"]
    )
    assert not any(c["tier"] == 2 for c in report["checks"])


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--safety-margin", "-0.1"),
        ("--safety-margin", "1"),
        ("--gpu-vram-gb", "nan"),
        ("--cuda-context-gb", "-1"),
    ],
)
def test_invalid_memory_inputs_are_rejected(flag, value):
    result = subprocess.run(
        [
            sys.executable,
            "tools/dry_run_validate.py",
            "--config",
            str(ROOT / "examples/configs" / MEGATRON),
            flag,
            value,
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert flag in result.stderr


@pytest.mark.parametrize(("tp", "expected"), [(1, "WARN"), (2, "PASS")])
def test_fp32_output_head_sets_unfused_floor(tmp_path, large_vocab_model, tp, expected):
    report = _run(
        tmp_path,
        "grpo_math_1B_megatron.yaml",
        "--model-config",
        large_vocab_model,
        "--gpu-type",
        "h100",
        "policy.logprob_chunk_size=128",
        "policy.megatron_cfg.defer_fp32_logits=true",
        "policy.megatron_cfg.fp32_lm_head=true",
        "policy.megatron_cfg.activation_checkpointing=true",
        "policy.max_total_sequence_length=131072",
        "policy.sequence_packing.train_mb_tokens=262144",
        f"cluster.gpus_per_node={tp}",
        f"policy.megatron_cfg.tensor_model_parallel_size={tp}",
    )
    check = next(c for c in report["checks"] if c["category"] == "policy_vram")
    assert check["details"]["logits_ce_gb"] == pytest.approx(
        262144 * 128256 * 4 / tp / 1024**3, abs=0.01
    )
    assert check["severity"] == expected


@pytest.mark.parametrize(("chunk", "tokens"), [(512, 262144), (128, 65536)])
def test_dynamic_fused_projection_includes_each_local_row(
    tmp_path, large_vocab_model, chunk, tokens
):
    report = _run(
        tmp_path,
        "grpo_math_1B_megatron.yaml",
        "--model-config",
        large_vocab_model,
        "--gpu-type",
        "h100",
        "policy.sequence_packing.enabled=false",
        "policy.dynamic_batching.enabled=true",
        "policy.dynamic_batching.train_mb_tokens=262144",
        "policy.train_global_batch_size=512",
        "policy.megatron_cfg.use_fused_linear_logprobs=true",
        "policy.megatron_cfg.distributed_data_parallel_config.overlap_param_gather=false",
        f"policy.megatron_cfg.fused_linear_logprobs_chunk_size={chunk}",
    )
    check = next(c for c in report["checks"] if c["category"] == "policy_vram")
    assert check["details"]["logits_ce_gb"] == pytest.approx(
        tokens * 128256 * 4 * 2.5 / 1024**3, abs=0.01
    )
    assert check["severity"] == "WARN"


@pytest.mark.parametrize("recipe", [MEGATRON, "grpo_math_1B_megatron.yaml"])
def test_quoted_false_uses_unfused_estimate(tmp_path, large_vocab_model, recipe):
    def estimate(flag):
        report = _run(
            tmp_path,
            recipe,
            "--model-config",
            large_vocab_model,
            "--gpu-type",
            "h100",
            f"policy.megatron_cfg.use_fused_linear_logprobs={flag}",
            "policy.sequence_packing.enabled=false",
            "policy.megatron_cfg.fused_linear_logprobs_chunk_size=1",
        )
        return next(
            c["details"]["logits_ce_gb"]
            for c in report["checks"]
            if c["category"] == "policy_vram"
        )

    assert estimate('"false"') == estimate("false")


@pytest.mark.parametrize(
    ("packing", "overlap", "cp", "reason"),
    [
        ("true", "false", 1, "sequence packing"),
        ("false", "true", 1, "overlap_param_gather"),
        ("false", "false", 2, "context parallelism"),
    ],
)
def test_classic_fusion_requires_compatible_layout(
    tmp_path, model, packing, overlap, cp, reason
):
    report = _run(
        tmp_path,
        "grpo_math_1B_megatron.yaml",
        "--model-config",
        model,
        f"policy.sequence_packing.enabled={packing}",
        "policy.megatron_cfg.use_fused_linear_logprobs=true",
        f"policy.megatron_cfg.distributed_data_parallel_config.overlap_param_gather={overlap}",
        f"cluster.gpus_per_node={cp}",
        f"policy.megatron_cfg.context_parallel_size={cp}",
        expected=1,
    )
    assert any(
        c["severity"] == "FAIL" and reason in c["message"] for c in report["checks"]
    )
    assert not any(c["tier"] == 2 for c in report["checks"])


@pytest.mark.parametrize(
    ("override", "category"),
    [
        ("policy.generation.vllm_cfg.tensor_parallel_size=8", "gen_parallel"),
        ("policy.megatron_cfg.fp32_lm_head=true", "config_input"),
    ],
)
def test_classic_fusion_preserves_backend_checks(tmp_path, model, override, category):
    report = _run(
        tmp_path,
        "grpo_math_1B_megatron.yaml",
        "--model-config",
        model,
        "--gpu-vram-gb",
        "24",
        "policy.sequence_packing.enabled=false",
        "policy.megatron_cfg.use_fused_linear_logprobs=true",
        "policy.megatron_cfg.distributed_data_parallel_config.overlap_param_gather=false",
        override,
        expected=1,
    )
    assert any(
        c["severity"] == "FAIL" and c["category"] == category for c in report["checks"]
    )
    if category == "gen_parallel":
        assert report["topology"]["gen_tp"] == 8
    if category == "config_input":
        assert any("fp32_lm_head" in c["message"] for c in report["checks"])


@pytest.mark.parametrize(("replay", "width"), [("false", 4), ("true", 2)])
@pytest.mark.parametrize("fuse_loss", [False, True])
def test_packed_filtering_cast_depends_on_sampler_replay(
    tmp_path, large_vocab_model, replay, width, fuse_loss
):
    capture = (
        [
            "policy.generation.top_logprobs=32",
            "token_capture.enabled=true",
            "+env.should_use_nemo_gym=true",
            "+policy.generation.vllm_cfg.expose_http_server=true",
        ]
        if replay == "true"
        else []
    )
    report = _run(
        tmp_path,
        MEGATRON,
        "--model-config",
        large_vocab_model,
        "--gpu-type",
        "h100",
        "policy.logprob_chunk_size=128",
        "policy.megatron_cfg.defer_fp32_logits=true",
        "policy.megatron_cfg.activation_checkpointing=true",
        "policy.max_total_sequence_length=262144",
        "policy.sequence_packing.train_mb_tokens=262144",
        *(["+policy.sequence_packing.fuse_loss=true"] if fuse_loss else []),
        "policy.generation.top_k=32",
        f"policy.generation.sampler_replay.enabled={replay}",
        *capture,
    )
    check = next(c for c in report["checks"] if c["category"] == "policy_vram")
    assert check["details"]["logits_ce_gb"] == pytest.approx(
        262144 * 128256 * width / 1024**3, abs=0.01
    )


@pytest.mark.parametrize(
    ("key", "value", "width"), [("top_k", "32", 4), ("top_p", "1.0", 2)]
)
def test_classic_sampling_overrides_use_runtime_types(
    tmp_path, large_vocab_model, key, value, width
):
    report = _run(
        tmp_path,
        "grpo_math_1B_megatron.yaml",
        "--model-config",
        large_vocab_model,
        "--gpu-type",
        "h100",
        "policy.logprob_chunk_size=128",
        "policy.megatron_cfg.defer_fp32_logits=true",
        "policy.max_total_sequence_length=16384",
        "policy.sequence_packing.train_mb_tokens=16384",
        f'policy.generation.{key}="{value}"',
    )
    check = next(c for c in report["checks"] if c["category"] == "policy_vram")
    assert check["details"]["logits_ce_gb"] == pytest.approx(
        16384 * 128256 * width / 1024**3, abs=0.01
    )


def test_sc_production_validation_runs_without_fallback(tmp_path):
    report = _run(tmp_path, MEGATRON, "--skip-tier2")
    by_cat = {c["category"]: c for c in report["checks"]}
    assert by_cat["outdated_keys"]["severity"] == "PASS"
    assert by_cat["sc_validator"]["severity"] == "PASS"
    assert "validate_config()" in by_cat["sc_validator"]["message"]
    assert by_cat["tier2_vram"]["severity"] == "WARN"
    assert report["status"] == "WARN"


def test_import_error_fallbacks_report_warn(monkeypatch):
    monkeypatch.setattr(
        "tools.dry_run_validate._ensure_dry_run_import_stubs", lambda: None
    )
    monkeypatch.setitem(sys.modules, "nemo_rl.config.validation.outdated_checks", None)
    monkeypatch.setitem(
        sys.modules, "nemo_rl.algorithms.single_controller_utils.config", None
    )
    cfg, _, expand_results = expand_config(
        str(ROOT / "examples/configs" / MEGATRON), []
    )
    assert cfg is not None
    assert any(
        r.category == "outdated_keys" and r.severity == "WARN" for r in expand_results
    )

    sc_results: list[CheckResult] = []
    master = run_sc_compatibility_checks(cfg, sc_results)
    assert master is None
    assert any(
        r.category == "sc_validator" and r.severity == "WARN" for r in sc_results
    )


@pytest.mark.parametrize(
    ("backend", "policy", "expected"),
    [
        (
            "megatron",
            {"megatron_cfg": {"peft": {"enabled": True}}},
            ["policy.megatron_cfg.peft"],
        ),
        (
            "megatron",
            {"megatron_cfg": {"fp8_cfg": {"enabled": True}}},
            ["policy.megatron_cfg.fp8_cfg"],
        ),
        (
            "megatron",
            {"megatron_cfg": {"fp4_cfg": {"enabled": True}}},
            ["policy.megatron_cfg.fp4_cfg"],
        ),
        (
            "megatron",
            {"megatron_cfg": {"fine_grained_activation_offloading": True}},
            ["policy.megatron_cfg.fine_grained_activation_offloading"],
        ),
        (
            "megatron",
            {
                "megatron_cfg": {
                    "distributed_data_parallel_config": {"use_custom_fsdp": True}
                }
            },
            ["policy.megatron_cfg.distributed_data_parallel_config.use_custom_fsdp"],
        ),
        (
            "automodel",
            {
                "automodel_cfg": {
                    "enabled": True,
                    "cpu_offload": True,
                    "lora_cfg": {"enabled": True},
                }
            },
            ["policy.automodel_cfg.lora_cfg", "policy.automodel_cfg.cpu_offload"],
        ),
        (
            "megatron",
            {"quant_cfg": "FP8_DEFAULT_CFG", "megatron_cfg": {}},
            ["policy.quant_cfg"],
        ),
        ("megatron", {"megatron_cfg": {"peft": {"enabled": False}}}, []),
    ],
)
def test_unmodeled_policy_memory_savers_detection(backend, policy, expected):
    assert _unmodeled_policy_memory_savers(policy, backend) == expected


@pytest.mark.parametrize(
    ("override", "expected_saver"),
    [
        ("policy.megatron_cfg.fp8_cfg.enabled=true", "policy.megatron_cfg.fp8_cfg"),
        ("policy.megatron_cfg.peft.enabled=true", "policy.megatron_cfg.peft"),
    ],
)
def test_policy_vram_warning_identifies_unmodeled_savings(
    tmp_path, large_vocab_model, override, expected_saver
):
    report = _run(
        tmp_path,
        "grpo_math_1B_megatron.yaml",
        "--model-config",
        large_vocab_model,
        "--gpu-type",
        "h100",
        "policy.logprob_chunk_size=128",
        "policy.megatron_cfg.defer_fp32_logits=true",
        "policy.megatron_cfg.activation_checkpointing=true",
        "policy.max_total_sequence_length=131072",
        "policy.sequence_packing.train_mb_tokens=524288",
        override,
        "++policy.generation.lora_refit_mode=merged",
        expected=0,
    )
    check = next(c for c in report["checks"] if c["category"] == "policy_vram")
    assert check["severity"] == "WARN"
    assert expected_saver in check["details"]["unmodeled_memory_savers"]
    assert report["status"] == "WARN"


def test_dedicated_critic_reserves_node(tmp_path: Path, model: str) -> None:
    report = _run(
        tmp_path,
        "recipes/llm/ppo-qwen2.5-1.5b-math-3n8g-megatron-dedicated-value.yaml",
        "--model-config",
        model,
        "--gpu-type",
        "h100",
    )
    topo = report["topology"]
    assert topo["value_nodes"] == topo["train_nodes"] == 1
    assert topo["policy_dp"] == 8
    assert not topo["colocated_ppo_critic"]


def test_malformed_model_dimensions(tmp_path: Path, model: str) -> None:
    metadata = json.loads(Path(model).read_text())
    metadata.update(hidden_size=-128, head_dim=32)
    Path(model).write_text(json.dumps(metadata))
    report = _run(tmp_path, MEGATRON, "--model-config", model, expected=1)
    assert any(
        c["category"] == "model_config"
        and c["severity"] == "FAIL"
        and "hidden_size" in c["message"]
        for c in report["checks"]
    )


def test_reward_model_reserves_one_gpu(tmp_path: Path) -> None:
    report = _run(
        tmp_path, "grpo_rm_1B_megatron_single_controller.yaml", "--skip-tier2"
    )
    topo = report["topology"]
    assert topo["reward_model_gpus_per_node"] == 1
    assert topo["policy_dp"] == topo["train_total_gpus"] == 1


def test_automodel_chunking_keeps_full_output(tmp_path, large_vocab_model):
    report = _run(
        tmp_path,
        "grpo_math_1B_automodel_single_controller.yaml",
        "policy.logprob_chunk_size=128",
        "policy.train_micro_batch_size=32",
        "policy.max_total_sequence_length=8192",
        "++policy.automodel_cfg.fsdp_output_dtype=bfloat16",
        "--gpu-type",
        "a100-40",
        "--model-config",
        large_vocab_model,
    )
    check = next(c for c in report["checks"] if c["category"] == "policy_vram")
    assert check["details"]["logits_ce_gb"] >= 62.62
    assert check["severity"] == report["status"] == "WARN"


DYNAMIC = (
    "policy.sequence_packing.enabled=false",
    "policy.dynamic_batching.enabled=true",
)


@pytest.mark.parametrize("recipe", [MEGATRON, "grpo_math_1B_megatron.yaml"])
def test_unused_logprob_budget(tmp_path, recipe):
    report = _run(
        tmp_path,
        recipe,
        *DYNAMIC,
        "policy.dynamic_batching.logprob_mb_tokens=1",
        "++loss_fn.force_on_policy_ratio=true",
        "loss_fn.reference_policy_kl_penalty=0",
        "--skip-tier2",
    )
    assert report["status"] == "WARN"


@pytest.mark.parametrize(
    ("recipe", "overrides", "expected_message"),
    [
        (
            "grpo_math_1B_megatron_generation_colocated_single_controller.yaml",
            [
                "++policy.generation.mcore_generation_config.tensor_model_parallel_size=8"
            ],
            "Megatron inference TP*PP=8",
        ),
        (
            "ppo_math_1B_megatron.yaml",
            ["value.megatron_cfg.tensor_model_parallel_size=2"],
            "does not divide training GPUs",
        ),
        (
            "recipes/llm/mopd-qwen3-1.7b-3n4g-megatron-pack-single-controller-fullvocab.yaml",
            [
                "on_policy_distillation.non_colocated_teachers.default_teacher_cfg.tensor_model_parallel_size=8"
            ],
            "must divide 4 GPUs",
        ),
        (
            "grpo_rm_1B_megatron_single_controller.yaml",
            ["env.reward_model.automodel_cfg.tensor_parallel_size=2"],
            "Reward model TP * CP * PP",
        ),
        (
            SGLANG,
            [
                "policy.generation.sglang_cfg.sglang_server_config.pause_generation_mode=in_place"
            ],
            "pause_generation_mode",
        ),
        (
            MEGATRON,
            [
                "policy.generation.vllm_cfg.precision=fp8",
                "~policy.generation.vllm_cfg.kv_cache_dtype",
            ],
            "kv_cache_dtype",
        ),
        (
            MEGATRON,
            ["+policy.generation.vllm_kwargs.gpu_memory_utilization=0.05"],
            "only in vllm_cfg",
        ),
        (
            MEGATRON,
            ["policy.generation.vllm_cfg.tensor_parallel_size=1.5"],
            "must be an integer",
        ),
        (
            PPO,
            [
                "value.dynamic_batching.enabled=true",
                "~value.dynamic_batching.logprob_mb_tokens",
            ],
            "value.dynamic_batching.logprob_mb_tokens",
        ),
        (
            PPO,
            [
                "value.dynamic_batching.enabled=true",
                "value.dynamic_batching.sequence_length_round=0",
            ],
            "value.dynamic_batching.sequence_length_round",
        ),
        (
            MEGATRON,
            [
                "token_capture.enabled=true",
                "+env.should_use_nemo_gym=true",
                "+policy.generation.vllm_cfg.expose_http_server=true",
                "token_capture.forest.enabled=true",
                "~policy.sequence_packing.logprob_mb_tokens",
            ],
            "policy.sequence_packing.logprob_mb_tokens",
        ),
        (
            "grpo_math_1B_megatron.yaml",
            [
                *DYNAMIC,
                "policy.max_total_sequence_length=513",
                "policy.make_sequence_length_divisible_by=64",
                "policy.dynamic_batching.sequence_length_round=64",
                "policy.dynamic_batching.train_mb_tokens=513",
            ],
            "576",
        ),
        (MEGATRON, ["~policy.sequence_packing.logprob_mb_tokens"], "logprob_mb_tokens"),
        (
            MEGATRON,
            [*DYNAMIC, "~policy.dynamic_batching.logprob_mb_tokens"],
            "logprob_mb_tokens",
        ),
        (
            MEGATRON,
            [*DYNAMIC, "policy.dynamic_batching.sequence_length_round=0"],
            "sequence_length_round",
        ),
        (
            MEGATRON,
            [
                *DYNAMIC,
                "policy.max_total_sequence_length=513",
                "policy.dynamic_batching.train_mb_tokens=513",
            ],
            "576",
        ),
        (
            "grpo_math_1B_megatron.yaml",
            ["policy.train_global_batch_size=0"],
            "train_global_batch_size",
        ),
        (
            "grpo_math_1B.yaml",
            ["policy.automodel_cfg.cpu_offload=true", "cluster.gpus_per_node=1"],
            "cpu_offload",
        ),
        (
            MEGATRON,
            [
                "cluster.num_nodes=3",
                "cluster.gpus_per_node=4",
                "policy.generation.colocated.resources.num_nodes=2",
                "policy.generation.colocated.resources.gpus_per_node=3",
                "policy.generation.vllm_cfg.tensor_parallel_size=2",
            ],
            "per node",
        ),
        (
            "grpo_math_1B_trtllm.yaml",
            [
                "cluster.num_nodes=2",
                "cluster.gpus_per_node=1",
                "policy.generation.trtllm_cfg.tensor_parallel_size=2",
            ],
            "cross-node",
        ),
        (MEGATRON, ["~policy.generation.vllm_cfg.precision"], "precision"),
        (MEGATRON, ["~policy.generation.vllm_cfg.enforce_eager"], "enforce_eager"),
        (
            MEGATRON,
            [
                "++policy.hf_config_overrides.rope_theta=500000",
                "++policy.generation.vllm_kwargs.hf_overrides.rope_theta=1000000",
            ],
            "rope_theta",
        ),
    ],
)
def test_reject_unusable_settings(tmp_path, recipe, overrides, expected_message):
    report = _run(tmp_path, recipe, *overrides, "--skip-tier2", expected=1)
    assert any(
        c["severity"] == "FAIL" and expected_message in c["message"]
        for c in report["checks"]
    )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            [
                "grpo.reward_shaping.enabled=true",
                "grpo.reward_shaping.max_response_length=128",
                "grpo.reward_shaping.overlong_buffer_length=128",
            ],
            "reward_shaping.max_response_length",
        ),
        (
            [
                "token_capture.enabled=true",
                "+env.should_use_nemo_gym=true",
                "+policy.generation.vllm_cfg.expose_http_server=true",
                "++token_capture.num_reassembler_workers=1024",
            ],
            "num_reassembler_workers",
        ),
        (["cluster.num_nodes=2", "++cluster.segment_size=2"], "segment_size"),
    ],
)
def test_advisory_setup_warnings(tmp_path, model, overrides, message):
    report = _run(
        tmp_path, MEGATRON, *overrides, "--model-config", model, "--gpu-type", "h100"
    )
    assert report["status"] == "WARN"
    assert any(
        c["severity"] == "WARN" and message in c["message"] for c in report["checks"]
    )


def test_interpolated_defaults_in_report(tmp_path, monkeypatch):
    child = tmp_path / "child.yaml"
    child.write_text("defaults: ${oc.env:DRY_RUN_PARENT}\n")
    monkeypatch.setenv("DRY_RUN_PARENT", str(ROOT / "examples/configs" / MEGATRON))
    report = _run(tmp_path, child, "--skip-tier2")
    assert [Path(p).name for p in report["defaults_chain"]] == [
        child.name,
        MEGATRON,
        "grpo_math_1B.yaml",
    ]


def test_outdated_backend_does_not_pass_parallelism(tmp_path):
    report = _run(
        tmp_path,
        MEGATRON,
        "--skip-tier2",
        "policy.megatron_cfg.enabled=false",
        "+policy.dtensor_cfg.enabled=true",
        expected=1,
    )
    assert any(
        c["category"] == "outdated_keys" and c["severity"] == "FAIL"
        for c in report["checks"]
    )
    assert not any(
        c["category"] == "policy_parallel" and c["severity"] == "PASS"
        for c in report["checks"]
    )


@pytest.mark.parametrize(
    ("recipe", "override", "error"),
    [
        (
            "recipes/llm/grpo-qwen2.5-math-1.5b-instruct-1n4g-megatron_generation-noncolocated-single-controller-async-lag4.yaml",
            "~policy.megatron_cfg.pipeline_model_parallel_size",
            "pipeline_model_parallel_size",
        ),
        (MEGATRON, "policy.generation.vllm_cfg.tensor_parallel_size=1e999", "infinity"),
    ],
)
def test_invalid_topology_still_writes_reports(tmp_path, recipe, override, error):
    report = _run(tmp_path, recipe, override, "--skip-tier2", expected=1)
    assert any(
        c["severity"] == "FAIL" and error in c["message"] for c in report["checks"]
    )


def test_ppo_skips_unused_policy_logprob_budget(tmp_path):
    report = _run(
        tmp_path,
        PPO,
        "--skip-tier2",
        "ppo.ppo_epochs=1",
        "loss_fn.force_on_policy_ratio=true",
        "~policy.sequence_packing.logprob_mb_tokens",
    )
    assert report["status"] == "WARN"


def test_classic_dynamic_rounding_is_capped_by_input_width(tmp_path):
    report = _run(
        tmp_path,
        "grpo_math_1B_megatron.yaml",
        *DYNAMIC,
        "policy.dynamic_batching.sequence_length_round=1024",
        "policy.dynamic_batching.train_mb_tokens=512",
        "--skip-tier2",
    )
    assert report["status"] == "WARN"


def test_negative_vision_width_rejected(tmp_path: Path, model: str) -> None:
    metadata = json.loads(Path(model).read_text())
    metadata["vision_config"] = {
        "depth": 24,
        "hidden_size": 1024,
        "intermediate_size": -4096,
    }
    Path(model).write_text(json.dumps(metadata))
    report = _run(tmp_path, MEGATRON, "--model-config", model, expected=1)
    assert any(
        c["severity"] == "FAIL" and "vision_config.intermediate_size" in c["message"]
        for c in report["checks"]
    )


@pytest.mark.parametrize(
    ("value_limit", "budget", "privileged", "required"),
    [
        (32768, 16384, False, 16384),
        (2048, 8192, False, 16384),
        (32768, 16641, True, 16704),
        (32768, 16704, True, 16704),
    ],
)
def test_critic_budget_uses_padded_rollout_length(
    tmp_path: Path, value_limit: int, budget: int, privileged: bool, required: int
) -> None:
    # The privileged prefix allows one token plus the template allowance.
    report = _run(
        tmp_path,
        PPO,
        "--skip-tier2",
        "policy.max_total_sequence_length=16384",
        f"value.max_total_sequence_length={value_limit}",
        "value.dynamic_batching.enabled=true",
        "value.dynamic_batching.sequence_length_round=64",
        f"value.dynamic_batching.train_mb_tokens={budget}",
        f"value.dynamic_batching.logprob_mb_tokens={budget}",
        f"value.privileged_value.enabled={str(privileged).lower()}",
        "value.privileged_value.max_total_tokens=1",
        expected=int(budget < required),
    )
    if budget < required:
        assert any(
            c["severity"] == "FAIL"
            and "value.dynamic_batching" in c["message"]
            and str(required) in c["message"]
            for c in report["checks"]
        )
    else:
        assert report["status"] == "WARN"


@pytest.mark.parametrize("budget", [32, 64])
def test_packing_budget_must_fit_one_aligned_row(tmp_path: Path, budget: int) -> None:
    report = _run(
        tmp_path,
        MEGATRON,
        "--skip-tier2",
        "policy.make_sequence_length_divisible_by=64",
        f"policy.sequence_packing.train_mb_tokens={budget}",
        expected=int(budget < 64),
    )
    if budget < 64:
        assert any(
            c["severity"] == "FAIL" and "must be at least 64" in c["message"]
            for c in report["checks"]
        )
    else:
        assert report["status"] == "WARN"


@pytest.mark.parametrize("ignore", [False, True])
def test_tp_accuracy_check_respects_launcher_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ignore: bool
) -> None:
    if ignore:
        monkeypatch.setenv("NRL_IGNORE_TP_ACCURACY_CHECK", "1")
    else:
        monkeypatch.delenv("NRL_IGNORE_TP_ACCURACY_CHECK", raising=False)
    report = _run(
        tmp_path,
        MEGATRON,
        "--skip-tier2",
        "cluster.gpus_per_node=8",
        "policy.generation.colocated.resources.gpus_per_node=4",
        "policy.megatron_cfg.tensor_model_parallel_size=4",
        "policy.logprob_batch_size=8",
        expected=int(not ignore),
    )
    assert any(
        c["severity"] == "FAIL" and "logprob_batch_size" in c["message"]
        for c in report["checks"]
    ) == (not ignore)
