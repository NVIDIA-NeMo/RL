# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU wiring tests; GPU checkpoint loading is covered by Megatron worker tests.

Execute the actual small worker/setup AST blocks without importing CUDA/Ray or
Megatron. These tests do not claim to deserialize a real distributed checkpoint.
"""

import ast
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[4]
WORKER = ROOT / "nemo_rl/models/value/workers/megatron_value_worker.py"


def _execute(node: ast.AST, namespace: dict) -> None:
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(WORKER), "exec"), namespace)


@pytest.mark.parametrize("donor", [None, "", "/critic/step_340/value/weights"])
def test_backbone_overrides_pretrained_source_only(donor):
    tree = ast.parse(WORKER.read_text())
    blocks = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "config.get('backbone_checkpoint')"
    ]
    assert len(blocks) == 1
    ns = {
        "config": {"backbone_checkpoint": donor},
        "pretrained_path": "/base/converted",
        "weights_path": "/resume/value/weights",
        "optimizer_path": "/resume/value/optimizer",
    }
    _execute(blocks[0], ns)
    assert ns["pretrained_path"] == (donor or "/base/converted")
    assert ns["weights_path"] == "/resume/value/weights"
    assert ns["optimizer_path"] == "/resume/value/optimizer"


def test_finetune_hides_head_and_restores_it_even_after_error():
    class Chunk:
        def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
            return {
                prefix + "decoder.weight": "backbone",
                prefix + "output_layer.weight": "new-head",
                prefix + "output_layer.bias": "new-prior",
            }

    tree = ast.parse(WORKER.read_text())
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_install_value_head_load_skip"
    )
    ns = {"GPTModel": Chunk, "contextmanager": contextmanager, "Optional": Optional}
    _execute(fn, ns)
    chunk = Chunk()
    ns[fn.name](chunk)
    with pytest.raises(RuntimeError):
        with chunk.hide_loss_modules():
            assert chunk.sharded_state_dict(prefix="model.") == {
                "model.decoder.weight": "backbone"
            }
            raise RuntimeError("loader failure")
    assert chunk.sharded_state_dict()["output_layer.weight"] == "new-head"
    assert chunk.sharded_state_dict()["output_layer.bias"] == "new-prior"


def test_full_resume_and_donor_use_separate_checkpoint_fields():
    path = ROOT / "nemo_rl/models/megatron/setup.py"
    tree = ast.parse(path.read_text())
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_create_checkpoint_config"
    )
    # Strip annotations to avoid loading training-only type dependencies.
    fn.returns = None
    for arg in fn.args.args:
        arg.annotation = None
    ns = {"CheckpointConfig": lambda **kwargs: SimpleNamespace(**kwargs)}
    _execute(fn, ns)
    cfg = ns[fn.name]("/donor", "/resume", "/optimizer")
    assert cfg.pretrained_checkpoint == "/donor"
    assert cfg.load == "/resume" and cfg.load_optim
    fresh = ns[fn.name]("/donor", None, None)
    assert fresh.load is None and not fresh.load_optim


def test_jbb_recipe_pins_actual_head_and_pretrain_settings():
    recipe = yaml.safe_load(
        (ROOT / "examples/hlgauss_ppo_sc/critic_pretrain_jbb.yaml").read_text()
    )
    assert recipe["value"]["backbone_checkpoint"] == "???"
    assert recipe["ppo"]["warm_start_value_checkpoint"] is None
    assert recipe["value"]["head"] == {"prior_success": 0.5, "weight_init_scale": 0.1}
    assert recipe["policy"]["train_global_batch_size"] == 1024
    assert recipe["critic_pretrain"]["heldout_responses_per_group"] == 8
    assert recipe["critic_pretrain"]["heldout_response_donor_groups_per_step"] == 4
    assert recipe["critic_pretrain"]["train_scoring"] == "always"


@pytest.mark.parametrize("converted", [False, True])
def test_driver_rejects_legacy_bank_and_dispatches_offline(tmp_path, converted):
    donor = tmp_path / "donor"
    donor.mkdir()
    bank = tmp_path / "bank"
    bank.mkdir()
    if converted:
        (bank / "bank_meta.json").write_text("{}")
    fake_uv = tmp_path / "uv"
    fake_uv.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    fake_uv.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "MODEL_PATH": "/test/nano4329",
        "CRITIC_BACKBONE_CHECKPOINT": str(donor),
        "CRITIC_BANK_DIR": str(bank),
        "CRITIC_HELDOUT_BANK_DIR": str(bank),
        "ENV_FILE": "",
    }
    for key in ("OPENSANDBOX_DOMAIN", "OPENSANDBOX_API_KEY", "TRAIN_DATA_PATH"):
        env.pop(key, None)
    result = subprocess.run(
        [
            "bash",
            str(ROOT / "examples/hlgauss_ppo_sc/run.sh"),
            "critic_pretrain_jbb.yaml",
            "cluster.num_nodes=16",
        ],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    if not converted:
        assert result.returncode != 0
        assert "adapt legacy shards first" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        assert "examples/run_critic_pretrain_single_controller.py" in result.stdout
        assert f"value.backbone_checkpoint={donor}" in result.stdout
        assert "cluster.num_nodes=16" in result.stdout
