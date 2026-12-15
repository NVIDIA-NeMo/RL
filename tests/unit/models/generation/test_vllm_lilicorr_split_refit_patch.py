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
"""A LiLiCorr drafter must accept a refit split across load_weights calls."""

import logging
from pathlib import Path

import pytest

from nemo_rl.models.generation.vllm import patches


def _source_with(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "lilicorr.py"
    path.write_text(
        "class LiLiCorrHead:\n    def __init__(self):\n"
        + patches._LILICORR_INIT_OLD
        + patches._LILICORR_MATERIALIZE_OLD
        + "        pass\n\n    def load_weights(self):\n"
        + body
    )
    return path


def test_patch_gates_coverage_check_and_is_idempotent(tmp_path, monkeypatch):
    path = _source_with(tmp_path, patches._LILICORR_COVERAGE_OLD)
    monkeypatch.setattr(patches, "_get_vllm_file", lambda _rel: str(path))
    logger = logging.getLogger("test")
    patches._patch_vllm_lilicorr_split_refit(logger)
    once = path.read_text()
    assert patches._LILICORR_COVERAGE_NEW in once
    assert "if missing and _nrl_coverage_check_enabled():" in once
    assert "_nrl_build_inference_buffers" in once  # in-place refill wrapper
    assert "self.materialize_inference_buffers(" in once  # built at construction
    patches._patch_vllm_lilicorr_split_refit(logger)
    assert path.read_text() == once


def test_patch_refuses_an_unknown_layout(tmp_path, monkeypatch):
    path = _source_with(tmp_path, "        pass\n")
    monkeypatch.setattr(patches, "_get_vllm_file", lambda _rel: str(path))
    with pytest.raises(RuntimeError, match="LiLiCorr refit patch"):
        patches._patch_vllm_lilicorr_split_refit(logging.getLogger("test"))


def test_patch_skips_vllm_without_lilicorr(monkeypatch):
    def missing(_rel):
        raise RuntimeError("not found")

    monkeypatch.setattr(patches, "_get_vllm_file", missing)
    # Only a vLLM older than the drafters may lack the file; newer ones raise.
    monkeypatch.setattr(patches.importlib.metadata, "version", lambda _pkg: "0.30.0")
    patches._patch_vllm_lilicorr_split_refit(logging.getLogger("test"))


@pytest.mark.vllm
def test_patch_applies_to_installed_vllm_lilicorr(tmp_path, monkeypatch):
    try:
        source = Path(patches._get_vllm_file("model_executor/models/lilicorr.py"))
    except RuntimeError:
        pytest.skip("installed vLLM has no LiLiCorr drafter (< 0.31)")
    copy = tmp_path / "lilicorr.py"
    copy.write_text(source.read_text())
    monkeypatch.setattr(patches, "_get_vllm_file", lambda _rel: str(copy))
    patches._patch_vllm_lilicorr_split_refit(logging.getLogger("test"))
    compile(copy.read_text(), str(copy), "exec")
    assert patches._LILICORR_COVERAGE_NEW in copy.read_text()


@pytest.mark.vllm
def test_patched_refill_keeps_buffer_storage(tmp_path, monkeypatch):
    """A rebuild must refill the first inference buffers, not bind new ones.

    Captured CUDA graphs keep reading the first buffers' storage, so a rebind
    after a refit leaves them scoring with stale (later freed) memory.
    """
    import ast

    torch = pytest.importorskip("torch")
    try:
        source = Path(patches._get_vllm_file("model_executor/models/lilicorr.py"))
    except RuntimeError:
        pytest.skip("installed vLLM has no LiLiCorr drafter (< 0.31)")
    copy = tmp_path / "lilicorr.py"
    copy.write_text(source.read_text())
    monkeypatch.setattr(patches, "_get_vllm_file", lambda _rel: str(copy))
    patches._patch_vllm_lilicorr_split_refit(logging.getLogger("test"))

    # Run the patched methods on a small CPU stand-in for vLLM's LiLiCorrHead.
    names = {
        "materialize_inference_buffers",
        "_nrl_build_inference_buffers",
        "_build_attention_bias",
    }
    head_cls = next(
        node
        for node in ast.parse(copy.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "LiLiCorrHead"
    )
    methods = ast.Module(
        body=[
            node
            for node in head_cls.body
            if isinstance(node, ast.FunctionDef) and node.name in names
        ],
        type_ignores=[],
    )
    namespace = {"torch": torch}
    exec(compile(methods, str(copy), "exec"), namespace)  # noqa: S102

    class Head(torch.nn.Module):
        def __init__(self, hidden=8, topk=2, block_size=4, heads=2, factor_dim=4):
            super().__init__()
            self.candidate_topk = topk
            self.block_size = block_size
            self.num_candidate_slots = block_size - 1
            self.hidden_size = hidden
            self.relative_slot_bias = torch.nn.Parameter(
                torch.zeros(heads, 2 * block_size - 1)
            )
            self.same_slot_bias = torch.nn.Parameter(torch.zeros(heads))
            self.out_head = torch.nn.Linear(hidden, factor_dim)
            self.in_head = torch.nn.Linear(hidden, factor_dim)
            self.factor_input_proj = torch.nn.Linear(3 * hidden, hidden)

    for name in names:
        setattr(Head, name, namespace[name])

    head = Head()
    cpu = torch.device("cpu")
    head.materialize_inference_buffers(cpu, torch.float32)  # construction build
    first = {
        name: getattr(head, name)
        for name in ("_attn_bias", "_fused_edge_weight", "_fused_edge_bias")
    }
    first_splits = head._factor_input_splits
    with torch.no_grad():
        head.out_head.weight.fill_(3.0)
        head.relative_slot_bias.fill_(1.5)
        head.factor_input_proj.weight.fill_(2.0)
    head.materialize_inference_buffers(cpu, torch.float32)  # a refit's rebuild

    for name, tensor in first.items():
        assert getattr(head, name) is tensor, name
    assert all(new is old for new, old in zip(head._factor_input_splits, first_splits))
    assert torch.all(head._fused_edge_weight[: head.out_head.out_features] == 3.0)
    assert torch.all(head._attn_bias == 1.5)
    assert all(torch.all(split == 2.0) for split in head._factor_input_splits)
