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
"""A NaN DFlash2/LiLiCorr draft step must degrade to a one-hot proposal."""

import logging
from pathlib import Path

import pytest

from nemo_rl.models.generation.vllm import patches

_REL = "v1/worker/gpu/spec_decode/dflash2/speculator.py"


def _source(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "speculator.py"
    path.write_text("import torch\n\n\ndef _generate_draft(self):\n" + body)
    return path


def test_patch_is_idempotent(tmp_path, monkeypatch):
    path = _source(tmp_path, patches._DFLASH2_SCORES_OLD)
    monkeypatch.setattr(patches, "_get_vllm_file", lambda _rel: str(path))
    patches._patch_vllm_dflash2_nonfinite_draft_fallback(logging.getLogger("test"))
    once = path.read_text()
    assert patches._DFLASH2_SCORES_NEW in once
    patches._patch_vllm_dflash2_nonfinite_draft_fallback(logging.getLogger("test"))
    assert path.read_text() == once


def test_patch_refuses_an_unknown_layout(tmp_path, monkeypatch):
    path = _source(tmp_path, "    pass\n")
    monkeypatch.setattr(patches, "_get_vllm_file", lambda _rel: str(path))
    with pytest.raises(RuntimeError, match="NaN-draft patch"):
        patches._patch_vllm_dflash2_nonfinite_draft_fallback(logging.getLogger("t"))


def test_patch_skips_vllm_without_dflash2(monkeypatch):
    def missing(_rel):
        raise RuntimeError("not found")

    monkeypatch.setattr(patches, "_get_vllm_file", missing)
    # Only a vLLM older than the drafters may lack the file; newer ones raise.
    monkeypatch.setattr(patches.importlib.metadata, "version", lambda _pkg: "0.30.0")
    patches._patch_vllm_dflash2_nonfinite_draft_fallback(logging.getLogger("test"))


def test_patched_scores_replace_only_nonfinite_steps():
    torch = pytest.importorskip("torch")
    scores = torch.randn(2, 3, 4, 4)
    scores[1, 2, 0, 1] = float("nan")
    expected = scores.clone()
    namespace = {"torch": torch}
    body = patches._DFLASH2_SCORES_NEW.split("\n", 1)[1]  # drop the scorer call
    # Run the injected source on a toy tensor.
    exec("def f(scores):\n" + body + "        return scores\n", namespace)  # noqa: S102
    out = namespace["f"](scores)
    assert torch.equal(out[0], expected[0])
    assert torch.equal(out[1, :2], expected[1, :2])
    assert torch.equal(out[1, 2, :, 0], torch.zeros(4))
    assert torch.isinf(out[1, 2, :, 1:]).all()


@pytest.mark.vllm
def test_patch_applies_to_installed_vllm(tmp_path, monkeypatch):
    try:
        source = Path(patches._get_vllm_file(_REL))
    except RuntimeError:
        pytest.skip("installed vLLM has no DFlash2 speculator")
    copy = tmp_path / "speculator.py"
    copy.write_text(source.read_text())
    monkeypatch.setattr(patches, "_get_vllm_file", lambda _rel: str(copy))
    patches._patch_vllm_dflash2_nonfinite_draft_fallback(logging.getLogger("test"))
    compile(copy.read_text(), str(copy), "exec")
    assert patches._DFLASH2_SCORES_NEW in copy.read_text()
