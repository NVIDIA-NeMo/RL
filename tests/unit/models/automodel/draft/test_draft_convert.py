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
"""Export of a co-trained draft checkpoint (DCP) to Hugging Face safetensors."""

import json
import os
import shutil
import stat
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

# Skip entire module if nemo_automodel is not available
try:
    import nemo_automodel  # noqa: F401
except ImportError:
    pytest.skip("nemo_automodel not available", allow_module_level=True)

from huggingface_hub.utils import filter_repo_objects
from safetensors.torch import load_file, save_file

from nemo_rl.models.automodel.draft.checkpoint import (
    DSPARK_META_FILENAME,
    draft_checkpoint_dir,
    draft_meta_record,
    save_draft_checkpoint,
)

pytestmark = pytest.mark.automodel

EMBED_AND_HEAD = {"embed_tokens.weight", "lm_head.weight"}


def _tiny_dflash_model(draft_vocab_size=None):
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

    from nemo_rl.models.automodel.draft.draft_qwen3 import Qwen3DSparkModel

    config = Qwen3Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        vocab_size=128,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        attention_bias=False,
    )
    config._attn_implementation = "sdpa"
    config.block_size = 4
    config.sample_from_anchor = False
    config.mask_token_id = 127
    config.target_layer_ids = [-1, 0]
    config.num_anchors = 4
    config.markov_rank = 0
    config.enable_confidence_head = False
    config.draft_vocab_size = draft_vocab_size
    return Qwen3DSparkModel(config)


def _save_run(tmp_path: Path, draft_vocab_size=None) -> SimpleNamespace:
    """An original DFlash checkpoint without embed/head, and a trained copy saved as GRPO saves it."""
    torch.manual_seed(0)
    draft_model = _tiny_dflash_model(draft_vocab_size)
    original_dir = tmp_path / "original"
    original_dir.mkdir()
    save_file(
        {
            name: (t.to(torch.bfloat16) if t.is_floating_point() else t).contiguous()
            for name, t in draft_model.state_dict().items()
            if name not in EMBED_AND_HEAD
        },
        str(original_dir / "model.safetensors"),
    )
    draft_model.config.save_pretrained(original_dir)
    with torch.no_grad():
        for param in draft_model.parameters():
            param.add_(0.5)
    weights_path = tmp_path / "step_1" / "policy" / "weights"
    save_draft_checkpoint(
        draft_model,
        str(weights_path),
        meta=draft_meta_record(
            draft_model,
            str(original_dir),
            None,
            algo="dflash",
            train_embed_and_head=True,
        ),
    )
    return SimpleNamespace(
        weights_path=str(weights_path),
        original_dir=original_dir,
        state_dict={k: v.clone() for k, v in draft_model.state_dict().items()},
    )


def _convert(*args, **kwargs):
    from nemo_rl.models.automodel.draft.convert import convert_draft_dcp_to_hf

    return convert_draft_dcp_to_hf(*args, **kwargs)


def _assert_nothing_written(tmp_path: Path) -> None:
    assert sorted(p.name for p in tmp_path.iterdir()) == ["original", "step_1"]


@pytest.mark.parametrize("draft_vocab_size", [None, 30])
def test_export_round_trip_keeps_trained_values_in_the_original_dtypes(
    tmp_path, draft_vocab_size
):
    run = _save_run(tmp_path, draft_vocab_size)
    out = tmp_path / "hf"

    assert _convert(run.weights_path, str(out)) == str(out)

    assert sorted(p.name for p in out.iterdir()) == ["config.json", "model.safetensors"]
    assert (out / "config.json").read_bytes() == (
        run.original_dir / "config.json"
    ).read_bytes()
    original = load_file(str(run.original_dir / "model.safetensors"))
    exported = load_file(str(out / "model.safetensors"))
    assert set(exported) == set(original) | EMBED_AND_HEAD
    for name, tensor in exported.items():
        dtype = original[name].dtype if name in original else torch.bfloat16
        assert tensor.dtype == dtype, name
        assert torch.equal(tensor, run.state_dict[name].to(dtype)), name


@pytest.mark.parametrize("original_has_embed_and_head", [False, True])
def test_omit_embed_and_head_leaves_the_target_owned_tensors_out(
    tmp_path, original_has_embed_and_head
):
    run = _save_run(tmp_path)
    original_file = run.original_dir / "model.safetensors"
    body = load_file(str(original_file))
    if original_has_embed_and_head:
        embed_and_head = {
            n: run.state_dict[n].to(torch.bfloat16) for n in EMBED_AND_HEAD
        }
        save_file({**body, **embed_and_head}, str(original_file))
    out = tmp_path / "hf"

    _convert(run.weights_path, str(out), omit_embed_and_head=True)

    exported = load_file(str(out / "model.safetensors"))
    assert set(exported) == set(body)
    assert not {"embed_tokens", "lm_head"} & {
        part for name in exported for part in name.split(".")
    }


def test_omit_embed_and_head_is_refused_for_a_reduced_vocabulary(tmp_path):
    run = _save_run(tmp_path, draft_vocab_size=30)

    with pytest.raises(ValueError, match="d2t"):
        _convert(run.weights_path, str(tmp_path / "hf"), omit_embed_and_head=True)
    _assert_nothing_written(tmp_path)


@pytest.mark.parametrize(
    ("edit_original", "message"),
    [
        (
            lambda t: {**t, "layers.1.mlp.up_proj.weight": t["fc.weight"].clone()},
            "missing",
        ),
        (lambda t: {k: v for k, v in t.items() if k != "fc.weight"}, "unexpected"),
        (lambda t: {**t, "fc.weight": t["fc.weight"][:, :8].contiguous()}, "shape"),
    ],
)
def test_a_layout_that_differs_from_the_original_is_refused(
    tmp_path, edit_original, message
):
    run = _save_run(tmp_path)
    original_file = run.original_dir / "model.safetensors"
    save_file(edit_original(load_file(str(original_file))), str(original_file))

    with pytest.raises(ValueError, match=message):
        _convert(run.weights_path, str(tmp_path / "hf"))
    _assert_nothing_written(tmp_path)


def test_a_starting_checkpoint_dtype_without_a_torch_dtype_is_refused(tmp_path):
    run = _save_run(tmp_path)
    # A hand-written shard holding a dtype safetensors' torch loader does not support.
    header = json.dumps(
        {"scale": {"dtype": "F8_E8M0", "shape": [4], "data_offsets": [0, 4]}}
    ).encode()
    header += b" " * (-len(header) % 8)
    (run.original_dir / "scales.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header + bytes(4)
    )

    with pytest.raises(ValueError, match="F8_E8M0"):
        _convert(run.weights_path, str(tmp_path / "hf"))
    _assert_nothing_written(tmp_path)


def test_an_existing_output_is_never_overwritten(tmp_path):
    run = _save_run(tmp_path)
    out = tmp_path / "hf"
    out.mkdir()
    (out / "keep").write_text("x")

    with pytest.raises(FileExistsError):
        _convert(run.weights_path, str(out))
    assert [p.name for p in out.iterdir()] == ["keep"]


def test_a_hub_repo_id_recorded_by_the_run_is_downloaded(tmp_path, monkeypatch):
    """Shipped recipes record a Hub repo id as policy.draft.model_name."""
    from nemo_rl.models.automodel.draft import convert

    run = _save_run(tmp_path)
    meta_path = Path(draft_checkpoint_dir(run.weights_path)) / DSPARK_META_FILENAME
    meta_path.write_text(
        json.dumps({**json.loads(meta_path.read_text()), "model_name": "org/drafter"})
    )
    snapshot = tmp_path / "snapshot"

    def fake_snapshot_download(repo_id, *, allow_patterns):
        # Same file filter as huggingface_hub.snapshot_download.
        assert repo_id == "org/drafter"
        snapshot.mkdir()
        names = [p.name for p in run.original_dir.iterdir()]
        for name in filter_repo_objects(names, allow_patterns=allow_patterns):
            shutil.copy(run.original_dir / name, snapshot)
        return str(snapshot)

    monkeypatch.setattr(convert, "snapshot_download", fake_snapshot_download)
    out = tmp_path / "hf"

    _convert(run.weights_path, str(out))

    assert sorted(p.name for p in out.iterdir()) == ["config.json", "model.safetensors"]


def test_a_file_that_does_not_read_back_is_refused(tmp_path, monkeypatch):
    from nemo_rl.models.automodel.draft import convert

    run = _save_run(tmp_path)
    real_save_file = convert.save_file

    def save_file_with_a_flipped_tensor(tensors, path, metadata=None):
        tensors = {**tensors, "fc.weight": -tensors["fc.weight"]}
        real_save_file(tensors, path, metadata=metadata)

    monkeypatch.setattr(convert, "save_file", save_file_with_a_flipped_tensor)

    with pytest.raises(RuntimeError, match="read back"):
        _convert(run.weights_path, str(tmp_path / "hf"))
    _assert_nothing_written(tmp_path)


class _Eagle3Layout(nn.Module):
    """The eagle3 drafter's module layout: the body under ``model.``, the head on top."""

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(8, 4)
        self.model.fc = nn.Linear(12, 4, bias=False)
        self.model.layers = nn.ModuleList([nn.Module()])
        self.model.layers[0].hidden_norm = nn.LayerNorm(4, bias=False)
        self.lm_head = nn.Linear(4, 8, bias=False)


# speculators checkpoints name the one decoder layer layers.0., SpecForge ones midlayer.
@pytest.mark.parametrize("layer_prefix", ["layers.0.", "midlayer."])
def test_eagle3_body_names_lose_the_model_prefix(tmp_path, layer_prefix):
    draft_model = _Eagle3Layout()
    original_dir = tmp_path / "original"
    original_dir.mkdir()
    save_file(
        {
            "fc.weight": torch.zeros(4, 12, dtype=torch.bfloat16),
            f"{layer_prefix}hidden_norm.weight": torch.zeros(4, dtype=torch.bfloat16),
            "lm_head.weight": torch.zeros(8, 4, dtype=torch.bfloat16),
        },
        str(original_dir / "model.safetensors"),
    )
    (original_dir / "config.json").write_text("{}")
    weights_path = tmp_path / "step_1" / "policy" / "weights"
    save_draft_checkpoint(
        draft_model,
        str(weights_path),
        meta={"algo": "eagle3", "model_name": str(original_dir)},
    )

    _convert(str(weights_path), str(tmp_path / "hf"))

    exported = load_file(str(tmp_path / "hf" / "model.safetensors"))
    assert set(exported) == {
        "embed_tokens.weight",
        "fc.weight",
        "layers.0.hidden_norm.weight",
        "lm_head.weight",
    }
    assert torch.equal(
        exported["fc.weight"], draft_model.model.fc.weight.detach().to(torch.bfloat16)
    )


@pytest.mark.parametrize("umask", [0o022, 0o002, 0o077])
def test_the_export_gets_the_modes_os_makedirs_and_open_give(tmp_path, umask):
    run = _save_run(tmp_path)
    # A private starting config.json must not make the exported one private.
    os.chmod(run.original_dir / "config.json", 0o600)
    old_umask = os.umask(umask)
    try:
        _convert(run.weights_path, str(tmp_path / "hf"))
        os.makedirs(tmp_path / "plain_dir")
        (tmp_path / "plain_file").write_text("x")
    finally:
        os.umask(old_umask)

    def mode(path):
        return stat.S_IMODE(os.stat(path).st_mode)

    assert mode(tmp_path / "hf") == mode(tmp_path / "plain_dir")
    assert mode(tmp_path / "hf" / "model.safetensors") == mode(tmp_path / "plain_file")
    assert mode(tmp_path / "hf" / "config.json") == mode(tmp_path / "plain_file")


def test_cli_passes_draft_model_name_and_omit_embed_and_head(tmp_path, monkeypatch):
    """--draft-model-name finds a starting checkpoint that moved after the run."""
    from examples.converters import convert_draft_dcp_to_hf as cli

    run = _save_run(tmp_path)
    moved = tmp_path / "moved"
    run.original_dir.rename(moved)
    out = tmp_path / "hf"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "convert_draft_dcp_to_hf.py",
            "--dcp-ckpt-path",
            run.weights_path,
            "--hf-ckpt-path",
            str(out),
            "--draft-model-name",
            str(moved),
            "--omit-embed-and-head",
        ],
    )

    cli.main()

    exported = load_file(str(out / "model.safetensors"))
    assert set(exported) == set(load_file(str(moved / "model.safetensors")))
