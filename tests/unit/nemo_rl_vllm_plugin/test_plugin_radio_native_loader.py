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

"""Run the fixed vLLM RADIO loader on legacy, native and hybrid names."""

import pytest
import torch
from nemo_rl_vllm_plugin import models
from nemo_rl_vllm_plugin.patching import rewrite, rewritten_source

pytestmark = pytest.mark.vllm

_RADIO = f"{models.MODELS}.radio"


@pytest.mark.parametrize("native_first", [False, True])
def test_native_names_and_layerscale_rewrites_stack(vllm_module_copy, native_first):
    """Both RADIO fixes edit RadioModel.load_weights; each lands in either order."""
    radio_model = vllm_module_copy(_RADIO).RadioModel
    fixes = [models.RADIO_LAYERSCALE_EDITS, models.RADIO_NATIVE_NAME_EDITS]
    if native_first:
        fixes.reverse()
    for edits in fixes:
        assert rewrite(radio_model, "load_weights", edits)
    rewritten = radio_model.load_weights
    source = rewritten_source(rewritten)
    for edits in fixes:
        for _, new in edits:
            assert new in source
        assert not rewrite(radio_model, "load_weights", edits)
    assert radio_model.load_weights is rewritten


class _QKVParam(torch.nn.Parameter):
    """Fused qkv parameter with a shard-aware loader like QKVParallelLinear."""

    def __new__(cls, hidden: int):
        return super().__new__(
            cls, torch.zeros(3 * hidden, hidden), requires_grad=False
        )

    def weight_loader(self, param, weight, shard_id=None):
        hidden = param.shape[1]
        if shard_id is None:
            param.data.copy_(weight)
            return
        offset = {"q": 0, "k": 1, "v": 2}[shard_id] * hidden
        param.data[offset : offset + hidden].copy_(weight)


@pytest.fixture
def radio_model(vllm_module_copy):
    """A stand-in RADIO model loaded through RadioModel.load_weights with both fixes."""
    radio_model_cls = vllm_module_copy(_RADIO).RadioModel
    # The order the plugin applies them in.
    rewrite(radio_model_cls, "load_weights", models.RADIO_LAYERSCALE_EDITS)
    rewrite(radio_model_cls, "load_weights", models.RADIO_NATIVE_NAME_EDITS)
    hidden = 4
    params = {
        "model.patch_generator.embedder.weight": torch.nn.Parameter(
            torch.zeros(hidden, 3)
        ),
        "model.patch_generator.pos_embed": torch.nn.Parameter(
            torch.zeros(1, 2, hidden)
        ),
        "model.patch_generator.cls_token.token": torch.nn.Parameter(
            torch.zeros(1, 1, hidden)
        ),
        "model.encoder.layers.0.attn.qkv.weight": _QKVParam(hidden),
        "model.encoder.layers.0.attn.proj.weight": torch.nn.Parameter(
            torch.zeros(hidden, hidden)
        ),
        "model.encoder.layers.0.norm1.weight": torch.nn.Parameter(torch.zeros(hidden)),
        "model.encoder.layers.0.ls1": torch.nn.Parameter(torch.zeros(hidden)),
        "model.encoder.layers.0.ls2": torch.nn.Parameter(torch.zeros(hidden)),
    }

    class Model:
        config = type("Config", (), {"initializer_factor": 1.0})()

        def named_parameters(self):
            return params.items()

    model = Model()
    return (
        model,
        params,
        lambda weights: radio_model_cls.load_weights(model, weights),
        hidden,
    )


def _assert_loaded(loaded: set[str], expected: set[str]) -> None:
    """Check the keys this loader call wrote.

    The LayerScale fix also fills every ``ls1``/``ls2`` the call did not load and
    adds it to ``loaded_params``; allow those.
    """
    assert expected <= loaded
    assert all(name.endswith((".ls1", ".ls2")) for name in loaded - expected)


def test_legacy_names_still_load_through_the_stock_path(radio_model):
    _, params, load, hidden = radio_model
    fused = torch.arange(3 * hidden * hidden, dtype=torch.float32).reshape(
        3 * hidden, hidden
    )
    loaded = load(
        [
            ("radio_model.model.blocks.0.attn.qkv.weight", fused),
            ("radio_model.model.patch_generator.pos_embed", torch.ones(1, 2, hidden)),
            ("radio_model.input_conditioner.norm_mean", torch.ones(3)),
            ("radio_model.summary_idxs", torch.zeros(1)),
            ("language_model.ignored", torch.ones(1)),
        ]
    )
    assert torch.equal(params["model.encoder.layers.0.attn.qkv.weight"], fused)
    assert torch.equal(
        params["model.patch_generator.pos_embed"], torch.ones(1, 2, hidden)
    )
    _assert_loaded(
        loaded,
        {
            "model.encoder.layers.0.attn.qkv.weight",
            "model.patch_generator.pos_embed",
        },
    )


def test_native_names_write_qkv_shards_and_layer_scale(radio_model):
    """Automodel main streams transformers-native RadioModel names at refit."""
    _, params, load, hidden = radio_model
    q = torch.full((hidden, hidden), 1.0)
    k = torch.full((hidden, hidden), 2.0)
    v = torch.full((hidden, hidden), 3.0)
    loaded = load(
        [
            ("encoder.layer.0.attention.attention.query.weight", q),
            ("encoder.layer.0.attention.attention.key.weight", k),
            ("encoder.layer.0.attention.attention.value.weight", v),
            (
                "encoder.layer.0.attention.output.dense.weight",
                torch.full((hidden, hidden), 4.0),
            ),
            ("encoder.layer.0.norm1.weight", torch.full((hidden,), 5.0)),
            ("encoder.layer.0.layer_scale1.lambda1", torch.full((hidden,), 6.0)),
            ("embeddings.patch_projection.weight", torch.full((hidden, 3), 7.0)),
            ("embeddings.cls_register_token", torch.full((1, 1, hidden), 8.0)),
            ("summary_idxs", torch.zeros(1)),
            ("encoder.layer.0.unknown.weight", torch.ones(1)),
        ]
    )
    assert torch.equal(
        params["model.encoder.layers.0.attn.qkv.weight"], torch.cat([q, k, v])
    )
    assert torch.equal(
        params["model.encoder.layers.0.attn.proj.weight"],
        torch.full((hidden, hidden), 4.0),
    )
    assert torch.equal(
        params["model.encoder.layers.0.norm1.weight"], torch.full((hidden,), 5.0)
    )
    assert torch.equal(params["model.encoder.layers.0.ls1"], torch.full((hidden,), 6.0))
    assert torch.equal(
        params["model.patch_generator.embedder.weight"], torch.full((hidden, 3), 7.0)
    )
    assert torch.equal(
        params["model.patch_generator.cls_token.token"], torch.full((1, 1, hidden), 8.0)
    )
    assert "model.encoder.layers.0.unknown.weight" not in loaded
    _assert_loaded(
        loaded,
        {
            "model.encoder.layers.0.attn.qkv.weight",
            "model.encoder.layers.0.attn.proj.weight",
            "model.encoder.layers.0.norm1.weight",
            "model.encoder.layers.0.ls1",
            "model.patch_generator.embedder.weight",
            "model.patch_generator.cls_token.token",
        },
    )


def test_hybrid_names_from_automodel_r060_write_qkv_shards(radio_model):
    """Automodel r0.6.0 renames native keys per tensor under the legacy block prefix."""
    _, params, load, hidden = radio_model
    q = torch.full((hidden, hidden), 1.0)
    k = torch.full((hidden, hidden), 2.0)
    v = torch.full((hidden, hidden), 3.0)
    loaded = load(
        [
            ("radio_model.model.blocks.0.attention.attention.query.weight", q),
            ("radio_model.model.blocks.0.attention.attention.key.weight", k),
            ("radio_model.model.blocks.0.attention.attention.value.weight", v),
            (
                "radio_model.model.blocks.0.attn.proj.weight",
                torch.full((hidden, hidden), 4.0),
            ),
            (
                "radio_model.model.blocks.0.layer_scale2.lambda1",
                torch.full((hidden,), 9.0),
            ),
        ]
    )
    assert torch.equal(
        params["model.encoder.layers.0.attn.qkv.weight"], torch.cat([q, k, v])
    )
    assert torch.equal(
        params["model.encoder.layers.0.attn.proj.weight"],
        torch.full((hidden, hidden), 4.0),
    )
    assert torch.equal(params["model.encoder.layers.0.ls2"], torch.full((hidden,), 9.0))
    _assert_loaded(
        loaded,
        {
            "model.encoder.layers.0.attn.qkv.weight",
            "model.encoder.layers.0.attn.proj.weight",
            "model.encoder.layers.0.ls2",
        },
    )
