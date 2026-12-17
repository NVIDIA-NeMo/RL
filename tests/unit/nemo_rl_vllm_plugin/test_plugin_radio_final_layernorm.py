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

"""Run the fixed vLLM Nemotron VL model methods with CPU tensors and small towers."""

import ast
import json
import textwrap
from types import SimpleNamespace

import pytest
import torch
from nemo_rl_vllm_plugin import models
from nemo_rl_vllm_plugin.patching import rewrite, rewritten_source
from nemo_rl_vllm_plugin.versions import installed_vllm
from packaging.specifiers import SpecifierSet
from packaging.version import Version
from torch import nn

pytestmark = pytest.mark.vllm

_RADIO = f"{models.MODELS}.radio"
_NANO_VL = f"{models.MODELS}.nano_nemotron_vl"


def _on_vllm_0_33() -> bool:
    return SpecifierSet(">=0.33,<0.34").contains(
        Version(installed_vllm()), prereleases=True
    )


def _apply_nano_vl_fixes(model_cls) -> None:
    """Apply the plugin's NemotronH_Nano_VL_V2 fixes for this vLLM, in the plugin's order.

    vLLM 0.35 routes native RADIO names itself, so only 0.33 gets that fix.
    """
    if _on_vllm_0_33():
        rewrite(model_cls, "load_weights", models.NANO_VL_NATIVE_NAME_EDITS)
    model_cls._apply_vision_final_layernorm = models._apply_vision_final_layernorm
    for method, edits in models.NANO_VL_FINAL_LAYERNORM_EDITS.items():
        rewrite(model_cls, method, edits)
    rewrite(model_cls, "load_weights", models.NANO_VL_PROJECTOR_EDITS)


def _final_norm_initialization(model_cls) -> ast.Module:
    """The fixed constructor's lines that build the final LayerNorm, up to ``mlp1``."""
    constructor = ast.parse(textwrap.dedent(rewritten_source(model_cls.__init__)))
    tower = next(
        node
        for node in constructor.body[0].body
        if isinstance(node, ast.With)
        and any(
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Attribute)
            and stmt.target.attr == "vision_final_layernorm"
            for stmt in node.body
        )
    )
    start = next(
        i
        for i, node in enumerate(tower.body)
        if isinstance(node, ast.AnnAssign)
        and node.target.attr == "vision_final_layernorm"
    )
    end = next(
        i
        for i, node in enumerate(tower.body)
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "mlp1"
    )
    return ast.Module(body=tower.body[start:end], type_ignores=[])


@pytest.fixture
def patched_model(vllm_module_copy):
    """A NemotronH_Nano_VL_V2 with the fixes, built without its heavy constructor."""
    model_cls = vllm_module_copy(_NANO_VL).NemotronH_Nano_VL_V2
    _apply_nano_vl_fixes(model_cls)
    model = model_cls.__new__(model_cls)
    nn.Module.__init__(model)
    initialization = compile(
        _final_norm_initialization(model_cls), "<NemotronH_Nano_VL_V2.__init__>", "exec"
    )

    def initialize(mtp_layers):
        exec(
            initialization,
            dict(
                self=model,
                nn=nn,
                vit_hidden_size=4,
                config=SimpleNamespace(
                    text_config=SimpleNamespace(num_nextn_predict_layers=mtp_layers)
                ),
                vision_config=SimpleNamespace(layer_norm_eps=1e-6),
            ),
        )

    initialize(1)
    model.initialize_final_norm = initialize
    model.model_config = SimpleNamespace(
        multimodal_config=SimpleNamespace(get_limit_per_prompt=lambda modality: 1)
    )
    model.language_model = SimpleNamespace(
        load_weights=lambda weights: next(iter(weights), None)
    )
    model.mlp1 = nn.Identity()
    model.vision_model = SimpleNamespace(load_weights=lambda weights: None)
    model.sound_encoder = None
    return model


@pytest.mark.parametrize(
    "prefix", ["vision_final_layernorm.", "vision_projector.vision_final_layernorm."]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_final_norm_load_forward_and_refit(patched_model, prefix, dtype):
    model = patched_model
    inputs = torch.tensor([[[1.0, 2.0, 4.0, 8.0], [2.0, 3.0, 5.0, 9.0]]], dtype=dtype)
    assert model._apply_vision_final_layernorm(inputs) is inputs
    for scale in (1.0, 2.0):
        weight = torch.tensor([1.0, 1.5, 2.0, 2.5], dtype=torch.bfloat16) * scale
        bias = torch.tensor([-0.5, 0.0, 0.5, 1.0], dtype=torch.bfloat16) * scale
        model.load_weights([(prefix + "weight", weight), (prefix + "bias", bias)])
        expected = torch.nn.functional.layer_norm(
            inputs.float(), (4,), weight.float(), bias.float(), 1e-6
        ).to(dtype)
        torch.testing.assert_close(
            model._apply_vision_final_layernorm(inputs), expected, rtol=0, atol=0
        )
        assert model.vision_final_layernorm.weight.dtype == torch.float32
    assert "vision_final_layernorm" in model.get_mm_mapping().connector


def test_final_norm_waits_for_both_parameters(patched_model):
    model = patched_model
    model.load_weights([("vision_final_layernorm.weight", torch.ones(4))])
    assert not model._vision_final_layernorm_enabled
    model.load_weights(
        [("vision_projector.vision_final_layernorm.bias", torch.zeros(4))]
    )
    assert model._vision_final_layernorm_enabled


def test_final_norm_refit_clones_reused_stream_buffers(patched_model):
    model = patched_model

    def stream():
        buffer = torch.full((4,), 2.0)
        yield "vision_final_layernorm.weight", buffer
        buffer.fill_(3.0)
        yield "vision_final_layernorm.bias", buffer
        buffer.fill_(99.0)

    model.load_weights(stream())
    assert torch.equal(model.vision_final_layernorm.weight, torch.full((4,), 2.0))
    assert torch.equal(model.vision_final_layernorm.bias, torch.full((4,), 3.0))


@pytest.mark.parametrize("frames", [None, 1])
def test_final_norm_applied_before_projection_in_both_paths(patched_model, frames):
    model = patched_model
    features = torch.tensor(
        [[[1.0, 2.0, 4.0, 8.0], [2.0, 3.0, 5.0, 9.0]]], dtype=torch.bfloat16
    )
    weight = torch.tensor([0.5, 2.0, 3.0, 1.5])
    bias = torch.tensor([1.0, -2.0, 0.25, 4.0])
    model.load_weights(
        [
            ("vision_final_layernorm.weight", weight),
            ("vision_final_layernorm.bias", bias),
        ]
    )
    model.mlp1 = nn.Linear(4, 4, dtype=torch.bfloat16)
    with torch.no_grad():
        model.mlp1.weight.copy_(
            torch.tensor([[1, 2, -1, 0], [-2, 1, 3, 1], [0, -1, 2, 4], [3, 0, -2, 1]])
        )
        model.mlp1.bias.copy_(torch.tensor([1.0, -0.5, 2.0, -1.0]))
    model.vision_model = lambda pixels, **kwargs: (None, features)
    # No on-device input normalization: the pixels pass through unchanged.
    model.input_norm = None
    model.patch_size = model.video_temporal_patch_size = 1
    model.downsample_ratio = 1
    model.pixel_shuffle = lambda features, **kwargs: features
    model.pixel_shuffle_dynamic_res = lambda features, **kwargs: features
    pixels = torch.zeros(1, 3, 1, 2)
    normalized = nn.functional.layer_norm(features.float(), (4,), weight, bias, 1e-6)
    expected = model.mlp1(normalized.to(torch.bfloat16))
    torch.testing.assert_close(
        model.extract_feature(pixels, num_frames=frames), expected, rtol=0, atol=0
    )
    torch.testing.assert_close(
        model.extract_feature_dynamic(pixels, imgs_sizes=[(1, 2)]),
        expected,
        rtol=0,
        atol=0,
    )


def test_final_norm_disabled_multimodal_and_missing_module(patched_model):
    model = patched_model
    model.vision_final_layernorm = None
    with pytest.raises(ValueError, match="did not construct"):
        model.load_weights([("vision_final_layernorm.weight", torch.ones(4))])
    model.model_config.multimodal_config.get_limit_per_prompt = lambda modality: 0
    model.load_weights([("vision_final_layernorm.weight", torch.ones(4))])
    assert not model._vision_final_layernorm_enabled


@pytest.mark.parametrize("mtp_layers", [0, 1])
def test_final_norm_constructor_keeps_startup_disabled(patched_model, mtp_layers):
    model = patched_model
    model.initialize_final_norm(mtp_layers)
    assert (model.vision_final_layernorm is not None) == (mtp_layers > 0)
    assert not model._vision_final_layernorm_enabled
    assert model._loaded_vision_final_layernorm_params == set()
    inputs = torch.randn(1, 2, 4)
    assert model._apply_vision_final_layernorm(inputs) is inputs


@pytest.fixture
def composed_radio_modules(vllm_module_copy, require_vllm):
    """Fresh copies of vLLM's RADIO and Nemotron VL modules with every plugin fix.

    The refit test below builds vLLM 0.35's RADIO layout (``layer_scale{1,2}.lambda1``).
    """
    require_vllm(">=0.35,<0.36")
    radio_module = vllm_module_copy(_RADIO)
    rewrite(
        radio_module.RadioModel, "load_weights", models.RADIO_LAYERSCALE_EDITS_V0_35
    )
    nano_module = vllm_module_copy(_NANO_VL)
    _apply_nano_vl_fixes(nano_module.NemotronH_Nano_VL_V2)
    return radio_module, nano_module


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Requires the vLLM GPU runner"
)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    ("reload_api", "real_quant", "architecture"),
    [
        (False, True, "NemotronH_Nano_VL_V2"),
        (True, True, "NemotronH_Nano_VL_V2"),
        (True, False, "NemotronH_Nano_VL_V2"),
        (False, True, "NemotronH_Omni_Reasoning_V3"),
    ],
    ids=["modelopt-chunked", "modelopt-native", "bf16-native", "super-modelopt"],
)
@pytest.mark.parametrize("scale_source", ["explicit", "folded", "unverified"])
@torch.inference_mode()
def test_composed_native_vision_refit(
    composed_radio_modules,
    tmp_path,
    monkeypatch,
    device,
    reload_api,
    scale_source,
    real_quant: bool,
    architecture,
):
    """Real loaders/lifecycle: late scales, folded defaults, frozen omission and graphs."""
    from vllm.config import (
        LoadConfig,
        MultiModalConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader
    from vllm.model_executor.model_loader.reload import record_metadata_for_reloading
    from vllm.model_executor.models.utils import AutoWeightsLoader
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from nemo_rl.modelopt.models.generation.vllm_quant_backend import (
        VllmQuantInternalWorkerExtension,
    )
    from nemo_rl.models.generation.vllm import vllm_backend

    radio_module, nano_module = composed_radio_modules
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    config = SimpleNamespace(
        model=str(checkpoint),
        revision=None,
        dtype=torch.bfloat16,
        quantization="modelopt" if real_quant else None,
        architectures=[architecture],
        # Published Nano-Omni remote-code RADIOConfig: empty model_type and no
        # layerscale_value; vLLM builds its own RadioConfig for the vision model.
        hf_config=SimpleNamespace(vision_config=SimpleNamespace(model_type="")),
        multimodal_config=MultiModalConfig(),
    )
    with torch.device(device):
        model = nano_module.NemotronH_Nano_VL_V2.__new__(
            nano_module.NemotronH_Nano_VL_V2
        )
        nn.Module.__init__(model)
        model.model_config = config
        model.language_model = nn.Module()
        model.language_model.load_weights = AutoWeightsLoader(
            model.language_model
        ).load_weights
        model.sound_encoder = None
        model.mlp1 = nn.Sequential(
            nn.Linear(4, 8), nn.GELU(), nn.Linear(8, 4)
        ).bfloat16()
        model.vision_final_layernorm = nn.LayerNorm(4, eps=1e-6).float()
        model._loaded_vision_final_layernorm_params = set()
        model._vision_final_layernorm_enabled = False
        radio = radio_module.RadioModel.__new__(radio_module.RadioModel)
        nn.Module.__init__(radio)
        radio.config = SimpleNamespace(model_type="radio", layerscale_value=1.0)
        radio.encoder = nn.Module()
        layer = nn.Module()
        for index in (1, 2):
            scale = nn.Module()
            scale.lambda1 = nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
            setattr(layer, f"layer_scale{index}", scale)
        layer.attention = nn.Module()
        layer.attention.proj = nn.Linear(4, 4).bfloat16()
        radio.encoder.layer = nn.ModuleList([layer])
        radio.embeddings = nn.Module()
        radio.embeddings.video_patch_projection = nn.Linear(4, 4, bias=False).bfloat16()
        model.vision_model = radio
        DummyModelLoader(LoadConfig(load_format="dummy")).load_weights(model, config)
        expected = {name: param.clone() for name, param in model.named_parameters()}
        pointers = {name: param.data_ptr() for name, param in model.named_parameters()}
        record_metadata_for_reloading(model)
        inputs = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4) / 8

        runner = GPUModelRunner.__new__(GPUModelRunner)
        runner.model = model
        runner.model_config = config
        runner.vllm_config = VllmConfig()
        runner.vllm_config.model_config = config
        runner.lora_config = None

        class _EncoderCache:
            # The two reset hooks the v2 runner forwards to its encoder cache.
            def __init__(self):
                self.encoder_outputs: dict[str, torch.Tensor] = {}
                self.mm_inputs: dict[str, torch.Tensor] = {}

            def reset_encoder_cache(self):
                self.encoder_outputs.clear()

            def reset_mm_cache(self):
                self.mm_inputs.clear()

        runner.encoder_cache = _EncoderCache()
        runner.pooling_runner = None
        runner.ec_connector = SimpleNamespace(reset=lambda: None)
        runner.speculator = None
        worker_cls = (
            VllmQuantInternalWorkerExtension
            if real_quant
            else vllm_backend.VllmInternalWorkerExtension
        )
        ext = worker_cls.__new__(worker_cls)
        if real_quant:
            ext._is_real_quant_model = lambda: True
        ext.model_runner, ext.model_config = runner, config
        ext.device = torch.device(device)
        ext.model_update_group = object()
        mapping = {
            name: name for name in expected if not name.startswith("vision_model.")
        }
        for leaf in ("weight", "bias"):
            mapping[f"vision_model.encoder.layer.0.attention.output.dense.{leaf}"] = (
                f"vision_model.encoder.layer.0.attention.proj.{leaf}"
            )
        for index in (1, 2):
            mapping[f"vision_model.encoder.layer.0.layer_scale{index}.lambda1"] = (
                f"vision_model.encoder.layer.0.layer_scale{index}.lambda1"
            )
        mapping[
            "vision_model.radio_model.model.patch_generator.video_embedder.weight"
        ] = "vision_model.embeddings.video_patch_projection.weight"
        index_keys = {
            name: "weights.safetensors"
            for name in mapping
            if scale_source != "folded" or "layer_scale" not in name
        }
        (checkpoint / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": index_keys})
        )

        def forward():
            features = (
                layer.attention.proj(inputs) * layer.layer_scale1.lambda1
                + inputs * layer.layer_scale2.lambda1
            )
            features = features + radio.embeddings.video_patch_projection(inputs)
            return model.mlp1(model._apply_vision_final_layernorm(features))

        def reference():
            state = expected
            prefix = "vision_model.encoder.layer.0."
            features = nn.functional.linear(
                inputs,
                state[prefix + "attention.proj.weight"],
                state[prefix + "attention.proj.bias"],
            )
            features = (
                features * state[prefix + "layer_scale1.lambda1"]
                + inputs * state[prefix + "layer_scale2.lambda1"]
            )
            features = features + nn.functional.linear(
                inputs,
                state["vision_model.embeddings.video_patch_projection.weight"],
            )
            features = nn.functional.layer_norm(
                features.float(),
                (4,),
                state["vision_final_layernorm.weight"],
                state["vision_final_layernorm.bias"],
                1e-6,
            ).bfloat16()
            hidden = nn.functional.gelu(
                nn.functional.linear(
                    features, state["mlp1.0.weight"], state["mlp1.0.bias"]
                )
            )
            return nn.functional.linear(
                hidden, state["mlp1.2.weight"], state["mlp1.2.bias"]
            )

        graph = None
        for step in range(4):
            names = list(mapping)
            if step == 0 and scale_source != "explicit":
                names = [name for name in names if "layer_scale" not in name]
                for index in (1, 2):
                    expected[
                        f"vision_model.encoder.layer.0.layer_scale{index}.lambda1"
                    ].fill_(1)
            elif step == 2:
                names = [name for name in names if name.startswith("mlp1.")]
            elif step == 3:
                names = ["vision_model.encoder.layer.0.layer_scale1.lambda1"]
            payload = []
            for name in names:
                target = expected[mapping[name]]
                value = (
                    (step + 1) / 10
                    + torch.arange(target.numel()).reshape(target.shape) / 100
                ).bfloat16()
                payload.append((name, value))
                expected[mapping[name]] = value.to(target.dtype).clone()
            ext.state_dict_info = {
                name: (tuple(value.shape), value.dtype) for name, value in payload
            }

            def consume(*, post_unpack_func, return_iterator=False, **kwargs):
                def stream():
                    storage = torch.empty(
                        max(value.numel() for _, value in payload), dtype=torch.bfloat16
                    )
                    for name, value in payload:
                        view = storage[: value.numel()].view(value.shape)
                        view.copy_(value)
                        yield name, view
                    storage.fill_(99)

                if return_iterator:
                    return stream()
                for item in stream():
                    post_unpack_func([item])

            monkeypatch.setattr(vllm_backend, "packed_broadcast_consumer", consume)
            runner.encoder_cache.encoder_outputs["stale"] = inputs
            runner.encoder_cache.mm_inputs["stale"] = inputs
            with set_current_vllm_config(runner.vllm_config):
                if scale_source == "unverified":
                    if real_quant:
                        with pytest.raises(ValueError, match="LayerScale"):
                            ext._update_weights_from_collective(reload_api)
                    else:
                        assert not ext._update_weights_from_collective(reload_api)
                    assert "load_weights" not in vars(model)
                    return
                assert ext._update_weights_from_collective(reload_api)
            for name, param in model.named_parameters():
                torch.testing.assert_close(param, expected[name], rtol=0, atol=0)
                assert param.data_ptr() == pointers[name]
            assert not runner.encoder_cache.encoder_outputs
            assert not runner.encoder_cache.mm_inputs
            assert "load_weights" not in vars(model)
            if device == "cuda":
                if graph is None:
                    for _ in range(3):
                        forward()
                    torch.accelerator.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        output = forward()
                graph.replay()
                actual = output
            else:
                actual = forward()
            torch.testing.assert_close(actual, reference(), rtol=1e-2, atol=1e-3)
