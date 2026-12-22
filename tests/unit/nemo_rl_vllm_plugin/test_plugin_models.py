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

"""Behavior of the model fixes in nemo_rl_vllm_plugin.models."""

from types import SimpleNamespace

import pytest
import torch
from nemo_rl_vllm_plugin import models
from nemo_rl_vllm_plugin.patching import rewrite


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.ls1 = torch.nn.Parameter(torch.full((4,), float("nan")))
        self.ls2 = torch.nn.Parameter(torch.full((4,), float("nan")))


class _Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([_Layer()])


class _Inner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = _Encoder()


class _Radio(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(initializer_factor=1.0)
        self.model = _Inner()


@pytest.mark.vllm
def test_radio_layerscale_keeps_values_loaded_by_earlier_refit_batches(
    vllm_module_copy, require_vllm
):
    """Load explicit LayerScales, fill the rest once, and keep both on later batches.

    Refit calls load_weights once per batch; a later batch must not reset LayerScale.
    """
    require_vllm(">=0.33,<0.34")
    radio_model_cls = vllm_module_copy(f"{models.MODELS}.radio").RadioModel
    rewrite(radio_model_cls, "load_weights", models.RADIO_LAYERSCALE_EDITS)
    model = _Radio()
    layer = model.model.encoder.layers[0]
    with torch.no_grad():
        radio_model_cls.load_weights(
            model, [("radio_model.model.blocks.0.ls1", torch.full((4,), 0.1))]
        )
        assert torch.allclose(layer.ls1, torch.full((4,), 0.1))
        assert torch.allclose(layer.ls2, torch.ones(4))

        # A later batch carrying no vision weights (e.g. LLM-only) must not
        # reset the explicitly loaded ls1 back to initializer_factor.
        radio_model_cls.load_weights(model, [])
    assert torch.allclose(layer.ls1, torch.full((4,), 0.1))
    assert torch.allclose(layer.ls2, torch.ones(4))


class _LayerScale(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lambda1 = torch.nn.Parameter(torch.full((4,), float("nan")))


class _NativeLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_scale1 = _LayerScale()
        self.layer_scale2 = _LayerScale()


class _NativeEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.ModuleList([_NativeLayer()])


@pytest.mark.vllm
def test_radio_layerscale_v0_35_keeps_values_loaded_by_earlier_refit_batches(
    vllm_module_copy, require_vllm
):
    """vLLM 0.35 loads explicit LayerScales itself; the fix fills the rest, once.

    The legacy ls1 name goes through vLLM's own name mapper to layer_scale1.lambda1.
    """
    require_vllm(">=0.35,<0.36")
    radio_model_cls = vllm_module_copy(f"{models.MODELS}.radio").RadioModel
    rewrite(radio_model_cls, "load_weights", models.RADIO_LAYERSCALE_EDITS_V0_35)

    class Radio(torch.nn.Module):
        hf_to_vllm_mapper = radio_model_cls.hf_to_vllm_mapper

        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(layerscale_value=1.0)
            self.encoder = _NativeEncoder()

    model = Radio()
    layer = model.encoder.layer[0]
    with torch.no_grad():
        radio_model_cls.load_weights(
            model, [("radio_model.model.blocks.0.ls1", torch.full((4,), 0.1))]
        )
        assert torch.allclose(layer.layer_scale1.lambda1, torch.full((4,), 0.1))
        assert torch.allclose(layer.layer_scale2.lambda1, torch.ones(4))

        # A later batch carrying no vision weights (e.g. LLM-only) must not
        # reset the explicitly loaded scale back to layerscale_value.
        radio_model_cls.load_weights(model, [])
    assert torch.allclose(layer.layer_scale1.lambda1, torch.full((4,), 0.1))
    assert torch.allclose(layer.layer_scale2.lambda1, torch.ones(4))
