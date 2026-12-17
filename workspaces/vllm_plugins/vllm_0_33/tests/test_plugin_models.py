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
    vllm_module_copy,
):
    """Load explicit LayerScales, fill the rest once, and keep both on later batches.

    Refit calls load_weights once per batch; a later batch must not reset LayerScale.
    """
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
