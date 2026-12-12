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

"""The per-GPU compile-cache folder fix reaches every model class vLLM compiles."""

import pytest
import torch
from nemo_rl_vllm_plugin import compile_cache
from nemo_rl_vllm_plugin.patching import ORIGINAL_ATTR, rewritten_source

pytestmark = pytest.mark.vllm


@pytest.fixture
def decorators(monkeypatch):
    """vLLM's decorators module; everything the fix replaces is set back afterwards."""
    from vllm.compilation import decorators

    monkeypatch.setattr(
        decorators, "_support_torch_compile", decorators._support_torch_compile
    )
    for cls in decorators.TorchCompileWithNoGuardsWrapper.__subclasses__():
        if "__call__" in vars(cls):
            monkeypatch.setattr(cls, "__call__", vars(cls)["__call__"])
    return decorators


def _compiled_model_class(decorators):
    class Toy(torch.nn.Module):
        def forward(self, x):
            return x

    return decorators._support_torch_compile(Toy, dynamic_arg_dims={"x": 0})


def test_aot_cache_folder_fix_reaches_classes_decorated_before_and_after(decorators):
    """Each decorated class gets its own ``__call__``, which builds the AOT folder name.

    So the fix edits the decorator for classes decorated later and rewrites the
    ``__call__`` of every class decorated before it ran.
    """
    before = _compiled_model_class(decorators)
    original_call = before.__call__
    compile_cache.name_aot_compile_cache_per_device()
    after = _compiled_model_class(decorators)

    assert getattr(before.__call__, ORIGINAL_ATTR) is original_call
    per_device_folder = compile_cache.PER_DEVICE_FOLDER_EDITS[0][1]
    assert per_device_folder in rewritten_source(before.__call__)
    assert per_device_folder in rewritten_source(decorators._support_torch_compile)
    # The f-string's literal parts are code constants of the __call__ it built.
    assert "_dev" in after.__call__.__code__.co_consts

    calls = before.__call__, after.__call__
    compile_cache.name_aot_compile_cache_per_device()
    assert (before.__call__, after.__call__) == calls
