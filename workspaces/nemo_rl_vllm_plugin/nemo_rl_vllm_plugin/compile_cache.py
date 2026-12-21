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

"""One vLLM compile-cache folder per GPU (feature: ``NRL_VLLM_COMPILE_CACHE_PER_DEVICE``).

The code Inductor generates hard-codes the device index (``cuda:N``), but vLLM names
the cache folder after the rank only, and since vllm#61211 (vLLM >= 0.33) the cache key
ignores placement. So with a persistent cache, an engine on GPUs 2-3 loads code an
engine on GPUs 0-1 compiled and fails with a CUDA error. With the device index in the
folder name, each placement compiles and caches its own copy.
Remove once vLLM puts the device index in the folder name or cache key; the fix is
drafted in https://github.com/terrykong/vllm/pull/3.
"""

from nemo_rl_vllm_plugin import envs
from nemo_rl_vllm_plugin.patching import on_import, rewrite
from nemo_rl_vllm_plugin.versions import Change

BACKENDS = "vllm.compilation.backends"
DECORATORS = "vllm.compilation.decorators"

PER_DEVICE_FOLDER_EDITS = (
    (
        'f"rank_{rank}_{dp_rank}"',
        'f"rank_{rank}_{dp_rank}_dev{torch.cuda.current_device()}"',
    ),
)


def name_torch_compile_cache_per_device() -> None:
    """The torch.compile cache folder, built in ``VllmBackend.__call__``."""
    from vllm.compilation.backends import VllmBackend

    rewrite(VllmBackend, "__call__", PER_DEVICE_FOLDER_EDITS)


def name_aot_compile_cache_per_device() -> None:
    """The AOT compile cache folder.

    It is built in the ``__call__`` that ``_support_torch_compile`` attaches to each
    model class it decorates. Model classes decorated from now on get the edited ``__call__``; one decorated
    before the plugin ran has its own ``__call__`` rewritten too.
    """
    from vllm.compilation import decorators

    rewrite(decorators, "_support_torch_compile", PER_DEVICE_FOLDER_EDITS)
    for cls in decorators.TorchCompileWithNoGuardsWrapper.__subclasses__():
        if "__call__" in vars(cls):
            rewrite(cls, "__call__", PER_DEVICE_FOLDER_EDITS)


CHANGES = (
    Change(
        "torch.compile cache folder per GPU",
        by_vllm={
            ">=0.33,<0.34": on_import(BACKENDS, name_torch_compile_cache_per_device),
            ">=0.35,<0.36": on_import(BACKENDS, name_torch_compile_cache_per_device),
        },
        env=envs.COMPILE_CACHE_PER_DEVICE,
    ),
    Change(
        "AOT compile cache folder per GPU",
        by_vllm={
            ">=0.33,<0.34": on_import(DECORATORS, name_aot_compile_cache_per_device),
            ">=0.35,<0.36": on_import(DECORATORS, name_aot_compile_cache_per_device),
        },
        env=envs.COMPILE_CACHE_PER_DEVICE,
    ),
)
