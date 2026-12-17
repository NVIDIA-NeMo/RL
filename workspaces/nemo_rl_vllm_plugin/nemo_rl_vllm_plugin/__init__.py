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

"""NeMo RL's vLLM plugin: every change NeMo RL makes to vLLM.

vLLM calls ``register()`` (entry point ``nemo_rl`` of ``vllm.general_plugins``) in every
process it starts. ``register()`` picks, for the installed vLLM, the code of each change
that must run inside vLLM's processes (``nemo_rl_vllm_plugin.versions``) and applies it.
Fixes are always applied; features are applied only when their env var
(``nemo_rl_vllm_plugin.envs``) turns them on.

This package imports only the standard library at the top of each module, and only
vLLM and vLLM's own dependencies (torch, ray, packaging, transformers) inside
functions. Two exceptions:

- ``fp8_refit`` and ``mxfp8_utils`` hold replacement code and import vLLM and torch at
  the top; they are imported only inside functions, or by NeMo RL's vLLM workers.
- ``modelopt_quant`` also imports ModelOpt, inside the functions only NeMo RL's
  ModelOpt workers call.

It never imports ``nemo_rl``, so it also installs into a stock vLLM image. See
fern/versions/nightly/pages/vllm-patches-and-plugins.md.
"""

import importlib
import os

from nemo_rl_vllm_plugin.versions import Change, implementations

# Every module that lists its changes in a CHANGES tuple.
CHANGE_MODULES = (
    "distributed",
    "models",
    "compile_cache",
    "speculative",
    "nsight",
    "sampling",
    "actor",
    "fp8",
    "modelopt_quant",
    "refit",
)


def changes() -> list[Change]:
    """Every change NeMo RL makes to vLLM, both those applied at startup and the rest."""
    return [
        change
        for name in CHANGE_MODULES
        for change in importlib.import_module(f"nemo_rl_vllm_plugin.{name}").CHANGES
    ]


def register() -> None:
    """Apply NeMo RL's changes to vLLM in this process. Safe to call more than once.

    Checks that every enabled change has a range for the installed vLLM before applying
    any, so an untested vLLM fails at startup and the error names every change it
    lacks.

    Raises:
        UnsupportedVllmError: A change has no range for the installed vLLM.
    """
    startup = [change for change in changes() if change.at_startup and change.enabled()]
    for _, apply in implementations(startup):
        if apply is not None:
            apply()


ENTRY_POINT = "nemo_rl"


def check_loaded_by_vllm(*, fix: str) -> None:
    """Raise unless vLLM will load this plugin in the processes it starts.

    Reads the same installed entry points and ``VLLM_PLUGINS`` that vLLM's plugin loader
    reads, then imports the plugin, because vLLM only logs a plugin that fails to import
    and runs without it.

    Args:
        fix: What to do about a missing or broken install; ends those two errors.
    """
    from importlib.metadata import entry_points

    plugins = [
        ep
        for ep in entry_points(group="vllm.general_plugins")
        if ep.name == ENTRY_POINT
    ]
    if not plugins:
        raise RuntimeError(
            f"NeMo RL's vLLM plugin {ENTRY_POINT!r} is not installed in this "
            f"environment. {fix}"
        )
    # Parsed as vllm.envs.VLLM_PLUGINS: unset loads every plugin.
    allowed_plugins = os.environ.get("VLLM_PLUGINS")
    if allowed_plugins is not None and ENTRY_POINT not in allowed_plugins.split(","):
        raise RuntimeError(
            f"VLLM_PLUGINS={allowed_plugins} excludes {ENTRY_POINT!r}; add it, or vLLM "
            "runs without NeMo RL's changes."
        )
    try:
        plugins[-1].load()  # vLLM keeps the last entry point of a name
    except Exception as e:
        raise RuntimeError(
            f"NeMo RL's vLLM plugin ({plugins[-1].value}) fails to import, so vLLM "
            f"would run without it. {fix}"
        ) from e
