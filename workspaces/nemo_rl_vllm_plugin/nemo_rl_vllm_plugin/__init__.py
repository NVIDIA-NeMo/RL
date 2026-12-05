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
process it starts. ``register()`` checks the vLLM version, then applies each change that
must run inside vLLM's processes. Fixes are always applied; features are applied only
when their env var (``nemo_rl_vllm_plugin.envs``) turns them on.

This package imports only the standard library at the top of each module, and only
vLLM and vLLM's own dependencies (torch, ray) inside functions. It never imports
``nemo_rl``, so it also installs into a stock vLLM image. See
docs/vllm-patches-and-plugins.md.
"""

import os
from importlib.metadata import version

from nemo_rl_vllm_plugin import envs

SUPPORTED_VLLM_VERSION = "0.33.0"


def check_vllm_version() -> None:
    """Raise unless the installed vLLM is the one version this package was tested with.

    Every patch and rewrite here targets that version's code. Set
    ``NRL_VLLM_PLUGIN_ALLOW_ANY_VLLM=1`` to run on another build, such as a custom vLLM;
    each change still raises at startup if it cannot apply.
    """
    installed = version("vllm")
    if installed.split("+")[0] == SUPPORTED_VLLM_VERSION:
        return
    if os.environ.get(envs.ALLOW_ANY_VLLM) == "1":
        return
    raise RuntimeError(
        f"nemo-rl-vllm-plugin supports vLLM {SUPPORTED_VLLM_VERSION}, but vLLM {installed} "
        "is installed. Use the plugin version that matches this vLLM, or set "
        f"{envs.ALLOW_ANY_VLLM}=1 to try it on this build."
    )


def register() -> None:
    """Apply NeMo RL's changes to vLLM in this process. Safe to call more than once.

    Most changes are attached to the vLLM module they edit and run when vLLM imports
    it (``patching.when_imported``), so this does not import vLLM's model code.
    """
    check_vllm_version()
    from nemo_rl_vllm_plugin import distributed, models, moe

    distributed.apply()
    models.apply()
    moe.apply()
    if os.environ.get(envs.COMPILE_CACHE_PER_DEVICE) == "1":
        from nemo_rl_vllm_plugin import compile_cache

        compile_cache.apply()
    if os.environ.get(envs.DRAFT_DISABLE_MODULE_SHARING) == "1":
        from nemo_rl_vllm_plugin import speculative

        speculative.apply()
    if os.environ.get(envs.NSYS_WORKER_PATTERNS):
        from nemo_rl_vllm_plugin.nsight import install_inner_worker_nsight

        install_inner_worker_nsight()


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
