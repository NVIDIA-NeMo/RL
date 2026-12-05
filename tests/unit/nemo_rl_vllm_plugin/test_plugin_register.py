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
"""How vLLM finds and loads the plugin, and what the package may import."""

import os
import subprocess
import sys
import textwrap
from importlib.metadata import entry_points

import nemo_rl_vllm_plugin
import pytest
from nemo_rl_vllm_plugin import envs


def _run(code: str, **env: str) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh interpreter, so no module is imported yet."""
    child_env = {k: v for k, v in os.environ.items() if k != "BASH_ENV"}
    child_env.update(env)
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        env=child_env,
        timeout=300,
    )


def test_entry_point_resolves_to_register():
    """vLLM finds the plugin only through installed metadata; a typo or stale install
    makes it silently absent."""
    eps = [e for e in entry_points(group="vllm.general_plugins") if e.name == "nemo_rl"]
    assert len(eps) == 1, (
        f"expected exactly one 'nemo_rl' vllm.general_plugins entry point, found {eps}. "
        "Reinstall the workspace (`uv sync`) so nemo-rl-vllm-plugin's metadata is current."
    )
    assert eps[0].load() is nemo_rl_vllm_plugin.register


def test_package_imports_nothing_from_nemo_rl_or_heavy_deps():
    """The package also installs into a stock vLLM image, where nemo_rl does not exist,
    and vLLM imports it in every process: its modules import only the standard library
    at the top."""
    result = _run(
        """
        import sys
        import nemo_rl_vllm_plugin, nemo_rl_vllm_plugin.envs, nemo_rl_vllm_plugin.patching
        import nemo_rl_vllm_plugin.nsight, nemo_rl_vllm_plugin.compile_cache
        import nemo_rl_vllm_plugin.distributed, nemo_rl_vllm_plugin.models
        import nemo_rl_vllm_plugin.moe, nemo_rl_vllm_plugin.speculative
        import nemo_rl_vllm_plugin.actor, nemo_rl_vllm_plugin.refit
        bad = sorted(
            m for m in sys.modules
            if m.split(".")[0] in {"nemo_rl", "vllm", "torch", "ray"}
        )
        print(bad)
        assert not bad, bad
        """
    )
    assert result.returncode == 0, result.stderr + result.stdout


@pytest.mark.parametrize("installed", ["0.33.0", "0.33.0+cu130"])
def test_version_check_accepts_the_supported_vllm(monkeypatch, installed):
    monkeypatch.setattr(nemo_rl_vllm_plugin, "SUPPORTED_VLLM_VERSION", "0.33.0")
    monkeypatch.setattr(nemo_rl_vllm_plugin, "version", lambda _: installed)
    nemo_rl_vllm_plugin.check_vllm_version()


def test_version_check_rejects_another_vllm(monkeypatch):
    monkeypatch.setattr(nemo_rl_vllm_plugin, "SUPPORTED_VLLM_VERSION", "0.33.0")
    monkeypatch.setattr(nemo_rl_vllm_plugin, "version", lambda _: "0.34.1")
    monkeypatch.delenv(envs.ALLOW_ANY_VLLM, raising=False)
    with pytest.raises(RuntimeError, match="supports vLLM 0.33.0, but vLLM 0.34.1"):
        nemo_rl_vllm_plugin.check_vllm_version()
    # register() runs the check first, before any change is applied.
    with pytest.raises(RuntimeError, match="supports vLLM 0.33.0"):
        nemo_rl_vllm_plugin.register()


def test_version_check_allows_a_custom_build_on_request(monkeypatch):
    monkeypatch.setattr(
        nemo_rl_vllm_plugin, "version", lambda _: "0.0.1.dev1+g69d5add74"
    )
    monkeypatch.setenv(envs.ALLOW_ANY_VLLM, "1")
    nemo_rl_vllm_plugin.check_vllm_version()


@pytest.mark.vllm
def test_supported_version_is_the_installed_vllm():
    """Bumping vLLM without updating the plugin fails here, not at every engine start."""
    from importlib.metadata import version

    assert version("vllm").split("+")[0] == nemo_rl_vllm_plugin.SUPPORTED_VLLM_VERSION


@pytest.mark.vllm
def test_vllm_loader_applies_every_change():
    """Layer 2: load the plugin the way vLLM does, with every feature on, in a fresh
    process, then check every change is in place. Catches a missing entry point, an
    import error vLLM would only log, and changes that break each other."""
    result = _run(
        """
        import importlib
        from vllm.plugins import load_general_plugins
        from nemo_rl_vllm_plugin.patching import ORIGINAL_ATTR

        load_general_plugins()
        # Most changes apply when vLLM imports their module, so import each one now.
        targets = [
            ("vllm.v1.executor.ray_executor_v2", "RayExecutorV2", "_build_runtime_env"),
            ("vllm.compilation.backends", "VllmBackend", "__call__"),
            ("vllm.compilation.decorators", "", "_support_torch_compile"),
            ("vllm.model_executor.models.llama_eagle3", "Eagle3LlamaForCausalLM", "__init__"),
            ("vllm.model_executor.models.radio", "RadioModel", "load_weights"),
            ("vllm.model_executor.models.nano_nemotron_vl", "NemotronH_Nano_VL_V2", "load_weights"),
            ("vllm.model_executor.models.nano_nemotron_vl", "NemotronH_Nano_VL_V2", "__init__"),
            ("vllm.model_executor.models.nano_nemotron_vl", "NemotronH_Nano_VL_V2", "extract_feature"),
            ("vllm.model_executor.models.nano_nemotron_vl", "NemotronH_Nano_VL_V2", "extract_feature_dynamic"),
            ("vllm.model_executor.models.deepseek_v2", "DeepseekV2DecoderLayer", "__init__"),
            ("vllm.model_executor.layers.fused_moe.runner.moe_runner", "MoERunner", "_apply_quant_method"),
            ("vllm.model_executor.layers.fused_moe.routed_experts_capturer", "", "bind_routed_experts_capturer"),
            ("vllm.distributed.aux_output_connector.worker", "", "bind_routed_experts_capturer"),
            ("vllm.distributed.device_communicators.shm_broadcast", "MessageQueue", "__init__"),
            ("vllm.v1.worker.gpu.spec_decode.eagle.utils", "", "_should_share"),
            ("vllm.v1.worker.gpu.spec_decode.dflash.utils", "", "_should_share"),
            ("vllm.v1.spec_decode.llm_base_proposer", "SpecDecodeBaseProposer", "_maybe_share_embeddings"),
        ]
        missing = []
        for module_name, owner, name in targets:
            holder = importlib.import_module(module_name)
            if owner:
                holder = getattr(holder, owner)
            if not hasattr(getattr(holder, name), ORIGINAL_ATTR):
                missing.append(f"{module_name}:{owner}.{name}")
        assert not missing, missing
        print("ok")
        """,
        VLLM_PLUGINS="nemo_rl",
        NRL_NSYS_WORKER_PATTERNS="*vllm*",
        NRL_NSYS_PROFILE_STEP_RANGE="1:2",
        NRL_VLLM_COMPILE_CACHE_PER_DEVICE="1",
        NRL_DRAFT_DISABLE_MODULE_SHARING="1",
    )
    assert result.returncode == 0 and "ok" in result.stdout, result.stderr


def test_check_loaded_by_vllm_names_the_fix(monkeypatch):
    """Callers say how to fix a missing install for their setup (venv vs image)."""
    monkeypatch.setattr("importlib.metadata.entry_points", lambda group: [])
    with pytest.raises(RuntimeError, match="is not installed.*Do this."):
        nemo_rl_vllm_plugin.check_loaded_by_vllm(fix="Do this.")


def test_check_loaded_by_vllm_passes_when_installed_and_allowed(monkeypatch):
    loaded = []
    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda group: [
            type(
                "EP",
                (),
                {
                    "name": "nemo_rl",
                    "value": "x",
                    "load": lambda self: loaded.append(1),
                },
            )()
        ],
    )
    monkeypatch.setenv("VLLM_PLUGINS", "other,nemo_rl")
    nemo_rl_vllm_plugin.check_loaded_by_vllm(fix="")
    assert loaded == [1]
