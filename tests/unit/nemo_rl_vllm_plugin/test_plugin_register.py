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
from nemo_rl_vllm_plugin import fp8, versions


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
        "Install exactly one of workspaces/vllm_plugins/*, or run `uv sync` so the "
        "plugin's metadata is current."
    )
    assert eps[0].load() is nemo_rl_vllm_plugin.register


def test_nemo_rl_installs_the_plugin_for_its_pinned_vllm():
    """The root pyproject's plugin dependency, its uv source path, that folder's package
    name, the Dockerfile's copy of it and the installed package all name one folder, so
    a vLLM bump that switches folders cannot switch only some of them."""
    import tomllib
    from pathlib import Path

    root = Path(__file__).parents[3]
    pyproject = tomllib.loads((root / "pyproject.toml").read_text())
    names = [
        dep
        for dep in pyproject["project"]["dependencies"]
        if dep.startswith("nemo-rl-vllm-plugin")
    ]
    assert len(names) == 1, names
    [name] = names
    path = pyproject["tool"]["uv"]["sources"][name]["path"]
    assert path.startswith("workspaces/vllm_plugins/"), path
    plugin = tomllib.loads((root / path / "pyproject.toml").read_text())
    assert plugin["project"]["name"] == name
    dockerfile = (root / "docker" / "Dockerfile").read_text()
    assert f"COPY --from=nemo-rl {path}/pyproject.toml ./{path}/" in dockerfile
    assert f"touch {path}/nemo_rl_vllm_plugin/__init__.py" in dockerfile
    installed = Path(nemo_rl_vllm_plugin.__file__).resolve()
    assert installed.is_relative_to((root / path).resolve()), installed


def test_package_imports_nothing_from_nemo_rl_or_heavy_deps():
    """The package also installs into a stock vLLM image, where nemo_rl does not exist,
    and vLLM imports it in every process: its modules import only the standard library
    at the top."""
    result = _run(
        """
        import importlib, sys
        import nemo_rl_vllm_plugin
        # Every module register() imports, plus the ones it and NeMo RL use directly.
        for name in (
            *nemo_rl_vllm_plugin.CHANGE_MODULES,
            "envs", "patching", "versions", "check",
        ):
            importlib.import_module(f"nemo_rl_vllm_plugin.{name}")
        bad = sorted(
            m for m in sys.modules
            if m.split(".")[0] in {"nemo_rl", "vllm", "torch", "ray", "modelopt"}
        )
        print(bad)
        assert not bad, bad
        """
    )
    assert result.returncode == 0, result.stderr + result.stdout


def test_register_refuses_an_untested_vllm_before_applying_anything(monkeypatch):
    """An enabled change with no range for the installed vLLM stops register() before
    any change is applied, and the error names it; a change that is off does not."""
    applied = []
    fakes = [
        versions.Change("tested fix", {">=0.99,<1": lambda: applied.append("fix")}),
        versions.Change(
            "untested feature",
            {">=0.33,<0.34": lambda: applied.append("feature")},
            env="NRL_TEST_FEATURE",
        ),
    ]
    monkeypatch.setattr(nemo_rl_vllm_plugin, "changes", lambda: fakes)
    monkeypatch.setattr(versions, "installed_vllm", lambda: "0.99.0")
    monkeypatch.delenv("NRL_TEST_FEATURE", raising=False)
    nemo_rl_vllm_plugin.register()
    assert applied == ["fix"]
    monkeypatch.setenv("NRL_TEST_FEATURE", "1")
    with pytest.raises(versions.UnsupportedVllmError, match="untested feature"):
        nemo_rl_vllm_plugin.register()
    assert applied == ["fix"]


def test_register_checks_every_change_before_applying_any(monkeypatch):
    """register() names every change the installed vLLM has no range for in one
    error, and applies none, not even the supported ones."""
    applied = []

    def change(name, spec):
        return versions.Change(name, by_vllm={spec: lambda: applied.append(name)})

    fakes = [
        change("new", ">=0.99,<1.0"),
        change("old a", "<0.34"),
        change("old b", "<0.34"),
    ]
    monkeypatch.setattr(nemo_rl_vllm_plugin, "changes", lambda: fakes)
    monkeypatch.setattr(versions, "installed_vllm", lambda: "0.99.0")
    with pytest.raises(versions.UnsupportedVllmError) as e:
        nemo_rl_vllm_plugin.register()
    assert "'old a'" in str(e.value) and "'old b'" in str(e.value)
    assert applied == []


def test_no_module_imports_nemo_rl_anywhere():
    """The check above sees only top-level imports; an `import nemo_rl` inside a
    function would pass CI and fail only in a stock vLLM image."""
    import ast
    from pathlib import Path

    for path in Path(nemo_rl_vllm_plugin.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module or ""]
            else:
                continue
            bad = [n for n in names if n.split(".")[0] == "nemo_rl"]
            assert not bad, f"{path.name}:{node.lineno} imports {bad}"


def test_change_modules_lists_every_module_with_changes():
    """A module with CHANGES that CHANGE_MODULES leaves out is never applied, checked
    or tested; parsed, not imported, since some modules import vLLM at the top."""
    import ast
    from pathlib import Path

    def defines_changes(path):
        tree = ast.parse(path.read_text())
        return any(
            isinstance(node, ast.Assign)
            and any(getattr(t, "id", None) == "CHANGES" for t in node.targets)
            for node in tree.body
        )

    pkg = Path(nemo_rl_vllm_plugin.__file__).parent
    found = {p.stem for p in pkg.glob("*.py") if defines_changes(p)}
    assert found == set(nemo_rl_vllm_plugin.CHANGE_MODULES)


@pytest.mark.vllm
def test_every_change_has_a_range_for_the_installed_vllm():
    """A vLLM bump fails here, naming every change to update, not at every engine start."""
    versions.implementations(nemo_rl_vllm_plugin.changes())


@pytest.mark.vllm
def test_vllm_loader_applies_every_change():
    """Layer 2: load the plugin the way vLLM does, with every feature on, in a fresh
    process, then check every change is in place. Catches a missing entry point, an
    import error vLLM would only log, and changes that break each other. A function
    several changes rewrite must hold every change's edits, so one missing change
    fails even when another already rewrote the function."""
    result = _run(
        """
        import importlib
        from vllm.plugins import load_general_plugins
        from nemo_rl_vllm_plugin import compile_cache, distributed, models
        from nemo_rl_vllm_plugin.patching import _EDITS_ATTR, ORIGINAL_ATTR
        from nemo_rl_vllm_plugin.versions import installed_vllm
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version

        load_general_plugins()
        on_0_33 = SpecifierSet(">=0.33,<0.34").contains(
            Version(installed_vllm()), prereleases=True
        )
        # Most changes apply when vLLM imports their module, so import each one now.
        wrapped = [
            ("vllm.v1.executor.ray_executor_v2", "RayExecutorV2", "_build_runtime_env"),
            ("vllm.model_executor.models.llama_eagle3", "Eagle3LlamaForCausalLM", "__init__"),
            ("vllm.v1.worker.gpu.spec_decode.eagle.utils", "", "_should_share"),
            ("vllm.v1.worker.gpu.spec_decode.dflash.utils", "", "_should_share"),
            ("vllm.v1.spec_decode.llm_base_proposer", "SpecDecodeBaseProposer", "_maybe_share_embeddings"),
            ("vllm.model_executor.layers.quantization.fp8", "Fp8LinearMethod", "process_weights_after_loading"),
            ("vllm.model_executor.layers.quantization.fp8", "Fp8MoEMethod", "process_weights_after_loading"),
            ("vllm.model_executor.layers.quantization.modelopt", "ModelOptLinearMethod", "process_weights_after_loading"),
            ("vllm.model_executor.layers.quantization.modelopt", "ModelOptMxFp8FusedMoE", "create_weights"),
            ("vllm.model_executor.layers.quantization.modelopt", "ModelOptMxFp8FusedMoE", "process_weights_after_loading"),
            ("vllm.model_executor.layers.quantization.modelopt", "ModelOptMxFp8FusedMoE", "apply_monolithic"),
            ("vllm.model_executor.layers.quantization.kv_cache", "BaseKVCacheMethod", "process_weights_after_loading"),
        ]
        if not on_0_33:
            wrapped.append(
                ("vllm.sampling_params", "SamplingParams", "update_from_generation_config")
            )
        # vLLM 0.35 loads and routes native RADIO names itself.
        if on_0_33:
            radio = models.RADIO_LAYERSCALE_EDITS + models.RADIO_NATIVE_NAME_EDITS
            native = models.NANO_VL_NATIVE_NAME_EDITS
            glm = models.GLM_SEQUENCE_PARALLEL_MOE_EDITS
        else:
            radio = models.RADIO_LAYERSCALE_EDITS_V0_35
            native = ()
            glm = models.GLM_SEQUENCE_PARALLEL_MOE_EDITS_V0_35
        nano = "vllm.model_executor.models.nano_nemotron_vl"
        layernorm = models.NANO_VL_FINAL_LAYERNORM_EDITS
        rewritten = {  # (module, owner, name) -> every edit the plugin makes to it
            ("vllm.compilation.backends", "VllmBackend", "__call__"):
                compile_cache.PER_DEVICE_FOLDER_EDITS,
            ("vllm.compilation.decorators", "", "_support_torch_compile"):
                compile_cache.PER_DEVICE_FOLDER_EDITS,
            ("vllm.model_executor.models.radio", "RadioModel", "load_weights"): radio,
            (nano, "NemotronH_Nano_VL_V2", "load_weights"):
                native
                + layernorm["load_weights"]
                + models.NANO_VL_PROJECTOR_EDITS,
            (nano, "NemotronH_Nano_VL_V2", "__init__"): layernorm["__init__"],
            (nano, "NemotronH_Nano_VL_V2", "extract_feature"):
                layernorm["extract_feature"],
            (nano, "NemotronH_Nano_VL_V2", "extract_feature_dynamic"):
                layernorm["extract_feature_dynamic"],
            ("vllm.model_executor.models.deepseek_v2", "DeepseekV2DecoderLayer", "__init__"):
                glm,
            ("vllm.distributed.device_communicators.shm_broadcast", "MessageQueue", "__init__"):
                distributed.MESSAGE_QUEUE_BIND_EDITS,
        }

        def target(module_name, owner, name):
            holder = importlib.import_module(module_name)
            return getattr(getattr(holder, owner) if owner else holder, name)

        missing = []
        for module_name, owner, name in wrapped:
            if not hasattr(target(module_name, owner, name), ORIGINAL_ATTR):
                missing.append(f"{module_name}:{owner}.{name}")
        for (module_name, owner, name), edits in rewritten.items():
            applied = getattr(target(module_name, owner, name), _EDITS_ATTR, ())
            missing += [
                f"{module_name}:{owner}.{name}: {new[:40]!r}"
                for edit in edits if edit not in applied
                for _, new in [edit]
            ]
        assert not missing, missing
        print("ok")
        """,
        VLLM_PLUGINS="nemo_rl",
        NRL_NSYS_WORKER_PATTERNS="*vllm*",
        NRL_NSYS_PROFILE_STEP_RANGE="1:2",
        NRL_VLLM_COMPILE_CACHE_PER_DEVICE="1",
        NRL_DRAFT_DISABLE_MODULE_SHARING="1",
        # Every fp8 refit change applies to this config.
        NRL_VLLM_FP8_CONFIG=fp8.FP8Config(is_mx=True, kv_cache_dtype="fp8").to_env(),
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
