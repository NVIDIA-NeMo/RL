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
"""Every in-memory rewrite and wrapper still fits the installed vLLM.

A rewrite carries a copy of vLLM's function, so it pins a hash of that function's
source: any vLLM edit to the function fails here, on the vLLM bump. Then either the
rewrite's vLLM PR landed (delete the rewrite) or someone re-reads the new function,
confirms the rewrite still does the right thing, and records the new hash under the
fix's new vLLM range.
"""

import hashlib
import importlib
import inspect

import pytest
from nemo_rl_vllm_plugin import compile_cache, distributed, models
from nemo_rl_vllm_plugin.patching import ORIGINAL_ATTR
from nemo_rl_vllm_plugin.versions import installed_vllm
from packaging.specifiers import SpecifierSet
from packaging.version import Version

pytestmark = pytest.mark.vllm

M = "vllm.model_executor.models"

V0_33 = ">=0.33,<0.34"

# (module, owner within the module or "" for a module function, function, fix,
#  {vLLM range: sha256 of the function's source on that range})
REWRITES = [
    (
        "vllm.compilation.backends",
        "VllmBackend",
        "__call__",
        compile_cache.name_torch_compile_cache_per_device,
        {
            V0_33: "5d2e0bdf704337c1948fe0d673ef0d7646a3e1302335a2168e5a7ae965e32667",  # pragma: allowlist secret
        },
    ),
    (
        "vllm.compilation.decorators",
        "",
        "_support_torch_compile",
        compile_cache.name_aot_compile_cache_per_device,
        {
            V0_33: "c785b3c0c4259e483b7c2a4adb3f0e032d3993bb07eb15a71b27b179994704fb",  # pragma: allowlist secret
        },
    ),
    (
        f"{M}.radio",
        "RadioModel",
        "load_weights",
        models.fill_radio_layerscale,
        {
            V0_33: "de3eca20ad866f9e8b47e0959f1e0f524dcc8bc4b889b453d8807051c9cfa77b",  # pragma: allowlist secret
        },
    ),
    (
        f"{M}.radio",
        "RadioModel",
        "load_weights",
        models.load_native_radio_names,
        {
            V0_33: "de3eca20ad866f9e8b47e0959f1e0f524dcc8bc4b889b453d8807051c9cfa77b",  # pragma: allowlist secret
        },
    ),
    (
        f"{M}.nano_nemotron_vl",
        "NemotronH_Nano_VL_V2",
        "load_weights",
        models.route_native_radio_names_to_vision_model,
        {
            V0_33: "834c46a822f5f2175fbabd545effa15f1721cb55e7c3f696b8615393ba4f8668",  # pragma: allowlist secret
        },
    ),
    (
        f"{M}.nano_nemotron_vl",
        "NemotronH_Nano_VL_V2",
        "load_weights",
        models.load_nano_vl_projector_through_hooks,
        {
            V0_33: "834c46a822f5f2175fbabd545effa15f1721cb55e7c3f696b8615393ba4f8668",  # pragma: allowlist secret
        },
    ),
    (
        f"{M}.nano_nemotron_vl",
        "NemotronH_Nano_VL_V2",
        "__init__",
        models.match_final_vision_layernorm,
        {
            V0_33: "d619ee4742f9808455149da28e50d1be0e2d0deb7351a2524020940bb2835980",  # pragma: allowlist secret
        },
    ),
    (
        f"{M}.nano_nemotron_vl",
        "NemotronH_Nano_VL_V2",
        "extract_feature_dynamic",
        models.match_final_vision_layernorm,
        {
            V0_33: "312115ea5974956486b385c858546b785dc09fa71d69640d82f9a98a933a37a8",  # pragma: allowlist secret
        },
    ),
    (
        f"{M}.nano_nemotron_vl",
        "NemotronH_Nano_VL_V2",
        "extract_feature",
        models.match_final_vision_layernorm,
        {
            V0_33: "afbbdb6f2b09c91784db9c656b2f6809e2d860a87ed6cb39d890ea831d86711c",  # pragma: allowlist secret
        },
    ),
    (
        f"{M}.deepseek_v2",
        "DeepseekV2DecoderLayer",
        "__init__",
        models.keep_glm_moe_local_sequence_parallel,
        {
            V0_33: "bfbe4abc03a31f475a6a954a1ddaf53958afe5c59d200019d43502eac5c1cc1d",  # pragma: allowlist secret
        },
    ),
    (
        "vllm.distributed.device_communicators.shm_broadcast",
        "MessageQueue",
        "__init__",
        distributed.bind_message_queue_in_port_band,
        {
            V0_33: "4e4b88d58ea26f0d08525543bdbbb28cb72df9f99b599ab45e5785eca076daf9",  # pragma: allowlist secret
        },
    ),
]
IDS = [
    f"{fix.__name__}:{owner or module}.{name}"
    for module, owner, name, fix, _ in REWRITES
]


_MISSING = object()


def _owner(module_name: str, owner: str):
    module = importlib.import_module(module_name)
    return getattr(module, owner) if owner else module


def _start_from_vllm(monkeypatch, holder, name: str) -> None:
    """Put vLLM's own function back, in case an earlier test loaded the plugin.

    The restore fixture sets the current function back after the test.
    """
    current = getattr(holder, name)
    monkeypatch.setattr(holder, name, getattr(current, ORIGINAL_ATTR, current))


@pytest.fixture(autouse=True)
def restore(monkeypatch):
    """Undo every function the fixes replace, after each test, by setting it back.

    One fix can touch several functions (the final-LayerNorm fix edits four methods
    and adds one), so every target is saved, plus model classes vLLM decorated with
    support_torch_compile before the test.
    """
    from vllm.compilation.decorators import TorchCompileWithNoGuardsWrapper
    from vllm.model_executor.models.llama_eagle3 import Eagle3LlamaForCausalLM
    from vllm.model_executor.models.nano_nemotron_vl import NemotronH_Nano_VL_V2

    def save(owner, name):
        value = getattr(owner, name, _MISSING)
        if value is _MISSING:  # added by a fix: delete it again afterwards
            monkeypatch.setattr(owner, name, None, raising=False)
            monkeypatch.delattr(owner, name)
        else:
            monkeypatch.setattr(owner, name, value)

    for module_name, owner, name, _, _ in REWRITES:
        save(_owner(module_name, owner), name)
    save(NemotronH_Nano_VL_V2, "_apply_vision_final_layernorm")
    save(Eagle3LlamaForCausalLM, "__init__")
    for cls in TorchCompileWithNoGuardsWrapper.__subclasses__():
        if "__call__" in vars(cls):
            save(cls, "__call__")
    return save


@pytest.mark.parametrize("module_name,owner,name,fix,hashes", REWRITES, ids=IDS)
def test_vllm_function_is_unchanged(module_name, owner, name, fix, hashes):
    """The rewrite's copy of vLLM's function is the function vLLM ships."""
    installed = installed_vllm()
    ranges = [
        spec
        for spec in hashes
        if SpecifierSet(spec).contains(Version(installed), prereleases=True)
    ]
    assert len(ranges) == 1, (
        f"{fix.__module__}.{fix.__name__} pins no hash for vLLM {installed}. Give its "
        "Change a range for this vLLM, then record the function's hash for that range."
    )
    target = getattr(_owner(module_name, owner), name)
    original = getattr(target, ORIGINAL_ATTR, target)
    source = inspect.getsource(inspect.unwrap(original))
    assert hashlib.sha256(source.encode()).hexdigest() == hashes[ranges[0]], (
        f"vLLM changed {owner or module_name}.{name}. If the vLLM PR behind "
        f"{fix.__module__}.{fix.__name__} landed, delete it; otherwise re-read the "
        "function, check the rewrite still does the right thing, and update this hash."
    )


@pytest.mark.parametrize("module_name,owner,name,fix,hashes", REWRITES, ids=IDS)
def test_fix_applies_once(monkeypatch, module_name, owner, name, fix, hashes):
    holder = _owner(module_name, owner)
    _start_from_vllm(monkeypatch, holder, name)
    before = getattr(holder, name)
    fix()
    applied = getattr(holder, name)
    assert applied is not before
    assert hasattr(applied, ORIGINAL_ATTR)
    fix()  # register() may run twice: nothing changes
    assert getattr(holder, name) is applied


def test_eagle3_draft_keeps_its_own_lm_head(monkeypatch):
    """A2 is a wrapper: vLLM's __init__ still runs, then the attribute is set."""
    from vllm.model_executor.models.llama_eagle3 import Eagle3LlamaForCausalLM

    _start_from_vllm(monkeypatch, Eagle3LlamaForCausalLM, "__init__")
    original = Eagle3LlamaForCausalLM.__init__
    assert list(inspect.signature(original).parameters) == [
        "self",
        "vllm_config",
        "prefix",
    ]
    models.keep_eagle3_draft_lm_head()
    wrapper = Eagle3LlamaForCausalLM.__init__
    assert getattr(wrapper, ORIGINAL_ATTR) is original
    models.keep_eagle3_draft_lm_head()
    assert Eagle3LlamaForCausalLM.__init__ is wrapper

    class Stub:
        config = type("Config", (), {"draft_vocab_size": 32, "vocab_size": 128})()

    calls = []
    models._wrap_eagle3_init(lambda self, **kw: calls.append(kw))(
        Stub(), vllm_config=None, prefix=""
    )
    assert calls == [{"vllm_config": None, "prefix": ""}]
    stub = Stub()
    models._wrap_eagle3_init(lambda self, **kw: None)(stub, vllm_config=None)
    assert stub.has_own_lm_head is True


def test_final_layernorm_adds_its_helper_method():
    from vllm.model_executor.models.nano_nemotron_vl import NemotronH_Nano_VL_V2

    models.match_final_vision_layernorm()
    assert NemotronH_Nano_VL_V2._apply_vision_final_layernorm is (
        models._apply_vision_final_layernorm
    )


def test_stacked_load_weights_rewrites_compose():
    """Three fixes edit NemotronH_Nano_VL_V2.load_weights; all edits land, in any order."""
    from nemo_rl_vllm_plugin.patching import rewritten_source
    from vllm.model_executor.models.nano_nemotron_vl import NemotronH_Nano_VL_V2

    models.load_nano_vl_projector_through_hooks()
    models.match_final_vision_layernorm()
    models.route_native_radio_names_to_vision_model()
    source = rewritten_source(NemotronH_Nano_VL_V2.load_weights)
    for edits in (
        models.NANO_VL_PROJECTOR_EDITS,
        models.NANO_VL_FINAL_LAYERNORM_EDITS["load_weights"],
        models.NANO_VL_NATIVE_NAME_EDITS,
    ):
        for _, new in edits:
            assert new in source


def test_every_rewritten_function_has_a_hash_pin():
    """A rewrite left off REWRITES would run with no hash pin, so a vLLM bump that
    changed its function would go unnoticed. Load the plugin the way vLLM does, with
    every feature on, apply every change, and compare the functions it rewrote with
    REWRITES. Runs in a fresh process, so no earlier test's changes are in place."""
    import json
    import os
    import subprocess
    import sys
    import textwrap

    program = textwrap.dedent(
        """
        import importlib, inspect, json, sys
        from vllm.compilation.decorators import TorchCompileWithNoGuardsWrapper
        from vllm.plugins import load_general_plugins
        from nemo_rl_vllm_plugin import patching

        load_general_plugins()
        # Apply the changes that wait for vLLM to import their module.
        for module_name in list(patching._HOOKS.callbacks):
            importlib.import_module(module_name)

        def is_rewritten(value):
            return inspect.isfunction(value) and patching._SOURCE_ATTR in vars(value)

        found = set()
        for module_name, module in list(sys.modules.items()):
            if module is None or module_name.partition(".")[0] != "vllm":
                continue
            for attr, value in list(vars(module).items()):
                if is_rewritten(value) and value.__module__ == module_name:
                    found.add((module_name, "", attr))
                if not inspect.isclass(value) or value.__module__ != module_name:
                    continue
                # A model class's __call__ comes from _support_torch_compile, which
                # has its own row.
                try:
                    if issubclass(value, TorchCompileWithNoGuardsWrapper):
                        continue
                except TypeError:
                    pass
                for name, member in vars(value).items():
                    if is_rewritten(member):
                        found.add((module_name, value.__qualname__, name))
        print(json.dumps(sorted(found)))
        """
    )
    env = {k: v for k, v in os.environ.items() if k != "BASH_ENV"}
    env.update(VLLM_PLUGINS="nemo_rl", NRL_VLLM_COMPILE_CACHE_PER_DEVICE="1")
    result = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
    found = {tuple(t) for t in json.loads(result.stdout.strip().splitlines()[-1])}
    pinned = {(module, owner, name) for module, owner, name, _, _ in REWRITES}
    assert found == pinned, (
        f"rewritten but not in REWRITES: {sorted(found - pinned)}; "
        f"in REWRITES but not rewritten: {sorted(pinned - found)}"
    )
