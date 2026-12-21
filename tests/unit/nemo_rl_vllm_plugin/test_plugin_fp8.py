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

"""fp8 refit in nemo_rl_vllm_plugin.fp8: which change applies to which config."""

import importlib
import subprocess
import sys
import textwrap

import pytest
from nemo_rl_vllm_plugin import envs, fp8
from nemo_rl_vllm_plugin.patching import ORIGINAL_ATTR, import_now
from nemo_rl_vllm_plugin.versions import implementation

WEIGHTS = "fp8 refit keeps linear and MoE parameters"
MXFP8 = "MXFP8 refit keeps linear and MoE parameters"
KV_SCALES = "fp8 KV cache keeps k/v scales for refit"


@pytest.fixture
def fp8_env(monkeypatch):
    """Set NRL_VLLM_FP8_CONFIG to a config, as init_fp8 does for vLLM's processes."""
    monkeypatch.setattr(fp8, "current", None)
    monkeypatch.delenv(envs.FP8_CONFIG, raising=False)

    def set_config(**fields):
        monkeypatch.setattr(fp8, "current", None)
        monkeypatch.setenv(envs.FP8_CONFIG, fp8.FP8Config(**fields).to_env())

    return set_config


def _applied() -> set[str]:
    return {change.name for change in fp8.CHANGES if change.enabled()}


def test_no_fp8_config_applies_nothing(fp8_env):
    assert fp8.config() is None
    assert _applied() == set()


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({}, {WEIGHTS}),
        ({"is_mx": True}, {WEIGHTS, MXFP8}),
        ({"kv_cache_dtype": "fp8"}, {WEIGHTS, KV_SCALES}),
        ({"kv_cache_dtype": "fp8_e4m3"}, {WEIGHTS, KV_SCALES}),
        # Dynamic caches have no per-tensor k/v scales to refit.
        ({"kv_cache_dtype": "fp8_ds_mla"}, {WEIGHTS}),
        ({"kv_cache_dtype": "fp8_per_token_head"}, {WEIGHTS}),
        # vLLM's reload API runs the post-load steps itself.
        (
            {"refit_with_reload_api": True, "is_mx": True, "kv_cache_dtype": "fp8"},
            set(),
        ),
        ({"use_fp8_weights": False, "is_mx": True, "kv_cache_dtype": "fp8"}, set()),
    ],
)
def test_each_config_applies_the_changes_it_needs(fp8_env, fields, expected):
    fp8_env(**fields)
    assert _applied() == expected


def test_config_is_read_from_the_env_once_and_an_installed_one_wins(
    fp8_env, monkeypatch
):
    fp8_env(is_mx=True, kv_cache_dtype="fp8")
    assert fp8.config() == fp8.FP8Config(is_mx=True, kv_cache_dtype="fp8")

    monkeypatch.setenv(envs.FP8_CONFIG, fp8.FP8Config().to_env())
    assert fp8.config().is_mx  # kept from the first read

    installed = fp8.FP8Config(use_weight_pow2_scale=True)
    fp8.current = installed
    assert fp8.config() is installed


# vLLM attributes the changes replace, as (module, class or None, attribute).
_TARGETS = [
    (fp8.FP8, "Fp8LinearMethod", "process_weights_after_loading"),
    (fp8.FP8, "Fp8MoEMethod", "process_weights_after_loading"),
    (fp8.MODELOPT, "ModelOptLinearMethod", "process_weights_after_loading"),
    (fp8.MODELOPT, "ModelOptMxFp8FusedMoE", "create_weights"),
    (fp8.MODELOPT, "ModelOptMxFp8FusedMoE", "process_weights_after_loading"),
    (fp8.MODELOPT, "ModelOptMxFp8FusedMoE", "apply_monolithic"),
    (fp8.KV_CACHE, "BaseKVCacheMethod", "process_weights_after_loading"),
]


@pytest.fixture
def vllm_targets(monkeypatch):
    """The attributes the fp8 changes replace, each restored after the test."""
    owners = []
    for module_name, class_name, attribute in _TARGETS:
        owner = importlib.import_module(module_name)
        if class_name is not None:
            owner = getattr(owner, class_name)
        monkeypatch.setattr(owner, attribute, getattr(owner, attribute))
        owners.append((owner, attribute))
    return owners


@pytest.mark.vllm
def test_every_change_replaces_its_vllm_targets(vllm_targets):
    originals = {(id(o), a): getattr(o, a) for o, a in vllm_targets}
    with import_now():
        for change in fp8.CHANGES:
            apply = implementation(change)
            apply()
            apply()  # a second apply leaves the first in place

    for owner, attribute in vllm_targets:
        replaced = getattr(owner, attribute)
        assert getattr(replaced, ORIGINAL_ATTR) is originals[(id(owner), attribute)]


def test_wrappers_import_fp8_refit_on_their_first_call_not_before():
    """vLLM runs the hooks mid-import; fp8_refit imports more of vLLM, which would be a
    circular import then (seen with Qwen3 and the fp8 KV cache on vLLM 0.33)."""
    builds = []

    def build(original):
        builds.append(original)
        return lambda *args: ("built", original(*args))

    wrapper = fp8._built_on_first_call(build)(lambda x: x + 1)
    assert builds == []
    assert wrapper(1) == ("built", 2)
    assert wrapper(2) == ("built", 3)
    assert len(builds) == 1


def test_applying_the_hooks_does_not_import_fp8_refit():
    """Run in a fresh process with vLLM's modules faked, so the import is visible."""
    script = textwrap.dedent(
        """
        import sys, types
        from nemo_rl_vllm_plugin import fp8

        def method_class():
            return type("M", (), {
                "process_weights_after_loading": lambda self, layer: None,
                "create_weights": lambda self, *a: None,
                "apply_monolithic": lambda self, *a: None,
            })

        def fake(name, **attrs):
            parts = name.split(".")
            for i in range(1, len(parts) + 1):
                path = ".".join(parts[:i])
                module = sys.modules.setdefault(path, types.ModuleType(path))
                if i > 1:
                    setattr(sys.modules[".".join(parts[:i - 1])], parts[i - 1], module)
            module.__dict__.update(attrs)

        fake(fp8.FP8, Fp8LinearMethod=method_class(), Fp8MoEMethod=method_class())
        fake(fp8.MODELOPT, ModelOptLinearMethod=method_class(),
             ModelOptMxFp8FusedMoE=method_class())
        fake(fp8.KV_CACHE, BaseKVCacheMethod=method_class())

        fp8.keep_fp8_parameters()
        fp8.keep_mxfp8_parameters()
        fp8.keep_kv_cache_scales()
        fp8.keep_fp8_parameters_v0_35()  # already wrapped: nothing changes
        fp8.keep_mxfp8_parameters_v0_35()
        assert "nemo_rl_vllm_plugin.fp8_refit" not in sys.modules
        print("ok")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
