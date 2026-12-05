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

"""Behavior of the routed-experts capture fixes in nemo_rl_vllm_plugin.moe."""

import importlib.util
from types import SimpleNamespace

import pytest
from nemo_rl_vllm_plugin import moe
from nemo_rl_vllm_plugin.patching import rewrite


class _Monolithic:
    moe_config = object()

    def __init__(self, supports):
        self.supports = supports

    def supports_routing_replay_capture(self):
        return self.supports


class _Sink:
    def __init__(self, moe_config, fn):
        self.moe_config = moe_config
        self.capture_fn = fn


class _Router:
    def __init__(self):
        self.bound = None

    def set_capture_fn(self, fn):
        self.bound = fn


@pytest.fixture
def bind(tmp_path):
    """A stand-in for vLLM's binder around the edited block, with the fix applied."""
    path = tmp_path / "routed_experts_capturer_stand_in.py"
    path.write_text(
        "def bind(module, quant_method, fused_experts, capture_fn, "
        "FusedMoEExpertsMonolithic, BaseRouter):\n"
        "    num_bound = 0\n"
        "    if True:\n"
        "        if quant_method.is_monolithic:\n"
        + moe.ROUTER_FALLBACK_EDITS[0][0]
        + "        return num_bound\n"
    )
    spec = importlib.util.spec_from_file_location("routed_experts_stand_in", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.RoutedExpertsSink = _Sink
    assert rewrite(module, "bind", moe.ROUTER_FALLBACK_EDITS)
    return module.bind


def _new_module(router):
    return SimpleNamespace(
        router=router, routed_experts=SimpleNamespace(routing_sink=None)
    )


_QUANT_METHOD = SimpleNamespace(is_monolithic=True)


def test_router_fallback_keeps_in_kernel_capture_when_supported(bind):
    kernel, router, capture_fn = _Monolithic(True), _Router(), object()
    module = _new_module(router)
    assert bind(module, _QUANT_METHOD, kernel, capture_fn, _Monolithic, _Router) == 1
    sink = module.routed_experts.routing_sink
    assert sink.capture_fn is capture_fn and sink.moe_config is kernel.moe_config
    assert router.bound is None


def test_router_fallback_binds_router_for_unsupported_kernel(bind):
    kernel, router, capture_fn = _Monolithic(False), _Router(), object()
    module = _new_module(router)
    assert bind(module, _QUANT_METHOD, kernel, capture_fn, _Monolithic, _Router) == 1
    assert module.routed_experts.routing_sink is None and router.bound is capture_fn


def test_router_fallback_still_rejects_a_kernel_without_a_router(bind):
    module = _new_module(object())
    with pytest.raises(ValueError, match="not supported with monolithic"):
        bind(module, _QUANT_METHOD, _Monolithic(False), object(), _Monolithic, _Router)
