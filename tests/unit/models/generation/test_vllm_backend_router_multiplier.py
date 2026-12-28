# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

import contextlib
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.vllm

MULTIPLIER = 0.25


class _FoldingMoE(torch.nn.Module):
    """Mimics vLLM Muse Spark's one-shot router output-multiplier fold."""

    def __init__(self):
        super().__init__()
        self.router = torch.nn.Linear(2, 2, bias=False)
        self.router_output_multiplier = MULTIPLIER
        self.moe_router = SimpleNamespace(router_output_multiplier=MULTIPLIER)

    def fold_router_output_multiplier(self):
        if self.router_output_multiplier is None:
            return
        with torch.no_grad():
            self.router.weight.mul_(self.router_output_multiplier)
        self.router_output_multiplier = None
        self.moe_router.router_output_multiplier = None


class _GatedResidual(torch.nn.Module):
    """Mimics vLLM Muse Spark's residual connection, which caches its coefficients."""

    def __init__(self):
        super().__init__()
        self.gate = torch.nn.Parameter(torch.zeros(2))
        self.materialize_coefficients()

    def materialize_coefficients(self):
        beta = torch.sigmoid(self.gate.detach().float())
        self.register_buffer("beta", beta, persistent=False)
        self.register_buffer("alpha", torch.sqrt(1 - beta**2), persistent=False)


def _model_config(**text_config):
    return SimpleNamespace(hf_text_config=SimpleNamespace(**text_config))


def test_rearm_makes_refit_fold_again():
    from nemo_rl.models.generation.vllm.vllm_backend import (
        _rearm_router_output_multiplier,
    )

    moe = _FoldingMoE()
    model = torch.nn.Sequential(moe)
    config = _model_config(output_multiplier=MULTIPLIER)
    raw = torch.ones(2, 2)

    for _ in range(2):  # initial load, then a refit with unfolded weights
        with torch.no_grad():
            moe.router.weight.copy_(raw)
        _rearm_router_output_multiplier(model, config)
        moe.fold_router_output_multiplier()
        torch.testing.assert_close(moe.router.weight, raw * MULTIPLIER)
    assert moe.moe_router.router_output_multiplier is None


def test_rearm_is_noop_before_first_fold_and_without_multiplier():
    from nemo_rl.models.generation.vllm.vllm_backend import (
        _rearm_router_output_multiplier,
    )

    moe = _FoldingMoE()
    _rearm_router_output_multiplier(
        torch.nn.Sequential(moe), _model_config(output_multiplier=0.5)
    )
    assert moe.router_output_multiplier == MULTIPLIER  # armed modules are untouched

    moe.fold_router_output_multiplier()
    _rearm_router_output_multiplier(torch.nn.Sequential(moe), _model_config())
    assert (
        moe.router_output_multiplier is None
    )  # no multiplier in config: nothing to re-arm


RAW_GATE = torch.tensor([[1.0, -2.0], [3.0, 0.5]])


def _loaded_moe() -> _FoldingMoE:
    """A gate after its first load: weight folded, multiplier cleared."""
    moe = _FoldingMoE()
    with torch.no_grad():
        moe.router.weight.copy_(RAW_GATE)
    moe.fold_router_output_multiplier()
    return moe


def test_layerwise_refit_folds_a_gate_weight_the_refit_replaced():
    from nemo_rl.models.generation.vllm.vllm_backend import (
        _fold_router_output_multiplier,
        _unfold_router_output_multiplier,
    )

    moe = _loaded_moe()
    model = torch.nn.Sequential(moe)
    config = _model_config(output_multiplier=MULTIPLIER)

    for scale in (2.0, 3.0):  # two refits, each with new unfolded weights
        unfolded = _unfold_router_output_multiplier(model, config)
        assert unfolded == [moe]
        assert moe.router_output_multiplier == MULTIPLIER
        assert moe.moe_router.router_output_multiplier == MULTIPLIER
        with torch.no_grad():
            moe.router.weight.copy_(RAW_GATE * scale)  # what the transport loads
        _fold_router_output_multiplier(unfolded)
        torch.testing.assert_close(moe.router.weight, RAW_GATE * scale * MULTIPLIER)
        assert moe.router_output_multiplier is None
        assert moe.moe_router.router_output_multiplier is None


def test_layerwise_refit_keeps_a_gate_weight_the_refit_did_not_replace():
    from nemo_rl.models.generation.vllm.vllm_backend import (
        _fold_router_output_multiplier,
        _unfold_router_output_multiplier,
    )

    moe = _loaded_moe()
    model = torch.nn.Sequential(moe)
    config = _model_config(output_multiplier=MULTIPLIER)

    for _ in range(2):
        unfolded = _unfold_router_output_multiplier(model, config)
        torch.testing.assert_close(moe.router.weight, RAW_GATE)
        _fold_router_output_multiplier(unfolded)
        torch.testing.assert_close(moe.router.weight, RAW_GATE * MULTIPLIER)
    assert moe.router_output_multiplier is None


def test_unfold_skips_models_without_a_folded_gate():
    from nemo_rl.models.generation.vllm.vllm_backend import (
        _unfold_router_output_multiplier,
    )

    # No folding hook: the model config is never read.
    plain = torch.nn.Sequential(torch.nn.Linear(2, 2))
    assert _unfold_router_output_multiplier(plain, object()) == []

    armed = _FoldingMoE()  # its first fold has not happened
    before = armed.router.weight.detach().clone()
    assert (
        _unfold_router_output_multiplier(
            torch.nn.Sequential(armed), _model_config(output_multiplier=0.5)
        )
        == []
    )
    assert armed.router_output_multiplier == MULTIPLIER
    torch.testing.assert_close(armed.router.weight, before)

    folded = _loaded_moe()  # no multiplier in config: nothing to undo
    assert (
        _unfold_router_output_multiplier(torch.nn.Sequential(folded), _model_config())
        == []
    )
    assert folded.router_output_multiplier is None
    torch.testing.assert_close(folded.router.weight, RAW_GATE * MULTIPLIER)


@pytest.mark.parametrize("transport", ["ipc", "collective", "nccl_reshard"])
def test_layerwise_weight_update_refreshes_derived_state(monkeypatch, transport):
    """A layerwise refit folds the router gate once and refreshes residual coefficients."""
    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        UnquantizedMoeBackend,
    )
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod,
    )

    from nemo_rl.models.generation.vllm import vllm_backend

    quant_method = UnquantizedFusedMoEMethod.__new__(UnquantizedFusedMoEMethod)
    quant_method.unquantized_backend = UnquantizedMoeBackend("FlashInfer TRTLLM")
    experts = torch.nn.Module()
    experts.__dict__["quant_method"] = quant_method
    experts.expert_placement_strategy = "linear"
    moe = _loaded_moe()
    model = torch.nn.Module()
    model.add_module("experts", experts)
    model.add_module("moe", moe)
    residual = _GatedResidual()
    model.add_module("residual", residual)
    alpha, beta = residual.alpha, residual.beta

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        model=model,
        vllm_config=SimpleNamespace(
            kernel_config=SimpleNamespace(moe_backend="auto"), quant_config=None
        ),
    )
    ext.model_config = _model_config(output_multiplier=MULTIPLIER)
    ext.device = torch.device("cpu")
    ext._maybe_process_mtp_drafter_after_loading = lambda: None
    ext._uses_fp8_kv_cache = lambda: False

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        "vllm.config.set_current_vllm_config", lambda _: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.reload.initialize_layerwise_reload",
        lambda _module: None,
    )
    # vLLM's layerwise finalizer does not fold the router output multiplier.
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.reload.finalize_layerwise_reload",
        lambda _model, _config: None,
    )
    monkeypatch.setattr(
        vllm_backend, "_refresh_hpc_modules_after_layerwise_reload", lambda _model: None
    )

    for scale in (2.0, 3.0):
        with ext._weight_update_lifecycle(transport) as finalize:
            assert moe.router_output_multiplier == MULTIPLIER  # armed for the reload
            with torch.no_grad():
                moe.router.weight.copy_(RAW_GATE * scale)  # the refit's weight
                residual.gate.fill_(scale)
            finalize()
        torch.testing.assert_close(moe.router.weight, RAW_GATE * scale * MULTIPLIER)
        expected_beta = torch.sigmoid(torch.full((2,), scale))
        torch.testing.assert_close(residual.beta, expected_beta)
        torch.testing.assert_close(residual.alpha, torch.sqrt(1 - expected_beta**2))
        assert residual.alpha is alpha and residual.beta is beta  # updated in place
        assert moe.router_output_multiplier is None
        assert moe.moe_router.router_output_multiplier is None
