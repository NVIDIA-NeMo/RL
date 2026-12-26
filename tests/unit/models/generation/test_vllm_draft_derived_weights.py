# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A refit keeps vLLM drafter weights derived from the target's in step.

vLLM can give a drafter that shares the target's lm_head a quantized copy of it
(``speculative_config.draft_lm_head_quantization``). vLLM swaps the copies out
for their source heads while weights load and re-derives them once the target's
weights are replaced (``on_target_weights_replaced``); a NeMo RL refit must do
the same, or the drafter keeps drafting with the step-0 head.

The helper tests need neither vLLM nor torch. The lifecycle tests import
``vllm_backend``, which imports vLLM eagerly, so they are marked ``vllm``.
"""

import builtins
import contextlib
import sys
from types import SimpleNamespace

import pytest

from nemo_rl.models.generation.vllm import draft_derived_weights
from nemo_rl.models.generation.vllm.draft_derived_weights import (
    QuantizedLmHeadSwap,
    refresh_target_derived_draft_weights,
)

LM_HEAD_MODULE = "vllm.model_executor.layers.quantization.online.lm_head"


def _fake_swap_fns(monkeypatch, calls):
    def share(model):
        calls.append(("share", model))

    def restore(model, refresh=True):
        calls.append(("restore", model, refresh))

    monkeypatch.setattr(
        draft_derived_weights, "_lm_head_copy_swap_fns", lambda: (share, restore)
    )


def _no_swap_fns_expected(monkeypatch):
    def fail():
        raise AssertionError("no drafter: vLLM's swap helpers must not be loaded")

    monkeypatch.setattr(draft_derived_weights, "_lm_head_copy_swap_fns", fail)


def test_swap_moves_copies_out_and_back_without_refreshing(monkeypatch):
    calls = []
    _fake_swap_fns(monkeypatch, calls)
    draft = object()
    swap = QuantizedLmHeadSwap()

    assert swap.start(draft)
    assert swap.active
    swap.restore()
    assert not swap.active
    # Idempotent: the lifecycle restores in finalize and again on exit.
    swap.restore()

    assert calls == [("share", draft), ("restore", draft, False)]


def test_swap_is_a_no_op_without_a_drafter(monkeypatch):
    _no_swap_fns_expected(monkeypatch)
    swap = QuantizedLmHeadSwap()
    assert not swap.start(None)
    assert not swap.active
    swap.restore()


def test_swap_is_a_no_op_with_a_vllm_without_lm_head_copies(monkeypatch):
    monkeypatch.setattr(draft_derived_weights, "_lm_head_copy_swap_fns", lambda: None)
    swap = QuantizedLmHeadSwap()
    assert not swap.start(object())
    swap.restore()


def test_swap_cannot_start_twice(monkeypatch):
    calls = []
    _fake_swap_fns(monkeypatch, calls)
    swap = QuantizedLmHeadSwap()
    swap.start(object())
    with pytest.raises(RuntimeError, match="twice"):
        swap.start(object())


def test_swap_restores_after_a_failed_share(monkeypatch):
    calls = []

    def share(model):
        calls.append("share")
        raise ValueError("boom")

    def restore(model, refresh=True):
        calls.append(("restore", refresh))

    monkeypatch.setattr(
        draft_derived_weights, "_lm_head_copy_swap_fns", lambda: (share, restore)
    )
    swap = QuantizedLmHeadSwap()
    with pytest.raises(ValueError, match="boom"):
        swap.start(object())
    swap.restore()
    assert calls == ["share", ("restore", False)]


def test_swap_fns_are_none_when_vllm_has_no_lm_head_copies(monkeypatch):
    original_import = builtins.__import__

    def no_lm_head_module(name, globals=None, locals=None, fromlist=(), level=0):
        if name == LM_HEAD_MODULE:
            raise ModuleNotFoundError(f"No module named {name!r}")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.delitem(sys.modules, LM_HEAD_MODULE, raising=False)
    monkeypatch.setattr(builtins, "__import__", no_lm_head_module)
    assert draft_derived_weights._lm_head_copy_swap_fns() is None


def test_swap_fns_are_none_when_the_helpers_are_missing(monkeypatch):
    # An older vLLM with the module but without the swap helpers.
    monkeypatch.setitem(sys.modules, LM_HEAD_MODULE, SimpleNamespace())
    assert draft_derived_weights._lm_head_copy_swap_fns() is None


def test_swap_fns_come_from_vllm(monkeypatch):
    def share(model):
        pass

    def restore(model, refresh=True):
        pass

    fake = SimpleNamespace(
        share_source_lm_heads=share, restore_quantized_lm_heads=restore
    )
    monkeypatch.setitem(sys.modules, LM_HEAD_MODULE, fake)
    assert draft_derived_weights._lm_head_copy_swap_fns() == (share, restore)


def test_refresh_calls_the_runner_hook_once():
    calls = []
    runner = SimpleNamespace(on_target_weights_replaced=lambda: calls.append("hook"))
    assert refresh_target_derived_draft_weights(runner)
    assert calls == ["hook"]


@pytest.mark.parametrize(
    "runner",
    [SimpleNamespace(), SimpleNamespace(on_target_weights_replaced=None)],
    ids=["no_hook", "not_callable"],
)
def test_refresh_without_a_runner_hook_does_nothing(runner):
    assert not refresh_target_derived_draft_weights(runner)


@pytest.mark.vllm
def test_swap_with_vllms_helpers(monkeypatch):
    torch = pytest.importorskip("torch")
    from vllm.model_executor.layers.quantization.online import lm_head as lm_head_module
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    # Fail, not skip: the refit silently drops the swap and the refresh when the
    # pinned vLLM lacks these.
    assert callable(getattr(GPUModelRunner, "on_target_weights_replaced", None))

    source = torch.nn.Linear(4, 8, bias=False)
    copy = torch.nn.Linear(4, 8, bias=False)
    draft = torch.nn.Module()
    draft.lm_head = copy
    monkeypatch.setitem(lm_head_module._SOURCES, copy, (source, "fp8"))
    refreshed = []
    monkeypatch.setattr(
        lm_head_module, "refresh_quantized_lm_heads", lambda m: refreshed.append(m)
    )

    swap = QuantizedLmHeadSwap()
    assert swap.start(draft)
    assert draft.lm_head is source
    swap.restore()
    assert draft.lm_head is copy
    assert refreshed == []


# Lifecycle: the copies are swapped out for the whole refit and back in before
# the runner hook re-derives them from the target's final weights.


def _lifecycle_extension(monkeypatch, order, *, draft, layerwise):
    import torch

    from nemo_rl.models.generation.vllm import vllm_backend

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    target = torch.nn.Module()
    ext.device = torch.device("cpu")
    ext.model_config = object()
    ext.model_runner = SimpleNamespace(
        model=target,
        vllm_config=SimpleNamespace(
            quant_config=None, model_config=SimpleNamespace(architectures=[])
        ),
        get_draft_model=lambda: draft,
        on_target_weights_replaced=lambda: order.append("hook"),
    )
    ext._refit_unusable_reason = None
    ext._uses_native_layerwise_refit = lambda transport: layerwise
    ext._maybe_process_draft_after_loading = lambda process: order.append(
        "finalize_draft"
    )
    ext._maybe_process_mtp_drafter_after_loading = lambda: order.append("mtp")

    def share(model):
        assert model is draft
        order.append("swap_out")

    def restore(model, refresh=True):
        assert model is draft
        order.append(("swap_in", refresh))

    monkeypatch.setattr(
        draft_derived_weights, "_lm_head_copy_swap_fns", lambda: (share, restore)
    )
    monkeypatch.setattr(
        "vllm.config.set_current_vllm_config", lambda _: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.utils.process_weights_after_loading",
        lambda model, config, device: order.append(
            "finalize_target" if model is target else "finalize_other"
        ),
    )
    if layerwise:
        from vllm.model_executor.model_loader import reload as layerwise_reload

        ext._validate_native_layerwise_refit = lambda transport=None: None
        ext._uses_deepseek_v4_fp8_refit = lambda: False
        ext._get_native_layerwise_reload_targets = lambda: [target]
        monkeypatch.setattr(
            layerwise_reload,
            "initialize_layerwise_reload",
            lambda model: order.append("init_reload"),
        )
        monkeypatch.setattr(
            layerwise_reload,
            "finalize_layerwise_reload",
            lambda model, config: order.append("finalize_target"),
        )
        for name in (
            "finalize_radio_layerscale_loading",
            "_process_mxfp8_modules_after_native_reload",
            "_refresh_hpc_modules_after_layerwise_reload",
        ):
            monkeypatch.setattr(vllm_backend, name, lambda *args, **kwargs: None)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: order.append("sync"))
    return ext


@pytest.mark.vllm
@pytest.mark.parametrize("layerwise", [False, True], ids=["legacy", "layerwise"])
def test_refit_swaps_copies_out_and_refreshes_them_after_finalize(
    monkeypatch, layerwise
):
    order = []
    draft = object()
    ext = _lifecycle_extension(monkeypatch, order, draft=draft, layerwise=layerwise)

    with ext._weight_update_lifecycle("collective") as finalize:
        order.append("load")
        finalize()

    expected = [
        "swap_out",
        "load",
        "finalize_target",
        "finalize_draft",
        "mtp",
        ("swap_in", False),
        "hook",
    ]
    if layerwise:
        expected = ["init_reload", *expected, "sync"]
    assert order == expected


@pytest.mark.vllm
@pytest.mark.parametrize("layerwise", [False, True], ids=["legacy", "layerwise"])
def test_failed_refit_swaps_copies_back_without_refreshing(monkeypatch, layerwise):
    order = []
    draft = object()
    ext = _lifecycle_extension(monkeypatch, order, draft=draft, layerwise=layerwise)
    if layerwise:
        from nemo_rl.models.generation.vllm import vllm_backend

        monkeypatch.setattr(vllm_backend, "_abort_layerwise_reload", lambda root: None)

    with pytest.raises(ValueError, match="transport failed"):
        with ext._weight_update_lifecycle("collective"):
            order.append("load")
            raise ValueError("transport failed")

    assert ("swap_in", False) in order
    assert order.count(("swap_in", False)) == 1
    assert "hook" not in order
    assert (
        order.index("swap_out") < order.index("load") < order.index(("swap_in", False))
    )


@pytest.mark.vllm
def test_refit_without_a_drafter_still_calls_the_runner_hook(monkeypatch):
    order = []
    ext = _lifecycle_extension(monkeypatch, order, draft=None, layerwise=False)
    _no_swap_fns_expected(monkeypatch)

    with ext._weight_update_lifecycle("collective") as finalize:
        finalize()

    assert order == ["finalize_target", "finalize_draft", "mtp", "hook"]
