# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
import gc
import weakref
from types import SimpleNamespace

import pytest
import torch
from torch import nn

try:
    import nemo_automodel  # noqa: F401
except ImportError:
    pytest.skip("nemo_automodel not available", allow_module_level=True)

from nemo_automodel.components.moe.megatron.token_dispatcher import (
    MoEFlexTokenDispatcher,
)

from nemo_rl.models.automodel.utils import (
    move_optimizer_state_to_device,
    release_moe_dispatcher_state,
    resolve_model_class,
)
from nemo_rl.models.policy.workers.automodel_policy_worker import (
    AutomodelPolicyWorkerImpl,
)
from nemo_rl.models.value.workers.automodel_value_worker import (
    AutomodelValueWorkerImpl,
)


@pytest.mark.automodel
@pytest.mark.parametrize(
    ("model_type", "class_name"),
    [
        ("qwen2_5_vl", "nemo_image_text"),
        ("qwen2_5_omni", "nemo_text_waveform"),
        ("unknown_model", "nemo_causal_lm"),
    ],
)
def test_resolve_model_class_maps_model_type_to_loader(
    monkeypatch: pytest.MonkeyPatch, model_type: str, class_name: str
) -> None:
    """An unmapped model type falls back to the causal-LM loader."""
    classes = {
        "nemo_image_text": object(),
        "nemo_text_waveform": object(),
        "nemo_causal_lm": object(),
    }
    monkeypatch.setattr(
        "nemo_rl.models.automodel.utils.AUTOMODEL_FACTORY",
        {
            "qwen2_5_vl": classes["nemo_image_text"],
            "qwen2_5_omni": classes["nemo_text_waveform"],
        },
    )
    monkeypatch.setattr(
        "nemo_rl.models.automodel.utils.NeMoAutoModelForCausalLM",
        classes["nemo_causal_lm"],
    )

    assert resolve_model_class(model_type) is classes[class_name]


@pytest.mark.automodel
def test_resolve_model_class_routes_gemma4_unified_to_image_text_model():
    assert "ImageTextToText" in resolve_model_class("gemma4_unified").__name__


def _experts_with_manager(manager: SimpleNamespace) -> nn.Module:
    """An experts-like module holding a dispatcher the way Automodel does.

    The dispatcher is a plain attribute, not a submodule, and is built without
    __init__ because a real one needs an expert-parallel process group.
    """
    dispatcher = MoEFlexTokenDispatcher.__new__(MoEFlexTokenDispatcher)
    dispatcher._comm_manager = manager
    experts = nn.Linear(2, 2)
    experts.token_dispatcher = dispatcher
    return experts


@pytest.mark.automodel
def test_release_moe_dispatcher_state_clears_shared_and_per_layer_managers():
    """A manager shared by several layers is cleared once; config attrs stay."""
    shared = SimpleNamespace(
        num_experts=8,
        routing_map=torch.ones(4, 8, dtype=torch.bool),
        token_probs=torch.rand(4, 8),
        dispatched_probs=torch.rand(6),
        tokens_per_expert=torch.ones(8, dtype=torch.long),
        handle=object(),
        num_permuted_tokens=torch.tensor(6),
    )
    per_layer = SimpleNamespace(
        num_experts=8,
        token_probs=torch.rand(4, 2),
        token_indices=torch.zeros(4, 2, dtype=torch.long),
        dispatched_indices=torch.zeros(3, 2, dtype=torch.long),
        dispatched_routing_map=None,
        reversed_mapping_for_combine=torch.arange(3),
    )
    model = nn.Sequential(
        _experts_with_manager(shared),
        _experts_with_manager(shared),
        _experts_with_manager(per_layer),
        nn.Linear(2, 2),
    )

    assert release_moe_dispatcher_state(model) == 6 + 4

    for manager in (shared, per_layer):
        assert manager.num_experts == 8
        assert manager.token_probs is None
    assert shared.routing_map is None
    assert shared.dispatched_probs is None
    assert shared.tokens_per_expert is None
    assert shared.handle is None
    assert shared.num_permuted_tokens is None
    assert per_layer.token_indices is None
    assert per_layer.dispatched_indices is None
    assert per_layer.reversed_mapping_for_combine is None
    # A second call has nothing left to clear.
    assert release_moe_dispatcher_state(model) == 0


@pytest.mark.automodel
def test_release_moe_dispatcher_state_frees_activations_held_by_grad_fn():
    """Dispatch state with a grad_fn keeps saved activations alive until cleared.

    This mirrors the leak: after backward, ``token_probs`` comes from the
    activation-checkpoint recompute and its graph still holds the activations
    that the recompute saved.
    """
    hidden = torch.randn(16, 32, requires_grad=True)
    activation = hidden * 2.0
    activation_ref = weakref.ref(activation)
    # sigmoid saves its output, matmul saves ``activation``.
    weight = torch.randn(32, 8, requires_grad=True)
    probs = (activation @ weight).sigmoid()
    manager = SimpleNamespace(token_probs=probs, dispatched_probs=probs * 1.0)
    model = nn.Sequential(_experts_with_manager(manager))
    del activation, probs
    gc.collect()
    assert activation_ref() is not None

    assert release_moe_dispatcher_state(model) == 2
    gc.collect()
    assert activation_ref() is None


@pytest.mark.automodel
def test_release_moe_dispatcher_state_ignores_dense_models():
    """Models without MoE dispatchers are a no-op."""
    model = nn.Sequential(nn.Linear(2, 2), nn.ReLU())
    model[0].token_dispatcher = None
    assert release_moe_dispatcher_state(model) == 0


@pytest.mark.automodel
@pytest.mark.parametrize(
    "worker_cls", [AutomodelPolicyWorkerImpl, AutomodelValueWorkerImpl]
)
def test_move_optimizer_to_device_invalidates_plans_only_when_device_changes(
    worker_cls: type,
) -> None:
    """No-op same-device calls keep cached plans; cross-device moves drop them first."""
    param = nn.Parameter(torch.ones(4))
    optimizer = torch.optim.AdamW([param], lr=1e-2)
    param.grad = torch.ones_like(param)
    optimizer.step()

    sentinel_plan = [object()]
    optimizer.__dict__["_nemo_fused_adam_plans"] = sentinel_plan

    worker = object.__new__(worker_cls)
    worker.optimizer = optimizer

    # Same-device move (e.g. prepare_for_training when offload is disabled) keeps plan.
    worker.move_optimizer_to_device("cpu")
    assert optimizer.__dict__.get("_nemo_fused_adam_plans") is sentinel_plan
    assert optimizer.state[param]["exp_avg"].device.type == "cpu"

    # Cross-device move drops cached plan before replacing state tensors.
    worker.move_optimizer_to_device("meta")
    assert "_nemo_fused_adam_plans" not in optimizer.__dict__
    assert optimizer.state[param]["exp_avg"].device.type == "meta"


@pytest.mark.automodel
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FusedAdam")
def test_move_optimizer_state_to_device_keeps_te_fused_adam_state_updated() -> None:
    """End-to-end check against Automodel's apply_te_patches() cached FusedAdam step.

    Verifies that offloading to CPU and restoring to CUDA between steps neither
    pins stale GPU state buffers nor freezes optimizer.state / state_dict() at
    Step 2 values, while same-device("cuda") calls preserve the cached plan.
    """
    try:
        import transformer_engine.pytorch.optimizers.fused_adam as te_optim
    except ImportError as exc:
        pytest.skip(f"Transformer Engine FusedAdam unavailable: {exc}")
    from nemo_automodel.shared.te_patches import apply_te_patches

    apply_te_patches()

    def _make_pair() -> tuple[nn.Parameter, torch.optim.Optimizer]:
        torch.manual_seed(0)
        p = nn.Parameter(torch.randn(64, 64, device="cuda", dtype=torch.bfloat16))
        opt = te_optim.FusedAdam(
            [p],
            lr=1e-2,
            master_weights=True,
            store_param_remainders=True,
            exp_avg_dtype=torch.bfloat16,
            exp_avg_sq_dtype=torch.bfloat16,
        )
        return p, opt

    p_offload, opt_offload = _make_pair()
    p_ref, opt_ref = _make_pair()
    step2_gpu_exp_avg_ref: weakref.ReferenceType[torch.Tensor] | None = None

    for step in range(1, 4):
        torch.manual_seed(100 + step)
        grad = torch.randn_like(p_ref)

        if step > 1:
            move_optimizer_state_to_device(opt_offload, "cpu")
            gc.collect()
            if step == 3:
                assert step2_gpu_exp_avg_ref is not None
                assert step2_gpu_exp_avg_ref() is None
            move_optimizer_state_to_device(opt_offload, "cuda")

        # prepare_for_training() calls move_optimizer_to_device("cuda") unconditionally;
        # when already on CUDA, an existing cached plan must stay intact.
        if step == 2:
            p_offload.grad = grad.clone()
            opt_offload.step()
            plan_after_step2 = opt_offload.__dict__.get("_nemo_fused_adam_plans")
            assert plan_after_step2 is not None and plan_after_step2[0] is not None
            plan_after_step2_id = id(plan_after_step2)
            del plan_after_step2
            move_optimizer_state_to_device(opt_offload, "cuda")
            assert (
                id(opt_offload.__dict__.get("_nemo_fused_adam_plans"))
                == plan_after_step2_id
            )
            step2_gpu_exp_avg_ref = weakref.ref(opt_offload.state[p_offload]["exp_avg"])
        else:
            p_offload.grad = grad.clone()
            opt_offload.step()

        p_ref.grad = grad.clone()
        opt_ref.step()

    torch.testing.assert_close(p_offload, p_ref)
    for key in ("exp_avg", "exp_avg_sq", "master_param"):
        torch.testing.assert_close(
            opt_offload.state[p_offload][key], opt_ref.state[p_ref][key]
        )
        torch.testing.assert_close(
            opt_offload.state_dict()["state"][0][key],
            opt_ref.state_dict()["state"][0][key],
        )
