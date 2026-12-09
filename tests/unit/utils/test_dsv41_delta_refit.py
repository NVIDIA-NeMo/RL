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

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from nemo_rl.utils import dsv41_delta_refit as delta


def test_delta_refit_unit_partition_and_drops():
    names = [
        "embed_tokens.weight",
        "layers.0.self_attn.q_proj.weight",
        "layers.0.ffn.experts.3.w1.weight",
        "layers.1.self_attn.o_proj.weight",
        "layers.1.ffn.experts.7.w2.weight",
        "lm_head.weight",
    ]
    num_layers = delta.num_layers_of(names)
    assert num_layers == 2
    assert delta.num_units(num_layers) == 5
    assert delta.unit_of("layers.0.self_attn.q_proj.weight", num_layers) == 0
    assert delta.unit_of("layers.0.ffn.experts.3.w1.weight", num_layers) == 1
    assert delta.unit_of("layers.1.self_attn.o_proj.weight", num_layers) == 2
    assert delta.unit_of("layers.1.ffn.experts.7.w2.weight", num_layers) == 3
    assert delta.unit_of("embed_tokens.weight", num_layers) == 4
    assert delta.unit_of("lm_head.weight", num_layers) == 4
    assert delta.engine_drops("mtp.layers.0.weight")
    assert delta.engine_drops("vision.patch.weight")
    assert not delta.engine_drops("layers.0.self_attn.q_proj.weight")


def test_delta_refit_fingerprint_detects_change_and_zero_sign_free():
    tensor = torch.arange(64, dtype=torch.bfloat16).reshape(8, 8)
    fp0 = delta.fingerprint(tensor).clone()
    fp1 = delta.fingerprint(tensor).clone()
    assert torch.equal(fp0, fp1)

    modified = tensor.clone()
    modified[3, 5] += 1
    fp2 = delta.fingerprint(modified)
    assert not torch.equal(fp0, fp2)

    pos_zero = torch.zeros(4, dtype=torch.bfloat16)
    neg_zero = -pos_zero
    assert not torch.equal(delta.fingerprint(pos_zero), delta.fingerprint(neg_zero))
    assert torch.equal(
        delta.fingerprint(pos_zero, zero_sign_free=True),
        delta.fingerprint(neg_zero, zero_sign_free=True),
    )


def test_trainer_plan_full_then_delta_skips_unchanged_experts():
    device = (
        torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    )
    t_embed = torch.ones(4, 4, dtype=torch.bfloat16, device=device)
    t_attn = torch.ones(4, 4, dtype=torch.bfloat16, device=device)
    t_exp0 = torch.ones(4, 4, dtype=torch.bfloat16, device=device)
    t_exp1 = torch.ones(4, 4, dtype=torch.bfloat16, device=device)

    tasks = [
        SimpleNamespace(
            param_name="embed",
            param_weight=t_embed,
            mapping=SimpleNamespace(hf_param="embed.weight"),
        ),
        SimpleNamespace(
            param_name="l0_attn",
            param_weight=t_attn,
            mapping=SimpleNamespace(hf_param="layers.0.attn.q.weight"),
        ),
        SimpleNamespace(
            param_name="l0_exp",
            param_weight=t_exp0,
            mapping=SimpleNamespace(hf_param="layers.0.ffn.experts.0.w1.weight"),
        ),
        SimpleNamespace(
            param_name="l1_exp",
            param_weight=t_exp1,
            mapping=SimpleNamespace(hf_param="layers.1.ffn.experts.0.w1.weight"),
        ),
    ]
    plan = delta.TrainerPlan(tasks)
    info = {}
    for task in plan.tasks:
        name = task.mapping.hf_param
        info[name] = (task.param_weight.shape, task.param_weight.dtype)
        plan.note(name)

    assert plan.finish(info) is True
    assert plan.units == 5

    group = MagicMock()
    first = plan.plan(group)
    assert first["first"] is True
    assert first["full"] is True
    assert first["selected"] == {0, 1, 2, 3, 4}
    plan.commit(first)

    # Mutate only layer-0 attention; routed experts on layers 0 and 1 stay unchanged.
    t_attn.add_(1.0)
    second = plan.plan(group)
    assert second["first"] is False
    assert second["full"] is False
    assert second["selected"] == {0, 2, 4}
    assert second["names"] == ["embed.weight", "layers.0.attn.q.weight"]


def test_refit_skips_task_scopes_engram_and_mtp():
    class InitOnlyMapping:
        hf_param = "layers.0.buf"

    assert delta.refit_skips_task(SimpleNamespace(mapping=InitOnlyMapping())) is True

    frozen_engram = SimpleNamespace(
        mapping=SimpleNamespace(hf_param="layers.1.engram.embed.weight"),
        param_weight=torch.nn.Parameter(torch.zeros(2, 2), requires_grad=False),
    )
    assert delta.refit_skips_task(frozen_engram) is True

    trainable_engram = SimpleNamespace(
        mapping=SimpleNamespace(hf_param="layers.1.engram.embed.weight"),
        param_weight=torch.nn.Parameter(torch.zeros(2, 2), requires_grad=True),
    )
    with pytest.raises(ValueError, match="trainable"):
        delta.refit_skips_task(trainable_engram)

    mtp_task = SimpleNamespace(mapping=SimpleNamespace(hf_param="mtp.layers.0.weight"))
    assert delta.refit_skips_task(mtp_task, skip_mtp=False) is False
    assert delta.refit_skips_task(mtp_task, skip_mtp=True) is True


def test_engine_grid_weights_ignores_non_dsv41_models():
    """Standard models sharing Megatron parameter names must never trigger DSv4.1 snapping."""

    class _RegularGPTModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=64)
            self.self_attention = torch.nn.Module()
            self.self_attention.linear_proj = torch.nn.Linear(64, 64, bias=False)

    worker = SimpleNamespace(
        model=_RegularGPTModel(),
        cfg={
            "megatron_cfg": {
                "optimizer": {
                    "use_precision_aware_optimizer": True,
                    "store_param_remainders": True,
                    "optimizer_cpu_offload": False,
                }
            }
        },
    )
    with patch("megatron.core.utils.unwrap_model", side_effect=lambda m: m):
        grid = delta.Dsv41EngineGridWeights(worker)
    assert grid.tensors == []


def test_engine_grid_weights_rejects_store_param_remainders_for_dsv41():
    class DeepSeekV41Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(dsv4_version="v4.1")
            self.self_attention = torch.nn.Module()
            self.self_attention.linear_proj = torch.nn.Linear(64, 64, bias=False)

    worker = SimpleNamespace(
        model=DeepSeekV41Model(),
        cfg={
            "megatron_cfg": {
                "optimizer": {
                    "use_precision_aware_optimizer": True,
                    "store_param_remainders": True,
                    "optimizer_cpu_offload": False,
                }
            }
        },
    )
    with patch("megatron.core.utils.unwrap_model", side_effect=lambda m: m):
        with pytest.raises(RuntimeError, match="store_param_remainders=false"):
            delta.Dsv41EngineGridWeights(worker)
