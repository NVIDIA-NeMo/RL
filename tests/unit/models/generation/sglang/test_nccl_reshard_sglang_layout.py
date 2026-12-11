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

"""Verify SGLang NCCL reshard views match SGLang's real Qwen2MLP fused layout."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from nemo_rl.models.generation.sglang.utils.nccl_reshard import (
    build_sglang_refit_param_map,
)

pytestmark = pytest.mark.sglang

# tests/unit/models/generation has no __init__.py, so pytest's default "prepend"
# import mode puts it on sys.path and registers this test package as top-level
# "sglang", hiding the installed library.
_SHADOWING_DIR = Path(__file__).resolve().parents[1]


def _unshadow_sglang(monkeypatch) -> None:
    """Let ``import sglang`` resolve to the installed library for this test."""
    monkeypatch.setattr(
        sys,
        "path",
        [p for p in sys.path if Path(p or ".").resolve() != _SHADOWING_DIR],
    )
    for name, module in list(sys.modules.items()):
        module_file = getattr(module, "__file__", None) or ""
        if name.split(".")[0] == "sglang" and str(_SHADOWING_DIR) in module_file:
            monkeypatch.delitem(sys.modules, name)


@pytest.mark.parametrize("tp_size", [1, 2])
def test_qwen2_mlp_fused_gate_up_and_down_match_sglang_loader(
    monkeypatch, tp_size: int
) -> None:
    """Compare build_sglang_refit_param_map views against real Qwen2ForCausalLM.load_weights."""
    from transformers import Qwen2Config

    _unshadow_sglang(monkeypatch)
    from sglang.srt.models import qwen2 as qwen2_mod
    from sglang.srt.runtime_context import get_context, get_parallel

    hidden_size = 4
    intermediate_size = 8
    full_gate = torch.arange(
        intermediate_size * hidden_size, dtype=torch.bfloat16
    ).reshape(intermediate_size, hidden_size)
    full_up = full_gate + 100
    full_down = (
        torch.arange(hidden_size * intermediate_size, dtype=torch.bfloat16).reshape(
            hidden_size, intermediate_size
        )
        + 200
    )

    metadata = {
        "layer_names": ["model.layers.0"],
        "per_layer_params": {
            "model.layers.0": [
                {
                    "name": "model.layers.0.mlp.gate_proj.weight",
                    "global_shape": [intermediate_size, hidden_size],
                    "dtype": "torch.bfloat16",
                },
                {
                    "name": "model.layers.0.mlp.up_proj.weight",
                    "global_shape": [intermediate_size, hidden_size],
                    "dtype": "torch.bfloat16",
                },
                {
                    "name": "model.layers.0.mlp.down_proj.weight",
                    "global_shape": [hidden_size, intermediate_size],
                    "dtype": "torch.bfloat16",
                },
            ]
        },
    }

    class _MlpOnlyLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = qwen2_mod.Qwen2MLP(
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                hidden_act="silu",
                quant_config=None,
                prefix="model.layers.0.mlp",
            )

    class _SingleMlpQwen2Model(nn.Module):
        def __init__(self, config, quant_config=None, prefix: str = "") -> None:
            del config, quant_config, prefix
            super().__init__()
            self.layers = nn.ModuleList([_MlpOnlyLayer()])

    monkeypatch.setattr(
        qwen2_mod,
        "get_pp_group",
        lambda: SimpleNamespace(is_last_rank=False, world_size=1),
    )
    monkeypatch.setattr(qwen2_mod, "Qwen2Model", _SingleMlpQwen2Model)

    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )

    for tp_rank in range(tp_size):
        old_dtype = torch.get_default_dtype()
        with (
            get_context().override_server_args(
                disable_cuda_graph=True,
                disable_radix_cache=True,
                enable_dp_lm_head=True,
            ),
            get_parallel().override(
                tp_size=tp_size,
                tp_rank=tp_rank,
                pp_size=1,
                attn_tp_size=tp_size,
                attn_tp_rank=tp_rank,
                attn_dp_size=1,
            ),
        ):
            torch.set_default_dtype(torch.bfloat16)
            try:
                ref_model = qwen2_mod.Qwen2ForCausalLM(cfg)
                dst_model = qwen2_mod.Qwen2ForCausalLM(cfg)
            finally:
                torch.set_default_dtype(old_dtype)

            # Ground truth loaded exclusively through SGLang's own Qwen2 loader.
            ref_model.load_weights(
                [
                    ("model.layers.0.mlp.gate_proj.weight", full_gate),
                    ("model.layers.0.mlp.up_proj.weight", full_up),
                    ("model.layers.0.mlp.down_proj.weight", full_down),
                ]
            )

            # Reshard path populates destination views returned by build_sglang_refit_param_map.
            mapping = build_sglang_refit_param_map(dst_model, metadata, tp_size=tp_size)
            mapping.specs["model.layers.0.mlp.gate_proj.weight"].base.copy_(
                full_gate.chunk(tp_size, dim=0)[tp_rank]
            )
            mapping.specs["model.layers.0.mlp.up_proj.weight"].base.copy_(
                full_up.chunk(tp_size, dim=0)[tp_rank]
            )
            mapping.specs["model.layers.0.mlp.down_proj.weight"].base.copy_(
                full_down.chunk(tp_size, dim=1)[tp_rank]
            )

            ref_mlp = ref_model.model.layers[0].mlp
            dst_mlp = dst_model.model.layers[0].mlp
            assert torch.equal(dst_mlp.gate_up_proj.weight, ref_mlp.gate_up_proj.weight)
            assert torch.equal(dst_mlp.down_proj.weight, ref_mlp.down_proj.weight)
