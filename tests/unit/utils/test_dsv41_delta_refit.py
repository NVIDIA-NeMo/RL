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

import torch

from nemo_rl.algorithms.loss.utils import _pack_input_ids
from nemo_rl.distributed.model_utils import set_contiguous_cp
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


def test_delta_refit_fingerprint_detects_single_element_change():
    tensor = torch.arange(64, dtype=torch.bfloat16).reshape(8, 8)
    fp0 = delta.fingerprint(tensor).clone()
    fp1 = delta.fingerprint(tensor).clone()
    assert torch.equal(fp0, fp1)

    modified = tensor.clone()
    modified[3, 5] += 1
    fp2 = delta.fingerprint(modified)
    assert not torch.equal(fp0, fp2)


def test_pack_input_ids_contiguous_cp_slices_contiguously():
    input_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    cu_q = (0, 4, 8)
    cu_pad = (0, 4, 8)
    try:
        set_contiguous_cp(True)
        rank0 = _pack_input_ids(input_ids, cu_q, cu_pad, cp_rank=0, cp_size=2)
        rank1 = _pack_input_ids(input_ids, cu_q, cu_pad, cp_rank=1, cp_size=2)
    finally:
        set_contiguous_cp(False)

    assert torch.equal(rank0, torch.tensor([[1, 2, 3, 4]]))
    assert torch.equal(rank1, torch.tensor([[5, 6, 7, 8]]))
