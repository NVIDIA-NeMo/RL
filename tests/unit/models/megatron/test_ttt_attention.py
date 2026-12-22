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

import pytest
import torch


@pytest.mark.mcore
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="FlashAttention requires CUDA"
)
@pytest.mark.parametrize("kv_heads", [4, 2])
def test_ttt_matches_modelopt_mask_and_gradients(kv_heads):
    """Compare three passes, including gradients into earlier K/V, with dense attention."""
    from modelopt.torch.speculative.plugins.megatron_eagle import (
        set_multi_step_attention_mask,
    )
    from nemo_rl.models.megatron.draft.ttt import TTTDraftCoreAttention

    torch.manual_seed(7)
    length, heads, dim = 37, 4, 64
    module = TTTDraftCoreAttention(
        SimpleNamespace(
            attention_dropout=0.0, recompute_granularity=None, softmax_scale=None
        )
    )

    def make(n):
        return torch.randn(
            3,
            length,
            2,
            n,
            dim,
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        )

    q, k, v = make(heads), make(kv_heads), make(kv_heads)
    base = torch.ones(1, 1, length, length, dtype=torch.bool, device="cuda").triu(1)
    base[..., -1, :] = True
    base[..., -1] = True
    actual, reference = [], []
    for step in range(3):
        # ModelOpt places anchor i at row i+step in its concatenated cache.
        def cache(t):
            blocks = [t[j].float().roll(j, dims=0) for j in range(step + 1)]
            return torch.cat(blocks).repeat_interleave(heads // kv_heads, dim=2)

        valid = length - step - 1
        mask = set_multi_step_attention_mask(base.clone(), step)[0, 0, step:-1]
        scores = (
            torch.einsum("ibhd,jbhd->bhij", q[step, :valid].float(), cache(k))
            * dim**-0.5
        )
        probs = scores.masked_fill(mask, -torch.inf).softmax(-1)
        reference.append(torch.einsum("bhij,jbhd->ibhd", probs, cache(v)).flatten(2))
        actual.append(module(q[step], k[step], v[step], None)[:valid].float())
    module.reset()
    grads = [torch.randn_like(x) for x in reference]
    torch.testing.assert_close(actual, reference, atol=0.02, rtol=0.03)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (q, k, v), grads),
        torch.autograd.grad(reference, (q, k, v), grads),
        atol=0.03,
        rtol=0.03,
    )


@pytest.mark.mcore
def test_ttt_advances_positions_and_reuses_pre_norm_states():
    from nemo_rl.models.megatron.draft.eagle import EagleModel

    from nemo_rl.models.megatron.draft.ttt import TTTEagleModule

    class Decoder:
        decoder = SimpleNamespace(layers=[])
        rotary_pos_emb = staticmethod(torch.arange)
        fc = eagle_output_layer = staticmethod(lambda x: (x, None))

        def __call__(self, embeddings, hidden_states, rotary_pos_emb, attention_mask):
            TTTEagleModule._eagle3_layer_forward_hook(
                self, None, (), (hidden_states * 2, None)
            )
            decoded = embeddings + rotary_pos_emb[:, None, None] + hidden_states
            return decoded, self._next_hidden_states_input

    model = SimpleNamespace(ttt_steps=3, eagle_module=Decoder())
    hidden = torch.ones(4, 1, 1, requires_grad=True)
    logits = EagleModel.forward_ttt(model, hidden, torch.arange(4.0).view_as(hidden))
    # Pass 3 at anchors 0 and 1 has embeddings and positions 2 and 3.
    torch.testing.assert_close(logits[2].flatten(), torch.tensor([8.0, 10.0, 8.0, 9.0]))
    torch.testing.assert_close(
        torch.autograd.grad(logits[2].sum(), hidden)[0], 4 * hidden
    )
