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

"""Multi-pass EAGLE-3 attention and recurrent hidden states."""

from typing import Any

import flash_attn  # pyrefly: ignore[missing-import]  Optional mcore dependency.
import torch
from modelopt.torch.speculative.plugins.megatron_eagle import EagleModule
from torch import Tensor


class TTTEagleModule(EagleModule):
    """Keep the pre-norm state differentiable across draft passes."""

    def _eagle3_layer_forward_hook(self, module, input, output):
        # ModelOpt returns this as its second output but detaches it by default.
        self._next_hidden_states_input = (
            output[0] if isinstance(output, tuple) else output
        )


class _TwoPartAttention(torch.autograd.Function):
    """Combine a causal prefix with each anchor's short branch using one softmax.

    For anchor i on pass d, the visible keys are pass 1 at 0..i and
    passes 2..d at i. Branch K/V are [batch, sequence, kv heads, depth, dim].
    """

    @staticmethod
    def forward(
        ctx: Any,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        branch_k: Tensor,
        branch_v: Tensor,
        scale: float,
    ) -> Tensor:
        trunk, lse, _, _ = flash_attn.flash_attn_interface._flash_attn_forward(
            q,
            k,
            v,
            dropout_p=0.0,
            softmax_scale=scale,
            causal=True,
            window_size_left=-1,
            window_size_right=-1,
            softcap=0.0,
            alibi_slopes=None,
            return_softmax=False,
        )
        # Group query heads by their shared KV head without expanding K/V.
        grouped = q.unflatten(2, (k.size(2), -1)).float()
        scores = torch.einsum("bskgd,bskpd->bskgp", grouped, branch_k.float()) * scale
        trunk_lse = lse.transpose(1, 2).unflatten(2, grouped.shape[2:4])
        joint = torch.logaddexp(trunk_lse, scores.logsumexp(-1))
        probs = (scores - joint.unsqueeze(-1)).exp()
        out = torch.einsum("bskgp,bskpd->bskgd", probs, branch_v.float())
        out.addcmul_(
            trunk.view_as(grouped).float(), (trunk_lse - joint).exp().unsqueeze(-1)
        )
        out = out.reshape_as(q).to(q.dtype)
        ctx.save_for_backward(q, k, v, branch_k, branch_v, out, joint)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor):
        (dout,) = grad_outputs

        q, k, v, branch_k, branch_v, out, joint = ctx.saved_tensors
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        # Supplying the joint output and LSE gives the trunk's share of the
        # gradient, including the softmax correction from the branch.
        flash_attn.flash_attn_interface._flash_attn_backward(
            dout.contiguous(),
            q,
            k,
            v,
            out,
            joint.flatten(2).transpose(1, 2).contiguous(),
            dq,
            dk,
            dv,
            dropout_p=0.0,
            softmax_scale=ctx.scale,
            causal=True,
            window_size_left=-1,
            window_size_right=-1,
            softcap=0.0,
            alibi_slopes=None,
            deterministic=False,
        )
        grouped = q.unflatten(2, joint.shape[2:]).float()
        grad = dout.reshape_as(grouped).float()
        keys = branch_k.float()
        scores = torch.einsum("bskgd,bskpd->bskgp", grouped, keys) * ctx.scale
        probs = (scores - joint.unsqueeze(-1)).exp()
        dvalues = torch.einsum("bskgp,bskgd->bskpd", probs, grad)
        dprobs = torch.einsum("bskgd,bskpd->bskgp", grad, branch_v.float())
        correction = (grad * out.view_as(grouped).float()).sum(-1, keepdim=True)
        dscores = probs * (dprobs - correction) * ctx.scale
        dkeys = torch.einsum("bskgp,bskgd->bskpd", dscores, grouped)
        dq_branch = torch.einsum("bskgp,bskpd->bskgd", dscores, keys)
        dq = (dq.float() + dq_branch.reshape_as(q)).to(q.dtype)
        return dq, dk, dv, dkeys.to(k.dtype), dvalues.to(v.dtype), None


class TTTDraftCoreAttention(torch.nn.Module):
    """Cache post-RoPE K/V once per pass until the draft forward finishes."""

    def __init__(self, config):
        super().__init__()
        # The joint backward uses the private FlashAttention 2.x interface.
        major, minor = map(int, flash_attn.__version__.split(".")[:2])
        if major != 2 or minor < 7:
            raise RuntimeError("Multi-pass EAGLE requires flash-attn >= 2.7, < 3.")
        if config.attention_dropout:
            raise ValueError("TTT requires zero attention dropout.")
        if config.recompute_granularity is not None:
            raise ValueError(
                "Draft activation recomputation would append duplicate TTT keys."
            )
        self.scale = config.softmax_scale
        self.keys: list[Tensor] = []
        self.values: list[Tensor] = []

    def reset(self) -> None:
        self.keys.clear()
        self.values.clear()

    def forward(
        self,
        query,
        key,
        value,
        attention_mask,
        attn_mask_type=None,
        attention_bias=None,
        packed_seq_params=None,
    ):
        if (
            attention_mask is not None
            or attention_bias is not None
            or packed_seq_params is not None
        ):
            raise ValueError(
                "TTT attention requires unpacked causal input without a custom mask or bias."
            )
        q, k, v = (x.transpose(0, 1).contiguous() for x in (query, key, value))
        self.keys.append(k)
        self.values.append(v)
        scale = self.scale if self.scale is not None else q.size(-1) ** -0.5
        if len(self.keys) == 1:
            out = flash_attn.flash_attn_func(q, k, v, softmax_scale=scale, causal=True)
        else:
            out = _TwoPartAttention.apply(
                q,
                self.keys[0],
                self.values[0],
                torch.stack(self.keys[1:], dim=3),
                torch.stack(self.values[1:], dim=3),
                scale,
            )
        return out.transpose(0, 1).flatten(2)
