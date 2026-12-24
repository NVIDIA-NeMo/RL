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
"""A block draft that serves and trains with the policy's embed_tokens/lm_head.

vLLM aliases the drafter's embed_tokens/lm_head to the target's, so the refit
leaves the draft's copies out. The trainer draft cannot alias them (draft and
policy are sharded on different meshes), so it keeps frozen copies that
receive the policy's values before each global batch.
"""

import torch
from torch import nn
from torch.distributed.tensor import DTensor, distribute_tensor

from nemo_rl.models.automodel.draft.hidden_capture import _resolve_layers

# Draft state-dict names vLLM aliases to the target's modules.
SHARED_EMBED_AND_HEAD_NAMES = frozenset({"embed_tokens.weight", "lm_head.weight"})


def check_policy_embed_and_head(
    draft_model: nn.Module, policy_model: nn.Module
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Pair the draft's embed/head weights with the policy's after checking them."""
    policy_base, _ = _resolve_layers(policy_model)
    policy_embed = getattr(policy_base, "embed_tokens", None)
    policy_head = getattr(policy_model, "lm_head", None)
    if policy_head is None:
        policy_head = getattr(policy_base, "lm_head", None)
    if policy_embed is None or policy_head is None:
        raise ValueError(
            "share_embed_and_head_with_policy: the policy has no embed_tokens or "
            "lm_head."
        )
    pairs = [
        (draft_model.embed_tokens.weight, policy_embed.weight),
        (draft_model.lm_head.weight, policy_head.weight),
    ]
    for draft_weight, policy_weight in pairs:
        if draft_weight.shape != policy_weight.shape:
            raise ValueError(
                "share_embed_and_head_with_policy needs the draft's embed/head "
                f"shape {tuple(draft_weight.shape)} to match the policy's "
                f"{tuple(policy_weight.shape)}."
            )
        if draft_weight.requires_grad:
            raise ValueError(
                "share_embed_and_head_with_policy needs the draft's embed/head "
                "frozen (train_embed_and_head=false)."
            )
    return pairs


@torch.no_grad()
def copy_policy_embed_and_head(draft_model: nn.Module, policy_model: nn.Module) -> None:
    """Copy the policy's current embed/head values into the draft's frozen copies.

    Gathers DTensor policy weights, so every rank must call it.
    """
    for draft_weight, policy_weight in check_policy_embed_and_head(
        draft_model, policy_model
    ):
        value = policy_weight.detach()
        if isinstance(value, DTensor):
            value = value.full_tensor()
        value = value.to(device=draft_weight.device, dtype=draft_weight.dtype)
        if isinstance(draft_weight, DTensor):
            # Every rank holds the full value, so take the shard locally.
            value = distribute_tensor(
                value,
                draft_weight.device_mesh,
                draft_weight.placements,
                src_data_rank=None,
            ).to_local()
            draft_weight = draft_weight.to_local()
        draft_weight.copy_(value)
