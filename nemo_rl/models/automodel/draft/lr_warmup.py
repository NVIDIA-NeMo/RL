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
"""The draft param group's own learning-rate warm-up (``policy.draft.lr_warmup_steps``)."""

from typing import Any

import torch

from nemo_rl.models.policy.draft_config import (
    DFlashDraftConfig,
    DSparkDraftConfig,
    Eagle3DraftConfig,
)


def _draft_optimizer_steps(
    optimizer: torch.optim.Optimizer, group: dict[str, Any]
) -> int:
    """Optimizer steps the draft group has taken, as saved with the optimizer state."""
    # TE FusedAdam counts steps per param group; torch Adam/AdamW per parameter.
    if "step" in group:
        return int(group["step"])
    states = [optimizer.state[p] for p in group["params"] if p in optimizer.state]
    steps = [int(state["step"]) for state in states if "step" in state]
    if states and not steps:
        raise RuntimeError(
            "policy.draft.lr_warmup_steps keys the draft lr on the optimizer's "
            f"step count, which {type(optimizer).__name__} does not keep; use an "
            "Adam-family optimizer or unset policy.draft.lr_warmup_steps."
        )
    return max(steps, default=0)


def apply_draft_lr_warmup(
    optimizer: torch.optim.Optimizer,
    draft_config: Eagle3DraftConfig | DSparkDraftConfig | DFlashDraftConfig,
) -> None:
    """Set the draft group's lr for its next optimizer step from its own warm-up.

    The k-th draft step runs at ``learning_rate * min(1, k / (lr_warmup_steps + 1))``:
    torch's ``LinearLR(start_factor=1 / (N + 1), total_iters=N)`` stepped once per
    draft step. Unset ``lr_warmup_steps`` leaves the lr ``policy.scheduler`` set.
    """
    if not isinstance(draft_config, (DSparkDraftConfig, DFlashDraftConfig)):
        return
    if draft_config.lr_warmup_steps is None:
        return
    # [policy, draft], as build_policy_and_draft_optimizer orders them.
    draft_group = optimizer.param_groups[1]
    step = _draft_optimizer_steps(optimizer, draft_group) + 1
    draft_group["lr"] = draft_config.learning_rate * min(
        1.0, step / (draft_config.lr_warmup_steps + 1)
    )
