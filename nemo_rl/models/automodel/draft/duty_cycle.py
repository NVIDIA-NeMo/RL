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
"""Duty-cycled draft training (``policy.draft.train_interval`` and ``train_burst``).

A duty-cycled draft trains on the last ``train_burst`` GRPO updates of every
``train_interval``-update window. On the other updates the worker skips the
draft's capture, forward, loss and clip, and steps the shared optimizer with
the draft group held, so the policy trains as usual and the draft's weights and
optimizer state stay exactly as they were.
"""

from collections.abc import Mapping
from typing import Any, Optional

import torch

from nemo_rl.models.automodel.draft.checkpoint import DSPARK_OPTIMIZER_GROUP_NAMES
from nemo_rl.models.policy.draft_config import (
    DFlashDraftConfig,
    DSparkDraftConfig,
    Eagle3DraftConfig,
    draft_duty_cycle,
)


def draft_trains_at_update(
    draft_config: Eagle3DraftConfig
    | DSparkDraftConfig
    | DFlashDraftConfig
    | Mapping[str, Any]
    | None,
    update: Optional[int],
) -> bool:
    """Return whether GRPO update ``update`` trains the draft.

    Args:
        draft_config: The policy's ``draft`` config, validated or raw.
        update: The 1-based GRPO update index, or None when the caller has none.

    Returns:
        True for a draft without a duty cycle, else whether ``update`` falls in
        the last ``train_burst`` updates of its ``train_interval``-update window.

    Raises:
        ValueError: If the draft has a duty cycle and ``update`` is not a
            positive update index.
    """
    duty_cycle = draft_duty_cycle(draft_config)
    if duty_cycle is None:
        return True
    if update is None or update < 1:
        raise ValueError(
            "policy.draft.train_interval needs the 1-based GRPO update index "
            f"(draft_update) to pick the draft's training updates, got {update!r}."
        )
    interval, burst = duty_cycle
    return (update - 1) % interval >= interval - burst


def step_without_draft_group(optimizer: torch.optim.Optimizer) -> None:
    """Step every param group but the draft group, which stays exactly as it was.

    The draft params get no grad, so no update, moment or weight decay. TE
    FusedAdam keeps one ``step`` per group and advances it even for a group
    without grads, so the draft group's step is restored: Adam's bias
    correction then counts draft training steps only. A draft group that has
    never stepped gets step 0 of the kind the other groups hold, so a
    checkpoint saved before its first training update still carries the key.

    Args:
        optimizer: The shared policy and draft optimizer, with one param group
            named ``"draft"``.

    Raises:
        ValueError: If the optimizer does not have exactly one draft group.
    """
    _, draft_name = DSPARK_OPTIMIZER_GROUP_NAMES
    draft_groups = [g for g in optimizer.param_groups if g.get("name") == draft_name]
    if len(draft_groups) != 1:
        raise ValueError(
            f"expected one optimizer param group named {draft_name!r}, got "
            f"{[g.get('name') for g in optimizer.param_groups]}"
        )
    draft_group = draft_groups[0]
    for param in draft_group["params"]:
        param.grad = None
    held_step = draft_group.get("step")
    if isinstance(held_step, torch.Tensor):
        # A capturable-mode step is advanced in place.
        held_step = held_step.clone()

    optimizer.step()

    if held_step is None:
        held_step = _zero_step_like_other_groups(optimizer, draft_group)
    if held_step is None:
        draft_group.pop("step", None)
    else:
        draft_group["step"] = held_step


def _zero_step_like_other_groups(
    optimizer: torch.optim.Optimizer, draft_group: dict[str, Any]
) -> Any:
    """Return a zero step of the kind another group holds, or None if none holds one."""
    for group in optimizer.param_groups:
        if group is not draft_group and "step" in group:
            step = group["step"]
            # A new tensor: the other group's own step is advanced in place.
            return torch.zeros_like(step) if isinstance(step, torch.Tensor) else 0
    return None
