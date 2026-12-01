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

"""Temporarily scale scheduled policy learning rates after an optimizer restore."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class RestartLRWarmup:
    """Segment-local progress counted in successful optimizer updates."""

    steps: int
    start_lr: float | None = None
    completed: int = field(init=False, default=0)

    @classmethod
    def from_checkpoint(
        cls,
        steps: int | None,
        *,
        restored_optimizer: bool,
        start_lr: float | None = None,
    ) -> "RestartLRWarmup":
        return cls(steps if restored_optimizer and steps is not None else 0, start_lr)

    def _scale(self, scheduler: Any) -> float:
        if self.completed >= self.steps:
            return 1.0
        if self.start_lr is None:
            return (self.completed + 1) / self.steps
        if self.steps > 1 and self.completed == self.steps - 1:
            return 1.0
        # An empty group reads Megatron's nominal LR without any group overrides.
        # Scale every group equally to preserve relative and frozen group rates.
        if scheduler is None:
            raise ValueError(
                "An explicit restart LR requires the restored Megatron scheduler"
            )
        scheduled_lr = scheduler.get_lr({})
        if scheduled_lr <= self.start_lr:
            return 1.0
        progress = self.completed / max(1, self.steps - 1)
        return self.start_lr / scheduled_lr * (1 - progress) + progress

    @contextmanager
    def apply(self, optimizer: Any, scheduler: Any = None) -> Iterator[float]:
        """Scale only the step itself so checkpoints retain the base schedule."""
        scale = self._scale(scheduler)
        if scale == 1.0:
            yield 1.0
            return
        rates = []
        for group in optimizer.param_groups:
            lr = group["lr"]
            rates.append((group, lr.clone() if isinstance(lr, torch.Tensor) else lr))
        try:
            for group, lr in rates:
                if isinstance(lr, torch.Tensor):
                    group["lr"].copy_(lr * scale)
                else:
                    group["lr"] = lr * scale
            yield scale
        finally:
            for group, lr in rates:
                if isinstance(lr, torch.Tensor):
                    group["lr"].copy_(lr)
                else:
                    group["lr"] = lr

    def advance(self, update_successful: bool) -> None:
        if update_successful and self.completed < self.steps:
            self.completed += 1
