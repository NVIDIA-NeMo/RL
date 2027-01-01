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
"""Policy wrapper that redraws the ELBO masks for every policy update."""

from typing import Any, Optional

import torch

from nemo_rl.algorithms.loss.loss_functions import ClippedPGLossFn
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.policy.interfaces import ColocatablePolicyInterface
from nemo_rl.utils.timer import Timer


def _draw_mask_seed(batch_size: int) -> torch.Tensor:
    """Draw one update's mask seed, repeated per row so it shards with the batch."""
    return torch.randint(0, 2**31 - 1, (1,)).repeat(batch_size)


class GDPOPolicy:
    """Gives each update on a rollout batch its own masks and matching old ELBO.

    The importance ratio is only meaningful when both ELBOs share their masks, so
    the old policy is scored once per update, before the first update changes it.
    """

    def __init__(self, policy: ColocatablePolicyInterface, num_iterations: int):
        self._policy = policy
        self._num_iterations = num_iterations
        self._pending: list[dict[str, torch.Tensor]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._policy, name)

    def get_logprobs(
        self, data: BatchedDataDict[Any], timer: Optional[Timer] = None
    ) -> BatchedDataDict[Any]:
        """Score the old policy under every upcoming update's masks."""
        self._pending = []
        for _ in range(self._num_iterations):
            mask_seed = _draw_mask_seed(data.size)
            result = self._policy.get_logprobs(
                BatchedDataDict({**data, "mask_seed": mask_seed}), timer=timer
            )
            self._pending.append(
                {"mask_seed": mask_seed, "prev_logprobs": result["logprobs"]}
            )
        return BatchedDataDict({"logprobs": self._pending[0]["prev_logprobs"]})

    def train(
        self, data: BatchedDataDict[Any], loss_fn: ClippedPGLossFn, **kwargs: Any
    ) -> dict[str, Any]:
        """Run one update with the next masks and the old ELBO scored on them."""
        if self._pending:
            update = self._pending.pop(0)
        elif loss_fn.force_on_policy_ratio:
            # The ratio is fixed to 1, so the trainer never scores the old policy.
            update = {"mask_seed": _draw_mask_seed(data.size)}
        else:
            raise RuntimeError(
                "GDPO needs old log probabilities for each update: call "
                "get_logprobs on the rollout batch before training on it."
            )
        return self._policy.train(
            BatchedDataDict({**data, **update}), loss_fn, **kwargs
        )
