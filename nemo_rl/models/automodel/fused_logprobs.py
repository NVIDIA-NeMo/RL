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

"""Compute selected logprobs within the FSDP-managed Qwen3 LM head."""

from contextlib import contextmanager
from typing import Any, Iterator

import torch
from torch import nn
from torch.distributed.tensor import DTensor

from nemo_rl.distributed.model_utils import from_parallel_hidden_states_to_logprobs


class FusedLogprobHead:
    """Hold the projection settings and inputs for the current model forward."""

    def __init__(self, head: nn.Module, tp_group: Any, chunk_size: int):
        self.head = head
        self.tp_group = tp_group
        self.chunk_size = chunk_size
        self.input_ids: torch.Tensor | None = None
        self.temperature = 1.0
        self.projected = False
        self.original_forward = head.forward
        head.forward = self.forward

    @contextmanager
    def select_tokens(
        self, input_ids: torch.Tensor, temperature: float
    ) -> Iterator[None]:
        self.input_ids = input_ids
        self.temperature = temperature
        self.projected = False
        try:
            yield
            if not self.projected:
                raise RuntimeError(
                    "The model forward did not invoke the fused LM head."
                )
        finally:
            self.input_ids = None

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.input_ids is None:
            return self.original_forward(input)

        hidden_states = input

        weight = self.head.weight
        if isinstance(weight, DTensor):
            if not all(placement.is_replicate() for placement in weight.placements):
                raise RuntimeError(
                    "Fused logprobs require a fully materialized LM-head weight."
                )
            weight = weight.to_local()
        if isinstance(hidden_states, DTensor):
            if not all(
                placement.is_replicate() for placement in hidden_states.placements
            ):
                raise RuntimeError("Fused logprobs require replicated LM-head inputs.")
            hidden_states = hidden_states.to_local()
        if hidden_states.shape[:2] != self.input_ids.shape:
            raise ValueError("Fused logprobs require one LM-head input per token.")
        if self.temperature != 1.0:
            weight = weight / self.temperature

        self.projected = True
        # Return a non-view so FSDP can attach its pre-backward hook to the result.
        return from_parallel_hidden_states_to_logprobs(
            tensor_parallel_hidden_states=hidden_states.transpose(0, 1).contiguous(),
            output_weight_layer=weight,
            runtime_gather_output=False,
            target=self.input_ids,
            vocab_start_index=0,
            vocab_end_index=weight.shape[0],
            tp_group=self.tp_group,
            inference_only=not torch.is_grad_enabled(),
            chunk_size=self.chunk_size,
        ).clone()
