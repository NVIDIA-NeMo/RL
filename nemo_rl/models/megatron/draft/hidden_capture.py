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

from __future__ import annotations

from collections import deque
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any, ContextManager, Optional, Tuple

import torch
import torch.distributed as dist
from megatron.core import parallel_state
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.utils import unwrap_model
from torch import Tensor, nn


_EMBEDDING = -1  # Policy layer indices are zero-based.


def get_eagle3_aux_hidden_state_layers(num_layers: int) -> tuple[int, ...]:
    """Pick the default auxiliary policy layers whose activations feed Eagle training."""
    candidate_indices = (
        1,
        max(0, num_layers // 2 - 1),
        max(1, num_layers - 4),
    )
    valid_indices = sorted(set(candidate_indices))
    return tuple(valid_indices)


@dataclass
class CapturedStates:
    """Container for hidden states captured from the policy model."""

    hidden_states: Optional[Tensor] = None
    inputs_embeds: Optional[Tensor] = None


class HiddenStateCapture:
    """Capture policy embeddings and auxiliary hidden states for Eagle training."""

    def __init__(
        self,
        model: nn.Module,
        aux_layer_indices: Optional[Tuple[int, ...]] = None,
    ):
        self.model = unwrap_model(model)
        self.num_layers = self.model.config.num_layers

        self.aux_layer_indices = (
            aux_layer_indices
            if aux_layer_indices is not None
            else get_eagle3_aux_hidden_state_layers(self.num_layers)
        )

        self.tensors: dict[int, Tensor] = {}

    def _capture(self, idx: int):
        def hook(_module, _args, output):
            value = output[0] if isinstance(output, tuple) else output
            self.tensors[idx] = value.detach().clone()

        return hook

    @contextmanager
    def capture_context(self):
        hooks = []
        self.tensors.clear()
        try:
            if parallel_state.is_pipeline_first_stage():
                hooks.append(
                    self.model.embedding.register_forward_hook(
                        self._capture(_EMBEDDING)
                    )
                )
            for layer in self.model.decoder.layers:
                idx = layer.layer_number - 1
                if idx in self.aux_layer_indices:
                    hooks.append(layer.register_forward_hook(self._capture(idx)))
            yield self
        finally:
            for handle in hooks:
                handle.remove()

    def get_captured_states(self) -> CapturedStates | None:
        """Assemble taps on the draft owner in checkpoint order."""
        if not parallel_state.is_pipeline_last_stage():
            return None
        return CapturedStates(
            hidden_states=torch.cat(
                [self.tensors[idx] for idx in self.aux_layer_indices], dim=-1
            ),
            inputs_embeds=self.tensors[_EMBEDDING],
        )


class DraftPipeline(P2PCommunicator):
    """Match detached taps to the non-interleaved pipeline's backward order.

    Sending during a source forward can block the activation the last stage
    needs to run that very forward. Instead, queue taps during warmup. Just
    before a stage requests the gradient for microbatch i, the last stage
    needs its taps for i. This also covers cooldown and short schedules.
    """

    def __init__(
        self,
        model: nn.Module,
        draft_model: nn.Module | None,
        pp_group: dist.ProcessGroup,
        forward_only: bool,
    ):
        policy = unwrap_model(model)
        super().__init__(pp_group, policy.config)
        if self.virtual_pipeline_model_parallel_size is not None:
            raise ValueError(
                "Draft training requires non-interleaved pipeline parallelism."
            )
        self.forward_only = forward_only
        self.pending: deque[list[Tensor]] = deque()
        # Discover uneven layer placement once, outside the microbatch loop.
        stages: list[Any] = [None] * self.total_stages
        layers = [layer.layer_number - 1 for layer in policy.decoder.layers]
        ids = (
            draft_model.config.eagle_aux_hidden_state_layer_ids
            if draft_model is not None
            else None
        )
        dist.all_gather_object(stages, (layers, ids), group=pp_group)
        if not stages[-1][1]:
            raise ValueError(
                "The last pipeline stage must own an EAGLE draft with auxiliary layers."
            )
        self.aux_layer_indices = tuple(stages[-1][1])
        self.taps = [
            [idx for idx in self.aux_layer_indices if idx in owned]
            for owned, _ in stages
        ]
        if sorted(idx for stage in self.taps for idx in stage) != sorted(
            self.aux_layer_indices
        ):
            raise ValueError(
                "Each EAGLE auxiliary layer must belong to one pipeline stage."
            )
        self.taps[0].insert(0, _EMBEDDING)
        self.ranks = dist.get_process_group_ranks(pp_group)

    def collect(self, captured: dict[int, Tensor], output: Tensor) -> None:
        """Keep CP/SP shards local to each pipeline column."""
        if not self.is_pp_last_stage:
            taps = self.taps[self.current_stage]
            if taps:
                self.pending.append(
                    [
                        captured[i].to(self.config.pipeline_dtype).contiguous()
                        for i in taps
                    ]
                )
            return

        batch, seq, _ = output.shape
        if self.config.sequence_parallel:
            seq //= self.config.tensor_model_parallel_size
        ops = []
        for stage, taps in enumerate(self.taps[:-1]):
            for idx in taps:
                buf = torch.empty(
                    (seq, batch, self.config.hidden_size),
                    device=output.device,
                    dtype=self.config.pipeline_dtype,
                )
                captured[idx] = buf
                ops.append(
                    dist.P2POp(dist.irecv, buf, self.ranks[stage], self.pp_group)
                )
        for work in dist.batch_isend_irecv(ops):
            work.wait()

    def _send_oldest(self) -> None:
        if self.is_pp_last_stage or not self.taps[self.current_stage]:
            return
        ops = [
            dist.P2POp(dist.isend, t, self.ranks[-1], self.pp_group)
            for t in self.pending.popleft()
        ]
        for work in dist.batch_isend_irecv(ops):
            work.wait()

    def send_forward_recv_backward(self, output_tensors, tensor_shapes, is_last_stage):
        self._send_oldest()
        return super().send_forward_recv_backward(
            output_tensors, tensor_shapes, is_last_stage
        )

    def recv_backward(self, tensor_shapes, is_last_stage):
        self._send_oldest()
        return super().recv_backward(tensor_shapes, is_last_stage)

    def send_forward(self, output_tensors, is_last_stage):
        super().send_forward(output_tensors, is_last_stage)
        # Evaluation has no backward. Deliver after the activation is sent.
        if self.forward_only:
            self._send_oldest()


def get_capture_context(
    model: nn.Module,
    enabled: bool = False,
    aux_layer_indices: Optional[Tuple[int, ...]] = None,
) -> Tuple[ContextManager, Optional[HiddenStateCapture]]:
    """Return a no-op context unless draft training needs hidden-state capture for this step."""
    if not enabled:
        return nullcontext(), None
    capture = HiddenStateCapture(
        model=model,
        aux_layer_indices=aux_layer_indices,
    )
    return capture.capture_context(), capture
