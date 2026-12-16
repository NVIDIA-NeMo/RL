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
"""Automodel policy worker that trains with the shared-prompt update."""

from typing import Any, Callable, Iterator

import ray
import torch

from nemo_rl.models.automodel.data import ProcessedMicrobatch
from nemo_rl.models.automodel.train import LossPostProcessor
from nemo_rl.models.policy import PolicyConfig
from nemo_rl.models.policy.utils import get_runtime_env_for_policy_worker
from nemo_rl.models.policy.workers.automodel_policy_worker import (
    AutomodelPolicyWorkerImpl,
)
from prompt_side_gradient.forward_backward import shared_prompt_forward_backward
from prompt_side_gradient.shared_prompt_update import (
    PromptGradientConfig,
    SharedPromptUpdate,
)


@ray.remote(
    runtime_env=get_runtime_env_for_policy_worker("automodel_policy_worker")
)  # pragma: no cover
class SharedPromptPolicyWorker(AutomodelPolicyWorkerImpl):
    """Automodel policy worker whose training update prefills each microbatch's shared prompt once.

    Select it with `policy.worker_extension_cls_fqn` and set `policy.prompt_gradient`.
    Evaluation and log-probability passes are those of the base worker.
    """

    def __init__(self, config: PolicyConfig, *args: Any, **kwargs: Any):
        """Initialize the base worker and bind the shared-prompt update to its model."""
        super().__init__(config, *args, **kwargs)
        unsupported = {
            "sequence packing": self.enable_seq_packing,
            "context parallelism": self.cp_size > 1,
            "tensor parallelism": self.tp_size > 1,
            "pipeline parallelism": self.pipeline is not None,
            "multimodal inputs": self.is_vlm,
        }
        enabled = [name for name, is_enabled in unsupported.items() if is_enabled]
        if enabled:
            raise NotImplementedError(
                f"The shared-prompt update does not support {', '.join(enabled)}."
            )
        self.shared_prompt_update = SharedPromptUpdate(
            self.model, PromptGradientConfig.model_validate(config["prompt_gradient"])
        )

    def _forward_backward(
        self,
        data_iterator: Iterator[ProcessedMicrobatch],
        loss_post_processor: LossPostProcessor,
        *,
        forward_only: bool,
        global_valid_seqs: torch.Tensor,
        global_valid_toks: torch.Tensor,
        sequence_dim: int,
        num_global_batches: int,
        num_valid_microbatches: int,
        on_microbatch_start: Callable[[int], None],
    ) -> list[tuple[Any, dict[str, Any]]]:
        """Run one global batch's microbatches, training ones with the shared-prompt update."""
        if forward_only:
            return super()._forward_backward(
                data_iterator,
                loss_post_processor,
                forward_only=forward_only,
                global_valid_seqs=global_valid_seqs,
                global_valid_toks=global_valid_toks,
                sequence_dim=sequence_dim,
                num_global_batches=num_global_batches,
                num_valid_microbatches=num_valid_microbatches,
                on_microbatch_start=on_microbatch_start,
            )
        return shared_prompt_forward_backward(
            self.shared_prompt_update,
            data_iterator,
            loss_post_processor,
            autocast_context_factory=self._autocast_context,
            global_valid_seqs=global_valid_seqs,
            global_valid_toks=global_valid_toks,
            sampling_params=self.sampling_params,
            sequence_dim=sequence_dim,
            dp_size=self.dp_size,
            num_global_batches=num_global_batches,
            num_valid_microbatches=num_valid_microbatches,
            on_microbatch_start=on_microbatch_start,
        )
