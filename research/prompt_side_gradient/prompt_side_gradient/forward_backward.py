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
"""Microbatch loop of the Automodel policy worker for the shared-prompt update."""

from contextlib import AbstractContextManager
from typing import Any, Callable, Iterator, Optional

import torch

from nemo_rl.algorithms.logits_sampling_utils import TrainingSamplingParams
from nemo_rl.algorithms.loss.interfaces import LossInputType
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.automodel.data import ProcessedMicrobatch
from nemo_rl.models.automodel.train import (
    LossPostProcessor,
    backward_loss_scale,
    post_process_logits,
    scale_metrics_for_global_batches,
)
from prompt_side_gradient.shared_prompt_update import SharedPromptUpdate


def drop_leading_positions(
    data_dict: BatchedDataDict[Any], num_positions: int
) -> BatchedDataDict[Any]:
    """Copy of `data_dict` whose sequence-aligned tensors start at `num_positions`."""
    sequence_length = data_dict["input_ids"].shape[1]
    return BatchedDataDict(
        {
            key: value[:, num_positions:]
            if torch.is_tensor(value)
            and not value.is_nested
            and value.dim() > 1
            and value.shape[1] == sequence_length
            else value
            for key, value in data_dict.items()
        }
    )


def shared_prompt_forward_backward(
    shared_prompt_update: SharedPromptUpdate,
    data_iterator: Iterator[ProcessedMicrobatch],
    loss_post_processor: LossPostProcessor,
    *,
    autocast_context_factory: Callable[[], AbstractContextManager[Any]],
    global_valid_seqs: torch.Tensor,
    global_valid_toks: torch.Tensor,
    sampling_params: Optional[TrainingSamplingParams],
    sequence_dim: int,
    dp_size: int,
    num_global_batches: int,
    num_valid_microbatches: int,
    on_microbatch_start: Callable[[int], None],
) -> list[tuple[torch.Tensor, dict[str, Any]]]:
    """Counterpart of `automodel_forward_backward` that prefills each microbatch's shared prompt once.

    The loss is computed by `loss_post_processor` as in the ordinary update, on the
    logits and the data of the positions after the shared prompt.

    Args:
        shared_prompt_update: Update bound to the worker's model.
        data_iterator: Microbatches of one global batch.
        loss_post_processor: The worker's loss post-processor.
        autocast_context_factory: The worker's precision context.
        global_valid_seqs: Valid sequences of the global batch, for loss normalization.
        global_valid_toks: Valid tokens of the global batch, for loss normalization.
        sampling_params: Sampling parameters of the rollout.
        sequence_dim: Sequence dimension of the data.
        dp_size: Data-parallel size.
        num_global_batches: Number of global batches, for metric scaling.
        num_valid_microbatches: Number of microbatches that hold data.
        on_microbatch_start: Called with the index of each microbatch.

    Returns:
        (loss, metrics) of each microbatch.
    """
    if loss_post_processor.loss_fn.input_type != LossInputType.LOGPROB:
        raise NotImplementedError(
            "The shared-prompt update supports losses on next-token log-probabilities "
            f"only, not input type {loss_post_processor.loss_fn.input_type}."
        )
    if loss_post_processor.draft_runtime is not None:
        raise NotImplementedError(
            "The shared-prompt update does not support draft co-training."
        )
    results = []
    for microbatch_index, processed_microbatch in enumerate(data_iterator):
        if microbatch_index >= num_valid_microbatches:
            # Only sequence packing pads the iterator, and the worker rejects it.
            raise RuntimeError(
                "The shared-prompt update got a padding microbatch, which it "
                "would train on."
            )
        on_microbatch_start(microbatch_index)
        data_dict = processed_microbatch.data_dict
        with autocast_context_factory():
            shared = shared_prompt_update.forward(
                processed_microbatch.processed_inputs.input_ids,
                data_dict["token_mask"],
            )
            result, metrics = post_process_logits(
                shared.logits,
                loss_post_processor,
                ProcessedMicrobatch(
                    data_dict=drop_leading_positions(data_dict, shared.prefix_length),
                    processed_inputs=processed_microbatch.processed_inputs,
                    original_batch_size=processed_microbatch.original_batch_size,
                    original_seq_len=processed_microbatch.original_seq_len,
                ),
                cp_sharder=None,
                global_valid_seqs=global_valid_seqs,
                global_valid_toks=global_valid_toks,
                sampling_params=sampling_params,
                sequence_dim=sequence_dim,
            )
            scale_metrics_for_global_batches(metrics, num_global_batches)
            shared_prompt_update.backward(
                shared,
                result
                * backward_loss_scale(loss_post_processor, dp_size=dp_size, cp_size=1),
            )
        results.append((result, metrics))
    return results
