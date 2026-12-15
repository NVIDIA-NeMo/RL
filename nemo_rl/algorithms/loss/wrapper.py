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

import math
from copy import copy
from typing import Any, Callable, Optional, TypeVar

import torch
import torch.distributed

from nemo_rl.algorithms.loss.draft import DEFAULT_DRAFT_TOKEN_CHUNK_SIZE
from nemo_rl.algorithms.loss.interfaces import SEQ_LOGPROB_KEEP_MASK_KEY, LossFunction
from nemo_rl.algorithms.loss.loss_functions import DraftCrossEntropyLossFn
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.utils.sequence_lengths import CpuIntTuple

Tensor = TypeVar("Tensor", bound=torch.Tensor)

# Metrics combined across the sequences of one packed bin by extremum, not sum.
# Keep in sync with _MB_METRIC_MIN / _MB_METRIC_MAX in
# single_controller_utils/utils.py, grpo.py and ppo.py.
#
# TODO: duplicated across six sites. Omitting one silently sums extrema instead
# of reducing them, reporting a "min" larger than any individual value. Hoist
# into a single shared definition in loss/interfaces.py.
_SEQ_METRIC_MIN: frozenset[str] = frozenset(
    {"probs_ratio_min", "probs_ratio_clamped_min", "opd_full_reverse_kl_min"}
)
_SEQ_METRIC_MAX: frozenset[str] = frozenset(
    {
        "probs_ratio_max",
        "probs_ratio_clamped_max",
        "opd_full_reverse_kl_max",
        "opd_full_decomposition_error",
    }
)


class StreamingObjectiveLoss:
    """Hand the split worker's placeholder count to the loss as its explicit denominator.

    The forward callbacks pass ``global_valid_toks = global_valid_seqs = 1``;
    the worker divides the raw sums by the all-reduced objective count at finish.
    """

    def __init__(self, loss_fn: LossFunction) -> None:
        self.loss_fn = loss_fn

    def __getattr__(self, name: str) -> Any:
        if name == "loss_fn":  # deepcopy/unpickle probe before __init__ ran
            raise AttributeError(name)
        return getattr(self.loss_fn, name)

    def __call__(
        self,
        *args: Any,
        global_valid_seqs: torch.Tensor,
        global_valid_toks: torch.Tensor,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        # Keyword-only, so a positional caller fails loudly here.
        return self.loss_fn(
            *args,
            global_valid_seqs=global_valid_seqs,
            global_valid_toks=global_valid_toks,
            global_objective_denominator=global_valid_toks,
            **kwargs,
        )


class SequencePackingLossWrapper:
    def __init__(
        self,
        loss_fn: LossFunction,
        prepare_fn: Callable[Any, Any],
        cu_seqlens_q: CpuIntTuple,
        cu_seqlens_q_padded: Optional[CpuIntTuple] = None,
        vocab_parallel_rank: Optional[int] = None,
        vocab_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
        context_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
    ):
        """Wrap a loss function to handle sequence packing.

        Args:
            loss_fn: Loss function.
            prepare_fn: Prepare function.
            cu_seqlens_q: Unpadded cu seqlens q.
            cu_seqlens_q_padded: Padded cu seqlens q.
            vocab_parallel_rank: Vocab parallel rank.
            vocab_parallel_group: Vocab parallel group.
            context_parallel_group: Context parallel group.

            Parallel groups are supplied by Megatron and Automodel workers.
            Automodel uses a singleton vocabulary group for chunked local logprobs.

        Returns:
            Sequence packing loss wrapper.
        """
        self.loss_fn = loss_fn
        self.prepare_fn = prepare_fn
        self.cu_seqlens_q = cu_seqlens_q
        self.cu_seqlens_q_padded = (
            cu_seqlens_q_padded if cu_seqlens_q_padded is not None else cu_seqlens_q
        )
        self.vocab_parallel_rank = vocab_parallel_rank
        self.vocab_parallel_group = vocab_parallel_group
        self.context_parallel_group = context_parallel_group

    def __call__(
        self,
        next_token_logits: Tensor,
        data: BatchedDataDict[Any],
        global_valid_seqs: Tensor | None,
        global_valid_toks: Tensor | None,
    ) -> tuple[Tensor, dict[str, Any]]:
        """Wraps a loss function to handle sequence packing by doing one sequence at a time to avoid excessive padding."""
        unpadded_cu_seqlens = self.cu_seqlens_q
        unpadded_seq_lengths = tuple(
            end - start
            for start, end in zip(unpadded_cu_seqlens[:-1], unpadded_cu_seqlens[1:])
        )
        padded_cu_seqlens = self.cu_seqlens_q_padded
        seq_starts = padded_cu_seqlens[:-1]
        seq_ends = padded_cu_seqlens[1:]

        loss_accum = 0
        metrics_accum = {}
        for seq_idx in range(len(seq_starts)):
            seq_start = seq_starts[seq_idx]
            seq_end = seq_ends[seq_idx]

            # get sequence and unpad all 'data' tensors. The data dict is a BatchedDataDict of unpacked tensors
            seq_data = data.slice(seq_idx, seq_idx + 1)
            unpadded_seq_data = {}
            for k, v in seq_data.items():
                if isinstance(v, torch.Tensor) and v.ndim > 1 and v.shape[1] > 1:
                    unpadded_seq_data[k] = v[:, : unpadded_seq_lengths[seq_idx]]
                else:
                    unpadded_seq_data[k] = v

            cp_size = (
                1
                if self.context_parallel_group is None
                else torch.distributed.get_world_size(self.context_parallel_group)
            )
            # prepare data for loss function
            if (
                hasattr(self.loss_fn, "use_fused_linear_logprobs")
                and self.loss_fn.use_fused_linear_logprobs
            ):
                # Linear CE fusion returns precomputed token logprobs where shape
                # can be shorter by 1 token than padded sequence metadata.
                # Use slicing (clamped end) to avoid narrow() OOB on packed tails.
                logit_start = seq_start // cp_size
                logit_end = min(
                    seq_end // cp_size,
                    next_token_logits.shape[1],
                )
                logit_slice_idxs = slice(logit_start, logit_end)
                next_token_logits_slice = next_token_logits[:, logit_slice_idxs]
            else:
                logit_start = seq_start // cp_size
                logit_end = seq_end // cp_size
                logit_length = logit_end - logit_start
                next_token_logits_slice = next_token_logits.narrow(
                    1, logit_start, logit_length
                )
            loss_input, unpadded_seq_data = self.prepare_fn(
                logits=next_token_logits_slice,
                data=unpadded_seq_data,
                loss_fn=self.loss_fn,
                vocab_parallel_rank=self.vocab_parallel_rank,
                vocab_parallel_group=self.vocab_parallel_group,
                context_parallel_group=self.context_parallel_group,
            )

            # call loss function
            loss, metrics = self.loss_fn(
                data=unpadded_seq_data,
                global_valid_seqs=global_valid_seqs,
                global_valid_toks=global_valid_toks,
                **loss_input,
            )

            # aggregate loss and metrics
            loss_accum += loss
            for k, v in metrics.items():
                if k == SEQ_LOGPROB_KEEP_MASK_KEY:
                    metrics_accum.setdefault(k, []).extend(v)
                    continue
                if k not in metrics_accum:
                    if k in _SEQ_METRIC_MIN:
                        metrics_accum[k] = float("inf")
                    elif k in _SEQ_METRIC_MAX:
                        metrics_accum[k] = float("-inf")
                    else:
                        metrics_accum[k] = 0

                val = v.item() if isinstance(v, torch.Tensor) and v.ndim == 0 else v

                # Skip inf/-inf sentinel values (from sequences with no valid tokens)
                if k in _SEQ_METRIC_MIN:
                    if not math.isinf(val):
                        metrics_accum[k] = min(metrics_accum[k], val)
                elif k in _SEQ_METRIC_MAX:
                    if not math.isinf(val):
                        metrics_accum[k] = max(metrics_accum[k], val)
                else:
                    metrics_accum[k] += val

        return loss_accum, metrics_accum


class SequencePackingFusionLossWrapper:
    """Fused sequence packing loss wrapper that processes all sequences in one forward pass.

    Unlike SequencePackingLossWrapper which iterates over sequences one at a time,
    this wrapper calls prepare_fn once on the packed logits to compute log
    probabilities in a single shot, then calls the loss function once with the
    pre-computed result.

    This avoids per-sequence kernel launches and TP/CP communication overhead while
    producing numerically identical results.

    The prepare_fn should be prepare_packed_loss_input (from
    nemo_rl.algorithms.loss.loss_input), which currently only supports
    LossInputType.LOGPROB.
    """

    def __init__(
        self,
        loss_fn: LossFunction,
        prepare_fn: Callable[..., Any],
        cu_seqlens_q: CpuIntTuple,
        cu_seqlens_q_padded: Optional[CpuIntTuple] = None,
        vocab_parallel_rank: Optional[int] = None,
        vocab_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
        context_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
    ):
        self.loss_fn = loss_fn
        self.prepare_fn = prepare_fn
        self.cu_seqlens_q = cu_seqlens_q
        self.cu_seqlens_q_padded = (
            cu_seqlens_q_padded if cu_seqlens_q_padded is not None else cu_seqlens_q
        )
        self.vocab_parallel_rank = vocab_parallel_rank
        self.vocab_parallel_group = vocab_parallel_group
        self.context_parallel_group = context_parallel_group

    def __call__(
        self,
        next_token_logits: Tensor,
        data: BatchedDataDict[Any],
        global_valid_seqs: Tensor | None,
        global_valid_toks: Tensor | None,
    ) -> tuple[Tensor, dict[str, Any]]:
        """Compute loss for all packed sequences in one forward pass."""
        loss_input, prepared_data = self.prepare_fn(
            logits=next_token_logits,
            data=data,
            loss_fn=self.loss_fn,
            cu_seqlens_q=self.cu_seqlens_q,
            cu_seqlens_q_padded=self.cu_seqlens_q_padded,
            vocab_parallel_rank=self.vocab_parallel_rank,
            vocab_parallel_group=self.vocab_parallel_group,
            context_parallel_group=self.context_parallel_group,
        )

        return self.loss_fn(
            data=prepared_data,
            global_valid_seqs=global_valid_seqs,
            global_valid_toks=global_valid_toks,
            **loss_input,
        )


class DraftLossWrapper:
    """Combine policy loss with draft soft cross-entropy loss.

    With a ``draft_provider``, the provider owns the draft objective for every
    layout, including packed sequences. Without one, ``prepare_fn``
    (``prepare_loss_input`` with ``LossInputType.DRAFT``) builds the shifted
    teacher logits and token mask from the unpacked ``[B, S]`` batch, and the
    student logits come from ``data["student_logits"]``.
    """

    def __init__(
        self,
        loss_fn: Callable[..., tuple[torch.Tensor, dict[str, Any]]],
        prepare_fn: Optional[Callable[Any, Any]],
        data_dict: BatchedDataDict[Any],
        loss_weight: float = 1.0,
        vocab_parallel_rank: Optional[int] = None,
        vocab_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
        context_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
        defer_normalization: bool = False,
        draft_provider: Any | None = None,
        draft_normalization_counts: torch.Tensor | None = None,
        token_chunk_size: int = DEFAULT_DRAFT_TOKEN_CHUNK_SIZE,
    ):
        self.loss_fn = loss_fn
        self.prepare_fn = prepare_fn
        self.data_dict = data_dict
        self.loss_weight = loss_weight
        self.vocab_parallel_rank = vocab_parallel_rank
        self.vocab_parallel_group = vocab_parallel_group
        self.context_parallel_group = context_parallel_group
        self.defer_normalization = defer_normalization
        self.draft_provider = draft_provider
        self.draft_normalization_counts = draft_normalization_counts
        if prepare_fn is None and draft_provider is None:
            raise ValueError("prepare_fn is required without a draft provider.")
        self.draft_loss_fn = DraftCrossEntropyLossFn(
            vocab_parallel_group=vocab_parallel_group,
            token_chunk_size=token_chunk_size,
        )

    def __call__(
        self,
        next_token_logits: torch.Tensor,
        data: BatchedDataDict[Any],
        global_valid_seqs: torch.Tensor | None,
        global_valid_toks: torch.Tensor | None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if global_valid_toks is None:
            raise ValueError("global_valid_toks is required for DraftLossWrapper.")
        policy_data = data
        if self.draft_provider is not None:
            # Per-step drafter outputs (dataclasses, even modules) live in `data`
            # for loss_stats; the policy loss slices every entry per sequence.
            transient_output_keys = (
                self.draft_provider.transient_output_keys & data.keys()
            )
            if transient_output_keys:
                policy_data = copy(data)
                policy_data.data = {
                    key: value
                    for key, value in data.items()
                    if key not in transient_output_keys
                }
        policy_loss, metrics = self.loss_fn(
            next_token_logits,
            policy_data,
            global_valid_seqs,
            global_valid_toks,
            **kwargs,
        )

        # Function-local import: step_state lives under models.megatron.draft,
        # whose package import pulls the modelopt chain non-megatron users avoid.
        from nemo_rl.models.megatron.draft.step_state import (
            DRAFT_AUX_LOSS_KEY,
            DRAFT_STEP_PAYLOAD_KEY,
            DraftStepState,
        )

        loss_input: dict[str, Any] = {}
        if self.draft_provider is None:
            loss_input, data = self.prepare_fn(
                logits=next_token_logits,
                data=data,
                loss_fn=self.draft_loss_fn,
                vocab_parallel_rank=self.vocab_parallel_rank,
                vocab_parallel_group=self.vocab_parallel_group,
                context_parallel_group=self.context_parallel_group,
            )
            stats = (
                self.draft_loss_fn.loss_stats(data=data, **loss_input)
                if self.defer_normalization
                else None
            )
        else:
            stats = self.draft_provider.loss_stats(
                target_logits=next_token_logits,
                data=data,
                prepare_fn=self.prepare_fn,
                vocab_parallel_rank=self.vocab_parallel_rank,
                vocab_parallel_group=self.vocab_parallel_group,
                context_parallel_group=self.context_parallel_group,
            )
        # A provider whose objective has an extra term (LiLiCorr's lattice NLL) carries
        # it inside the stats as its own bin; this raw weighted numerator only feeds
        # the draft_aux_loss metric.
        aux_numerator = data.get(DRAFT_AUX_LOSS_KEY)
        aux_metric = None
        if self.defer_normalization:
            assert stats is not None
            draft_loss = (stats.numerators * stats.weights).sum()
            aux_metric = aux_numerator
            # Deferred payloads are only consumed by the Megatron split API.
            metrics[DRAFT_STEP_PAYLOAD_KEY] = DraftStepState.metric_payload(stats)
        else:
            if self.draft_provider is None:
                draft_loss = self.draft_loss_fn(
                    data=data,
                    global_valid_seqs=global_valid_seqs,
                    global_valid_toks=global_valid_toks,
                    **loss_input,
                )
            else:
                assert stats is not None
                if self.draft_provider.config.plans_anchor_blocks:
                    if self.draft_normalization_counts is None:
                        raise RuntimeError(
                            "block-draft synchronous loss requires full-batch global counts"
                        )
                    normalization_counts = self.draft_normalization_counts
                else:
                    normalization_counts = global_valid_toks.reshape(1)
                draft_loss = stats.normalized(
                    normalization_counts=normalization_counts,
                )
                if aux_numerator is not None:
                    denominator = (
                        normalization_counts.detach().to(
                            device=stats.weights.device, dtype=torch.float32
                        )
                        * stats.weights
                    ).sum()
                    aux_metric = aux_numerator / (denominator + 1e-8)
        return self._combine(policy_loss, draft_loss, metrics, aux_metric=aux_metric)

    def _combine(
        self,
        policy_loss: torch.Tensor,
        draft_loss: torch.Tensor,
        metrics: dict[str, Any],
        aux_metric: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        from nemo_rl.models.megatron.draft.step_state import DRAFT_LOSS_METRIC_KEY

        # Any extra draft term is already inside draft_loss (as its own stats bin), so
        # policy.draft.loss_weight scales the whole draft contribution; aux_metric only
        # reports that term's share.

        combined_loss = policy_loss + self.loss_weight * draft_loss
        draft_metrics = torch.stack(
            [
                draft_loss.detach().float().reshape(()),
                (
                    aux_metric.detach().float().reshape(())
                    if aux_metric is not None
                    else draft_loss.detach().new_zeros((), dtype=torch.float32)
                ),
            ]
        )
        cp_group = self.context_parallel_group
        if (
            not self.defer_normalization
            and cp_group is not None
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size(cp_group) > 1
        ):
            # Each CP rank holds only the draft windows it owns, but metrics are
            # read from CP rank 0. Average over CP so the logged draft loss covers
            # the whole microbatch (the split path reduces over CP at finish).
            torch.distributed.all_reduce(draft_metrics, group=cp_group)
            draft_metrics /= torch.distributed.get_world_size(cp_group)
        draft_loss_value = float(draft_metrics[0].item())
        if aux_metric is not None:
            metrics["draft_aux_loss"] = float(draft_metrics[1].item())
        if not self.defer_normalization:
            metrics["total_loss"] = (
                metrics["loss"] + self.loss_weight * draft_loss_value
            )
        metrics[DRAFT_LOSS_METRIC_KEY] = draft_loss_value
        return combined_loss, metrics


def wrap_loss_fn_with_input_preparation(
    next_token_logits: Tensor,
    data: BatchedDataDict[Any],
    global_valid_seqs: Tensor | None,
    global_valid_toks: Tensor | None,
    loss_fn: LossFunction,
    prepare_fn: Callable[Any, Any],
    vocab_parallel_rank: Optional[int] = None,
    vocab_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
    context_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
) -> tuple[Tensor, dict[str, Any]]:
    """Wraps a loss function to handle input preparation for megatron policy worker."""
    # prepare loss input
    loss_input, data = prepare_fn(
        logits=next_token_logits,
        data=data,
        loss_fn=loss_fn,
        vocab_parallel_rank=vocab_parallel_rank,
        vocab_parallel_group=vocab_parallel_group,
        context_parallel_group=context_parallel_group,
    )

    # call loss function
    loss, loss_metrics = loss_fn(
        data=data,
        global_valid_seqs=global_valid_seqs,
        global_valid_toks=global_valid_toks,
        **loss_input,
    )

    return loss, loss_metrics


class DraftRuntimeLossWrapper:
    """Combine policy loss with a co-trained drafter loss (automodel path).

    Structural sibling of DraftLossWrapper: the policy loss is computed exactly
    as without a draft, then the draft runtime (dspark/dflash block drafter or
    eagle3 TTT drafter) runs the draft forward on the hidden states and raw
    teacher logits captured during the policy forward (both detached, so the
    policy trunk's gradients are unchanged).

    No context-parallel correction is needed here: the trainer's outer
    backward multiplier (``dp*cp/cp_gradient_fanout``, see
    ``LossPostProcessor``) is applied uniformly to the whole combined loss,
    and that multiplier is calibrated for a loss that's *replicated* across
    CP ranks (each local model contributes to cp_size loss consumers, hence
    the ``/cp_gradient_fanout`` correction). The draft loss shares that same
    replicated shape under CP -- its teacher/hidden inputs are allgathered
    and computed identically on every CP rank -- so the policy-calibrated
    outer multiplier already gives it the correct per-replica gradient scale
    with no further adjustment.
    """

    def __init__(
        self,
        loss_fn: Callable[..., tuple[torch.Tensor, dict[str, Any]]],
        prepare_fn: Callable[..., Any],
        draft_runtime: Any,
    ):
        self.loss_fn = loss_fn
        self.prepare_fn = prepare_fn
        self.draft_runtime = draft_runtime

    def __call__(
        self,
        next_token_logits: torch.Tensor,
        data: BatchedDataDict[Any],
        global_valid_seqs: torch.Tensor | None,
        global_valid_toks: torch.Tensor | None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        loss_input, prepared_data = self.prepare_fn(
            next_token_logits,
            data,
            self.loss_fn,
        )
        policy_loss, metrics = self.loss_fn(
            data=prepared_data,
            global_valid_seqs=global_valid_seqs,
            global_valid_toks=global_valid_toks,
            **loss_input,
        )

        draft_loss, draft_metrics = self.draft_runtime.compute_loss(prepared_data)
        combined_loss = policy_loss + self.draft_runtime.loss_weight * draft_loss
        metrics.update(draft_metrics)
        # Mirrors DraftLossWrapper (Megatron path): draft_metrics["draft_loss"]
        # is already divided to match the backward value (see
        # DSparkRuntime/Eagle3Runtime.compute_loss), so this sums cleanly with
        # the policy's own "loss" metric.
        metrics["total_loss"] = (
            metrics["loss"]
            + self.draft_runtime.loss_weight * draft_metrics["draft_loss"]
        )
        return combined_loss, metrics
