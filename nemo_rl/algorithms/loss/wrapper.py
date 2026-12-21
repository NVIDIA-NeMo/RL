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
from typing import Any, Callable, Optional, TypeVar

import torch
import torch.distributed

from nemo_rl.algorithms.loss.draft import (
    DEFAULT_DRAFT_TOKEN_CHUNK_SIZE,
    DRAFT_LOSS_METRIC_KEY,
    DraftLossStats,
)
from nemo_rl.algorithms.loss.interfaces import (
    ROW_OUTPUT_KEYS,
    ROW_OUTPUTS_KEY,
    LossFunction,
)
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
        metrics_accum: dict[str, Any] = {}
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
                if k == ROW_OUTPUTS_KEY:
                    joined = metrics_accum.setdefault(k, {})
                    for name, rows in v.items():
                        joined.setdefault(name, []).extend(rows)
                    continue
                if k in ROW_OUTPUT_KEYS:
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

    Two layouts are supported:

    - Unpacked (default): ``prepare_fn`` (``prepare_loss_input`` with
      ``LossInputType.DRAFT``) builds the shifted teacher logits and token mask
      from the ``[B, S]`` batch, and the student logits come from
      ``data["student_logits"]``.
    - Packed (``cu_seqlens_q`` given): the draft cross-entropy is computed once
      over the packed ``[1, T_packed]`` layout. The teacher logits are
      left-shifted within each packed segment and restricted to the draft
      vocabulary, and the token mask is packed with the same per-sequence
      shift; ``student_logits`` must be passed explicitly (it is kept out of
      the data dict so the packing loss wrappers never slice it).

    Multi-pass EAGLE uses unshifted teacher logits and DP-reduced counts per pass.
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
        cu_seqlens_q: Optional[torch.Tensor] = None,
        cu_seqlens_q_padded: Optional[torch.Tensor] = None,
        d2t: Optional[torch.Tensor] = None,
        student_logits: Optional[torch.Tensor] = None,
        token_chunk_size: int = DEFAULT_DRAFT_TOKEN_CHUNK_SIZE,
        global_draft_pass_counts: Optional[torch.Tensor] = None,
        ttt_step_loss_decay: float = 1.0,
    ):
        self.loss_fn = loss_fn
        self.prepare_fn = prepare_fn
        self.data_dict = data_dict
        self.loss_weight = loss_weight
        self.global_draft_pass_counts = global_draft_pass_counts
        self.vocab_parallel_rank = vocab_parallel_rank
        self.vocab_parallel_group = vocab_parallel_group
        self.context_parallel_group = context_parallel_group
        self.defer_normalization = defer_normalization
        self.cu_seqlens_q = cu_seqlens_q
        self.cu_seqlens_q_padded = (
            cu_seqlens_q_padded if cu_seqlens_q_padded is not None else cu_seqlens_q
        )
        self.d2t = d2t
        self.student_logits = student_logits
        if cu_seqlens_q is not None and student_logits is None:
            raise ValueError("student_logits must be passed explicitly in packed mode.")
        if cu_seqlens_q is not None and defer_normalization:
            # The packed path normalizes inside _packed_draft_loss and emits no
            # step payload, so a deferred caller would silently keep the policy
            # denominator on the draft gradients. Fail loudly instead.
            raise ValueError(
                "deferred draft normalization is not supported in packed mode."
            )
        if (
            cu_seqlens_q is None
            and prepare_fn is None
            and global_draft_pass_counts is None
        ):
            raise ValueError("prepare_fn is required in unpacked mode.")
        self.ttt_step_loss_decay = ttt_step_loss_decay
        self.draft_loss_fn = DraftCrossEntropyLossFn(
            vocab_parallel_group=vocab_parallel_group,
            token_chunk_size=token_chunk_size,
        )

    def _ttt_loss(
        self, logits: torch.Tensor, data: BatchedDataDict[Any]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Pair pass d at position i with teacher i+d and target mask i+d+1."""
        from nemo_rl.algorithms.loss.utils import map_teacher_logits_to_draft_vocab

        counts = self.global_draft_pass_counts
        students = data["student_logits_by_pass"]
        if counts is None or counts.numel() != len(students):
            raise ValueError(
                "TTT requires one global valid-token count per draft pass."
            )
        teacher = map_teacher_logits_to_draft_vocab(
            logits.detach(),
            self.d2t,
            vocab_parallel_rank=self.vocab_parallel_rank,
            vocab_parallel_group=self.vocab_parallel_group,
            token_chunk_size=self.draft_loss_fn.token_chunk_size,
        )
        numerators, local_counts = [], []
        for depth, student in enumerate(students, 1):
            targets = teacher[:, depth:-1]
            if targets.size(1) == 0:
                # Keep the graph connected even on a rank with no valid targets.
                numerators.append(student[:, :0].sum(dtype=torch.float32).reshape(1))
                local_counts.append(counts.new_zeros(1))
                continue
            stats = self.draft_loss_fn.loss_stats(
                teacher_logits=targets,
                student_logits=student[:, : targets.size(1)],
                token_mask=data["token_mask"][:, depth + 1 :],
                data=data,
            )
            numerators.append(stats.numerators)
            local_counts.append(stats.counts)

        weights = counts.new_tensor(
            [self.ttt_step_loss_decay**i for i in range(len(students))],
            dtype=torch.float32,
        )
        stats = DraftLossStats(torch.cat(numerators), torch.cat(local_counts), weights)
        # The driver sums microbatch metrics, so use global denominators here too.
        per_pass = stats.numerators.detach() / counts.clamp_min(1)
        metrics = {
            f"draft_loss_pass_{i}": value
            for i, value in enumerate(per_pass.tolist(), 1)
        }
        return stats.normalized(normalization_counts=counts), metrics

    def _packed_draft_loss(
        self,
        next_token_logits: torch.Tensor,
        data: BatchedDataDict[Any],
        global_valid_seqs: torch.Tensor | None,
        global_valid_toks: torch.Tensor,
    ) -> torch.Tensor:
        from nemo_rl.algorithms.loss.utils import (
            map_teacher_logits_to_draft_vocab,
            pack_rolled_draft_token_mask,
            roll_packed_seq_dim,
        )

        teacher_logits = roll_packed_seq_dim(
            next_token_logits.detach(), self.cu_seqlens_q_padded, seq_dim=1
        )
        teacher_logits = map_teacher_logits_to_draft_vocab(
            teacher_logits,
            self.d2t,
            vocab_parallel_rank=self.vocab_parallel_rank,
            vocab_parallel_group=self.vocab_parallel_group,
        )
        token_mask = pack_rolled_draft_token_mask(
            data["token_mask"],
            data["sample_mask"],
            self.cu_seqlens_q,
            self.cu_seqlens_q_padded,
        )
        # sample_mask is already folded into the packed token mask.
        ones_sample_mask = torch.ones(
            1, dtype=token_mask.dtype, device=token_mask.device
        )
        return self.draft_loss_fn(
            teacher_logits=teacher_logits,
            student_logits=self.student_logits,
            token_mask=token_mask,
            data=BatchedDataDict({"sample_mask": ones_sample_mask}),
            global_valid_seqs=global_valid_seqs,
            global_valid_toks=global_valid_toks,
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
        policy_loss, metrics = self.loss_fn(
            next_token_logits,
            data,
            global_valid_seqs,
            global_valid_toks,
            **kwargs,
        )

        if "student_logits_by_pass" in data:
            draft_loss, pass_metrics = self._ttt_loss(next_token_logits, data)
            metrics.update(pass_metrics)
        elif self.cu_seqlens_q is not None:
            draft_loss = self._packed_draft_loss(
                next_token_logits, data, global_valid_seqs, global_valid_toks
            )
        else:
            assert self.prepare_fn is not None
            loss_input, data = self.prepare_fn(
                logits=next_token_logits,
                data=data,
                loss_fn=self.draft_loss_fn,
                vocab_parallel_rank=self.vocab_parallel_rank,
                vocab_parallel_group=self.vocab_parallel_group,
                context_parallel_group=self.context_parallel_group,
            )
            if self.defer_normalization:
                # Only split-step training requires the Megatron package.
                from nemo_rl.models.megatron.draft.step_state import (
                    DRAFT_STEP_PAYLOAD_KEY,
                    DraftStepState,
                )

                stats = self.draft_loss_fn.loss_stats(data=data, **loss_input)
                draft_loss = stats.normalized(
                    normalization_counts=torch.ones_like(stats.counts),
                )
                # Deferred payloads are only consumed by the Megatron split API.
                metrics[DRAFT_STEP_PAYLOAD_KEY] = DraftStepState.metric_payload(stats)
            else:
                draft_loss = self.draft_loss_fn(
                    data=data,
                    global_valid_seqs=global_valid_seqs,
                    global_valid_toks=global_valid_toks,
                    **loss_input,
                )
        combined_loss = policy_loss + self.loss_weight * draft_loss
        draft_loss_value = float(draft_loss.detach().item())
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
