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
"""Automodel policy worker extension for X-Token cross-tokenizer distillation."""

from __future__ import annotations

import gc
from typing import TYPE_CHECKING, Any, Optional, Tuple

import ray
import torch
from torch.distributed.tensor import DTensor
from cross_tokenizer_distillation.algorithms.loss.loss_utils import (
    prepare_xtoken_cross_tokenizer_loss_input,
)
from cross_tokenizer_distillation.algorithms.loss.projection_based import (
    CrossTokenizerDistillationLossFn,
)
from cross_tokenizer_distillation.policy import ensure_teacher_ipc_buffer

from nemo_rl.algorithms.logits_sampling_utils import apply_temperature_scaling
from nemo_rl.algorithms.loss.interfaces import LossFunction
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.model_utils import get_cp_sharded_next_token_logprobs
from nemo_rl.models.automodel.data import (
    check_sequence_dim,
    get_microbatch_iterator,
)
from nemo_rl.models.automodel.train import (
    LossPostProcessor,
    extract_logits,
    model_forward,
    prepare_model_forward,
)
from nemo_rl.models.policy import PolicyConfig
from nemo_rl.models.policy.utils import get_runtime_env_for_policy_worker
from nemo_rl.models.policy.workers.automodel_policy_worker import (
    AutomodelPolicyWorkerImpl,
)

if TYPE_CHECKING:
    from nemo_automodel.components.distributed.context_parallel import (
        ContextParallelSharder,
    )


class FullLogitsPostProcessor:
    """Export this rank's raw teacher logits (full vocab, no reduction at the worker).

    Teacher TP/CP are supported and may differ from the student's: under TP each
    rank emits its vocab shard, under CP it allgathers and re-emits its
    contiguous seq slice; the IPC consumer reassembles the global ``[B, T_t, V_t]``.
    """

    def __init__(
        self,
        cfg: PolicyConfig,
        cp_mesh: Any,
        cp_size: int,
        enable_seq_packing: bool = False,
    ):
        self.cfg = cfg
        self.cp_mesh = cp_mesh
        self.cp_size = cp_size
        self.enable_seq_packing = enable_seq_packing

    def __call__(
        self,
        logits: torch.Tensor,
        data_dict: BatchedDataDict[Any],
        processed_inputs: Any,
        original_batch_size: int,
        original_seq_len: int,
        *,
        cp_sharder: Optional[ContextParallelSharder],
        sequence_dim: int = 1,
    ) -> torch.Tensor:
        if self.enable_seq_packing:
            raise NotImplementedError(
                "FullLogitsPostProcessor: sequence packing is not supported in v0."
            )
        if isinstance(logits, DTensor):
            logits = logits.to_local()
        # fp32 for precision-sensitive log_softmax / top-k / projection and
        # a dtype-consistent IPC buffer producer<->consumer.
        logits = logits.to(torch.float32)

        if cp_sharder is not None and self.cp_mesh is not None:
            full = cp_sharder.gather_token_tensor(
                logits, seq_dim=sequence_dim, trim=True
            )
            full_seq_len = full.shape[sequence_dim]
            if full_seq_len % self.cp_size != 0:
                raise ValueError(
                    "X-token teacher sequence length must be divisible by the "
                    "teacher context parallel size, but got "
                    f"sequence_length={full_seq_len}, cp_size={self.cp_size}. "
                    "Set the teacher's make_sequence_length_divisible_by to a "
                    "multiple of its automodel_cfg.context_parallel_size."
                )
            local_len = full_seq_len // self.cp_size
            cp_rank = torch.distributed.get_rank(self.cp_mesh.get_group())
            logits = full.narrow(
                sequence_dim, cp_rank * local_len, local_len
            ).contiguous()
        return logits


def prepare_cross_tokenizer_loss_input(
    logits: torch.Tensor,
    data_dict: BatchedDataDict[Any],
    loss_fn: CrossTokenizerDistillationLossFn,
    *,
    vocab_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
    context_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
    cp_sharder: Optional[ContextParallelSharder] = None,
    chunk_size: Optional[int] = None,
) -> Tuple[dict[str, Any], BatchedDataDict[Any]]:
    """Prepare loss inputs for CrossTokenizerDistillationLossFn."""
    (
        student_logits_contig,
        teacher_full_logits_by_idx,
        aligns_by_idx,
        tp_group,
        cp_group,
    ) = prepare_xtoken_cross_tokenizer_loss_input(
        logits,
        data_dict,
        projection_matrix_paths=loss_fn.projection_matrix_paths,
        vocab_parallel_group=vocab_parallel_group,
        context_parallel_group=context_parallel_group,
        cp_sharder=cp_sharder,
    )
    loss_input: dict[str, Any] = {
        "logits": logits,
        "student_logits_contig": student_logits_contig,
        "teacher_full_logits_by_idx": teacher_full_logits_by_idx,
        "aligns_by_idx": aligns_by_idx,
        "tp_group": tp_group,
        "cp_group": cp_group,
    }
    if cp_sharder is not None:
        next_token_logprobs = get_cp_sharded_next_token_logprobs(
            logits,
            data_dict["input_ids"],
            cp_sharder,
            chunk_size=chunk_size,
        )
        full_logprobs = torch.cat(
            [next_token_logprobs, torch.zeros_like(next_token_logprobs[:, :1])],
            dim=1,
        )
        cp_size = (
            torch.distributed.get_world_size(context_parallel_group)
            if context_parallel_group is not None
            else 1
        )
        full_seq_len = full_logprobs.shape[1]
        if full_seq_len % cp_size != 0:
            raise ValueError(
                "Student sequence length must be divisible by the student "
                "context parallel size, but got "
                f"sequence_length={full_seq_len}, cp_size={cp_size}. "
                "Set policy.make_sequence_length_divisible_by to a multiple of "
                "policy.automodel_cfg.context_parallel_size."
            )
        cp_rank = (
            torch.distributed.get_rank(context_parallel_group)
            if context_parallel_group is not None
            else 0
        )
        local_seq_len = full_seq_len // cp_size
        seq_start = cp_rank * local_seq_len
        next_token_mask = (
            data_dict["token_mask"].to(full_logprobs.device).roll(shifts=-1, dims=1)
        )
        next_token_mask[:, -1] = 0
        loss_input.update(
            student_next_token_logprobs=full_logprobs.narrow(
                1, seq_start, local_seq_len
            ).contiguous(),
            student_next_token_mask=next_token_mask.narrow(
                1, seq_start, local_seq_len
            ).contiguous(),
        )
    return loss_input, data_dict


class XTokenLossPostProcessor(LossPostProcessor):
    """LossPostProcessor for CrossTokenizerDistillationLossFn."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Cross-tokenizer loss partitions CP work per rank, so fanout is 1.
        self._cp_gradient_fanout = 1

    def __call__(
        self,
        logits: torch.Tensor,
        data_dict: BatchedDataDict[Any],
        processed_inputs: Any,
        global_valid_seqs: torch.Tensor,
        global_valid_toks: torch.Tensor,
        *,
        cp_sharder: Optional[ContextParallelSharder],
        sequence_dim: int = 1,
    ) -> Tuple[torch.Tensor, dict[str, Any]]:
        if self.enable_seq_packing:
            raise NotImplementedError(
                "Cross-tokenizer distillation does not support sequence packing."
            )
        context_parallel_group = self.cp_mesh.get_group() if self.cp_size > 1 else None
        loss_input, prepared_data = prepare_cross_tokenizer_loss_input(
            logits,
            data_dict,
            self.loss_fn,
            context_parallel_group=context_parallel_group,
            cp_sharder=cp_sharder,
            chunk_size=self.cfg.get("logprob_chunk_size"),
        )
        return self.loss_fn(
            data=prepared_data,
            global_valid_seqs=global_valid_seqs,
            global_valid_toks=global_valid_toks,
            **loss_input,
        )


class XTokenAutomodelPolicyWorkerImpl(AutomodelPolicyWorkerImpl):
    """AutomodelPolicyWorkerImpl extended with X-Token IPC export and loss prep."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._teacher_ipc_storage: Optional[torch.Tensor] = None
        self._teacher_ipc_handle: Optional[tuple[Any, ...]] = None
        super().__init__(*args, **kwargs)

    def _make_loss_post_processor(
        self, loss_fn: LossFunction, *, draft_runtime: Optional[Any]
    ) -> LossPostProcessor:
        if isinstance(loss_fn, CrossTokenizerDistillationLossFn):
            return XTokenLossPostProcessor(
                loss_fn=loss_fn,
                cfg=self.cfg,
                cp_mesh=self.cp_mesh,
                cp_size=self.cp_size,
                dp_size=self.dp_size,
                enable_seq_packing=self.enable_seq_packing,
                sampling_params=self.sampling_params,
                draft_runtime=draft_runtime,
                tp_mesh=self.tp_mesh,
            )
        return super()._make_loss_post_processor(loss_fn, draft_runtime=draft_runtime)

    def get_full_logits_ipc(
        self,
        data: BatchedDataDict[Any],
        micro_batch_size: Optional[int] = None,
    ) -> dict[str, Any]:
        """Teacher forward; full-vocab logits exposed via persistent CUDA IPC storage."""
        self._raise_if_pipeline_parallel("get_full_logits_ipc")
        forward_batch_size = (
            micro_batch_size
            if micro_batch_size is not None
            else self.cfg["logprob_batch_size"]
        )
        sequence_dim, seq_dim_size = check_sequence_dim(data)
        target_local_seq = (
            seq_dim_size // self.cp_size if self.cp_size > 1 else seq_dim_size
        )

        self.model.eval()

        post_processor = FullLogitsPostProcessor(
            cfg=self.cfg,
            cp_mesh=self.cp_mesh,
            cp_size=self.cp_size,
            enable_seq_packing=self.enable_seq_packing,
        )

        tp_rank = self.tp_mesh.get_local_rank() if self.tp_mesh is not None else 0
        cp_rank = self.cp_mesh.get_local_rank() if self.cp_mesh is not None else 0
        dp_rank = self.dp_mesh.get_local_rank() if self.dp_mesh is not None else 0
        world_rank = torch.distributed.get_rank()
        full_seq_len = target_local_seq * self.cp_size
        global_seq_start = cp_rank * full_seq_len // self.cp_size

        per_sample_handles: list[dict[str, Any]] = []
        storage: Optional[torch.Tensor] = None
        payload_ipc: Optional[tuple[Any, ...]] = None
        with torch.no_grad():
            data.to("cuda")
            processed_iterator, iterator_len = get_microbatch_iterator(
                data,
                self.cfg,
                forward_batch_size,
                self.dp_mesh,
                tokenizer=self.tokenizer,
            )
            for buf_idx, processed_mb in enumerate(processed_iterator):
                processed_inputs = processed_mb.processed_inputs
                prepared = prepare_model_forward(
                    self.model,
                    processed_inputs,
                    device_mesh=self.device_mesh,
                    cp_size=self.cp_size,
                    padding_token_id=self.tokenizer.pad_token_id or 0,
                    allow_flash_attn_args=self.allow_flash_attn_args,
                )
                with prepared.model_context_factory(), self._autocast_context():
                    cp_sharder = prepared.cp_sharder
                    if prepared.cp_size > 1 and cp_sharder is None:
                        raise RuntimeError(
                            "ContextParallelSharder is required when context_parallel_size > 1"
                        )
                    outputs = model_forward(self.model, prepared.model_batch)
                    logits = extract_logits(self.model, outputs)
                    del outputs
                    logits = apply_temperature_scaling(logits, self.sampling_params)
                    vals = post_processor(
                        logits=logits,
                        data_dict=processed_mb.data_dict,
                        processed_inputs=processed_inputs,
                        original_batch_size=processed_mb.original_batch_size,
                        original_seq_len=processed_mb.original_seq_len,
                        cp_sharder=cp_sharder,
                        sequence_dim=sequence_dim,
                    )
                    del logits
                if buf_idx >= iterator_len:
                    continue
                pad_needed = target_local_seq - vals.shape[1]
                if pad_needed > 0:
                    vals = torch.nn.functional.pad(
                        vals, (0, 0, 0, pad_needed, 0, 0), mode="constant", value=0.0
                    )
                batch_size_mb, seq_len_mb, local_vocab_size = vals.shape

                self._teacher_ipc_storage, self._teacher_ipc_handle = (
                    ensure_teacher_ipc_buffer(
                        self._teacher_ipc_storage,
                        self._teacher_ipc_handle,
                        iterator_len,
                        batch_size_mb,
                        target_local_seq,
                        local_vocab_size,
                        vals.dtype,
                        vals.device,
                    )
                )
                storage = self._teacher_ipc_storage
                payload_ipc = self._teacher_ipc_handle
                storage[buf_idx, :batch_size_mb, :seq_len_mb, :local_vocab_size].copy_(
                    vals
                )
                del vals
                full_vocab_size = local_vocab_size * self.tp_size
                vocab_start_index = tp_rank * local_vocab_size
                vocab_end_index = (tp_rank + 1) * local_vocab_size
                for sample_index_in_buf in range(batch_size_mb):
                    per_sample_handles.append(
                        {
                            "payload_ipc": payload_ipc,
                            "buf_idx": buf_idx,
                            "sample_index_in_buf": sample_index_in_buf,
                            "storage_shape": tuple(storage.shape),
                            "actual_shape": (target_local_seq, local_vocab_size),
                            "dtype": storage.dtype,
                            "tp_rank": tp_rank,
                            "cp_rank": cp_rank,
                            "tp_size": self.tp_size,
                            "cp_size": self.cp_size,
                            "world_rank": world_rank,
                            "vocab_start_index": vocab_start_index,
                            "vocab_end_index": vocab_end_index,
                            "global_seq_start": global_seq_start,
                            "full_vocab_size": full_vocab_size,
                            "full_seq_len": full_seq_len,
                            "vocab_sharded": self.tp_size > 1,
                            "sequence_sharded": self.cp_size > 1,
                        }
                    )
        # Ensure async storage copies complete before student reads the IPC handle.
        torch.cuda.synchronize()
        return {"per_sample_handles": per_sample_handles, "dp_rank": dp_rank}

    def release_ipc_buffer(self) -> None:
        """Free the persistent teacher-logit IPC storage."""
        self._teacher_ipc_storage = None
        self._teacher_ipc_handle = None
        gc.collect()
        torch.cuda.empty_cache()


@ray.remote(
    runtime_env=get_runtime_env_for_policy_worker("automodel_policy_worker")
)  # pragma: no cover
class XTokenAutomodelPolicyWorker(XTokenAutomodelPolicyWorkerImpl):
    """Ray actor wrapper for XTokenAutomodelPolicyWorkerImpl."""
