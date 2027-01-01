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
"""Policy wrapper and CUDA IPC helpers for X-Token cross-tokenizer distillation."""

from contextlib import nullcontext
from typing import Any, Optional

import ray
import torch

from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.generation.interfaces import GenerationDatumSpec
from nemo_rl.models.policy.lm_policy import Policy
from nemo_rl.models.policy.utils import get_handle_from_tensor
from nemo_rl.utils.timer import Timer


def ensure_teacher_ipc_buffer(
    storage: Optional[torch.Tensor],
    handle: Optional[tuple[Any, ...]],
    num_microbatches: int,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, tuple[Any, ...]]:
    """Lazy-alloc / grow ``[N_mb, B, T, V]`` teacher-logits IPC storage.

    Returns the (possibly reallocated) ``(storage, handle)``. Reallocates and
    re-exports the IPC handle whenever any dim of the requested shape exceeds
    the current storage, or dtype/device changed; otherwise the existing
    storage and cached handle are returned unchanged.
    """
    needs_realloc = (
        storage is None
        or storage.shape[0] < num_microbatches
        or storage.shape[1] < batch_size
        or storage.shape[2] < seq_len
        or storage.shape[3] < vocab_size
        or storage.dtype != dtype
        or storage.device != device
    )
    if needs_realloc:
        storage = torch.empty(
            (num_microbatches, batch_size, seq_len, vocab_size),
            dtype=dtype,
            device=device,
        )
        handle = get_handle_from_tensor(storage)
    assert storage is not None and handle is not None
    return storage, handle


def aggregate_per_sample_handles(
    worker_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Flatten teacher per-sample IPC handles into a global-batch-ordered list.

    Each worker returns ``{"dp_rank": int, "per_sample_handles": list}`` where
    the handle list is in local sample order; the several workers sharing a
    ``dp_rank`` are TP/CP replicas that each contribute one shard per sample.
    Concatenating samples in ``sorted(dp_rank)`` order reproduces the original
    global sample order, independent of the teacher's DP degree.
    """
    handles_by_dp_rank: dict[int, list[list[dict[str, Any]]]] = {}
    for worker_result in worker_results:
        dp_rank = worker_result["dp_rank"]
        handles_by_dp_rank.setdefault(dp_rank, []).append(
            worker_result["per_sample_handles"]
        )
    aggregated: list[dict[str, Any]] = []
    for dp_rank in sorted(handles_by_dp_rank.keys()):
        worker_handles_in_dp = handles_by_dp_rank[dp_rank]
        num_samples = len(worker_handles_in_dp[0])
        for worker_handles in worker_handles_in_dp:
            assert len(worker_handles) == num_samples, (
                f"dp={dp_rank}: per_sample_handles length mismatch "
                f"{[len(h) for h in worker_handles_in_dp]}"
            )
        for sample_idx in range(num_samples):
            aggregated.append(
                {
                    "teacher_shards": [
                        worker_handles[sample_idx]
                        for worker_handles in worker_handles_in_dp
                    ]
                }
            )
    return aggregated


class XTokenPolicy(Policy):
    """Policy subclass exposing full-vocab teacher logit CUDA IPC export."""

    def get_full_logits_ipc(
        self,
        data: BatchedDataDict[GenerationDatumSpec],
        micro_batch_size: Optional[int] = None,
        timer: Optional[Timer] = None,
    ) -> list[dict[str, Any]]:
        """Ship the teacher's full-vocab logits to the student via CUDA IPC."""
        if self.use_dynamic_batches or self.use_sequence_packing:
            raise NotImplementedError(
                "get_full_logits_ipc does not support dynamic batching "
                "or sequence packing in v0."
            )
        dp_size = self.data_parallel_size
        with timer.time("get_full_logits_ipc/shard_data") if timer else nullcontext():
            sharded_data = data.shard_by_batch_size(  # type: ignore
                dp_size,
                batch_size=None,
            )
        with timer.time("get_full_logits_ipc/submit") if timer else nullcontext():
            futures = self.worker_group.run_all_workers_sharded_data(
                "get_full_logits_ipc",
                data=sharded_data,
                in_sharded_axes=["data_parallel"],
                replicate_on_axes=[
                    "context_parallel",
                    "tensor_parallel",
                    "pipeline_parallel",
                ],
                # Keep every TP x CP output; consumer routes via overlap.
                output_is_replicated=["pipeline_parallel"],
                common_kwargs={"micro_batch_size": micro_batch_size},
            )
        worker_results = self.worker_group.get_all_worker_results(futures)
        return aggregate_per_sample_handles(worker_results)

    def release_ipc_buffer(self) -> None:
        """Tell all workers to drop their stashed IPC tensors."""
        futures = self.worker_group.run_all_workers_single_data("release_ipc_buffer")
        ray.get(futures)
