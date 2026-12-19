# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
import functools
import itertools
import math
import os
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import ray
import torch

from nemo_rl.algorithms.logits_sampling_utils import (
    TrainingSamplingParams,
    apply_top_k_top_p,
)
from nemo_rl.algorithms.loss.interfaces import LossInputType
from nemo_rl.algorithms.loss.loss_input import (
    prepare_loss_input,
    prepare_packed_loss_input,
)
from nemo_rl.distributed.model_utils import (
    ChunkedDistributedCrossEntropyToFixedLogits,
    ChunkedDistributedEntropy,
    ChunkedDistributedGatherLogprob,
    ChunkedDistributedLogprob,
    ChunkedDistributedLogprobWithSampling,
    ChunkedDistributedReverseKLToFixedLogits,
    DistributedLogprob,
    DistributedLogprobWithSampling,
    SamplerSupportLogprob,
    _compute_distributed_log_softmax,
    _compute_distributed_selected_logprobs,
    _get_tokens_on_this_cp_rank,
    allgather_cp_sharded_tensor,
    check_sampler_support,
    distributed_vocab_topk,
    from_parallel_logits_to_logprobs,
    from_parallel_logits_to_logprobs_packed_sequences,
    gather_logits_at_global_indices,
    get_distillation_topk_logprobs_from_logits,
    get_policy_logprobs_at_sampler_topk,
    sampler_support_ids,
)
from nemo_rl.distributed.named_sharding import NamedSharding
from nemo_rl.distributed.ray_actor_environment_registry import (
    ACTOR_ENVIRONMENT_REGISTRY,
    PY_EXECUTABLES,
)
from nemo_rl.distributed.virtual_cluster import RayVirtualCluster
from nemo_rl.distributed.worker_groups import RayWorkerBuilder, RayWorkerGroup
from nemo_rl.utils.sequence_lengths import to_cpu_int_tuple


def test_compute_distributed_selected_logprobs(monkeypatch):
    """Selected-token path matches gathering a complete log-softmax tensor."""
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)

    torch.manual_seed(42)
    logits = torch.randn(2, 5, 11, dtype=torch.float32)
    target = torch.randint(0, logits.shape[-1], (2, 5))
    target_mask = torch.zeros_like(target, dtype=torch.bool)
    target_mask[0, 3] = True

    actual = _compute_distributed_selected_logprobs(
        logits,
        masked_target=target,
        target_mask=target_mask,
        group=None,
    )
    expected = (
        torch.log_softmax(logits, dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
    )
    expected[target_mask] = 0.0

    torch.testing.assert_close(actual, expected)


def test_compute_distributed_selected_logprobs_without_output_reduce(monkeypatch):
    """The caller can own the final selected-logprob reduction."""
    reduce_ops = []

    def fake_all_reduce(tensor, *, op, group):
        reduce_ops.append(op)

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

    torch.manual_seed(42)
    logits = torch.randn(2, 5, 11, dtype=torch.float32)
    target = torch.randint(0, logits.shape[-1], (2, 5))
    target_mask = torch.zeros_like(target, dtype=torch.bool)

    actual = _compute_distributed_selected_logprobs(
        logits,
        masked_target=target,
        target_mask=target_mask,
        group=None,
        reduce_output=False,
    )
    expected = (
        torch.log_softmax(logits, dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
    )

    torch.testing.assert_close(actual, expected)
    assert reduce_ops == [
        torch.distributed.ReduceOp.MAX,
        torch.distributed.ReduceOp.SUM,
    ]


def test_compute_distributed_selected_logprobs_tp_shards(monkeypatch):
    """TP-local selected values reduce to full-vocabulary token logprobs."""
    torch.manual_seed(123)
    full_logits = torch.randn(2, 5, 12, dtype=torch.float32)
    target = torch.randint(0, full_logits.shape[-1], (2, 5))
    global_max = full_logits.amax(dim=-1, keepdim=True)
    shifted_full_logits = full_logits - global_max
    global_sum_exp = shifted_full_logits.exp().sum(dim=-1, keepdim=True)
    expected = (
        torch.log_softmax(full_logits, dim=-1)
        .gather(-1, target.unsqueeze(-1))
        .squeeze(-1)
    )

    shard_size = full_logits.shape[-1] // 2
    for rank in range(2):
        vocab_start = rank * shard_size
        vocab_end = vocab_start + shard_size
        target_mask = (target < vocab_start) | (target >= vocab_end)
        masked_target = target - vocab_start
        masked_target[target_mask] = 0
        remote_selected_logprobs = expected.masked_fill(~target_mask, 0.0)

        def fake_all_reduce(tensor, *, op, group):
            if op == torch.distributed.ReduceOp.MAX:
                tensor.copy_(global_max)
            elif tensor.shape == global_sum_exp.shape:
                tensor.copy_(global_sum_exp)
            else:
                tensor.add_(remote_selected_logprobs)

        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

        actual = _compute_distributed_selected_logprobs(
            full_logits[..., vocab_start:vocab_end].contiguous(),
            masked_target=masked_target,
            target_mask=target_mask,
            group=None,
        )
        torch.testing.assert_close(actual, expected)


@ray.remote(num_gpus=1)
class ModelUtilsTestActor:
    def __init__(self, tp_size, cp_size, sharding):
        self.tp_size = tp_size
        self.cp_size = cp_size
        self.sharding = sharding
        self.env_vars = dict(os.environ)

    def test_packed_sequences_equivalence(self):
        """Test that packed and unpacked functions return the same results."""
        # Initialize worker groups
        torch.distributed.init_process_group(backend="nccl")

        tp_rank = int(os.environ["RANK"]) % self.tp_size
        cp_rank = int(os.environ["RANK"]) // self.tp_size
        tp_ranks = self.sharding.get_ranks(tp=tp_rank)
        if type(tp_ranks) != int:
            tp_ranks = tp_ranks.layout.tolist()
        else:
            tp_ranks = [tp_ranks]
        cp_ranks = self.sharding.get_ranks(cp=cp_rank)
        if type(cp_ranks) != int:
            cp_ranks = cp_ranks.layout.tolist()
        else:
            cp_ranks = [cp_ranks]

        tp_group = torch.distributed.new_group(ranks=cp_ranks)
        cp_group = torch.distributed.new_group(ranks=tp_ranks)  # this is correct

        # Test parameters
        batch_size = 4
        seq_len = 32
        vocab_size = 1024

        if self.cp_size > 1 and seq_len % (2 * self.cp_size) != 0:
            seq_len = (seq_len // (2 * self.cp_size) + 1) * (2 * self.cp_size)

        vocab_part_size = vocab_size // self.tp_size
        vocab_start_index = tp_rank * vocab_part_size
        vocab_end_index = (tp_rank + 1) * vocab_part_size

        unpacked_seq_len = seq_len

        # Create random data
        torch.manual_seed(42)  # For reproducibility
        unpacked_logits = torch.randn(
            batch_size, unpacked_seq_len, vocab_part_size, device="cuda"
        )
        unpacked_target_ids = (
            torch.arange(batch_size * seq_len).reshape(batch_size, seq_len).to("cuda")
        )

        # 1. Get expected logprobs from non-packed function
        expected_logprobs = from_parallel_logits_to_logprobs(
            unpacked_logits,
            unpacked_target_ids,
            vocab_start_index,
            vocab_end_index,
            tp_group,
            cp_group=None,
        )

        # 1.5 get with_cp logprobs
        with_cp_logprobs = from_parallel_logits_to_logprobs(
            _get_tokens_on_this_cp_rank(
                unpacked_logits, cp_rank, self.cp_size, seq_dim=1
            ),
            unpacked_target_ids,
            vocab_start_index,
            vocab_end_index,
            tp_group,
            cp_group=cp_group,
        )

        torch.testing.assert_close(
            with_cp_logprobs, expected_logprobs, rtol=1e-5, atol=1e-5
        )

        # 2. Prepare inputs for packed function
        # For simplicity, all sequences have the same length
        seq_lengths = torch.full((batch_size,), seq_len, dtype=torch.int32)
        cu_seqlens = torch.nn.functional.pad(
            torch.cumsum(seq_lengths, dim=0, dtype=torch.int32), (1, 0)
        ).to("cuda")

        # Pack the logits and target_ids
        packed_logits = _get_tokens_on_this_cp_rank(
            unpacked_logits, cp_rank, self.cp_size, seq_dim=1
        ).reshape(1, -1, vocab_part_size)
        packed_target_ids = unpacked_target_ids.reshape(1, -1)

        # 3. Get actual logprobs from packed function
        actual_logprobs = from_parallel_logits_to_logprobs_packed_sequences(
            packed_logits,
            packed_target_ids,
            to_cpu_int_tuple(cu_seqlens),
            seq_len,  # unpacked_seqlen
            vocab_start_index,
            vocab_end_index,
            tp_group,
            cp_group=cp_group,
        )

        # 4. Compare results
        torch.testing.assert_close(
            actual_logprobs, expected_logprobs, rtol=1e-5, atol=1e-5
        )
        return {"success": True, "error": None}

    def test_topk_logprobs_equivalence(self):
        """TP+CP top-k log-probs and their gradient match a full-vocab log-softmax."""
        torch.distributed.init_process_group(backend="nccl")

        # Rank layout: rank = cp_rank * tp_size + tp_rank. Every rank creates
        # every group, in the same order, as new_group requires.
        rank = int(os.environ["RANK"])
        tp_rank = rank % self.tp_size
        cp_rank = rank // self.tp_size
        tp_group = cp_group = None
        for cp_r in range(self.cp_size):
            ranks = [cp_r * self.tp_size + tp_r for tp_r in range(self.tp_size)]
            group = torch.distributed.new_group(ranks=ranks)
            if rank in ranks:
                tp_group = group
        for tp_r in range(self.tp_size):
            ranks = [cp_r * self.tp_size + tp_r for cp_r in range(self.cp_size)]
            group = torch.distributed.new_group(ranks=ranks)
            if rank in ranks:
                cp_group = group

        batch_size, seq_len, vocab_size, top_k = 2, 16, 64, 5
        vocab_part_size = vocab_size // self.tp_size
        torch.manual_seed(7)  # identical full tensors on every rank
        full_logits = torch.randn(batch_size, seq_len, vocab_size, device="cuda")
        sampler_topk_token_ids = torch.randint(
            0,
            vocab_size,
            (batch_size, seq_len, top_k),
            dtype=torch.int32,
            device="cuda",
        )

        reference_logits = full_logits.clone().requires_grad_(True)
        expected = torch.log_softmax(reference_logits, dim=-1)[:, :-1].gather(
            dim=-1, index=sampler_topk_token_ids.long()[:, 1:]
        )
        expected.sum().backward()

        shard = full_logits[
            ..., tp_rank * vocab_part_size : (tp_rank + 1) * vocab_part_size
        ]
        shard = _get_tokens_on_this_cp_rank(shard, cp_rank, self.cp_size, seq_dim=1)
        shard = shard.clone().requires_grad_(True)
        actual = get_policy_logprobs_at_sampler_topk(
            sampler_topk_token_ids=sampler_topk_token_ids,
            next_token_logits=shard,
            vocab_parallel_rank=tp_rank,
            vocab_parallel_group=tp_group,
            context_parallel_group=cp_group if self.cp_size > 1 else None,
            chunk_size=4,
        )
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

        actual.sum().backward()
        expected_grad = reference_logits.grad[
            ..., tp_rank * vocab_part_size : (tp_rank + 1) * vocab_part_size
        ]
        expected_grad = _get_tokens_on_this_cp_rank(
            expected_grad, cp_rank, self.cp_size, seq_dim=1
        )
        # The CP all-gather's backward sums the identical per-rank losses, which
        # LossPostProcessor undoes by dividing by cp_size.
        torch.testing.assert_close(
            shard.grad / self.cp_size, expected_grad, rtol=1e-5, atol=1e-5
        )
        return {"success": True, "error": None}


MODEL_UTILS_TEST_ACTOR_FQN = f"{ModelUtilsTestActor.__module__}.ModelUtilsTestActor"


@pytest.fixture
def register_model_utils_test_actor():
    """Register the ModelUtilsTestActor for use in tests."""
    original_registry_value = ACTOR_ENVIRONMENT_REGISTRY.get(MODEL_UTILS_TEST_ACTOR_FQN)
    ACTOR_ENVIRONMENT_REGISTRY[MODEL_UTILS_TEST_ACTOR_FQN] = PY_EXECUTABLES.SYSTEM

    yield MODEL_UTILS_TEST_ACTOR_FQN

    # Clean up registry
    if MODEL_UTILS_TEST_ACTOR_FQN in ACTOR_ENVIRONMENT_REGISTRY:
        if original_registry_value is None:
            del ACTOR_ENVIRONMENT_REGISTRY[MODEL_UTILS_TEST_ACTOR_FQN]
        else:
            ACTOR_ENVIRONMENT_REGISTRY[MODEL_UTILS_TEST_ACTOR_FQN] = (
                original_registry_value
            )


@pytest.fixture
def virtual_cluster_2_gpus():
    """Create a virtual cluster with 2 GPU bundles."""
    cluster = RayVirtualCluster(bundle_ct_per_node_list=[2], use_gpus=True)
    yield cluster
    cluster.shutdown()


@pytest.fixture
def virtual_cluster_4_gpus():
    """Create a virtual cluster with 4 GPU bundles."""
    cluster = RayVirtualCluster(bundle_ct_per_node_list=[4], use_gpus=True)
    yield cluster
    cluster.shutdown()


import numpy as np


@pytest.mark.parametrize(
    "tp_cp_config",
    [
        (2, 1),  # TP=2, CP=1
        (1, 2),  # TP=1, CP=2
    ],
)
def test_from_parallel_logits_to_logprobs_packed_sequences(
    register_model_utils_test_actor, tp_cp_config
):
    """Test packed sequences function against unpacked version."""
    tp_size, cp_size = tp_cp_config
    world_size = tp_size * cp_size

    # Skip if not enough GPUs
    if not torch.cuda.is_available() or torch.cuda.device_count() < world_size:
        pytest.skip(
            f"Not enough GPUs available. Need {world_size}, got {torch.cuda.device_count()}"
        )

    # Create appropriate virtual cluster
    cluster = RayVirtualCluster(bundle_ct_per_node_list=[2], use_gpus=True)

    try:
        actor_fqn = register_model_utils_test_actor

        sharding = NamedSharding(
            layout=np.arange(world_size).reshape(tp_size, cp_size), names=["tp", "cp"]
        )
        builder = RayWorkerBuilder(actor_fqn, tp_size, cp_size, sharding)

        worker_group = RayWorkerGroup(
            cluster=cluster,
            remote_worker_builder=builder,
            workers_per_node=None,
            sharding_annotations=sharding,
        )

        # Run the test on all workers
        futures = worker_group.run_all_workers_single_data(
            "test_packed_sequences_equivalence"
        )
        results = ray.get(futures)

        # Check that all workers succeeded
        for i, result in enumerate(results):
            assert result["success"], f"Worker {i} failed: {result['error']}"

        worker_group.shutdown(force=True)

    finally:
        cluster.shutdown()


def test_get_policy_logprobs_at_sampler_topk_single_device():
    """The unsharded path is a rolled gather of the full log-softmax, with gradient."""
    torch.manual_seed(0)
    logits = torch.randn(2, 6, 11, requires_grad=True)
    sampler_topk_token_ids = torch.randint(0, 11, (2, 6, 3), dtype=torch.int32)

    actual = get_policy_logprobs_at_sampler_topk(
        sampler_topk_token_ids=sampler_topk_token_ids, next_token_logits=logits
    )
    expected = torch.log_softmax(logits, dim=-1)[:, :-1].gather(
        dim=-1, index=sampler_topk_token_ids.long()[:, 1:]
    )

    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


@pytest.mark.parametrize(
    "tp_cp_config",
    [
        (2, 1),  # TP=2, CP=1
        (1, 2),  # TP=1, CP=2
        (2, 2),  # TP=2, CP=2
    ],
)
def test_get_policy_logprobs_at_sampler_topk_tp_cp(
    register_model_utils_test_actor, tp_cp_config
):
    """Score centering's head log-probs under TP and CP against a full-vocab reference."""
    tp_size, cp_size = tp_cp_config
    world_size = tp_size * cp_size
    if not torch.cuda.is_available() or torch.cuda.device_count() < world_size:
        pytest.skip(
            f"Not enough GPUs available. Need {world_size}, got {torch.cuda.device_count()}"
        )

    cluster = RayVirtualCluster(bundle_ct_per_node_list=[world_size], use_gpus=True)
    try:
        sharding = NamedSharding(
            layout=np.arange(world_size).reshape(tp_size, cp_size), names=["tp", "cp"]
        )
        builder = RayWorkerBuilder(
            register_model_utils_test_actor, tp_size, cp_size, sharding
        )
        worker_group = RayWorkerGroup(
            cluster=cluster,
            remote_worker_builder=builder,
            workers_per_node=None,
            sharding_annotations=sharding,
        )
        results = ray.get(
            worker_group.run_all_workers_single_data("test_topk_logprobs_equivalence")
        )
        for i, result in enumerate(results):
            assert result["success"], f"Worker {i} failed: {result['error']}"
        worker_group.shutdown(force=True)
    finally:
        cluster.shutdown()


# ---------------------------------------------------------------------------
# distributed_test_runner-based packed-sequences tests (coverage-friendly)
# ---------------------------------------------------------------------------


def _run_packed_sequences_equivalence(rank, world_size, tp_size, cp_size, chunk_size):
    """Test from_parallel_logits_to_logprobs_packed_sequences with coverage.

    Uses _pack_input_ids to build packed targets and compares:
      1. target_is_pre_rolled=False against the unpacked baseline (CP=1 only)
      2. target_is_pre_rolled=True against target_is_pre_rolled=False
    with variable-length sequences.
    """
    from nemo_rl.algorithms.loss.utils import _pack_input_ids

    # Build 2-D process groups: inner=TP, outer=CP
    tp_groups = []
    cp_groups = []
    for cp_r in range(cp_size):
        ranks = [cp_r * tp_size + tp_r for tp_r in range(tp_size)]
        tp_groups.append(torch.distributed.new_group(ranks=ranks))
    for tp_r in range(tp_size):
        ranks = [cp_r * tp_size + tp_r for cp_r in range(cp_size)]
        cp_groups.append(torch.distributed.new_group(ranks=ranks))

    my_tp_rank = rank % tp_size
    my_cp_rank = rank // tp_size
    tp_group = tp_groups[my_cp_rank]
    cp_group = cp_groups[my_tp_rank] if cp_size > 1 else None
    my_cp_rank_val = 0 if cp_group is None else torch.distributed.get_rank(cp_group)

    batch_size = 4
    vocab_size = 1024
    vocab_part_size = vocab_size // tp_size
    vocab_start_index = my_tp_rank * vocab_part_size
    vocab_end_index = (my_tp_rank + 1) * vocab_part_size

    # Variable-length sequences
    raw_seq_lengths = [24, 48, 16, 40]
    max_seq_len = max(raw_seq_lengths)

    if cp_size > 1 and max_seq_len % (2 * cp_size) != 0:
        max_seq_len = (max_seq_len // (2 * cp_size) + 1) * (2 * cp_size)
        raw_seq_lengths = [min(l, max_seq_len) for l in raw_seq_lengths]

    pad_to = 2 * cp_size if cp_size > 1 else 1
    padded_seq_lengths = [
        ((l + pad_to - 1) // pad_to) * pad_to for l in raw_seq_lengths
    ]

    # Build cu_seqlens / cu_seqlens_padded
    cu_seqlens = torch.zeros(batch_size + 1, dtype=torch.int32, device="cuda")
    cu_seqlens_padded = torch.zeros(batch_size + 1, dtype=torch.int32, device="cuda")
    for i in range(batch_size):
        cu_seqlens[i + 1] = cu_seqlens[i] + raw_seq_lengths[i]
        cu_seqlens_padded[i + 1] = cu_seqlens_padded[i] + padded_seq_lengths[i]

    total_padded = int(cu_seqlens_padded[-1].item())
    cu_seqlens_cpu = to_cpu_int_tuple(cu_seqlens)
    cu_seqlens_padded_cpu = to_cpu_int_tuple(cu_seqlens_padded)

    torch.manual_seed(42)
    unpacked_logits_full = torch.randn(
        batch_size, max_seq_len, vocab_size, device="cuda"
    )
    input_ids = torch.randint(0, vocab_size, (batch_size, max_seq_len), device="cuda")

    unpacked_logits_local = unpacked_logits_full[
        :, :, vocab_start_index:vocab_end_index
    ]

    # --- Pack logits: [B, S, V_local] -> [1, T_padded // CP, V_local] ---
    # Each sequence is individually padded and CP-sharded (matching production).
    packed_logits = torch.zeros(
        1, total_padded // cp_size, vocab_part_size, device="cuda"
    )
    for i in range(batch_size):
        sl = raw_seq_lengths[i]
        psl = padded_seq_lengths[i]
        padded_seq = torch.zeros(1, psl, vocab_part_size, device="cuda")
        padded_seq[:, :sl, :] = unpacked_logits_local[i : i + 1, :sl, :]
        offset = int(cu_seqlens_padded[i].item())
        if cp_size > 1:
            sharded = _get_tokens_on_this_cp_rank(padded_seq, my_cp_rank_val, cp_size)
            packed_logits[:, offset // cp_size : (offset + psl) // cp_size, :] = sharded
        else:
            packed_logits[:, offset : offset + psl, :] = padded_seq

    # --- Path 1: target_is_pre_rolled=False ---
    # Pack raw (unrolled) input_ids to [1, T_padded] using _pack_input_ids.
    packed_target_raw = _pack_input_ids(
        input_ids, cu_seqlens_cpu, cu_seqlens_padded_cpu
    )

    logprobs_not_pre_rolled = from_parallel_logits_to_logprobs_packed_sequences(
        packed_logits,
        packed_target_raw,
        cu_seqlens_padded_cpu,
        max_seq_len,
        vocab_start_index,
        vocab_end_index,
        tp_group,
        cp_group=cp_group,
        chunk_size=chunk_size,
        target_is_pre_rolled=False,
    )

    # --- Path 2: target_is_pre_rolled=True ---
    packed_target_pre_rolled = _pack_input_ids(
        input_ids,
        cu_seqlens_cpu,
        cu_seqlens_padded_cpu,
        cp_rank=my_cp_rank_val,
        cp_size=cp_size,
        roll_shift=-1,
    )

    logprobs_pre_rolled = from_parallel_logits_to_logprobs_packed_sequences(
        packed_logits,
        packed_target_pre_rolled,
        cu_seqlens_padded_cpu,
        max_seq_len,
        vocab_start_index,
        vocab_end_index,
        tp_group,
        cp_group=cp_group,
        chunk_size=chunk_size,
        target_is_pre_rolled=True,
    )

    # Both paths must produce identical results
    for i in range(batch_size):
        valid_len = raw_seq_lengths[i] - 1
        torch.testing.assert_close(
            logprobs_pre_rolled[i, :valid_len],
            logprobs_not_pre_rolled[i, :valid_len],
            rtol=1e-5,
            atol=1e-5,
            msg=f"pre_rolled vs not_pre_rolled mismatch on rank {rank}, seq {i}",
        )

    # --- Also compare against the unpacked baseline ---
    # The unpacked function CP-shards each row from max_seq_len, which matches
    # the packed per-sequence CP-sharding only when CP=1.
    if cp_size == 1:
        baseline_logprobs = from_parallel_logits_to_logprobs(
            unpacked_logits_local,
            input_ids,
            vocab_start_index,
            vocab_end_index,
            tp_group,
            cp_group=cp_group,
        )
        for i in range(batch_size):
            valid_len = raw_seq_lengths[i] - 1
            torch.testing.assert_close(
                logprobs_not_pre_rolled[i, :valid_len],
                baseline_logprobs[i, :valid_len],
                rtol=1e-5,
                atol=1e-5,
                msg=f"packed vs unpacked mismatch on rank {rank}, seq {i}",
            )


@pytest.mark.parametrize(
    "tp_size, cp_size, chunk_size",
    [
        (2, 1, None),
        (1, 2, None),
        (2, 1, 8),
        (1, 2, 8),
    ],
    ids=lambda v: str(v),
)
def test_packed_sequences_with_distributed_runner(
    distributed_test_runner, tp_size, cp_size, chunk_size
):
    """Test from_parallel_logits_to_logprobs_packed_sequences using distributed_test_runner.

    Covers both target_is_pre_rolled paths, variable-length sequences, and chunk_size,
    with proper code coverage tracking (unlike Ray-based tests).
    """
    world_size = tp_size * cp_size
    test_fn = functools.partial(
        _run_packed_sequences_equivalence,
        tp_size=tp_size,
        cp_size=cp_size,
        chunk_size=chunk_size,
    )
    distributed_test_runner(test_fn, world_size=world_size)


@ray.remote(num_gpus=1)
class AllGatherCPTestActor:
    def __init__(self, cp_size):
        self.cp_size = cp_size
        self.env_vars = dict(os.environ)

    def test_allgather_cp_tensor(self):
        """Test that allgather_cp_sharded_tensor correctly reconstructs tensors."""
        # Initialize process group
        torch.distributed.init_process_group(backend="nccl")

        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])

        # Create CP group - all ranks participate in CP
        cp_group = torch.distributed.new_group(ranks=list(range(world_size)))

        # Test parameters
        batch_size = 2
        original_seq_len = 8
        hidden_size = 16

        # Ensure sequence length is compatible with CP load balancing
        if original_seq_len % (2 * self.cp_size) != 0:
            original_seq_len = (original_seq_len // (2 * self.cp_size) + 1) * (
                2 * self.cp_size
            )

        # Create original tensor (same on all ranks for testing)
        torch.manual_seed(42)  # Same seed for reproducibility
        original_tensor = (
            torch.arange(
                batch_size * original_seq_len * hidden_size, dtype=torch.float32
            )
            .reshape(batch_size, original_seq_len, hidden_size)
            .to("cuda")
        )
        original_tensor.requires_grad = True

        # Shard the tensor using CP logic
        sharded_tensor = _get_tokens_on_this_cp_rank(
            original_tensor, rank, self.cp_size, seq_dim=1
        )

        # Test 1: Gather sharded tensor and verify it matches original
        gathered_tensor = allgather_cp_sharded_tensor(
            sharded_tensor, cp_group, seq_dim=1
        )

        # Verify shapes match
        if gathered_tensor.shape != original_tensor.shape:
            return {
                "success": False,
                "error": f"Shape mismatch: expected {original_tensor.shape}, got {gathered_tensor.shape}",
            }

        # Verify content matches (should be identical)
        torch.testing.assert_close(
            gathered_tensor, original_tensor, rtol=1e-5, atol=1e-5
        )

        # test backward
        def loss_fn(x):
            return torch.sum(x**2)

        loss = loss_fn(gathered_tensor)
        loss.backward()
        grad = original_tensor.grad / self.cp_size
        grad_sharded = _get_tokens_on_this_cp_rank(grad, rank, self.cp_size, seq_dim=1)

        torch.testing.assert_close(
            grad_sharded,
            _get_tokens_on_this_cp_rank(
                2 * original_tensor, rank, self.cp_size, seq_dim=1
            ),
            rtol=1e-5,
            atol=1e-5,
        )
        torch.testing.assert_close(
            _get_tokens_on_this_cp_rank(
                grad, (rank + 1) % self.cp_size, self.cp_size, seq_dim=1
            ),
            torch.zeros_like(sharded_tensor),
            rtol=1e-5,
            atol=1e-5,
        )

        # Test 2: Test with different sequence dimension (seq_dim=0)
        # Create a tensor with sequence dimension at dim=0
        original_tensor_dim0 = torch.randn(
            original_seq_len, batch_size, hidden_size, device="cuda"
        )

        sharded_tensor_dim0 = _get_tokens_on_this_cp_rank(
            original_tensor_dim0, rank, self.cp_size, seq_dim=0
        )

        gathered_tensor_dim0 = allgather_cp_sharded_tensor(
            sharded_tensor_dim0, cp_group, seq_dim=0
        )

        # Verify shapes and content match
        if gathered_tensor_dim0.shape != original_tensor_dim0.shape:
            return {
                "success": False,
                "error": f"Shape mismatch for seq_dim=0: expected {original_tensor_dim0.shape}, got {gathered_tensor_dim0.shape}",
            }

        torch.testing.assert_close(
            gathered_tensor_dim0, original_tensor_dim0, rtol=1e-5, atol=1e-5
        )

        # Test 3: Test with different tensor shapes
        # Test with 2D tensor
        original_2d = torch.randn(original_seq_len, hidden_size, device="cuda")
        sharded_2d = _get_tokens_on_this_cp_rank(
            original_2d, rank, self.cp_size, seq_dim=0
        )
        gathered_2d = allgather_cp_sharded_tensor(sharded_2d, cp_group, seq_dim=0)

        torch.testing.assert_close(gathered_2d, original_2d, rtol=1e-5, atol=1e-5)

        return {"success": True, "error": None}


ALLGATHER_CP_TEST_ACTOR_FQN = f"{AllGatherCPTestActor.__module__}.AllGatherCPTestActor"


@pytest.fixture
def register_allgather_cp_test_actor():
    """Register the AllGatherCPTestActor for use in tests."""
    original_registry_value = ACTOR_ENVIRONMENT_REGISTRY.get(
        ALLGATHER_CP_TEST_ACTOR_FQN
    )
    ACTOR_ENVIRONMENT_REGISTRY[ALLGATHER_CP_TEST_ACTOR_FQN] = PY_EXECUTABLES.SYSTEM

    yield ALLGATHER_CP_TEST_ACTOR_FQN

    # Clean up registry
    if ALLGATHER_CP_TEST_ACTOR_FQN in ACTOR_ENVIRONMENT_REGISTRY:
        if original_registry_value is None:
            del ACTOR_ENVIRONMENT_REGISTRY[ALLGATHER_CP_TEST_ACTOR_FQN]
        else:
            ACTOR_ENVIRONMENT_REGISTRY[ALLGATHER_CP_TEST_ACTOR_FQN] = (
                original_registry_value
            )


@pytest.mark.parametrize("cp_size", [2])
def test_allgather_cp_sharded_tensor(register_allgather_cp_test_actor, cp_size):
    """Test allgather_cp_sharded_tensor function."""
    # Skip if not enough GPUs
    if not torch.cuda.is_available() or torch.cuda.device_count() < cp_size:
        pytest.skip(
            f"Not enough GPUs available. Need {cp_size}, got {torch.cuda.device_count()}"
        )

    # Create virtual cluster
    cluster = RayVirtualCluster(bundle_ct_per_node_list=[cp_size], use_gpus=True)

    try:
        actor_fqn = register_allgather_cp_test_actor

        # For CP, all ranks are in a single group
        sharding = NamedSharding(layout=list(range(cp_size)), names=["cp"])
        builder = RayWorkerBuilder(actor_fqn, cp_size)

        worker_group = RayWorkerGroup(
            cluster=cluster,
            remote_worker_builder=builder,
            workers_per_node=None,
            sharding_annotations=sharding,
        )

        # Run the test on all workers
        futures = worker_group.run_all_workers_single_data("test_allgather_cp_tensor")
        results = ray.get(futures)

        # Check that all workers succeeded
        for i, result in enumerate(results):
            assert result["success"], f"Worker {i} failed: {result['error']}"

        worker_group.shutdown(force=True)

    finally:
        cluster.shutdown()


@ray.remote(num_gpus=1)
class ChunkedGatherLogprobTestActor:
    def __init__(self, tp_size, chunk_size, inference_only, sharding):
        self.tp_size = tp_size
        self.chunk_size = chunk_size
        self.inference_only = inference_only
        self.sharding = sharding
        self.env_vars = dict(os.environ)

    def test_chunked_gather_logprob(self):
        torch.distributed.init_process_group(backend="nccl")

        rank = int(os.environ["RANK"])
        # TP-only: world_size == tp_size when cp_size == 1
        tp_rank = rank
        tp_group = torch.distributed.new_group(ranks=list(range(self.tp_size)))

        batch_size = 2
        seq_len = 16
        vocab_size = 256
        gather_k = 3

        torch.manual_seed(1337)
        full_logits = torch.randn(batch_size, seq_len, vocab_size, device="cuda")
        global_indices = torch.randint(
            low=0, high=vocab_size, size=(batch_size, seq_len, gather_k), device="cuda"
        )

        vocab_part_size = vocab_size // self.tp_size
        vocab_start_index = tp_rank * vocab_part_size
        vocab_end_index = (tp_rank + 1) * vocab_part_size

        baseline_logits = (
            full_logits.clone().detach().requires_grad_(not self.inference_only)
        )
        baseline_log_probs = torch.nn.functional.log_softmax(baseline_logits, dim=-1)
        baseline_selected = torch.gather(
            baseline_log_probs, dim=-1, index=global_indices
        )

        if not self.inference_only:
            torch.gather(
                baseline_log_probs, dim=-1, index=global_indices
            ).sum().backward()
            baseline_grad = baseline_logits.grad[
                :, :, vocab_start_index:vocab_end_index
            ]

        local_logits = full_logits[:, :, vocab_start_index:vocab_end_index]
        local_logits = (
            local_logits.clone().detach().requires_grad_(not self.inference_only)
        )

        gathered = ChunkedDistributedGatherLogprob.apply(
            local_logits,
            global_indices,
            vocab_start_index,
            vocab_end_index,
            self.chunk_size,
            tp_group,
            self.inference_only,
        )

        torch.testing.assert_close(gathered, baseline_selected, rtol=1e-4, atol=1e-4)

        forward_diff = torch.max(torch.abs(gathered - baseline_selected)).item()

        if not self.inference_only:
            gathered.sum().backward()
            grad_local = local_logits.grad
            torch.testing.assert_close(grad_local, baseline_grad, rtol=1e-4, atol=1e-4)
            grad_diff = torch.max(torch.abs(grad_local - baseline_grad)).item()
        else:
            grad_diff = None

        return {
            "forward_max_diff": forward_diff,
            "grad_max_diff": grad_diff,
        }


CHUNKED_GATHER_LOGPROB_TEST_ACTOR_FQN = (
    f"{ChunkedGatherLogprobTestActor.__module__}.ChunkedGatherLogprobTestActor"
)


@pytest.fixture
def register_chunked_gather_logprob_test_actor():
    original_registry_value = ACTOR_ENVIRONMENT_REGISTRY.get(
        CHUNKED_GATHER_LOGPROB_TEST_ACTOR_FQN
    )
    ACTOR_ENVIRONMENT_REGISTRY[CHUNKED_GATHER_LOGPROB_TEST_ACTOR_FQN] = (
        PY_EXECUTABLES.SYSTEM
    )

    yield CHUNKED_GATHER_LOGPROB_TEST_ACTOR_FQN

    if CHUNKED_GATHER_LOGPROB_TEST_ACTOR_FQN in ACTOR_ENVIRONMENT_REGISTRY:
        if original_registry_value is None:
            del ACTOR_ENVIRONMENT_REGISTRY[CHUNKED_GATHER_LOGPROB_TEST_ACTOR_FQN]
        else:
            ACTOR_ENVIRONMENT_REGISTRY[CHUNKED_GATHER_LOGPROB_TEST_ACTOR_FQN] = (
                original_registry_value
            )


@pytest.mark.parametrize(
    "tp_size, chunk_size, inference_only",
    [
        (1, 5, False),
        (2, 4, False),
        (1, 3, True),
    ],
)
def test_chunked_distributed_gather_logprob(
    register_chunked_gather_logprob_test_actor, tp_size, chunk_size, inference_only
):
    world_size = tp_size

    if not torch.cuda.is_available() or torch.cuda.device_count() < world_size:
        pytest.skip(
            f"Not enough GPUs available. Need {world_size}, got {torch.cuda.device_count()}"
        )

    cluster = RayVirtualCluster(bundle_ct_per_node_list=[world_size], use_gpus=True)

    try:
        actor_fqn = register_chunked_gather_logprob_test_actor

        sharding = NamedSharding(
            layout=np.arange(world_size).reshape(tp_size), names=["tp"]
        )
        builder = RayWorkerBuilder(
            actor_fqn, tp_size, chunk_size, inference_only, sharding
        )

        worker_group = RayWorkerGroup(
            cluster=cluster,
            remote_worker_builder=builder,
            workers_per_node=None,
            sharding_annotations=sharding,
        )

        futures = worker_group.run_all_workers_single_data(
            "test_chunked_gather_logprob"
        )
        results = ray.get(futures)

        for i, result in enumerate(results):
            assert result["forward_max_diff"] < 1e-4, (
                f"Worker {i} forward diff too large: {result['forward_max_diff']}"
            )
            if not inference_only:
                assert (
                    result["grad_max_diff"] is not None
                    and result["grad_max_diff"] < 1e-4
                ), f"Worker {i} grad diff too large: {result['grad_max_diff']}"
            else:
                assert result["grad_max_diff"] is None

        worker_group.shutdown(force=True)

    finally:
        cluster.shutdown()


@ray.remote(num_gpus=1)
class DistributedLogprobTestActor:
    def __init__(self, tp_size, chunk_size):
        self.tp_size = tp_size
        self.chunk_size = chunk_size
        self.env_vars = dict(os.environ)
        torch.distributed.init_process_group(backend="nccl")
        self.tp_group = torch.distributed.new_group(ranks=list(range(tp_size)))

    def _torch_baseline_logprob(self, full_logits, target):
        """Single-GPU PyTorch baseline implementation for comparison."""
        # Compute log softmax using standard PyTorch
        log_softmax = torch.nn.functional.log_softmax(full_logits, dim=-1)

        # Gather log probabilities for target tokens
        target_mask = target >= 0  # Valid targets (assuming -1 or similar for padding)
        log_probs = torch.gather(log_softmax, -1, target.unsqueeze(-1)).squeeze(-1)
        log_probs = log_probs * target_mask.float()

        return log_probs

    def test_distributed_logprob_forward_and_backward(self):
        """Test DistributedLogprob forward and backward passes against PyTorch baseline."""
        rank = int(os.environ["RANK"])

        # Test parameters
        batch_size = 4
        seq_len = 8
        full_vocab_size = 1024
        vocab_part_size = full_vocab_size // self.tp_size
        chunk_size = self.chunk_size

        # Calculate vocab partition for this rank
        vocab_start_index = rank * vocab_part_size
        vocab_end_index = (rank + 1) * vocab_part_size

        # Create test data with fixed seed for reproducibility (same across all ranks)
        torch.manual_seed(42)

        # Create full logits (same on all ranks for fair comparison)
        full_logits = torch.randn(
            batch_size, seq_len, full_vocab_size, device="cuda", requires_grad=True
        )

        # Extract this rank's vocab partition
        vocab_parallel_logits = (
            full_logits[:, :, vocab_start_index:vocab_end_index]
            .clone()
            .detach()
            .requires_grad_(True)
        )

        # Create target tokens (ensure they span across vocab partitions) - use same seed
        torch.manual_seed(
            43
        )  # Different seed for targets to ensure they span vocab partitions
        target = torch.randint(0, full_vocab_size, (batch_size, seq_len), device="cuda")

        # === FORWARD PASS TEST ===
        # Use the same full logits for baseline computation (without gradient tracking for forward test)
        baseline_logits_forward = full_logits.clone().detach()
        baseline_log_probs_forward = self._torch_baseline_logprob(
            baseline_logits_forward, target
        )

        # Compute using DistributedLogprob (forward only first)
        if chunk_size is not None:
            distributed_log_probs_inference = ChunkedDistributedLogprob.apply(
                vocab_parallel_logits.clone().detach(),  # Clone to avoid affecting backward test
                target,
                vocab_start_index,
                vocab_end_index,
                chunk_size,
                self.tp_group,
                True,  # inference_only=True for forward test
            )
        else:
            distributed_log_probs_inference = DistributedLogprob.apply(
                vocab_parallel_logits.clone().detach(),  # Clone to avoid affecting backward test
                target,
                vocab_start_index,
                vocab_end_index,
                self.tp_group,
                True,  # inference_only=True for forward test
            )

        # Compare forward results
        torch.testing.assert_close(
            distributed_log_probs_inference,
            baseline_log_probs_forward,
            rtol=1e-4,
            atol=1e-4,
        )

        forward_max_diff = torch.max(
            torch.abs(distributed_log_probs_inference - baseline_log_probs_forward)
        ).item()

        # === BACKWARD PASS TEST ===
        # Compute baseline gradients - use full_logits with gradient tracking
        baseline_log_probs = self._torch_baseline_logprob(full_logits, target)
        baseline_loss = torch.sum(baseline_log_probs)
        baseline_loss.backward()
        baseline_grad = full_logits.grad[
            :, :, vocab_start_index:vocab_end_index
        ].clone()

        # Reset full_logits grad for clean comparison
        full_logits.grad = None

        # Compute distributed gradients
        distributed_log_probs = DistributedLogprob.apply(
            vocab_parallel_logits,
            target,
            vocab_start_index,
            vocab_end_index,
            self.tp_group,
            False,  # inference_only=False to enable backward
        )

        distributed_loss = torch.sum(distributed_log_probs)
        distributed_loss.backward()
        distributed_grad = vocab_parallel_logits.grad

        # Compare gradients
        torch.testing.assert_close(
            distributed_grad, baseline_grad, rtol=1e-4, atol=1e-4
        )

        # Compare log probs again (should be same as forward test)
        torch.testing.assert_close(
            distributed_log_probs, baseline_log_probs, rtol=1e-4, atol=1e-4
        )

        grad_max_diff = torch.max(torch.abs(distributed_grad - baseline_grad)).item()
        logprob_max_diff = torch.max(
            torch.abs(distributed_log_probs - baseline_log_probs)
        ).item()

        return {
            "forward_max_diff": forward_max_diff,
            "grad_max_diff": grad_max_diff,
            "logprob_max_diff": logprob_max_diff,
        }

    def test_distributed_log_softmax(self):
        """Test the _compute_distributed_log_softmax function."""
        rank = int(os.environ["RANK"])

        # Test parameters
        batch_size = 3
        seq_len = 5
        full_vocab_size = 256
        vocab_part_size = full_vocab_size // self.tp_size

        # Calculate vocab partition for this rank
        vocab_start_index = rank * vocab_part_size
        vocab_end_index = (rank + 1) * vocab_part_size

        # Create test data with fixed seed
        torch.manual_seed(42)

        # Create full logits (same on all ranks for comparison)
        full_logits = torch.randn(batch_size, seq_len, full_vocab_size, device="cuda")

        # Extract this rank's vocab partition
        vocab_parallel_logits = full_logits[
            :, :, vocab_start_index:vocab_end_index
        ].clone()

        # 1. Compute baseline log softmax
        baseline_log_softmax = torch.nn.functional.log_softmax(full_logits, dim=-1)
        expected_log_softmax = baseline_log_softmax[
            :, :, vocab_start_index:vocab_end_index
        ]

        # 2. Compute distributed log softmax
        distributed_log_softmax = _compute_distributed_log_softmax(
            vocab_parallel_logits, self.tp_group
        )

        # 3. Compare results
        torch.testing.assert_close(
            distributed_log_softmax, expected_log_softmax, rtol=1e-5, atol=1e-5
        )

        max_diff = torch.max(
            torch.abs(distributed_log_softmax - expected_log_softmax)
        ).item()

        return {"max_diff": max_diff}

    def test_edge_cases(self):
        """Test edge cases like empty vocab partitions or extreme values."""
        rank = int(os.environ["RANK"])

        # Test parameters
        batch_size = 2
        seq_len = 3
        full_vocab_size = 64
        vocab_part_size = full_vocab_size // self.tp_size

        vocab_start_index = rank * vocab_part_size
        vocab_end_index = (rank + 1) * vocab_part_size

        # Test 1: Very large logits (test numerical stability)
        torch.manual_seed(42)
        large_logits = (
            torch.randn(batch_size, seq_len, full_vocab_size, device="cuda") * 100
        )  # Large values
        vocab_parallel_logits = large_logits[
            :, :, vocab_start_index:vocab_end_index
        ].clone()

        torch.manual_seed(43)  # Consistent seed for targets
        target = torch.randint(0, full_vocab_size, (batch_size, seq_len), device="cuda")

        # Should not produce NaN or Inf
        log_probs = DistributedLogprob.apply(
            vocab_parallel_logits,
            target,
            vocab_start_index,
            vocab_end_index,
            self.tp_group,
            True,
        )

        assert not torch.isnan(log_probs).any(), "Log probs contain NaN"
        assert not torch.isinf(log_probs).any(), "Log probs contain Inf"

        # Test 2: All targets pointing to vocab index 0 (all ranks must participate)
        out_of_range_target = torch.full(
            (batch_size, seq_len), 0, device="cuda"
        )  # All point to vocab index 0

        log_probs_oor = DistributedLogprob.apply(
            vocab_parallel_logits,
            out_of_range_target,
            vocab_start_index,
            vocab_end_index,
            self.tp_group,
            True,
        )

        # Compute baseline for comparison
        # All ranks should see the same full logits for this test
        torch.manual_seed(42)  # Reset seed to match the logits generation
        baseline_large_logits = (
            torch.randn(batch_size, seq_len, full_vocab_size, device="cuda") * 100
        )
        baseline_log_probs = self._torch_baseline_logprob(
            baseline_large_logits, out_of_range_target
        )

        # The distributed result should match the baseline
        torch.testing.assert_close(
            log_probs_oor, baseline_log_probs, rtol=1e-4, atol=1e-4
        )


DISTRIBUTED_LOGPROB_TEST_ACTOR_FQN = (
    f"{DistributedLogprobTestActor.__module__}.DistributedLogprobTestActor"
)


@pytest.fixture
def register_distributed_logprob_test_actor():
    """Register the DistributedLogprobTestActor for use in tests."""
    original_registry_value = ACTOR_ENVIRONMENT_REGISTRY.get(
        DISTRIBUTED_LOGPROB_TEST_ACTOR_FQN
    )
    ACTOR_ENVIRONMENT_REGISTRY[DISTRIBUTED_LOGPROB_TEST_ACTOR_FQN] = (
        PY_EXECUTABLES.SYSTEM
    )

    yield DISTRIBUTED_LOGPROB_TEST_ACTOR_FQN

    # Clean up registry
    if DISTRIBUTED_LOGPROB_TEST_ACTOR_FQN in ACTOR_ENVIRONMENT_REGISTRY:
        if original_registry_value is None:
            del ACTOR_ENVIRONMENT_REGISTRY[DISTRIBUTED_LOGPROB_TEST_ACTOR_FQN]
        else:
            ACTOR_ENVIRONMENT_REGISTRY[DISTRIBUTED_LOGPROB_TEST_ACTOR_FQN] = (
                original_registry_value
            )


@pytest.mark.parametrize(
    "tp_size, chunk_size",
    [
        (1, None),
        (2, None),
        (1, 4),
        (2, 4),
    ],
)
def test_distributed_logprob_all_tests(
    register_distributed_logprob_test_actor, tp_size, chunk_size
):
    """Test all DistributedLogprob functionality for a given TP size."""
    # Skip if not enough GPUs
    if not torch.cuda.is_available() or torch.cuda.device_count() < tp_size:
        pytest.skip(
            f"Not enough GPUs available. Need {tp_size}, got {torch.cuda.device_count()}"
        )

    cluster = RayVirtualCluster(bundle_ct_per_node_list=[tp_size], use_gpus=True)

    try:
        actor_fqn = register_distributed_logprob_test_actor

        # Create sharding for TP
        sharding = NamedSharding(layout=list(range(tp_size)), names=["tp"])
        builder = RayWorkerBuilder(actor_fqn, tp_size, chunk_size)

        worker_group = RayWorkerGroup(
            cluster=cluster,
            remote_worker_builder=builder,
            workers_per_node=None,
            sharding_annotations=sharding,
        )

        # Test 1: Combined Forward and Backward pass
        print(
            f"\n=== Testing TP={tp_size} ChunkSize={chunk_size}: Forward & Backward Pass ==="
        )
        futures = worker_group.run_all_workers_single_data(
            "test_distributed_logprob_forward_and_backward"
        )
        results = ray.get(futures)
        for i, result in enumerate(results):
            if "forward_max_diff" in result:
                print(f"Worker {i} forward max diff: {result['forward_max_diff']:.2e}")
            if "grad_max_diff" in result and "logprob_max_diff" in result:
                print(
                    f"Worker {i} gradient max diff: {result['grad_max_diff']:.2e}, "
                    f"logprob max diff: {result['logprob_max_diff']:.2e}"
                )

        # Test 2: Log softmax function
        print(f"\n=== Testing TP={tp_size} ChunkSize={chunk_size}: Log Softmax ===")
        futures = worker_group.run_all_workers_single_data(
            "test_distributed_log_softmax"
        )
        results = ray.get(futures)
        for i, result in enumerate(results):
            if "max_diff" in result:
                print(
                    f"Worker {i} log softmax max difference: {result['max_diff']:.2e}"
                )

        # Test 3: Edge cases (only for TP=2)
        if tp_size == 2:
            print(f"\n=== Testing TP={tp_size} ChunkSize={chunk_size}: Edge Cases ===")
            futures = worker_group.run_all_workers_single_data("test_edge_cases")
            results = ray.get(futures)
            print("Edge cases test completed successfully")

        worker_group.shutdown(force=True)

    finally:
        cluster.shutdown()


@ray.remote(num_gpus=1)
class SamplingParamsTestActor:
    def __init__(self, tp_size, sharding):
        self.tp_size = tp_size
        self.sharding = sharding
        self.env_vars = dict(os.environ)
        torch.distributed.init_process_group(backend="nccl")
        self.tp_group = torch.distributed.new_group(ranks=list(range(tp_size)))

    def test_top_k_top_p_filtering_forward_backward(self, top_k, top_p):
        """Test top-k and top-p filtering logic including backward pass."""
        batch_size = 2
        seq_len = 4
        vocab_size = 100

        torch.manual_seed(42)
        logits = torch.randn(
            batch_size, seq_len, vocab_size, device="cuda", requires_grad=True
        )

        filtered_logits, keep_mask = apply_top_k_top_p(logits, top_k=top_k, top_p=top_p)

        # Test 1: Verify top-k filtering
        if top_k is not None:
            for b in range(batch_size):
                for s in range(seq_len):
                    topk_vals, topk_indices = torch.topk(logits[b, s], k=top_k)
                    topk_mask = torch.zeros(
                        vocab_size, dtype=torch.bool, device=logits.device
                    )
                    topk_mask[topk_indices] = True
                    assert torch.all(torch.isinf(filtered_logits[b, s][~topk_mask])), (
                        "Values outside top-k should be -inf"
                    )
                    if top_p == 1.0:
                        assert not torch.any(
                            torch.isinf(filtered_logits[b, s][topk_mask])
                        ), "Top-k values should not be -inf when top_p=1.0"
                    non_inf_count = (~torch.isinf(filtered_logits[b, s])).sum().item()
                    assert non_inf_count <= top_k, (
                        f"Non-inf count {non_inf_count} exceeds top_k {top_k}"
                    )

        # Test 2: Verify top-p filtering
        if top_p < 1.0:
            for b in range(batch_size):
                for s in range(seq_len):
                    if top_k is not None:
                        topk_vals, topk_indices = torch.topk(logits[b, s], k=top_k)
                        temp_logits = torch.full_like(logits[b, s], float("-inf"))
                        temp_logits[topk_indices] = topk_vals
                    else:
                        temp_logits = logits[b, s]
                    probs = torch.nn.functional.softmax(temp_logits, dim=-1)
                    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                    cumsum_probs = torch.cumsum(sorted_probs, dim=0)
                    cutoff_idx = torch.where(cumsum_probs > top_p)[0]
                    if len(cutoff_idx) > 0:
                        cutoff_idx = cutoff_idx[0].item() + 1
                    else:
                        cutoff_idx = len(sorted_probs)
                    kept_indices = sorted_indices[:cutoff_idx]
                    for idx in kept_indices:
                        if not torch.isinf(filtered_logits[b, s, idx]):
                            continue
                        raise AssertionError(f"Index {idx} in top-p should not be -inf")

        # Test 3: No filtering case
        if top_k is None and top_p >= 1.0:
            torch.testing.assert_close(
                filtered_logits, logits.detach(), rtol=1e-5, atol=1e-5
            )

        # Test 4: Valid probabilities
        probs = torch.nn.functional.softmax(filtered_logits, dim=-1)
        assert torch.all(probs >= 0) and torch.all(probs <= 1), "Invalid probabilities"
        assert torch.allclose(
            probs.sum(dim=-1), torch.ones(batch_size, seq_len, device="cuda"), atol=1e-5
        ), "Probabilities don't sum to 1"

        # Test 5: Verify keep_mask alignment with filtered logits
        if keep_mask is not None:
            non_inf_mask = ~torch.isinf(filtered_logits.detach())
            assert torch.equal(keep_mask, non_inf_mask), (
                f"keep_mask doesn't match non-inf positions in filtered_logits! "
                f"Mismatch count: {(keep_mask != non_inf_mask).sum().item()} out of {keep_mask.numel()}"
            )

        # Test 6: Backward pass
        torch.manual_seed(44)
        output_grad = torch.randn_like(filtered_logits)
        non_inf_mask = ~torch.isinf(filtered_logits.detach())
        expected_grad = output_grad * non_inf_mask.float()
        filtered_logits.backward(output_grad)
        actual_grad = logits.grad
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=1e-5)

        return {"success": True, "error": None, "top_k": top_k, "top_p": top_p}

    def test_distributed_logprob_with_sampling(self, top_k, top_p, chunk_size):
        """Test DistributedLogprobWithSampling and ChunkedDistributedLogprobWithSampling."""
        tp_group = self.tp_group
        tp_rank = torch.distributed.get_rank(tp_group)

        batch_size = 4
        seq_len = 16
        vocab_size = 256
        vocab_part_size = vocab_size // self.tp_size
        vocab_start_index = tp_rank * vocab_part_size
        vocab_end_index = (tp_rank + 1) * vocab_part_size

        torch.manual_seed(42)
        full_logits = torch.randn(batch_size, seq_len, vocab_size, device="cuda")
        vocab_parallel_logits = (
            full_logits[:, :, vocab_start_index:vocab_end_index]
            .clone()
            .requires_grad_(True)
        )

        torch.manual_seed(43)
        target = torch.randint(0, vocab_size, (batch_size, seq_len), device="cuda")

        # === Expected computation using full logits ===
        expected_logits_filtered, _ = apply_top_k_top_p(
            full_logits.clone(), top_k=top_k, top_p=top_p
        )
        expected_log_probs = torch.nn.functional.log_softmax(
            expected_logits_filtered, dim=-1
        )
        expected_target_logprobs = torch.gather(
            expected_log_probs, -1, target.unsqueeze(-1)
        ).squeeze(-1)

        # === Actual computation using distributed function ===
        if chunk_size is None:
            actual_logprobs = DistributedLogprobWithSampling.apply(
                vocab_parallel_logits,
                target,
                tp_group,
                top_k,
                top_p,
                False,
            )
        else:
            actual_logprobs = ChunkedDistributedLogprobWithSampling.apply(
                vocab_parallel_logits,
                target,
                tp_group,
                top_k,
                top_p,
                chunk_size,
                False,
            )

        # === Forward pass validation ===
        torch.testing.assert_close(
            actual_logprobs, expected_target_logprobs, rtol=1e-4, atol=1e-4
        )

        # === Backward pass validation ===
        torch.manual_seed(44)
        output_grad = torch.randn_like(actual_logprobs)

        expected_logits_filtered_grad = full_logits.clone().requires_grad_(True)
        expected_logits_filtered_after_filter, _ = apply_top_k_top_p(
            expected_logits_filtered_grad, top_k=top_k, top_p=top_p
        )
        expected_log_probs_grad = torch.nn.functional.log_softmax(
            expected_logits_filtered_after_filter, dim=-1
        )
        expected_target_logprobs_grad = torch.gather(
            expected_log_probs_grad, -1, target.unsqueeze(-1)
        ).squeeze(-1)
        expected_target_logprobs_grad.backward(output_grad)
        expected_grad = expected_logits_filtered_grad.grad[
            :, :, vocab_start_index:vocab_end_index
        ].clone()

        actual_logprobs.backward(output_grad)
        actual_grad = vocab_parallel_logits.grad.clone()
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-4, atol=1e-4)

        return {
            "success": True,
            "error": None,
            "top_k": top_k,
            "top_p": top_p,
            "chunk_size": chunk_size,
        }


SAMPLING_PARAMS_TEST_ACTOR_FQN = (
    f"{SamplingParamsTestActor.__module__}.SamplingParamsTestActor"
)


@pytest.fixture
def register_sampling_params_test_actor():
    """Register the SamplingParamsTestActor for use in tests."""
    original_registry_value = ACTOR_ENVIRONMENT_REGISTRY.get(
        SAMPLING_PARAMS_TEST_ACTOR_FQN
    )
    ACTOR_ENVIRONMENT_REGISTRY[SAMPLING_PARAMS_TEST_ACTOR_FQN] = PY_EXECUTABLES.SYSTEM
    yield SAMPLING_PARAMS_TEST_ACTOR_FQN
    if SAMPLING_PARAMS_TEST_ACTOR_FQN in ACTOR_ENVIRONMENT_REGISTRY:
        if original_registry_value is None:
            del ACTOR_ENVIRONMENT_REGISTRY[SAMPLING_PARAMS_TEST_ACTOR_FQN]
        else:
            ACTOR_ENVIRONMENT_REGISTRY[SAMPLING_PARAMS_TEST_ACTOR_FQN] = (
                original_registry_value
            )


@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize(
    "top_k,top_p",
    [
        (None, 1.0),  # No filtering
        (10, 1.0),  # Only top-k
        (None, 0.9),  # Only top-p
        (10, 0.9),  # Both top-k and top-p
    ],
)
def test_sampling_params_top_k_top_p(
    register_sampling_params_test_actor, tp_size, top_k, top_p
):
    """Test top-k and top-p filtering logic."""
    if not torch.cuda.is_available() or torch.cuda.device_count() < tp_size:
        pytest.skip(
            f"Not enough GPUs available. Need {tp_size}, got {torch.cuda.device_count()}"
        )
    cluster = RayVirtualCluster(bundle_ct_per_node_list=[tp_size], use_gpus=True)
    try:
        actor_fqn = register_sampling_params_test_actor
        sharding = NamedSharding(layout=list(range(tp_size)), names=["tp"])
        builder = RayWorkerBuilder(actor_fqn, tp_size, sharding)
        worker_group = RayWorkerGroup(
            cluster=cluster,
            remote_worker_builder=builder,
            workers_per_node=None,
            sharding_annotations=sharding,
        )
        futures = worker_group.run_all_workers_single_data(
            "test_top_k_top_p_filtering_forward_backward", top_k=top_k, top_p=top_p
        )
        results = ray.get(futures)
        for i, result in enumerate(results):
            assert result["success"], f"Worker {i} failed: {result['error']}"
        worker_group.shutdown(force=True)
    finally:
        cluster.shutdown()


@pytest.mark.parametrize("tp_size", [2])
@pytest.mark.parametrize(
    "top_k,top_p",
    [
        (10, 1.0),  # Only top-k
        (None, 0.9),  # Only top-p
        (10, 0.9),  # Both top-k and top-p
    ],
)
@pytest.mark.parametrize("chunk_size", [None, 4])
def test_sampling_params_distributed_logprob(
    register_sampling_params_test_actor, tp_size, top_k, top_p, chunk_size
):
    """Test DistributedLogprobWithSampling and ChunkedDistributedLogprobWithSampling."""
    if not torch.cuda.is_available() or torch.cuda.device_count() < tp_size:
        pytest.skip(
            f"Not enough GPUs available. Need {tp_size}, got {torch.cuda.device_count()}"
        )
    cluster = RayVirtualCluster(bundle_ct_per_node_list=[tp_size], use_gpus=True)
    try:
        actor_fqn = register_sampling_params_test_actor
        sharding = NamedSharding(layout=list(range(tp_size)), names=["tp"])
        builder = RayWorkerBuilder(actor_fqn, tp_size, sharding)
        worker_group = RayWorkerGroup(
            cluster=cluster,
            remote_worker_builder=builder,
            workers_per_node=None,
            sharding_annotations=sharding,
        )
        futures = worker_group.run_all_workers_single_data(
            "test_distributed_logprob_with_sampling",
            top_k=top_k,
            top_p=top_p,
            chunk_size=chunk_size,
        )
        results = ray.get(futures)
        for i, result in enumerate(results):
            assert result["success"], f"Worker {i} failed: {result['error']}"
        worker_group.shutdown(force=True)
    finally:
        cluster.shutdown()


@ray.remote(num_gpus=1)
class DistributedVocabTopkOpsTestActor:
    """Equivalence of the chunked, TP-sharded top-k / gather ops vs an fp32 baseline."""

    def __init__(self, tp_size, chunk_size, sharding):
        self.tp_size = tp_size
        self.chunk_size = chunk_size
        self.sharding = sharding
        self.env_vars = dict(os.environ)
        torch.distributed.init_process_group(backend="nccl")
        self.tp_group = torch.distributed.new_group(ranks=list(range(tp_size)))

    def test_distributed_vocab_topk(self):
        """Top-k values match the global fp32 top-k and indices point at them."""
        tp_rank = torch.distributed.get_rank(self.tp_group)
        batch_size = 2
        seq_len = 16
        vocab_size = 256
        vocab_part_size = vocab_size // self.tp_size
        vocab_start_index = tp_rank * vocab_part_size
        vocab_end_index = (tp_rank + 1) * vocab_part_size
        k = 5

        torch.manual_seed(1337)
        full_logits = torch.randn(
            batch_size, seq_len, vocab_size, device="cuda", dtype=torch.bfloat16
        )

        expected_vals, _ = torch.topk(full_logits.float(), k, dim=-1)
        topk_vals, topk_indices = distributed_vocab_topk(
            full_logits[:, :, vocab_start_index:vocab_end_index],
            k,
            self.tp_group,
            vocab_start_index=vocab_start_index,
            vocab_end_index=vocab_end_index,
            chunk_size=self.chunk_size,
        )

        torch.testing.assert_close(topk_vals, expected_vals, rtol=0, atol=0)
        regathered = torch.gather(full_logits.float(), -1, topk_indices)
        torch.testing.assert_close(regathered, topk_vals, rtol=0, atol=0)
        return {"success": True, "error": None}

    def test_gather_logits_at_global_indices(self):
        """Gathered logits at global indices match the single-GPU fp32 gather."""
        tp_rank = torch.distributed.get_rank(self.tp_group)
        batch_size = 2
        seq_len = 16
        vocab_size = 256
        vocab_part_size = vocab_size // self.tp_size
        vocab_start_index = tp_rank * vocab_part_size
        vocab_end_index = (tp_rank + 1) * vocab_part_size

        torch.manual_seed(2024)
        full_logits = torch.randn(
            batch_size, seq_len, vocab_size, device="cuda", dtype=torch.bfloat16
        )
        global_indices = torch.randint(
            0, vocab_size, (batch_size, seq_len, 4), device="cuda"
        )

        expected = torch.gather(full_logits.float(), -1, global_indices)
        gathered = gather_logits_at_global_indices(
            full_logits[:, :, vocab_start_index:vocab_end_index],
            global_indices,
            tp_group=self.tp_group,
            cp_group=None,
            vocab_start_index=vocab_start_index,
            vocab_end_index=vocab_end_index,
            chunk_size=self.chunk_size,
        )

        torch.testing.assert_close(gathered, expected, rtol=0, atol=0)
        return {"success": True, "error": None}


DISTRIBUTED_VOCAB_TOPK_OPS_TEST_ACTOR_FQN = (
    f"{DistributedVocabTopkOpsTestActor.__module__}.DistributedVocabTopkOpsTestActor"
)


@pytest.fixture
def register_distributed_vocab_topk_ops_test_actor():
    """Register the DistributedVocabTopkOpsTestActor for use in tests."""
    original_registry_value = ACTOR_ENVIRONMENT_REGISTRY.get(
        DISTRIBUTED_VOCAB_TOPK_OPS_TEST_ACTOR_FQN
    )
    ACTOR_ENVIRONMENT_REGISTRY[DISTRIBUTED_VOCAB_TOPK_OPS_TEST_ACTOR_FQN] = (
        PY_EXECUTABLES.SYSTEM
    )

    yield DISTRIBUTED_VOCAB_TOPK_OPS_TEST_ACTOR_FQN

    if DISTRIBUTED_VOCAB_TOPK_OPS_TEST_ACTOR_FQN in ACTOR_ENVIRONMENT_REGISTRY:
        if original_registry_value is None:
            del ACTOR_ENVIRONMENT_REGISTRY[DISTRIBUTED_VOCAB_TOPK_OPS_TEST_ACTOR_FQN]
        else:
            ACTOR_ENVIRONMENT_REGISTRY[DISTRIBUTED_VOCAB_TOPK_OPS_TEST_ACTOR_FQN] = (
                original_registry_value
            )


# chunk_size 5 leaves a remainder, 4 divides seq_len, None disables chunking.
@pytest.mark.parametrize("tp_size, chunk_size", [(1, 5), (2, 4), (2, None)])
@pytest.mark.parametrize(
    "method_name",
    ["test_distributed_vocab_topk", "test_gather_logits_at_global_indices"],
)
def test_distributed_vocab_topk_ops(
    register_distributed_vocab_topk_ops_test_actor, method_name, tp_size, chunk_size
):
    """Test chunked, TP-sharded top-k and gather equivalence vs an fp32 baseline."""
    if not torch.cuda.is_available() or torch.cuda.device_count() < tp_size:
        pytest.skip(
            f"Not enough GPUs available. Need {tp_size}, got {torch.cuda.device_count()}"
        )

    cluster = RayVirtualCluster(bundle_ct_per_node_list=[tp_size], use_gpus=True)
    try:
        actor_fqn = register_distributed_vocab_topk_ops_test_actor
        sharding = NamedSharding(layout=list(range(tp_size)), names=["tp"])
        builder = RayWorkerBuilder(actor_fqn, tp_size, chunk_size, sharding)
        worker_group = RayWorkerGroup(
            cluster=cluster,
            remote_worker_builder=builder,
            workers_per_node=None,
            sharding_annotations=sharding,
        )
        futures = worker_group.run_all_workers_single_data(method_name)
        results = ray.get(futures)
        for i, result in enumerate(results):
            assert result["success"], f"Worker {i} failed: {result['error']}"
        worker_group.shutdown(force=True)
    finally:
        cluster.shutdown()


def _distinct_topk_indices(batch, seq, vocab, k):
    """Top-k indices with no repeats within a position, as torch.topk returns."""
    return torch.stack(
        [
            torch.stack([torch.randperm(vocab)[:k] for _ in range(seq)])
            for _ in range(batch)
        ]
    )


def _topk_grad(indices, upstream, logits, *, upcast_first):
    """Gradient w.r.t. ``logits``: the helper, or the full-vocab-upcast reference."""
    student = logits.clone().requires_grad_(True)
    if upcast_first:
        topk_logprobs = torch.nn.functional.log_softmax(
            student.to(torch.float32).gather(dim=-1, index=indices), dim=-1
        )[:, :-1, :]
    else:
        topk_logprobs, _, _ = get_distillation_topk_logprobs_from_logits(
            student_logits=student,
            teacher_topk_logits=torch.zeros_like(upstream),
            teacher_topk_indices=indices,
            zero_outside_topk=False,
            calculate_entropy=False,
        )
    (topk_logprobs * upstream[:, :-1, :]).sum().backward()
    return topk_logprobs, student.grad


def test_distillation_topk_non_tp_matches_full_vocab_upcast():
    """Gathering before the fp32 cast gives bitwise-equal fp32 log-probs and grads."""
    torch.manual_seed(0)
    batch, seq, vocab, k = 1, 8, 512, 4
    logits = torch.randn(batch, seq, vocab, dtype=torch.bfloat16)
    indices = _distinct_topk_indices(batch, seq, vocab, k)
    upstream = torch.randn(batch, seq, k)

    values, grad = _topk_grad(indices, upstream, logits, upcast_first=False)
    expected_values, expected_grad = _topk_grad(
        indices, upstream, logits, upcast_first=True
    )

    assert values.dtype == torch.float32
    assert torch.equal(values, expected_values)
    assert torch.equal(grad, expected_grad)


def test_distillation_topk_equivalence_needs_masked_padding():
    """Padded positions repeat index 0, so the gather backward accumulates there.

    The bf16 and fp32 accumulations agree only when those positions get zero
    gradient, which is why DistillationLossFn requires its masks. The upstream
    gradient must be non-uniform: a uniform one gives zero gradient through a
    log_softmax over K equal logits and would hide the difference.
    """
    torch.manual_seed(0)
    batch, seq, vocab, k = 2, 8, 512, 4
    pad_from = 6
    logits = torch.randn(batch, seq, vocab, dtype=torch.bfloat16)
    indices = _distinct_topk_indices(batch, seq, vocab, k)
    indices[:, pad_from:, :] = 0  # the padded tail, as the policy worker writes it
    upstream = torch.randn(batch, seq, k)
    mask = torch.ones(batch, seq, 1)
    mask[:, pad_from:, :] = 0.0

    _, masked = _topk_grad(indices, upstream * mask, logits, upcast_first=False)
    _, masked_ref = _topk_grad(indices, upstream * mask, logits, upcast_first=True)
    assert torch.equal(masked, masked_ref)

    _, unmasked = _topk_grad(indices, upstream, logits, upcast_first=False)
    _, unmasked_ref = _topk_grad(indices, upstream, logits, upcast_first=True)
    assert not torch.equal(unmasked, unmasked_ref), (
        "unmasked grads should differ; if not, this test no longer reproduces the "
        "duplicate-index accumulation"
    )


def test_distillation_topk_gathers_before_upcasting(monkeypatch):
    """The full-vocab tensor is still bf16 when the gather runs.

    The spy is bound to ``Tensor.gather``: an equivalent rewrite to
    ``torch.gather`` or ``index_select`` needs the spy updated, not a revert.
    """
    torch.manual_seed(0)
    batch, seq, vocab, k = 1, 8, 512, 4
    logits = torch.randn(batch, seq, vocab, dtype=torch.bfloat16)
    seen_dtypes = []
    real_gather = torch.Tensor.gather

    def spy(self, dim, index):
        if self.shape[-1] == vocab:
            seen_dtypes.append(self.dtype)
        return real_gather(self, dim, index)

    monkeypatch.setattr(torch.Tensor, "gather", spy, raising=True)
    get_distillation_topk_logprobs_from_logits(
        student_logits=logits,
        teacher_topk_logits=torch.randn(batch, seq, k),
        teacher_topk_indices=_distinct_topk_indices(batch, seq, vocab, k),
        zero_outside_topk=False,
        calculate_entropy=False,
    )

    assert seen_dtypes == [torch.bfloat16]


# ── Full-vocabulary MOPD divergence kernels ─────────────────────────────────
# At TP=1 the distributed log-softmax degenerates to a plain one, so both
# opd_full kernels can be pinned against a closed-form reference with no GPU and
# no process group -- same monkeypatch style as _compute_distributed_selected_logprobs.


@pytest.fixture
def single_rank_collectives(monkeypatch):
    """Neutralize the collectives so the kernels compute their TP=1 limit.

    ``_compute_distributed_log_softmax`` reduces through two different entry
    points -- ``torch.distributed.all_reduce`` for the running max and the
    *differentiable* ``torch.distributed.nn.functional.all_reduce`` for the
    normalizer -- and the per-token reduction uses the first one again. Patching
    only one of them would silently leave a real collective in the path.
    """
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, *a, **kw: None)
    monkeypatch.setattr(
        torch.distributed.nn.functional,
        "all_reduce",
        lambda tensor, *a, **kw: tensor,
    )


def _student_teacher_reference(
    student: torch.Tensor, teacher: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form [B, S] reverse KL, cross entropy, and sum_v p_s log p_s."""
    student_log_probs = torch.log_softmax(student.float(), dim=-1)
    teacher_log_probs = torch.log_softmax(teacher.float(), dim=-1)
    student_probs = student_log_probs.exp()
    return (
        (student_probs * (student_log_probs - teacher_log_probs)).sum(-1),
        (-student_probs * teacher_log_probs).sum(-1),
        (student_probs * student_log_probs).sum(-1),
    )


@pytest.mark.parametrize("chunk_size", [1, 3, 7, 32])
def test_student_teacher_kernels_match_closed_form(single_rank_collectives, chunk_size):
    """Forward values and chunk invariance for both opd_full kernels.

    chunk_size 3 and 7 straddle S=7 so both the ragged-tail and the
    single-chunk ``out_chunks[0]`` shortcut are exercised; 32 > S covers the
    "whole sequence at once" default that ``chunk_size: null`` resolves to.
    """
    torch.manual_seed(0)
    student = torch.randn(2, 7, 11)
    teacher = torch.randn(2, 7, 11)
    expected_kl, expected_ce, expected_neg_entropy = _student_teacher_reference(
        student, teacher
    )

    reverse_kl = ChunkedDistributedReverseKLToFixedLogits.apply(
        student, teacher, chunk_size, None, True
    )
    cross_entropy = ChunkedDistributedCrossEntropyToFixedLogits.apply(
        student, teacher, chunk_size, None, True
    )

    torch.testing.assert_close(reverse_kl, expected_kl, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(cross_entropy, expected_ce, rtol=1e-5, atol=1e-6)
    # Both kernels normalize in fp32 regardless of the input dtype.
    assert reverse_kl.dtype == torch.float32
    assert cross_entropy.dtype == torch.float32


def test_student_teacher_decomposition_identity(single_rank_collectives):
    """entropy + cross entropy == reverse KL, the residual the recipe gates on.

    ``opd_full_decomposition_error`` in the nightly recipe asserts this holds;
    pin the true noise floor here so a regression cannot hide under that
    recipe's much looser threshold.
    """
    torch.manual_seed(1)
    student = torch.randn(3, 5, 13)
    teacher = torch.randn(3, 5, 13)

    reverse_kl = ChunkedDistributedReverseKLToFixedLogits.apply(
        student, teacher, 2, None, True
    )
    cross_entropy = ChunkedDistributedCrossEntropyToFixedLogits.apply(
        student, teacher, 2, None, True
    )
    neg_entropy = ChunkedDistributedEntropy.apply(student, 2, None, True)

    torch.testing.assert_close(
        neg_entropy + cross_entropy, reverse_kl, rtol=0, atol=1e-5
    )


@pytest.mark.parametrize(
    "kernel",
    [
        ChunkedDistributedReverseKLToFixedLogits,
        ChunkedDistributedCrossEntropyToFixedLogits,
    ],
)
@pytest.mark.parametrize("chunk_size", [2, 5])
def test_student_teacher_backward_matches_autograd(
    single_rank_collectives, kernel, chunk_size
):
    """The hand-written backward equals autograd through the reference.

    Both kernels share ``dL/dz = p_s * (w - L)``, which drops the
    ``dw/dlog p_s`` term because it is constant and cancels against
    ``sum_v p_s = 1``. That cancellation is the whole reason the two weights can
    share one backward, and nothing else checks it.
    """
    torch.manual_seed(2)
    teacher = torch.randn(2, 5, 9)
    grad_output = torch.randn(2, 5)

    student = torch.randn(2, 5, 9, requires_grad=True)
    kernel.apply(student, teacher, chunk_size, None, False).mul(
        grad_output
    ).sum().backward()

    reference_student = student.detach().clone().requires_grad_(True)
    reference_kl, reference_ce, _ = _student_teacher_reference(
        reference_student, teacher
    )
    reference = (
        reference_kl
        if kernel is ChunkedDistributedReverseKLToFixedLogits
        else reference_ce
    )
    reference.mul(grad_output).sum().backward()

    torch.testing.assert_close(
        student.grad, reference_student.grad, rtol=1e-4, atol=1e-5
    )


def test_student_teacher_backward_leaves_teacher_gradient_free(
    single_rank_collectives,
):
    """The teacher is a frozen constant: no gradient may flow back into it."""
    torch.manual_seed(3)
    student = torch.randn(1, 4, 6, requires_grad=True)
    teacher = torch.randn(1, 4, 6, requires_grad=True)

    ChunkedDistributedReverseKLToFixedLogits.apply(
        student, teacher, 2, None, False
    ).sum().backward()

    assert student.grad is not None
    assert teacher.grad is None


def test_reverse_kl_vanishes_for_identical_logits(single_rank_collectives):
    """The self-distillation invariant the nightly recipe gates on, unit-sized."""
    torch.manual_seed(4)
    logits = torch.randn(1, 4, 13)

    reverse_kl = ChunkedDistributedReverseKLToFixedLogits.apply(
        logits, logits.clone(), 4, None, True
    )

    torch.testing.assert_close(
        reverse_kl, torch.zeros_like(reverse_kl), rtol=0, atol=1e-6
    )


def test_student_teacher_kernels_accept_bf16_logits(single_rank_collectives):
    """bf16 logits in, fp32 value and bf16 grad out -- the mainline dtype path."""
    torch.manual_seed(5)
    student = torch.randn(1, 4, 8, dtype=torch.bfloat16, requires_grad=True)
    teacher = torch.randn(1, 4, 8, dtype=torch.bfloat16)

    reverse_kl = ChunkedDistributedReverseKLToFixedLogits.apply(
        student, teacher, 2, None, False
    )
    reverse_kl.sum().backward()

    assert reverse_kl.dtype == torch.float32
    assert student.grad is not None
    # The grad buffer is allocated in the logits' dtype; every multiply still
    # happens in fp32, before the copy_ narrows it.
    assert student.grad.dtype == student.dtype


@pytest.mark.parametrize(
    ("student_shape", "teacher_shape", "match"),
    [
        ((2, 5, 9), (2, 5, 8), r"same \[B, S, V_local\] shape"),
        ((5, 9), (5, 9), "must be rank 3"),
    ],
)
def test_student_teacher_kernels_reject_misaligned_shards(
    single_rank_collectives, student_shape, teacher_shape, match
):
    """A teacher shard that is not this rank's vocabulary window must not run."""
    with pytest.raises(ValueError, match=match):
        ChunkedDistributedReverseKLToFixedLogits.apply(
            torch.randn(*student_shape), torch.randn(*teacher_shape), 2, None, True
        )


def test_student_teacher_reduction_normalizes_both_sides_across_tp(monkeypatch):
    """Both distributions are TP-normalized, not just the student's.

    This is the one part of the kernels that TP=1 cannot observe: skipping the
    teacher's log-softmax collectives is exactly correct at TP=1 and silently
    wrong at TP>1, because the teacher's softmax denominator would then only
    span this rank's vocabulary shard. Assert the collective trace instead.
    """
    plain_ops: list[object] = []
    autograd_ops: list[object] = []

    def fake_all_reduce(tensor, *args, **kwargs):
        plain_ops.append(kwargs["op"])

    def fake_autograd_all_reduce(tensor, *args, **kwargs):
        autograd_ops.append(kwargs["op"])
        return tensor

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(
        torch.distributed.nn.functional, "all_reduce", fake_autograd_all_reduce
    )

    torch.manual_seed(6)
    # S=4 over chunks of 2 -> two chunks, so the counts below are per-chunk x2.
    ChunkedDistributedReverseKLToFixedLogits.apply(
        torch.randn(1, 4, 6), torch.randn(1, 4, 6), 2, None, True
    )

    # Per chunk: a MAX for the student log-softmax, a MAX for the teacher's, and
    # a SUM for the per-token reduction across vocabulary shards.
    assert (
        plain_ops
        == [
            torch.distributed.ReduceOp.MAX,
            torch.distributed.ReduceOp.MAX,
            torch.distributed.ReduceOp.SUM,
        ]
        * 2
    )
    # Per chunk: one normalizer SUM for each of the two distributions.
    assert autograd_ops == [torch.distributed.ReduceOp.SUM] * 4


def test_student_teacher_backward_reduces_the_normalizer_across_tp(monkeypatch):
    """``dL/dz = p_s * (w - L)`` needs the GLOBAL ``L`` in backward as well.

    The forward trace above stops at ``inference_only=True``. Backward
    recomputes both log-softmaxes and ``L`` from the saved shards, so a backward
    that forgot the SUM all-reduce on ``L`` would be exact at TP=1 and silently
    wrong at TP>1 -- the same blind spot, one call later.
    """
    plain_ops: list[object] = []
    autograd_ops: list[object] = []

    def fake_all_reduce(tensor, *args, **kwargs):
        plain_ops.append(kwargs["op"])

    def fake_autograd_all_reduce(tensor, *args, **kwargs):
        autograd_ops.append(kwargs["op"])
        return tensor

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(
        torch.distributed.nn.functional, "all_reduce", fake_autograd_all_reduce
    )

    torch.manual_seed(7)
    student = torch.randn(1, 4, 6, requires_grad=True)
    reverse_kl = ChunkedDistributedReverseKLToFixedLogits.apply(
        student, torch.randn(1, 4, 6), 2, None, False
    )
    # Keep only the backward's collectives.
    plain_ops.clear()
    autograd_ops.clear()

    reverse_kl.sum().backward()

    # Per chunk: MAX for the student log-softmax, MAX for the teacher's, and the
    # SUM that turns the shard-local ``L`` into the global one.
    assert (
        plain_ops
        == [
            torch.distributed.ReduceOp.MAX,
            torch.distributed.ReduceOp.MAX,
            torch.distributed.ReduceOp.SUM,
        ]
        * 2
    )
    assert autograd_ops == [torch.distributed.ReduceOp.SUM] * 4


def test_student_teacher_kernels_normalize_bf16_logits_in_fp32(
    single_rank_collectives,
):
    """A log-softmax taken in bf16 is off by ~1e-2; the fp32 path is within 1e-5."""
    torch.manual_seed(5)
    student = torch.randn(1, 4, 8, dtype=torch.bfloat16)
    teacher = torch.randn(1, 4, 8, dtype=torch.bfloat16)

    reverse_kl = ChunkedDistributedReverseKLToFixedLogits.apply(
        student, teacher, 2, None, True
    )

    expected_kl, _, _ = _student_teacher_reference(student, teacher)
    torch.testing.assert_close(reverse_kl, expected_kl, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
@pytest.mark.parametrize("leaf", [False, True])
def test_chunked_logprob_backward_grad_reuses_logits_storage(
    single_rank_collectives, leaf, dtype
):
    """Activation logits take their grad in place; leaves are never overwritten."""
    torch.manual_seed(0)
    batch, seq, vocab = 2, 7, 11
    base = torch.randn(batch, seq, vocab, dtype=dtype, requires_grad=True)
    target = torch.randint(0, vocab, (batch, seq))

    ref = base.detach().float().requires_grad_(True)
    expected = torch.log_softmax(ref, dim=-1).gather(-1, target.unsqueeze(-1))
    (expected_grad,) = torch.autograd.grad(expected.sum(), ref)
    # The grad is computed in fp32 and rounded to the logits' dtype.
    expected_grad = expected_grad.to(dtype)

    logits = base if leaf else base * 1.0  # non-leaf activation
    before = logits.detach().clone()
    logprobs = ChunkedDistributedLogprob.apply(
        logits, target, 0, vocab, 3, None, False, True
    )
    logprobs.sum().backward()

    torch.testing.assert_close(base.grad, expected_grad)
    if leaf:
        torch.testing.assert_close(logits.detach(), before)
    else:
        # The grad was written into the logits' own storage.
        torch.testing.assert_close(logits.detach(), expected_grad)


def test_chunked_logprob_fp32_default_grad_with_shared_logits(single_rank_collectives):
    """Reverse KL and logprob on the same fp32 logits: the default must not reuse them."""
    torch.manual_seed(1)
    base = torch.randn(1, 4, 6, requires_grad=True)
    teacher = torch.randn(1, 4, 6)
    target = torch.randint(0, 6, (1, 4))
    ref = base.detach().double().requires_grad_(True)
    log_p = torch.log_softmax(ref, -1)
    expected_loss = (
        log_p.exp() * (log_p - torch.log_softmax(teacher.double(), -1))
    ).sum()
    expected_loss = expected_loss + log_p.gather(-1, target.unsqueeze(-1)).sum()
    (expected,) = torch.autograd.grad(expected_loss, ref)

    logits = base * 1.0
    kl = ChunkedDistributedReverseKLToFixedLogits.apply(logits, teacher, 2, None, False)
    lp = ChunkedDistributedLogprob.apply(logits, target, 0, 6, 2, None, False)
    (kl.sum() + lp.sum()).backward()
    torch.testing.assert_close(base.grad, expected.float(), rtol=1e-5, atol=1e-5)


def test_chunked_logprob_fp32_default_grad_with_narrow_views(single_rank_collectives):
    """Two sequences as narrow views of one packed logits (non-fused packing)."""
    torch.manual_seed(2)
    base = torch.randn(1, 6, 5, requires_grad=True)
    target = torch.randint(0, 5, (1, 6))
    expected_loss = torch.log_softmax(base.double(), -1).gather(
        -1, target.unsqueeze(-1)
    )
    (expected,) = torch.autograd.grad(expected_loss.sum(), base)

    logits = base * 1.0
    total = sum(
        ChunkedDistributedLogprob.apply(
            logits.narrow(1, start, 3),
            target[:, start : start + 3],
            0,
            5,
            2,
            None,
            False,
        ).sum()
        for start in (0, 3)
    )
    total.backward()
    torch.testing.assert_close(base.grad, expected.float(), rtol=1e-5, atol=1e-5)


# Filtered score centering replays the sampler's support captured in the head.
_SCORE_CENTERING_FILTERS = TrainingSamplingParams(
    top_k=8, top_p=0.9, sampler_replay=True
)


def _run_score_centering_packed_equivalence(
    rank, world_size, tp_size, cp_size, device, sampling_params=None
):
    """Compare packed TP/CP values and gradients with a full-vocabulary reference."""
    from types import SimpleNamespace

    from nemo_rl.algorithms.loss.interfaces import LossInputType
    from nemo_rl.algorithms.loss.loss_input import prepare_packed_loss_input
    from nemo_rl.algorithms.loss.utils import _pack_input_ids

    tp_groups = [
        torch.distributed.new_group([c * tp_size + t for t in range(tp_size)])
        for c in range(cp_size)
    ]
    cp_groups = [
        torch.distributed.new_group([c * tp_size + t for c in range(cp_size)])
        for t in range(tp_size)
    ]
    tp_rank, cp_rank = rank % tp_size, rank // tp_size
    tp_group = tp_groups[cp_rank]
    cp_group = cp_groups[tp_rank] if cp_size > 1 else None
    torch.manual_seed(12)
    full = torch.randn(2, 8, 12, device=device, requires_grad=True)
    ids = torch.stack([torch.randperm(12)[:3] for _ in range(16)]).view(2, 8, 3)
    ids = ids.to(device)
    sampler_logprobs = torch.zeros(2, 8, 3, device=device)
    if sampling_params is not None:
        # The sampler kept slots 0 and 1 (all of its mass) and filtered slot 2.
        sampler_logprobs[..., :2] = -math.log(2)
        sampler_logprobs[..., 2] = -float("inf")
    # Under replay the caller marks filtered head slots with -1.
    head_ids = sampler_support_ids(ids, sampler_logprobs) if sampling_params else ids
    lengths, padded = (0, 5, 12), (0, 8, 20)

    def pack_rows(tensor):
        rows = []
        for i, (actual_len, padded_len) in enumerate([(5, 8), (7, 12)]):
            row = torch.cat(
                [
                    tensor[i : i + 1, :actual_len],
                    tensor.new_zeros(1, padded_len - actual_len, 12),
                ],
                dim=1,
            )
            rows.append(_get_tokens_on_this_cp_rank(row, cp_rank, cp_size, seq_dim=1))
        return torch.cat(rows, dim=1)

    local = (
        pack_rows(full)[..., tp_rank * 6 : (tp_rank + 1) * 6]
        if tp_size == 2
        else pack_rows(full)
    )
    local = local.detach().requires_grad_()
    actual = get_policy_logprobs_at_sampler_topk(
        sampler_topk_token_ids=head_ids,
        next_token_logits=local,
        vocab_parallel_rank=tp_rank,
        vocab_parallel_group=tp_group,
        context_parallel_group=cp_group,
        chunk_size=2,
        cu_seqlens_q=lengths,
        cu_seqlens_q_padded=padded,
        packed_sampler_topk_token_ids=_pack_input_ids(
            head_ids, lengths, padded, cp_rank=cp_rank, cp_size=cp_size, roll_shift=-1
        ),
        sampling_params=sampling_params,
    )
    data = {
        "input_ids": ids[..., 0],
        "token_mask": torch.ones(2, 8, device=device),
        "sample_mask": torch.ones(2, device=device),
        "sampler_topk_token_ids": ids,
        "sampler_topk_logprobs": sampler_logprobs,
    }
    loss_fn = SimpleNamespace(input_type=LossInputType.LOGPROB, score_centering=True)
    prepared, _ = prepare_packed_loss_input(
        local,
        data,
        loss_fn,
        lengths,
        padded,
        vocab_parallel_rank=tp_rank,
        vocab_parallel_group=tp_group,
        context_parallel_group=cp_group,
        sampling_params=sampling_params,
        chunk_size=2,
    )
    torch.testing.assert_close(prepared["policy_logprobs_at_sampler_topk"], actual)
    with pytest.raises(ValueError, match="externally prepacked"):
        prepare_packed_loss_input(
            local,
            {**data, "cu_seqlens": lengths},
            loss_fn,
            lengths,
            padded,
            vocab_parallel_rank=tp_rank,
            vocab_parallel_group=tp_group,
            context_parallel_group=cp_group,
            chunk_size=2,
        )
    actual = prepared["policy_logprobs_at_sampler_topk"]
    if sampling_params is None:
        expected = full[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:])
    else:
        expected = _sampler_support_reference(full[:, :-1], head_ids[:, 1:])
    mask = torch.zeros_like(expected, dtype=torch.bool)
    mask[0, :4] = True
    mask[1, :6] = True
    assert torch.isneginf(expected[mask]).any() == (sampling_params is not None)
    torch.testing.assert_close(
        prepared["next_token_logprobs"].where(mask[..., 0], 0.0),
        expected[..., 0].where(mask[..., 0], 0.0),
    )
    torch.testing.assert_close(
        actual.where(mask, 0.0), expected.where(mask, 0.0), atol=1e-6, rtol=1e-5
    )
    mask &= torch.isfinite(expected)
    (actual.where(mask, 0.0).sum() / cp_size).backward()
    expected.where(mask, 0.0).sum().backward()
    reference_grad = pack_rows(full.grad)
    if tp_size == 2:
        reference_grad = reference_grad[..., tp_rank * 6 : (tp_rank + 1) * 6]
    torch.testing.assert_close(local.grad, reference_grad, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("filtered", [False, True])
@pytest.mark.parametrize("tp_size,cp_size", [(2, 1), (1, 2), (2, 2)])
def test_score_centering_packed_tp_cp(
    distributed_test_runner, tp_size, cp_size, filtered
):
    if torch.cuda.device_count() < tp_size * cp_size:
        pytest.skip(f"Packed TP/CP gradient test requires {tp_size * cp_size} GPUs")
    distributed_test_runner(
        functools.partial(
            _run_score_centering_packed_equivalence,
            tp_size=tp_size,
            cp_size=cp_size,
            device="cuda",
            sampling_params=_SCORE_CENTERING_FILTERS if filtered else None,
        ),
        world_size=tp_size * cp_size,
    )


def _run_score_centering_packed_gloo(rank, tp_size, cp_size, init_file, filtered):
    """Exercise combined TP/CP collectives without requiring four GPU devices."""
    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=tp_size * cp_size,
        timeout=timedelta(seconds=120),
    )
    try:
        _run_score_centering_packed_equivalence(
            rank,
            tp_size * cp_size,
            tp_size,
            cp_size,
            device="cpu",
            sampling_params=_SCORE_CENTERING_FILTERS if filtered else None,
        )
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("filtered", [False, True])
@pytest.mark.parametrize("tp_size,cp_size", [(2, 1), (1, 2), (2, 2)])
def test_score_centering_packed_tp_cp_gloo(tmp_path, tp_size, cp_size, filtered):
    """Retain combined TP=2/CP=2 value/gradient coverage on two-GPU CI runners."""
    torch.multiprocessing.spawn(
        _run_score_centering_packed_gloo,
        args=(tp_size, cp_size, str(tmp_path / "gloo-init"), filtered),
        nprocs=tp_size * cp_size,
        join=True,
    )


def _sampler_support(batch_size, seq_len, vocab_size, k, generator=None):
    """Distinct per-position support ids ``[B, S, k]``, ``-1`` where the sampler filtered."""
    ids = torch.stack(
        [
            torch.randperm(vocab_size, generator=generator)[:k]
            for _ in range(batch_size * seq_len)
        ]
    ).view(batch_size, seq_len, k)
    filtered = torch.rand(batch_size, seq_len, k, generator=generator) < 0.3
    filtered[..., 0] = False  # the likeliest id is always kept
    return ids.masked_fill(filtered, -1)


def _sampler_support_reference(logits, support):
    """Log-softmax over each position's support ids, ``-inf`` at filtered slots."""
    valid = support >= 0
    z = (
        logits.float()
        .gather(-1, support.clamp(min=0))
        .masked_fill(~valid, -float("inf"))
    )
    log_norm = z.logsumexp(-1, keepdim=True)
    return z - torch.where(torch.isneginf(log_norm), 0.0, log_norm)


@pytest.mark.parametrize("chunk_size", [None, 2])
def test_sampler_support_logprob_matches_the_renormalized_support(chunk_size):
    """Exact sampler replay: renormalize over the captured S_q, no vocab top-k."""
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 11, dtype=torch.float64).float().requires_grad_(True)
    support = _sampler_support(2, 5, 11, 4)
    support[1, 4] = -1  # a position without support (e.g. padding) stays finite-free
    actual = SamplerSupportLogprob.apply(logits, support, 0, None, chunk_size, False)
    expected = _sampler_support_reference(logits, support)
    torch.testing.assert_close(actual, expected)
    assert torch.isneginf(actual[1, 4]).all() and not actual.isnan().any()

    finite = torch.isfinite(expected)
    weights = torch.randn(expected.shape)
    grad = torch.autograd.grad(actual.where(finite, 0.0).mul(weights).sum(), logits)[0]
    reference = torch.autograd.grad(
        expected.where(finite, 0.0).mul(weights).sum(), logits
    )[0]
    torch.testing.assert_close(grad, reference)


@pytest.mark.parametrize(
    ("head", "sampled_in_head", "expected"),
    [
        # vLLM's small-batch top-k path keeps a tie the full head left out, and
        # the sampler drew it: drop the position, don't raise.
        ("full", False, False),
        ("full", True, True),
        # A head with a -inf slot holds every kept token: a miss is corruption.
        ("filtered", False, None),
        ("filtered", True, True),
    ],
)
def test_check_sampler_support_drops_a_tie_left_out_of_a_full_head(
    head, sampled_in_head, expected
):
    ids = torch.tensor([[[0, 1, 2, 3], [4, 5, 6, 7]]])
    # Position 1's head misses 5e-5 of the sampler's mass, under the 1e-4
    # tolerance; the full head's last slot is a finite near-zero entry.
    last = 5e-5 if head == "full" else 0.0
    probs = torch.tensor([[[0.4, 0.3, 0.2, 0.1], [0.5, 0.3, 0.19995 - last, last]]])
    input_ids = torch.tensor([[0, 5 if sampled_in_head else 8]])
    args = (input_ids, ids, probs.log(), torch.ones(1, 2))
    if expected is None:
        with pytest.raises(ValueError, match="not in its captured sampler support"):
            check_sampler_support(*args)
        return
    complete = check_sampler_support(*args)
    assert complete.tolist() == [[True, expected]]


def _run_sampler_support_tp_gloo(rank, world_size, init_file):
    """TP=2: one all-reduce of the K gathered logits per chunk, nothing vocabulary-sized."""
    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=120),
    )
    dist = torch.distributed
    originals = {
        name: getattr(dist, name)
        for name in ("all_reduce", "all_gather", "all_to_all", "all_to_all_single")
    }
    calls = []

    def spy(name):
        def wrapped(*args, **kwargs):
            calls.append((name, args[0].numel()))
            return originals[name](*args, **kwargs)

        return wrapped

    for name in originals:
        setattr(dist, name, spy(name))
    try:
        batch_size, seq_len, vocab_size, k = 2, 6, 16, 4
        local_vocab = vocab_size // world_size
        generator = torch.Generator().manual_seed(3)
        full = torch.randn(batch_size, seq_len, vocab_size, generator=generator)
        full = full.to(torch.bfloat16).requires_grad_(True)
        support = _sampler_support(batch_size, seq_len, vocab_size, k, generator)
        local = full.detach()[..., rank * local_vocab : (rank + 1) * local_vocab]
        local = local.clone().requires_grad_(True)
        actual = SamplerSupportLogprob.apply(
            local, support, rank * local_vocab, dist.group.WORLD, 4, False
        )
        assert [name for name, _ in calls] == ["all_reduce"] * 2, calls
        assert all(numel <= batch_size * 4 * k for _, numel in calls), calls

        expected = _sampler_support_reference(full, support)
        torch.testing.assert_close(actual, expected.detach())
        finite = torch.isfinite(expected)
        actual.where(finite, 0.0).sum().backward()
        expected.where(finite, 0.0).sum().backward()
        torch.testing.assert_close(
            local.grad,
            full.grad[..., rank * local_vocab : (rank + 1) * local_vocab],
        )
        assert [name for name, _ in calls] == ["all_reduce"] * 2, calls
    finally:
        for name, fn in originals.items():
            setattr(dist, name, fn)
        torch.distributed.destroy_process_group()


def test_sampler_support_logprob_tp_gloo(tmp_path):
    torch.multiprocessing.spawn(
        _run_sampler_support_tp_gloo,
        args=(2, str(tmp_path / "gloo-init")),
        nprocs=2,
        join=True,
    )


def _score_centering_packed_inputs():
    torch.manual_seed(13)
    full = torch.randn(2, 8, 12, requires_grad=True)
    ids = torch.randint(0, 12, (2, 8, 3))
    packed = torch.cat(
        [
            torch.cat([full[i : i + 1, :n], full.new_zeros(1, p - n, 12)], dim=1)
            for i, (n, p) in enumerate([(5, 8), (7, 12)])
        ],
        dim=1,
    )
    data = {
        "input_ids": ids[..., 0],
        "sampler_topk_token_ids": ids,
        "sampler_topk_logprobs": torch.zeros_like(ids, dtype=torch.float32),
    }
    return full, ids, packed * 1.0, data  # non-leaf logits, as in training


@pytest.fixture
def single_rank_gloo_group(tmp_path):
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'init'}", rank=0, world_size=1
    )
    yield torch.distributed.group.WORLD
    torch.distributed.destroy_process_group()


@pytest.mark.parametrize(
    "reuse,chunk_size", [(False, 2), (True, 2), (True, None)], ids=str
)
def test_packed_logits_reuse_follows_the_flag_and_chunking(
    single_rank_gloo_group, monkeypatch, reuse, chunk_size
):
    """The chunked logprob reuses the logits' storage only when asked and chunked."""
    from types import SimpleNamespace

    from nemo_rl.algorithms.loss import loss_input as loss_input_module
    from nemo_rl.algorithms.loss.interfaces import LossInputType

    seen = []
    original = loss_input_module.from_parallel_logits_to_logprobs_packed_sequences

    def spy(*args, **kwargs):
        seen.append(kwargs["reuse_logits_storage"])
        return original(*args, **kwargs)

    monkeypatch.setattr(
        loss_input_module, "from_parallel_logits_to_logprobs_packed_sequences", spy
    )
    _, _, logits, data = _score_centering_packed_inputs()
    loss_fn = SimpleNamespace(input_type=LossInputType.LOGPROB, score_centering=False)
    loss_input_module.prepare_packed_loss_input(
        logits,
        data,
        loss_fn,
        (0, 5, 12),
        (0, 8, 20),
        vocab_parallel_rank=0,
        vocab_parallel_group=single_rank_gloo_group,
        chunk_size=chunk_size,
        reuse_logits_storage=reuse,
    )
    assert seen == [reuse and chunk_size is not None]


def test_score_centering_chunked_grad_with_activation_logits(single_rank_gloo_group):
    """Both consumers of the packed logits get their grad from the original values."""
    from types import SimpleNamespace

    from nemo_rl.algorithms.loss.interfaces import LossInputType
    from nemo_rl.algorithms.loss.loss_input import prepare_packed_loss_input

    full, ids, logits, data = _score_centering_packed_inputs()
    loss_fn = SimpleNamespace(input_type=LossInputType.LOGPROB, score_centering=True)
    prepared, _ = prepare_packed_loss_input(
        logits,
        data,
        loss_fn,
        (0, 5, 12),
        (0, 8, 20),
        vocab_parallel_rank=0,
        vocab_parallel_group=single_rank_gloo_group,
        chunk_size=2,
    )
    mask = torch.zeros(2, 7, 1)
    mask[0, :4] = 1
    mask[1, :6] = 1
    actual = (prepared["policy_logprobs_at_sampler_topk"] * mask).sum()
    actual = actual + (prepared["next_token_logprobs"] * mask[..., 0]).sum()
    actual.backward()

    ref = full.detach().double().requires_grad_(True)
    log_p = ref[:, :-1].log_softmax(-1)
    expected = (log_p.gather(-1, ids[:, 1:]) * mask).sum()
    expected = expected + (log_p.gather(-1, ids[:, 1:, :1]) * mask).sum()
    expected.backward()
    torch.testing.assert_close(full.grad, ref.grad.float(), atol=1e-6, rtol=1e-5)


def _run_sampling_filter_chunk_equivalence(rank, tp_size, init_file):
    """Compare chunked with unchunked training logprobs under top-k/top-p filters.

    Covers the filtered logprobs and the unfiltered ones of the reference-KL
    penalty, their gradients, and a last chunk shorter than the chunk size.
    """
    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=tp_size,
        timeout=timedelta(seconds=120),
    )
    try:
        vocab = 64
        shard = slice(rank * vocab // tp_size, (rank + 1) * vocab // tp_size)
        loss_fn = SimpleNamespace(
            input_type=LossInputType.LOGPROB, reference_policy_kl_penalty=0.1
        )
        torch.manual_seed(7)
        input_ids = torch.randint(0, vocab, (2, 8))
        full = torch.randn(2, 8, vocab)
        # Every other target is the most likely token, which every filter keeps.
        input_ids[:, 1::2] = full[:, 0:-1:2].argmax(-1)
        weights = torch.randn(2, 7)
        # Rows of 5 and 7 tokens, padded to 8 and 12, as one packed row.
        boundaries = ((0, 5, 12), (0, 8, 20))
        packed = torch.cat(
            [
                torch.cat([full[i : i + 1, :n], full.new_zeros(1, p - n, vocab)], dim=1)
                for i, (n, p) in enumerate([(5, 8), (7, 12)])
            ],
            dim=1,
        )

        def run(is_packed, dtype, sampling_params, chunk_size):
            logits = (packed if is_packed else full)[..., shard].to(dtype)
            logits = logits.clone().requires_grad_()
            prepare = prepare_packed_loss_input if is_packed else prepare_loss_input
            loss_input, data = prepare(
                logits * 1.0,  # non-leaf logits, as in training
                {"input_ids": input_ids},
                loss_fn,
                *(boundaries if is_packed else ()),
                vocab_parallel_rank=rank,
                vocab_parallel_group=torch.distributed.group.WORLD,
                sampling_params=sampling_params,
                chunk_size=chunk_size,
            )
            filtered = loss_input["next_token_logprobs"]
            unfiltered = data["curr_logprobs_unfiltered"]
            kept = torch.isfinite(filtered)
            (filtered_grad,) = torch.autograd.grad(
                (filtered.where(kept, 0.0) * weights).sum(), logits, retain_graph=True
            )
            (unfiltered_grad,) = torch.autograd.grad(
                (unfiltered * weights).sum(), logits
            )
            return filtered, unfiltered, filtered_grad, unfiltered_grad

        def spy(kernel):
            return patch.object(kernel, "apply", wraps=kernel.apply)

        filters = (
            TrainingSamplingParams(top_k=8),
            TrainingSamplingParams(top_p=0.9),
            TrainingSamplingParams(top_k=8, top_p=0.9),
        )
        for case in itertools.product(
            (False, True), (torch.float32, torch.bfloat16), filters
        ):
            unchunked = run(*case, chunk_size=None)
            with (
                spy(ChunkedDistributedLogprobWithSampling) as filtered_kernel,
                spy(ChunkedDistributedLogprob) as unfiltered_kernel,
            ):
                # 6 divides neither sequence length (8 unpacked, 20 packed).
                chunked = run(*case, chunk_size=6)
            assert filtered_kernel.call_count == 1, case
            assert unfiltered_kernel.call_count == 1, case
            # The filtered gradient is only compared at targets that the filter keeps.
            assert torch.isfinite(unchunked[0]).sum() >= 5, case
            for actual, expected in zip(chunked, unchunked):
                torch.testing.assert_close(
                    actual, expected, msg=lambda message: f"{case}: {message}"
                )
        if tp_size > 1:
            # One packed row times a chunk size of 3 is not divisible by tp_size.
            with pytest.raises(ValueError, match="divisible by the tensor parallel"):
                run(True, torch.float32, filters[0], chunk_size=3)
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("tp_size", [1, 2])
def test_sampling_filter_chunk_equivalence_gloo(tmp_path, tp_size):
    """Top-k/top-p training honors logprob_chunk_size without changing the result."""
    torch.multiprocessing.spawn(
        _run_sampling_filter_chunk_equivalence,
        args=(tp_size, str(tmp_path / "gloo-init")),
        nprocs=tp_size,
        join=True,
    )


@pytest.mark.parametrize("top_k,top_p", [(8, 1.0), (None, 0.9), (8, 0.9)])
def test_chunked_sampling_logprob_matches_autograd_on_the_filtered_logits(
    single_rank_gloo_group, top_k, top_p
):
    """The chunked top-k/top-p logprobs and their gradient match autograd on the filtered logits."""
    torch.manual_seed(11)
    vocab = 32
    logits = torch.randn(2, 7, vocab, requires_grad=True)
    target = torch.randint(0, vocab, (2, 7))
    # Every other target is the most likely token, which every filter keeps.
    target[:, ::2] = logits[:, ::2].argmax(-1)
    weights = torch.randn(2, 7)

    filtered, _ = apply_top_k_top_p(logits, top_k=top_k, top_p=top_p)
    expected = filtered.log_softmax(-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)

    # 2 batch rows times a chunk size of 3: the 14 logit rows form chunks of 6, 6 and 2.
    actual = ChunkedDistributedLogprobWithSampling.apply(
        logits, target, single_rank_gloo_group, top_k, top_p, 3, False
    )
    torch.testing.assert_close(actual, expected)

    (actual_grad,) = torch.autograd.grad(actual, logits, grad_outputs=weights)
    (expected_grad,) = torch.autograd.grad(expected, logits, grad_outputs=weights)
    torch.testing.assert_close(actual_grad, expected_grad)


def test_replay_reference_kl_chunks_the_packed_logits_in_their_dtype(
    single_rank_gloo_group,
):
    """Under sampler replay, the packed reference-KL pass chunks the logits in their own dtype."""
    _, _, packed, data = _score_centering_packed_inputs()
    data.update(token_mask=torch.ones(2, 8), sample_mask=torch.ones(2))
    loss_fn = SimpleNamespace(
        input_type=LossInputType.LOGPROB, reference_policy_kl_penalty=0.1
    )
    weights = torch.randn(2, 7)

    def run(chunk_size):
        logits = packed.detach().to(torch.bfloat16).requires_grad_()
        with patch.object(
            ChunkedDistributedLogprob, "apply", wraps=ChunkedDistributedLogprob.apply
        ) as kernel:
            _, out = prepare_packed_loss_input(
                logits * 1.0,  # non-leaf logits, as in training
                dict(data),
                loss_fn,
                (0, 5, 12),
                (0, 8, 20),
                vocab_parallel_rank=0,
                vocab_parallel_group=single_rank_gloo_group,
                sampling_params=TrainingSamplingParams(
                    top_k=8, top_p=0.9, sampler_replay=True
                ),
                chunk_size=chunk_size,
            )
        unfiltered = out["curr_logprobs_unfiltered"]
        (grad,) = torch.autograd.grad((unfiltered * weights).sum(), logits)
        return kernel, unfiltered, grad

    _, *unchunked = run(None)
    kernel, *chunked = run(6)
    # One chunked call on the bf16 logits themselves, not on a float32 copy.
    assert kernel.call_count == 1
    assert kernel.call_args.args[0].dtype == torch.bfloat16
    for actual, expected in zip(chunked, unchunked):
        torch.testing.assert_close(actual, expected)
