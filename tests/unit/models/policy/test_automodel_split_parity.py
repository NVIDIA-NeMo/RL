# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Multi-GPU AutoModel split-API parity, paired with MCore's split parity suite.

Runs the same GRPO batches through ``Policy.train()`` and through the
``begin_train_step`` / ``train_microbatch`` / ``finish_train_step`` path on two
policies built from the same checkpoint, and compares the loss, the grad norm
and every per-microbatch metric of each optimizer step.
"""

import itertools
import math
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import ray
import torch
from torch.distributed.tensor import DTensor
from transformers import AutoConfig

pytest.importorskip("nemo_automodel")

from nemo_rl.algorithms.loss import ClippedPGLossConfig, ClippedPGLossFn
from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.data_plane.column_io import kv_first_write, write_columns
from nemo_rl.data_plane.preshard import shard_meta_for_dp
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.virtual_cluster import RayVirtualCluster
from nemo_rl.models.generation import configure_generation_config
from nemo_rl.models.policy import PytorchOptimizerConfig
from nemo_rl.models.policy.lm_policy import Policy
from nemo_rl.models.policy.tq_policy import TQPolicy, _aggregate_train_results
from tests.unit.models.policy.test_automodel_worker import (
    create_test_config,
    update_lora_config,
)

pytestmark = pytest.mark.automodel

NUM_GPUS = 2
NUM_STEPS = 2
SEQ_LEN = 64
# The two policies are separate processes on the same GPUs. Deterministic
# kernels keep them this close; a normalization or grad-path divergence is
# orders of magnitude larger.
RTOL = 1e-5
ATOL = 1e-7


@pytest.fixture
def tiny_moe_model_path(tiny_fp32_model_path, tmp_path):
    """Native MoE with real expert dispatch; reuse the existing test tokenizer."""
    from transformers import AutoTokenizer, Qwen3MoeConfig, Qwen3MoeForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(tiny_fp32_model_path)
    config = Qwen3MoeConfig(
        vocab_size=len(tokenizer),
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        num_experts=4,
        num_experts_per_tok=2,
        router_aux_loss_coef=0.0,
        tie_word_embeddings=False,
    )
    model = Qwen3MoeForCausalLM(config)
    path = tmp_path / "tiny_moe"
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path


def _make_policy(
    model_name: str,
    cluster_name: str,
    *,
    expert_parallel_size: int,
    logprob_chunk_size: int | None,
    context_parallel_size: int = 1,
    precision: str = "bfloat16",
    torch_moe: bool = False,
    packed: bool = False,
    pipeline_parallel_size: int = 1,
    microbatches_per_step: int | None = None,
    dynamic_batching: bool = False,
    batch_size: int = 4,
    sequence_length: int = SEQ_LEN,
    sequence_length_round: int = 4,
    optimizer: PytorchOptimizerConfig | None = None,
    lora_targets: tuple[str, ...] = (),
    router_replay: bool = False,
    donor: Path | None = None,
    resume: Path | None = None,
) -> tuple[Policy, RayVirtualCluster]:
    cluster = RayVirtualCluster(
        name=cluster_name,
        bundle_ct_per_node_list=[NUM_GPUS],
        use_gpus=True,
        num_gpus_per_node=NUM_GPUS,
        max_colocated_worker_groups=1,
    )
    config = create_test_config(
        model_name,
        cp=context_parallel_size,
        precision=precision,
        expert_parallel_size=expert_parallel_size,
        activation_checkpointing=bool(lora_targets),
    )
    if optimizer is not None:
        config["optimizer"] = optimizer
    if router_replay:
        config["router_replay"] = {"enabled": True}
        config["generation"].update(backend="vllm", vllm_cfg={})
    automodel_cfg = config["automodel_cfg"]
    if pipeline_parallel_size > 1:
        automodel_cfg["pipeline_parallel_size"] = pipeline_parallel_size
        automodel_cfg["defer_fsdp_grad_sync"] = False
        automodel_cfg["pipeline"] = {
            "microbatches_per_step": microbatches_per_step or pipeline_parallel_size
        }
    if lora_targets:
        update_lora_config(
            config,
            target_modules=list(lora_targets),
            match_all_linear=False,
            use_triton=False,
        )
        if donor is not None:
            automodel_cfg["lora_cfg"]["restore_from"] = str(donor)
    if expert_parallel_size == 1:
        # Shipped dense recipes omit the key; setup treats that as EP=1.
        del automodel_cfg["expert_parallel_size"]
    else:
        backend = {
            "_target_": "nemo_automodel.components.models.common.utils.BackendConfig",
            "attn": "te",
            "linear": "te",
            "rms_norm": "te",
            "experts": "gmm",
            "dispatcher": "hybridep",
            "rope_fusion": False,
            "enable_hf_state_dict_adapter": True,
        }
        if torch_moe:
            backend.update(
                attn="sdpa",
                linear="torch",
                rms_norm="torch",
                experts="torch",
                dispatcher="torch",
            )
        automodel_cfg["automodel_kwargs"] = {"backend": backend}
    automodel_cfg["deterministic"] = True
    automodel_cfg["env_vars"] = {
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "NVTE_ALLOW_NONDETERMINISTIC_ALGO": "0",
    }
    config["dynamic_batching"].update(
        enabled=dynamic_batching,
        train_mb_tokens=sequence_length,
        logprob_mb_tokens=2 * sequence_length,
        sequence_length_round=sequence_length_round,
    )
    config["train_global_batch_size"] = batch_size
    config["train_micro_batch_size"] = 2 if dynamic_batching else 1
    if pipeline_parallel_size > 1:
        config["logprob_batch_size"] = config["train_micro_batch_size"]
        config["max_total_sequence_length"] = sequence_length
    config["make_sequence_length_divisible_by"] = sequence_length_round
    config["logprob_chunk_size"] = logprob_chunk_size
    if packed:
        config["train_global_batch_size"] = 8
        config["make_sequence_length_divisible_by"] = 1
        # SGD lets the parameter delta reflect the gradient directly. A first
        # Adam update amplifies even small BF16 rounding around zero.
        config["optimizer"] = {"name": "torch.optim.SGD", "kwargs": {"lr": 0.05}}
        config["sequence_packing"] = {
            "enabled": True,
            "train_mb_tokens": 64,
            "logprob_mb_tokens": 96,
            "algorithm": "modified_first_fit_decreasing",
        }
    tokenizer = get_tokenizer(config["tokenizer"])
    config["generation"] = configure_generation_config(config["generation"], tokenizer)
    policy_class = TQPolicy if dynamic_batching else Policy
    extra = (
        {
            "dp_cfg": {
                "enabled": True,
                "impl": "transfer_queue",
                "backend": "simple",
                "claim_meta_poll_interval_s": 0.5,
                "simple": {"storage_capacity": 1024, "num_storage_units": 1},
            }
        }
        if dynamic_batching
        else {}
    )
    policy = policy_class(
        cluster=cluster,
        config=config,
        tokenizer=tokenizer,
        init_reference_model=dynamic_batching or bool(lora_targets),
        weights_path=resume / "weights" if resume else None,
        optimizer_path=resume / "optimizer" if resume else None,
        **extra,
    )
    return policy, cluster


def _make_grpo_batch(
    batch_size: int, *, sequence_length: int = SEQ_LEN
) -> BatchedDataDict:
    """Deterministic batch with ragged lengths, a masked prefix and a masked row."""
    generator = torch.Generator().manual_seed(731)
    input_ids = torch.randint(
        100, 1000, (batch_size, sequence_length), generator=generator
    )
    lengths = torch.tensor(
        [sequence_length - 3 * (row % 4) for row in range(batch_size)],
        dtype=torch.int32,
    )
    attention_mask = (torch.arange(sequence_length)[None, :] < lengths[:, None]).float()
    token_mask = attention_mask.clone()
    token_mask[:, :8] = 0
    sample_mask = torch.ones(batch_size)
    sample_mask[-1] = 0
    return BatchedDataDict(
        {
            "input_ids": input_ids,
            "input_lengths": lengths,
            "attention_mask": attention_mask,
            "token_mask": token_mask,
            "sample_mask": sample_mask,
            "advantages": torch.randn(batch_size, sequence_length, generator=generator),
        }
    )


def _logprob_inputs(data: BatchedDataDict) -> BatchedDataDict:
    keys = ["input_ids", "input_lengths", "attention_mask"]
    if "routed_experts" in data:
        keys.append("routed_experts")
    return BatchedDataDict({key: data[key] for key in keys})


def _add_logprobs(policy: Policy, data: BatchedDataDict) -> None:
    """Add logprob fields derived from the untrained policy's own logprobs."""
    policy.prepare_for_lp_inference()
    logprobs = policy.get_logprobs(_logprob_inputs(data))["logprobs"].float().cpu()
    data["prev_logprobs"] = logprobs
    data["generation_logprobs"] = logprobs - 0.02
    data["reference_policy_logprobs"] = logprobs + 0.01


def _loss_fns() -> list[ClippedPGLossFn]:
    """Both normalizations, with the policy ratio forced to one and computed."""
    return [
        ClippedPGLossFn(
            ClippedPGLossConfig(
                normalization=normalization,
                reference_policy_kl_penalty=0.01,
                force_on_policy_ratio=force_on_policy_ratio,
                use_importance_sampling_correction=True,
            )
        )
        for normalization, force_on_policy_ratio in itertools.product(
            ("global_token_mean", "sequence_mean"), (True, False)
        )
    ]


def _run_sync(
    policy: Policy, data: BatchedDataDict, *, gbs: int | None = None
) -> list[dict[str, Any]]:
    policy.prepare_for_training()
    return [
        policy.train(data, loss_fn, gbs=gbs)
        for loss_fn in _loss_fns()
        for _step in range(NUM_STEPS)
    ]


def _dispatch_batch(
    policy: Policy, data: BatchedDataDict, *, uneven_packs: bool = False
) -> None:
    worker_group = policy.worker_group
    shards = policy._shard_for_train(data, data.size)
    if uneven_packs:
        assert sorted(shard.size for shard in shards) == [1, 3]
        # Split the three-row rank's pack to exercise dummy participation on
        # the other rank. The production planner balances pack counts.
        for shard in shards:
            if shard.size == 3:
                shard.micro_batch_indices = [[(0, 1), (1, 3)]]
                lengths = shard["input_lengths"]
                shard.micro_batch_lengths = [[int(lengths[0]), int(lengths[1:].sum())]]
    worker_group.get_all_worker_results(
        worker_group.run_all_workers_sharded_data(
            "train_microbatch",
            data=shards,
            in_sharded_axes=["data_parallel"],
            replicate_on_axes=[
                "context_parallel",
                "tensor_parallel",
                "pipeline_parallel",
            ],
            output_is_replicated=[
                "context_parallel",
                "tensor_parallel",
                "pipeline_parallel",
            ],
        )
    )


def _slice_to_seq_len(data: BatchedDataDict, seq_len: int) -> BatchedDataDict:
    """Trim sequence-axis tensors to ``seq_len`` to vary sequence lengths across chunks."""
    trimmed = {}
    for key, value in data.items():
        if isinstance(value, torch.Tensor) and value.ndim >= 2:
            trimmed[key] = value[:, :seq_len].clone()
        elif key == "input_lengths":
            trimmed[key] = value.clamp(max=seq_len).clone()
        else:
            trimmed[key] = value.clone() if isinstance(value, torch.Tensor) else value
    return BatchedDataDict(trimmed)


def _run_split(
    policy: Policy,
    data: BatchedDataDict,
    *,
    partial_dispatch: bool = False,
    varying_chunk_seqlen: bool = False,
    interleaved_logprobs: bool = True,
) -> list[dict[str, Any]]:
    """Drive the worker split API the way TQPolicy does, minus the TQ data plane.

    The first step of each loss is opened, dispatched and aborted once.
    When ``interleaved_logprobs`` is True, every step runs logprob inference
    before committing the accumulated gradients (exercising streaming SC).
    """
    worker_group = policy.worker_group
    gbs = policy.cfg["train_global_batch_size"]
    mbs = policy.cfg["train_micro_batch_size"]
    policy.prepare_for_training()
    results = []
    midpoint = data.size // 2
    if partial_dispatch:
        first_chunk = data.slice(0, midpoint)
        second_chunk = data.slice(midpoint, data.size)
        if varying_chunk_seqlen:
            # Trim the first chunk to a shorter aligned length so streaming
            # dispatches exercise changing sequence lengths under CP=2.
            first_seq_len = (
                (int(first_chunk["input_lengths"].max().item()) + 31) // 32
            ) * 32
            first_chunk = _slice_to_seq_len(first_chunk, first_seq_len)
        batches: tuple[BatchedDataDict, ...] = (first_chunk, second_chunk)
    else:
        batches = (data,)
    for loss_fn in _loss_fns():
        for step in range(NUM_STEPS):
            for abort in [True, False] if step == 0 else [False]:
                ray.get(
                    worker_group.run_all_workers_single_data(
                        "begin_train_step_presharded",
                        loss_fn=loss_fn,
                        gbs=gbs,
                        mbs=mbs,
                    )
                )
                for batch in batches:
                    _dispatch_batch(policy, batch)
                if abort:
                    ray.get(
                        worker_group.run_all_workers_single_data(
                            "abort_train_step_presharded"
                        )
                    )
            if interleaved_logprobs:
                policy.prepare_for_lp_inference(keep_train_buffers=True)
                policy.get_logprobs(_logprob_inputs(data))
                if policy.cfg["automodel_cfg"]["lora_cfg"]["enabled"]:
                    policy.get_reference_policy_logprobs(_logprob_inputs(data))
                policy.prepare_for_training()
            finish_results = ray.get(
                worker_group.run_all_workers_single_data("finish_train_step_presharded")
            )
            leaders = [r for r in finish_results if r["is_replica_leader"]]
            results.append(_aggregate_train_results(leaders))
    return results


@pytest.mark.hf_gated
@pytest.mark.timeout(900)
@pytest.mark.parametrize("expert_parallel_size", [1, 2], ids=["dense", "moe_ep2"])
@pytest.mark.parametrize("logprob_chunk_size", [None, 16])
def test_full_batch_split_matches_sync_train(
    request, expert_parallel_size, logprob_chunk_size
):
    """Loss, grad norm and per-microbatch metrics of SC steps equal ``train()``.

    Two updates per loss function exercise optimizer and scheduler progression,
    with two microbatches per rank and a masked sample, with and without chunked
    training logprobs. Network TQ and live refits are covered by L1.
    """
    if torch.cuda.device_count() < NUM_GPUS:
        pytest.skip("Requires two CUDA GPUs")
    model_path = str(
        request.getfixturevalue(
            "tiny_llama_model_path"
            if expert_parallel_size == 1
            else "tiny_moe_model_path"
        )
    )
    case = f"ep{expert_parallel_size}-chunk{logprob_chunk_size}"

    # Two fresh policies from the same checkpoint have identical initial weights
    # and optimizer state; the sync one is torn down first so both paths see the
    # same GPU memory conditions.
    policy, cluster = _make_policy(
        model_path,
        f"automodel-parity-sync-{case}",
        expert_parallel_size=expert_parallel_size,
        logprob_chunk_size=logprob_chunk_size,
    )
    data = _make_grpo_batch(policy.cfg["train_global_batch_size"])
    try:
        _add_logprobs(policy, data)
        sync_results = _run_sync(policy, data)
    finally:
        policy.shutdown()
        cluster.shutdown()

    policy, cluster = _make_policy(
        model_path,
        f"automodel-parity-split-{case}",
        expert_parallel_size=expert_parallel_size,
        logprob_chunk_size=logprob_chunk_size,
    )
    try:
        split_results = _run_split(policy, data)
    finally:
        policy.shutdown()
        cluster.shutdown()

    _assert_step_metrics_match(sync_results, split_results)


def _assert_step_metrics_match(
    sync_results,
    split_results,
    *,
    partial_dispatch: bool = False,
    rtol: float = RTOL,
    atol: float = ATOL,
) -> None:
    assert len(split_results) == len(sync_results) == NUM_STEPS * len(_loss_fns())
    for step, (sync_r, split_r) in enumerate(zip(sync_results, split_results)):
        for key in ("loss", "grad_norm"):
            torch.testing.assert_close(
                split_r[key].float(),
                sync_r[key].float(),
                rtol=rtol,
                atol=atol,
                msg=f"step {step}: {key} diverged "
                f"(sync={sync_r[key]}, split={split_r[key]})",
            )
        sync_mb = sync_r["all_mb_metrics"]
        split_mb = split_r["all_mb_metrics"]
        assert set(split_mb) == set(sync_mb), (
            f"step {step}: metric coverage differs: "
            f"sync-only={set(sync_mb) - set(split_mb)}, "
            f"split-only={set(split_mb) - set(sync_mb)}"
        )
        for key in sorted(sync_mb):
            expected, actual = sync_mb[key], split_mb[key]
            if partial_dispatch:
                # Partial dispatch changes the sample order when gathering by rank.
                expected, actual = sorted(expected), sorted(actual)
            assert actual == pytest.approx(expected, rel=rtol, abs=atol, nan_ok=True), (
                f"step {step}: metric {key!r} diverged "
                f"(sync={sync_mb[key]}, split={split_mb[key]})"
            )


def _local_weights(policy: Policy) -> list[dict[str, torch.Tensor]]:
    return [
        {
            name: (tensor.to_local() if isinstance(tensor, DTensor) else tensor).cpu()
            for name, tensor in weights.items()
        }
        for weights in ray.get(
            policy.worker_group.run_all_workers_single_data("return_state_dict")
        )
    ]


@pytest.fixture
def tiny_fp32_model_path(tmp_path):
    """Build a dense checkpoint and tokenizer without downloading test assets."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
    vocab.update({f"token_{i}": i for i in range(4, 1024)})
    config = LlamaConfig(
        vocab_size=len(vocab),
        hidden_size=64,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        pad_token_id=0,
        tie_word_embeddings=False,
    )
    LlamaForCausalLM(config).save_pretrained(tmp_path)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")),
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
    )
    tokenizer.save_pretrained(tmp_path)
    return tmp_path


@pytest.mark.timeout(900)
def test_partial_dispatch_matches_fp32_sync_train(tiny_fp32_model_path) -> None:
    if torch.cuda.device_count() < NUM_GPUS:
        pytest.skip("Requires two CUDA GPUs")
    model_path = str(tiny_fp32_model_path)
    policy, cluster = _make_policy(
        model_path,
        "automodel-parity-fp32-sync",
        expert_parallel_size=1,
        logprob_chunk_size=None,
        precision="float32",
    )
    data = _make_grpo_batch(policy.cfg["train_global_batch_size"])
    try:
        _add_logprobs(policy, data)
        sync_results = _run_sync(policy, data)
        sync_weights = _local_weights(policy)
    finally:
        policy.shutdown()
        cluster.shutdown()

    policy, cluster = _make_policy(
        model_path,
        "automodel-parity-fp32-split",
        expert_parallel_size=1,
        logprob_chunk_size=None,
        precision="float32",
    )
    try:
        split_results = _run_split(policy, data, partial_dispatch=True)
        split_weights = _local_weights(policy)
    finally:
        policy.shutdown()
        cluster.shutdown()

    assert all(result["grad_norm"] > 0 for result in sync_results)
    _assert_step_metrics_match(sync_results, split_results, partial_dispatch=True)
    for expected, actual in zip(sync_weights, split_weights, strict=True):
        torch.testing.assert_close(actual, expected, rtol=RTOL, atol=ATOL)


@pytest.mark.timeout(900)
def test_packed_streaming_matches_full_batch(tiny_fp32_model_path) -> None:
    if torch.cuda.device_count() < NUM_GPUS:
        pytest.skip("Requires two CUDA GPUs")
    data = _make_grpo_batch(8)
    data["input_lengths"] = torch.tensor([56, 33, 12, 10, 58, 31, 11, 10])
    data["attention_mask"] = (
        torch.arange(SEQ_LEN)[None, :] < data["input_lengths"][:, None]
    ).float()
    data["token_mask"] = data["attention_mask"].clone()
    data["token_mask"][:, :8] = 0
    results = []
    final_weights = []
    for streaming in (False, True):
        policy, cluster = _make_policy(
            str(tiny_fp32_model_path),
            f"automodel-packed-parity-{streaming}",
            expert_parallel_size=1,
            logprob_chunk_size=None,
            packed=True,
        )
        try:
            ray.get(
                policy.worker_group.run_all_workers_single_data(
                    "configure_sequence_packing"
                )
            )
            if not streaming:
                _add_logprobs(policy, data)
            worker_group = policy.worker_group
            policy.prepare_for_training()
            initial_weights = _local_weights(policy)
            loss_fn = ClippedPGLossFn(
                ClippedPGLossConfig(
                    normalization="global_token_mean", force_on_policy_ratio=True
                )
            )
            ray.get(
                worker_group.run_all_workers_single_data(
                    "begin_train_step_presharded", loss_fn=loss_fn
                )
            )
            if streaming:
                for offset in (0, 4):
                    _dispatch_batch(
                        policy, data.slice(offset, offset + 4), uneven_packs=True
                    )
            else:
                _dispatch_batch(policy, data)
            finished = ray.get(
                worker_group.run_all_workers_single_data("finish_train_step_presharded")
            )
            results.append(
                _aggregate_train_results(
                    [r for r in finished if r["is_replica_leader"]]
                )
            )
            final_weights.append(_local_weights(policy))
        finally:
            policy.shutdown()
            cluster.shutdown()

    full, streaming = results
    assert full["grad_norm"].item() > 0
    for key in ("loss", "grad_norm"):
        torch.testing.assert_close(streaming[key], full[key], atol=2e-4, rtol=2e-2)
    for initial, full_rank, streaming_rank in zip(
        initial_weights, *final_weights, strict=True
    ):
        full_update = torch.cat(
            [
                (full_rank[name].float() - value.float()).flatten()
                for name, value in initial.items()
            ]
        )
        streaming_update = torch.cat(
            [
                (streaming_rank[name].float() - value.float()).flatten()
                for name, value in initial.items()
            ]
        )
        update_norm = torch.linalg.vector_norm(full_update)
        assert update_norm > 0
        relative_update_error = (
            torch.linalg.vector_norm(streaming_update - full_update) / update_norm
        )
        assert relative_update_error < 0.02, (
            f"Relative BF16 optimizer-update error: {relative_update_error.item():.4f}"
        )


@pytest.mark.timeout(900)
def test_exhausted_tail_matches_direct_accepted_rows(
    tiny_fp32_model_path: Path,
) -> None:
    if torch.cuda.device_count() < NUM_GPUS:
        pytest.skip("Requires two CUDA GPUs")
    model_path = str(tiny_fp32_model_path)
    policy, cluster = _make_policy(
        model_path,
        "automodel-dapo-tail-sync",
        expert_parallel_size=1,
        logprob_chunk_size=None,
        precision="float32",
        batch_size=8,
    )
    accepted_rows = policy.cfg["train_global_batch_size"] // 2
    data = _make_grpo_batch(accepted_rows)
    try:
        _add_logprobs(policy, data)
        sync_results = _run_sync(policy, data, gbs=accepted_rows)
        sync_weights = _local_weights(policy)
    finally:
        policy.shutdown()
        cluster.shutdown()

    policy, cluster = _make_policy(
        model_path,
        "automodel-dapo-tail-split",
        expert_parallel_size=1,
        logprob_chunk_size=None,
        precision="float32",
        batch_size=8,
    )
    try:
        split_results = _run_split(policy, data)
        split_weights = _local_weights(policy)
    finally:
        policy.shutdown()
        cluster.shutdown()

    _assert_step_metrics_match(sync_results, split_results)
    for expected, actual in zip(sync_weights, split_weights, strict=True):
        torch.testing.assert_close(actual, expected, rtol=RTOL, atol=ATOL)


@pytest.mark.timeout(900)
def test_lora_warm_start_split_and_resume(
    tiny_fp32_model_path: Path, tmp_path: Path
) -> None:
    """Replay a nonzero donor and verify that resume preserves the reference."""
    if torch.cuda.device_count() < NUM_GPUS:
        pytest.skip("Requires two CUDA GPUs")
    donor = tmp_path / "donor"
    checkpoint = tmp_path / "checkpoint"

    @contextmanager
    def run(
        name: str, *, warm_start: bool, resume: Path | None = None
    ) -> Iterator[Policy]:
        policy, cluster = _make_policy(
            str(tiny_fp32_model_path),
            name,
            expert_parallel_size=1,
            logprob_chunk_size=None,
            precision="float32",
            lora_targets=("*_proj",),
            donor=donor if warm_start else None,
            resume=resume,
        )
        try:
            yield policy
        finally:
            policy.shutdown()
            cluster.shutdown()

    with run("lora-donor", warm_start=False) as policy:
        data = _make_grpo_batch(policy.cfg["train_global_batch_size"])
        _add_logprobs(policy, data)
        base = data["prev_logprobs"]
        policy.prepare_for_training()
        policy.train(data, _loss_fns()[0])
        policy.prepare_for_lp_inference()
        reference = policy.get_reference_policy_logprobs(_logprob_inputs(data))
        torch.testing.assert_close(reference["reference_logprobs"].float().cpu(), base)
        anchor = policy.get_logprobs(_logprob_inputs(data))["logprobs"].float().cpu()
        assert not torch.equal(anchor, base)
        policy.save_checkpoint(str(donor), is_final_checkpoint=True)
        policy.finalize_async_save()

    with run("lora-sync", warm_start=True) as policy:
        _add_logprobs(policy, data)
        torch.testing.assert_close(data["prev_logprobs"], anchor)
        data["reference_policy_logprobs"] = anchor
        expected = _run_sync(policy, data)
        expected_weights = _local_weights(policy)

    with run("lora-full-batch", warm_start=True) as policy:
        _assert_step_metrics_match(expected, _run_split(policy, data))
        torch.testing.assert_close(
            _local_weights(policy), expected_weights, rtol=RTOL, atol=ATOL
        )

    with run("lora-streaming", warm_start=True) as policy:
        actual = _run_split(policy, data, partial_dispatch=True)
        _assert_step_metrics_match(expected, actual, partial_dispatch=True)
        torch.testing.assert_close(
            _local_weights(policy), expected_weights, rtol=RTOL, atol=ATOL
        )
        policy.save_checkpoint(
            str(checkpoint / "weights"),
            str(checkpoint / "optimizer"),
            is_final_checkpoint=False,
        )
        policy.finalize_async_save()
        policy.train(data, _loss_fns()[0])
        uninterrupted = _local_weights(policy)

    with run("lora-resume", warm_start=True, resume=checkpoint) as policy:
        policy.prepare_for_lp_inference()
        reference = policy.get_reference_policy_logprobs(_logprob_inputs(data))
        torch.testing.assert_close(
            reference["reference_logprobs"].float().cpu(), anchor
        )
        live = policy.get_logprobs(_logprob_inputs(data))["logprobs"].cpu()
        assert not torch.equal(live, anchor)
        torch.testing.assert_close(
            _local_weights(policy), expected_weights, rtol=RTOL, atol=ATOL
        )
        policy.prepare_for_training()
        policy.train(data, _loss_fns()[0])
        torch.testing.assert_close(
            _local_weights(policy), uninterrupted, rtol=RTOL, atol=ATOL
        )


@pytest.mark.timeout(900)
@pytest.mark.parametrize(
    "lora_targets",
    [(), ("*_proj",), ("*_proj", "*experts")],
    ids=["full", "projections", "projections_and_experts"],
)
def test_partial_dispatch_moe_ep2(
    tiny_moe_model_path: Path, lora_targets: tuple[str, ...]
) -> None:
    if torch.cuda.device_count() < NUM_GPUS:
        pytest.skip("Requires two CUDA GPUs")
    policy, cluster = _make_policy(
        str(tiny_moe_model_path),
        "automodel-streaming-moe-ep2",
        expert_parallel_size=2,
        logprob_chunk_size=None,
        torch_moe=True,
        lora_targets=lora_targets,
    )
    data = _make_grpo_batch(policy.cfg["train_global_batch_size"])
    try:
        policy.run_all_workers_single_data("validate_sc_moe_gates")
        if lora_targets:
            policy.run_all_workers_single_data("validate_sc_lora")
        _add_logprobs(policy, data)
        results = _run_split(policy, data, partial_dispatch=True)
        if "*experts" in lora_targets:
            # Expert B matrices start at zero; projection gradients alone cannot pass.
            assert any(
                tensor.count_nonzero() > 0
                for shard in _local_weights(policy)
                for name, tensor in shard.items()
                if name.endswith("lora_down_B")
            )
    finally:
        policy.shutdown()
        cluster.shutdown()

    assert len(results) == len(_loss_fns()) * NUM_STEPS
    assert all(math.isfinite(result["loss"]) for result in results)
    assert all(
        math.isfinite(result["grad_norm"]) and result["grad_norm"] > 0
        for result in results
    )


CP_CASES = pytest.mark.parametrize(
    "expert_parallel_size,lora_targets",
    [
        pytest.param(1, (), id="dense"),
        pytest.param(2, (), id="moe_ep2"),
        pytest.param(1, ("*_proj",), id="dense_lora"),
        pytest.param(2, ("*experts",), id="moe_ep2_lora"),
    ],
)


def _save_initial_adapter(policy: Policy, tmp_path: Path) -> Path | None:
    """Share the random LoRA A initialization across independently created workers."""
    if not policy.cfg["automodel_cfg"]["lora_cfg"]["enabled"]:
        return None
    adapter = tmp_path / "initial_adapter"
    policy.save_checkpoint(str(adapter), is_final_checkpoint=True)
    policy.finalize_async_save()
    return adapter


@pytest.mark.timeout(900)
@CP_CASES
def test_full_batch_split_cp2_matches_cp1(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    expert_parallel_size: int,
    lora_targets: tuple[str, ...],
) -> None:
    """Chunked CP=2 matches unchunked CP=1 for dense and MoE/EP full-batch SC."""
    if torch.cuda.device_count() < NUM_GPUS:
        pytest.skip("Requires two CUDA GPUs")
    model_path = str(
        request.getfixturevalue(
            "tiny_fp32_model_path"
            if expert_parallel_size == 1
            else "tiny_moe_model_path"
        )
    )
    case = f"ep{expert_parallel_size}"
    router_replay = expert_parallel_size > 1 and bool(lora_targets)

    policy, cluster = _make_policy(
        model_path,
        f"automodel-cp1-split-{case}",
        expert_parallel_size=expert_parallel_size,
        logprob_chunk_size=None,
        context_parallel_size=1,
        lora_targets=lora_targets,
        router_replay=router_replay,
    )
    data = _make_grpo_batch(policy.cfg["train_global_batch_size"])
    try:
        if router_replay:
            # BF16 roundoff can flip top-k across CP layouts. Share expert IDs
            # while each policy still computes its own routing weights.
            config = AutoConfig.from_pretrained(model_path)
            scores = torch.rand(
                *data["input_ids"].shape,
                config.num_hidden_layers,
                config.num_experts,
                generator=torch.Generator().manual_seed(731),
            )
            data["routed_experts"] = scores.topk(config.num_experts_per_tok).indices
        adapter = _save_initial_adapter(policy, tmp_path)
        _add_logprobs(policy, data)
        cp1_results = _run_split(policy, data)
    finally:
        policy.shutdown()
        cluster.shutdown()

    policy, cluster = _make_policy(
        model_path,
        f"automodel-cp2-split-{case}",
        expert_parallel_size=expert_parallel_size,
        logprob_chunk_size=16,
        context_parallel_size=2,
        lora_targets=lora_targets,
        router_replay=router_replay,
        donor=adapter,
    )
    try:
        cp2_results = _run_split(policy, data)
    finally:
        policy.shutdown()
        cluster.shutdown()

    assert all(result["grad_norm"] > 0 for result in cp1_results)
    # CP=2 runs on bf16 ring-SDPA (DP=1, CP=2 vs DP=2, CP=1), so allow bf16
    # accumulation tolerance and sort per-microbatch metrics across DP layouts.
    _assert_step_metrics_match(
        cp1_results, cp2_results, partial_dispatch=True, rtol=1e-2, atol=1e-3
    )


@pytest.mark.timeout(900)
@CP_CASES
def test_streaming_split_cp2_matches_full_batch_cp2(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    expert_parallel_size: int,
    lora_targets: tuple[str, ...],
) -> None:
    """Streaming SC with CP=2 matches full-batch SC with CP=2 across changing seqlens."""
    if torch.cuda.device_count() < NUM_GPUS:
        pytest.skip("Requires two CUDA GPUs")
    model_path = str(
        request.getfixturevalue(
            "tiny_fp32_model_path"
            if expert_parallel_size == 1
            else "tiny_moe_model_path"
        )
    )
    case = f"ep{expert_parallel_size}"

    policy, cluster = _make_policy(
        model_path,
        f"automodel-cp2-full-{case}",
        expert_parallel_size=expert_parallel_size,
        logprob_chunk_size=None,
        context_parallel_size=2,
        lora_targets=lora_targets,
    )
    data = _make_grpo_batch(policy.cfg["train_global_batch_size"])
    # Make the first chunk strictly shorter than the second chunk so streaming
    # dispatches exercise changing sequence lengths under CP=2.
    midpoint = data.size // 2
    data["input_lengths"][:midpoint] = torch.tensor(
        [30, 27][:midpoint], dtype=torch.int32
    )
    data["attention_mask"] = (
        torch.arange(SEQ_LEN)[None, :] < data["input_lengths"][:, None]
    ).float()
    data["token_mask"] = data["attention_mask"].clone()
    data["token_mask"][:, :8] = 0
    try:
        adapter = _save_initial_adapter(policy, tmp_path)
        _add_logprobs(policy, data)
        full_results = _run_split(policy, data, partial_dispatch=False)
    finally:
        policy.shutdown()
        cluster.shutdown()

    policy, cluster = _make_policy(
        model_path,
        f"automodel-cp2-stream-{case}",
        expert_parallel_size=expert_parallel_size,
        logprob_chunk_size=None,
        context_parallel_size=2,
        lora_targets=lora_targets,
        donor=adapter,
    )
    try:
        stream_results = _run_split(
            policy, data, partial_dispatch=True, varying_chunk_seqlen=True
        )
    finally:
        policy.shutdown()
        cluster.shutdown()

    assert all(result["grad_norm"] > 0 for result in full_results)
    # Streaming accumulates unnormalized gradients across chunks and rescales
    # once at finish_train_step, changing bf16 rounding vs full-batch.
    _assert_step_metrics_match(
        full_results, stream_results, partial_dispatch=True, rtol=1e-2, atol=1e-3
    )


@pytest.mark.timeout(900)
def test_pipeline_parallel_full_batch_split_matches_sync_train(
    tiny_fp32_model_path,
) -> None:
    """Full-batch SC split lifecycle matches sync ``train()`` under PP=2."""
    if torch.cuda.device_count() < NUM_GPUS:
        pytest.skip("Requires two CUDA GPUs")
    model_path = str(tiny_fp32_model_path)
    policy, cluster = _make_policy(
        model_path,
        "automodel-parity-pp2-sync",
        expert_parallel_size=1,
        logprob_chunk_size=None,
        precision="float32",
        pipeline_parallel_size=2,
        microbatches_per_step=2,
    )
    data = _make_grpo_batch(policy.cfg["train_global_batch_size"])
    try:
        _add_logprobs(policy, data)
        sync_results = _run_sync(policy, data)
        sync_weights = _local_weights(policy)
    finally:
        policy.shutdown()
        cluster.shutdown()

    policy, cluster = _make_policy(
        model_path,
        "automodel-parity-pp2-split",
        expert_parallel_size=1,
        logprob_chunk_size=None,
        precision="float32",
        pipeline_parallel_size=2,
        microbatches_per_step=2,
    )
    try:
        # Match full-batch SC, which computes logprobs before begin_train_step.
        # Interleaved evaluation during a streaming PP step is still unvalidated.
        split_results = _run_split(
            policy, data, partial_dispatch=False, interleaved_logprobs=False
        )
        split_weights = _local_weights(policy)
    finally:
        policy.shutdown()
        cluster.shutdown()

    assert all(result["grad_norm"] > 0 for result in sync_results)
    _assert_step_metrics_match(sync_results, split_results)
    for expected, actual in zip(sync_weights, split_weights, strict=True):
        torch.testing.assert_close(actual, expected, rtol=RTOL, atol=ATOL)


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mask_extra_rows", [False, True])
@pytest.mark.parametrize("streaming", [False, True], ids=["full_batch", "streaming"])
@pytest.mark.parametrize(
    ("context_parallel_size", "expert_parallel_size"),
    [(1, 1), (1, 2), (2, 1)],
    ids=["cp1-dense_dp2", "cp1-moe_ep2", "cp2-dense_dp1"],
)
def test_dynamic_tq_matches_fixed_updates(
    request: pytest.FixtureRequest,
    expert_parallel_size: int,
    mask_extra_rows: bool,
    streaming: bool,
    context_parallel_size: int,
) -> None:
    """Compare logprobs and SGD updates for the same rows through real TQ workers.

    SGD exposes gradient differences without Adam's amplification near zero.
    CP2 uses 128-token alignment for FP32 ring-SDPA's padded logsumexp buffers.
    Qwen3-MoE CP2 requires TE attention, which does not support FP32 CP.
    """
    if torch.cuda.device_count() < NUM_GPUS:
        pytest.skip("Requires two CUDA GPUs")
    model_path = str(
        request.getfixturevalue(
            "tiny_fp32_model_path"
            if expert_parallel_size == 1
            else "tiny_moe_model_path"
        )
    )
    optimizer = PytorchOptimizerConfig(name="torch.optim.SGD", kwargs={"lr": 0.05})
    sequence_scale = 4 if context_parallel_size > 1 else 1
    sequence_length = SEQ_LEN * sequence_scale
    sequence_round = 128 if context_parallel_size > 1 else 4
    logprob_chunk_size = 16 if context_parallel_size > 1 else None
    policy, cluster = _make_policy(
        model_path,
        "automodel-dynamic-oracle",
        expert_parallel_size=expert_parallel_size,
        logprob_chunk_size=logprob_chunk_size,
        context_parallel_size=context_parallel_size,
        precision="float32",
        torch_moe=True,
        batch_size=6,
        sequence_length=sequence_length,
        sequence_length_round=sequence_round,
        optimizer=optimizer,
    )
    data = _make_grpo_batch(6, sequence_length=sequence_length)
    data["input_lengths"] = (
        torch.tensor([64, 8, 48, 12, 24, 16], dtype=torch.int32) * sequence_scale
    )
    data["attention_mask"] = (
        torch.arange(sequence_length)[None, :] < data["input_lengths"][:, None]
    ).float()
    data["token_mask"] = data["attention_mask"].clone()
    data["token_mask"][:, :4] = 0
    if mask_extra_rows:
        # Mask a whole DP rank at CP1 or the first sorted microbatch at CP2.
        rows = [0, 3, 4] if context_parallel_size == 1 else [1, 3]
        data["sample_mask"][rows] = 0
    try:
        _add_logprobs(policy, data)
        expected_logprobs = data["prev_logprobs"].clone()
        sync_results = _run_sync(policy, data)
        sync_weights = _local_weights(policy)
    finally:
        policy.shutdown()
        cluster.shutdown()

    policy, cluster = _make_policy(
        model_path,
        "automodel-dynamic-tq",
        expert_parallel_size=expert_parallel_size,
        logprob_chunk_size=logprob_chunk_size,
        context_parallel_size=context_parallel_size,
        precision="float32",
        torch_moe=True,
        dynamic_batching=True,
        batch_size=6,
        sequence_length=sequence_length,
        sequence_length_round=sequence_round,
        optimizer=optimizer,
    )
    try:
        policy.dp_client.register_partition(
            partition_id="dynamic-parity",
            fields=list(data),
            num_samples=6,
            consumer_tasks=["train", "prev_lp", "ref_lp"],
        )
        logprob_fields = ("prev_logprobs", "reference_policy_logprobs")
        # Seeding these columns would hide missed worker writes.
        meta = kv_first_write(
            BatchedDataDict(
                {key: value for key, value in data.items() if key not in logprob_fields}
            ),
            sample_ids=[f"row{row}" for row in range(6)],
            dp_client=policy.dp_client,
            partition_id="dynamic-parity",
        )
        _, train_args = policy._packing_args("train_mb_tokens")
        policy_dp = policy.sharding_annotations.get_axis_size("data_parallel")
        assert policy_dp == NUM_GPUS // context_parallel_size
        metas, _ = shard_meta_for_dp(
            meta, dp_world=policy_dp, dynamic_batching_args=train_args
        )
        if context_parallel_size == 2:
            expected_indices = [[0, 2], [2, 4], [4, 5], [5, 6]]
            expected_lengths = [128, 128, 256, 256]
        else:
            expected_indices = [[0, 2], [2, 3]]
            expected_lengths = [24, 64]
        for shard in metas:
            assert shard.extra_info["micro_batch_indices"] == [expected_indices]
            assert shard.extra_info["micro_batch_lengths"] == [expected_lengths]
        if not streaming and context_parallel_size == 1:
            # Both logprob passes must concatenate microbatches of different widths.
            _, logprob_args = policy._packing_args("logprob_mb_tokens")
            logprob_shards, _ = shard_meta_for_dp(
                meta, dp_world=policy_dp, dynamic_batching_args=logprob_args
            )
            for shard in logprob_shards:
                assert shard.extra_info["micro_batch_lengths"] == [[24, 64]]
        dispatches = (meta.slice(0, 4), meta.slice(4, 6)) if streaming else (meta,)
        policy.prepare_for_lp_inference()
        for dispatch in dispatches:
            policy.get_logprobs_from_meta(dispatch)
            policy.get_reference_policy_logprobs_from_meta(dispatch)
        scored = policy.read_from_dataplane(meta, select_fields=list(logprob_fields))
        valid = data["attention_mask"].bool()
        for key in logprob_fields:
            torch.testing.assert_close(
                scored[key][valid], expected_logprobs[valid], rtol=RTOL, atol=ATOL
            )
        write_columns(
            policy.dp_client,
            meta,
            {key: data[key] for key in logprob_fields},
        )
        dynamic_results = []
        policy.prepare_for_training()
        for loss_fn in _loss_fns():
            for step in range(NUM_STEPS):
                if step == 0:
                    before_abort = _local_weights(policy)
                    policy.begin_train_step(loss_fn)
                    policy.train_microbatches_from_meta(dispatches[0])
                    policy.abort_train_step()
                    torch.testing.assert_close(
                        _local_weights(policy), before_abort, rtol=0, atol=0
                    )
                policy.begin_train_step(loss_fn)
                for dispatch in dispatches:
                    policy.train_microbatches_from_meta(dispatch)
                dynamic_results.append(policy.finish_train_step())
        assert all(result["grad_norm"] > 0 for result in sync_results)
        assert all(result["grad_norm"] > 0 for result in dynamic_results)
        for expected, actual in zip(sync_results, dynamic_results, strict=True):
            for key in ("loss", "grad_norm"):
                torch.testing.assert_close(
                    actual[key], expected[key], rtol=RTOL, atol=ATOL
                )
        torch.testing.assert_close(
            _local_weights(policy), sync_weights, rtol=RTOL, atol=ATOL
        )
    finally:
        policy.shutdown()
        cluster.shutdown()
