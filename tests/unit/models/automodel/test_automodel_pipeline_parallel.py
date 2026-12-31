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

"""Unit tests for Automodel pipeline-parallel batch planning and the loss function."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from nemo_rl.algorithms.loss.interfaces import LossInputType, LossType
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.utils.packed_tensor import packed_broadcast_producer

try:
    from nemo_rl.models.automodel.data import ProcessedInputs, ProcessedMicrobatch
    from nemo_rl.models.automodel.pipeline_parallel import (
        ExecutionBatch,
        PipelineCallContext,
        PipelineWeightExporter,
        pipeline_loss_fn,
        plan_execution_batches,
    )
    from nemo_rl.models.automodel.train import (
        LogprobsPostProcessor,
        LossPostProcessor,
    )

    NEMO_AUTOMODEL_AVAILABLE = True
except ImportError:
    NEMO_AUTOMODEL_AVAILABLE = False

pytestmark = [
    pytest.mark.automodel,
    pytest.mark.skipif(
        not NEMO_AUTOMODEL_AVAILABLE, reason="nemo_automodel not available"
    ),
]

_SEQ_LEN = 6
_VOCAB = 11


class _SumLogitsLoss:
    """Loss = masked sum of logits / global token count, with a metric."""

    loss_type = LossType.TOKEN_LEVEL
    input_type = LossInputType.LOGIT

    def __call__(
        self,
        logits: torch.Tensor,
        data: BatchedDataDict,
        global_valid_seqs: torch.Tensor,
        global_valid_toks: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        mask = data["token_mask"] * data["sample_mask"].unsqueeze(-1)
        loss = (logits.sum(-1) * mask).sum() / global_valid_toks
        return loss, {
            "loss": loss.item(),
            "num_valid_samples": data["sample_mask"].sum().item(),
        }


def _microbatch(first_row: int, micro_batch_size: int) -> ProcessedMicrobatch:
    input_ids = (
        torch.arange(micro_batch_size * _SEQ_LEN).reshape(micro_batch_size, -1)
        + first_row
    ) % _VOCAB
    data = BatchedDataDict(
        {
            "input_ids": input_ids,
            "input_lengths": torch.full((micro_batch_size,), _SEQ_LEN),
            "token_mask": torch.ones(micro_batch_size, _SEQ_LEN),
            "sample_mask": torch.ones(micro_batch_size),
        }
    )
    return ProcessedMicrobatch(
        data_dict=data,
        processed_inputs=ProcessedInputs(input_ids=input_ids, seq_len=_SEQ_LEN),
        original_batch_size=micro_batch_size,
        original_seq_len=_SEQ_LEN,
    )


def _execution_batch(
    first_sample_id: int, *, num_microbatches: int, num_real: int, mbs: int = 2
) -> ExecutionBatch:
    return ExecutionBatch(
        microbatches=[
            _microbatch(first_sample_id + i * mbs, mbs) for i in range(num_microbatches)
        ],
        num_real_microbatches=num_real,
        sample_ids=torch.arange(
            first_sample_id, first_sample_id + num_microbatches * mbs
        ),
        model_inputs={},
        model_context_factory=nullcontext,
        cp_sharder=None,
    )


def _context(execution_batch: ExecutionBatch, mode: str) -> PipelineCallContext:
    if mode == "logprobs":
        post_processing_fn = LogprobsPostProcessor(cfg={})
    else:
        post_processing_fn = LossPostProcessor(
            loss_fn=_SumLogitsLoss(), cfg={}, cp_mesh=None, cp_size=1, dp_size=4
        )
    return PipelineCallContext(
        execution_batch=execution_batch,
        mode=mode,
        post_processing_fn=post_processing_fn,
        sampling_params=None,
        sequence_dim=1,
        global_valid_seqs=torch.tensor(8.0),
        global_valid_toks=torch.tensor(48.0),
        loss_scale=4.0,
        results={},
    )


@pytest.mark.parametrize("first_sample_id", [0, 8, 24])
@pytest.mark.parametrize("micro_batch_size", [1, 2, 4])
def test_microbatch_index_maps_sample_ids(first_sample_id, micro_batch_size):
    context = _context(
        _execution_batch(
            first_sample_id, num_microbatches=4, num_real=4, mbs=micro_batch_size
        ),
        mode="train",
    )
    targets = context.execution_batch.sample_ids.chunk(4)
    for mb_index in (3, 0, 2, 1):
        assert context.microbatch_index(targets[mb_index]) == mb_index


def test_loss_fn_train_returns_backward_scale_and_records_results():
    context = _context(_execution_batch(0, num_microbatches=2, num_real=1), "train")
    logits = torch.randn(2, _SEQ_LEN, _VOCAB, requires_grad=True)

    returned = pipeline_loss_fn(logits, torch.tensor([0, 1]), context=context)
    expected = logits.sum() / 48.0
    torch.testing.assert_close(returned, expected * 4.0)
    loss, metrics = context.results[0]
    assert not loss.requires_grad
    torch.testing.assert_close(loss, expected.detach())
    assert metrics["num_valid_samples"] == 2

    # A repeated call for the same microbatch overwrites instead of adding.
    pipeline_loss_fn(logits, torch.tensor([0, 1]), context=context)
    assert set(context.results) == {0}

    # Padding microbatches still return a graph for the schedule's backward,
    # but contribute nothing.
    padding = pipeline_loss_fn(logits, torch.tensor([2, 3]), context=context)
    assert padding.requires_grad
    assert padding.item() == 0.0
    assert context.results[1][0].item() == 0.0


def test_loss_fn_eval_frees_logits():
    context = _context(_execution_batch(0, num_microbatches=1, num_real=1), "eval")
    logits = torch.randn(2, _SEQ_LEN, _VOCAB)
    expected = logits.sum() / 48.0

    returned = pipeline_loss_fn(logits, torch.tensor([0, 1]), context=context)
    torch.testing.assert_close(returned, expected)
    torch.testing.assert_close(context.results[0][0], expected)
    assert logits.untyped_storage().size() == 0


def test_loss_fn_logprobs_records_token_logprobs_and_frees_logits():
    execution_batch = _execution_batch(4, num_microbatches=2, num_real=2)
    context = _context(execution_batch, "logprobs")
    logits = torch.randn(2, _SEQ_LEN, _VOCAB)
    input_ids = execution_batch.microbatches[1].processed_inputs.input_ids
    expected = torch.log_softmax(logits[:, :-1], dim=-1).gather(
        -1, input_ids[:, 1:].unsqueeze(-1)
    )
    expected = torch.cat([torch.zeros(2, 1), expected.squeeze(-1)], dim=1)

    pipeline_input = logits.clone()
    pipeline_loss_fn(pipeline_input, torch.tensor([6, 7]), context=context)
    torch.testing.assert_close(context.results[1], expected)
    assert pipeline_input.untyped_storage().size() == 0


class _Forward(nn.Module):
    def forward(self, input_ids, **kwargs):
        return input_ids


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_plan_execution_batches_pads_to_the_busiest_dp_rank(monkeypatch):
    def fake_all_reduce(tensor, op=None, group=None):
        # Another DP rank needs three schedule calls.
        tensor.fill_(3)

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    num_samples = 5
    data = BatchedDataDict(
        {
            "input_ids": torch.arange(num_samples * _SEQ_LEN).reshape(num_samples, -1),
            "input_lengths": torch.full((num_samples,), _SEQ_LEN),
            "token_mask": torch.ones(num_samples, _SEQ_LEN),
            "sample_mask": torch.ones(num_samples),
        }
    ).to("cuda")

    execution_batches = plan_execution_batches(
        data,
        model=_Forward(),
        micro_batch_size=2,
        microbatches_per_step=2,
        dp_group=None,
        tokenizer=None,
        cfg={"automodel_cfg": {"sequence_parallel": False}},
        allow_flash_attn_args=True,
        device_mesh=None,
        cp_size=1,
        padding_token_id=0,
    )

    assert [b.num_real_microbatches for b in execution_batches] == [2, 1, 0]
    assert [b.sample_ids.tolist() for b in execution_batches] == [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [8, 9, 10, 11],
    ]
    rows = torch.cat([b.model_inputs["input_ids"] for b in execution_batches])
    torch.testing.assert_close(rows[:num_samples], data["input_ids"])
    # Padding rows copy sample 0 with both masks zeroed.
    torch.testing.assert_close(rows[num_samples:], data["input_ids"][[0] * 7])
    sample_mask = torch.cat(
        [
            mb.data_dict["sample_mask"]
            for b in execution_batches
            for mb in b.microbatches
        ]
    )
    assert sample_mask.tolist() == [1.0] * num_samples + [0.0] * 7
    token_mask = torch.cat(
        [mb.data_dict["token_mask"] for b in execution_batches for mb in b.microbatches]
    )
    assert token_mask[num_samples:].sum().item() == 0
    first = execution_batches[0]
    assert first.model_inputs["position_ids"].shape == (4, _SEQ_LEN)
    assert first.model_inputs["use_cache"] is False
    # The caller's data is untouched.
    assert data["sample_mask"].tolist() == [1.0] * num_samples


class _PaddingMaskForward(nn.Module):
    """A model part that names ``padding_mask`` next to ``**kwargs``.

    Automodel's MoE models have this signature.
    """

    def forward(self, input_ids, *, padding_mask=None, **kwargs):
        return input_ids


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("names_padding_mask", [True, False])
def test_plan_execution_batches_marks_padding_rows_for_the_model(
    monkeypatch, names_padding_mask
):
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda tensor, op=None, group=None: None
    )
    num_samples = 3
    data = BatchedDataDict(
        {
            "input_ids": torch.arange(num_samples * _SEQ_LEN).reshape(num_samples, -1),
            "input_lengths": torch.full((num_samples,), _SEQ_LEN),
            "token_mask": torch.ones(num_samples, _SEQ_LEN),
            "sample_mask": torch.ones(num_samples),
        }
    ).to("cuda")

    (execution_batch,) = plan_execution_batches(
        data,
        model=_PaddingMaskForward() if names_padding_mask else _Forward(),
        micro_batch_size=2,
        microbatches_per_step=2,
        dp_group=None,
        tokenizer=None,
        cfg={"automodel_cfg": {"sequence_parallel": False}},
        allow_flash_attn_args=True,
        device_mesh=None,
        cp_size=1,
        padding_token_id=0,
    )

    if not names_padding_mask:
        # Models that only take **kwargs (e.g. Hugging Face models) keep their
        # inputs unchanged.
        assert "padding_mask" not in execution_batch.model_inputs
        return
    # The second microbatch mixes a real row with a padding row; only the
    # padding row is masked, over its whole sequence.
    padding_mask = execution_batch.model_inputs["padding_mask"]
    assert padding_mask.dtype == torch.bool
    assert padding_mask.shape == (4, _SEQ_LEN)
    assert padding_mask.all(dim=1).tolist() == [False, False, False, True]
    assert not padding_mask[:num_samples].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_plan_execution_batches_shards_each_call_once_for_cp(monkeypatch):
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda tensor, op=None, group=None: None
    )
    sharder = object()
    num_chunks_per_shard = []

    def fake_shard(model, model_batch, *, device_mesh, padding_token_id, num_chunks):
        num_chunks_per_shard.append(num_chunks)
        # Automodel shards the inputs in place.
        model_batch["input_ids"].fill_(-1)
        return sharder, nullcontext, model_batch

    monkeypatch.setattr(
        "nemo_rl.models.automodel.pipeline_parallel.shard_model_batch_for_cp",
        fake_shard,
    )
    num_samples = 8
    data = BatchedDataDict(
        {
            "input_ids": torch.arange(num_samples * _SEQ_LEN).reshape(num_samples, -1),
            "input_lengths": torch.full((num_samples,), _SEQ_LEN),
            "token_mask": torch.ones(num_samples, _SEQ_LEN),
            "sample_mask": torch.ones(num_samples),
        }
    ).to("cuda")
    original_input_ids = data["input_ids"].clone()

    execution_batches = plan_execution_batches(
        data,
        model=_Forward(),
        micro_batch_size=2,
        microbatches_per_step=2,
        dp_group=None,
        tokenizer=None,
        cfg={"automodel_cfg": {"sequence_parallel": False}},
        allow_flash_attn_args=True,
        device_mesh=None,
        cp_size=2,
        padding_token_id=0,
    )

    # One sharding per schedule call, told how many microbatches it holds.
    assert num_chunks_per_shard == [2, 2]
    assert all(batch.cp_sharder is sharder for batch in execution_batches)
    # In-place sharding of the model inputs must not reach the canonical data
    # the loss reads.
    canonical_input_ids = torch.cat(
        [mb.data_dict["input_ids"] for b in execution_batches for mb in b.microbatches]
    )
    torch.testing.assert_close(canonical_input_ids, original_input_ids)


class _ChunkDimsForward(_Forward):
    """A model part with Automodel's ``get_pipeline_kwargs_chunk_dims`` hook."""

    def __init__(self, chunk_dims: dict[str, int]):
        super().__init__()
        self.chunk_dims = chunk_dims
        self.seen_position_ids_shapes: list[tuple[int, ...]] = []

    def get_pipeline_kwargs_chunk_dims(self, kwargs: dict[str, Any]) -> dict[str, int]:
        self.seen_position_ids_shapes.append(tuple(kwargs["position_ids"].shape))
        return self.chunk_dims


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("chunk_dims", [{}, {"position_ids": 1}])
def test_plan_execution_batches_checks_model_chunk_dims(monkeypatch, chunk_dims):
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda tensor, op=None, group=None: None
    )
    data = BatchedDataDict(
        {
            "input_ids": torch.arange(4 * _SEQ_LEN).reshape(4, -1),
            "input_lengths": torch.full((4,), _SEQ_LEN),
            "token_mask": torch.ones(4, _SEQ_LEN),
            "sample_mask": torch.ones(4),
        }
    ).to("cuda")
    model = _ChunkDimsForward(chunk_dims)

    def plan():
        return plan_execution_batches(
            data,
            model=model,
            micro_batch_size=2,
            microbatches_per_step=2,
            dp_group=None,
            tokenizer=None,
            cfg={"automodel_cfg": {"sequence_parallel": False}},
            allow_flash_attn_args=True,
            device_mesh=None,
            cp_size=1,
            padding_token_id=0,
        )

    if chunk_dims:
        # Inputs split along a non-batch dimension cannot be concatenated
        # along dim 0 into an execution batch.
        with pytest.raises(NotImplementedError, match="position_ids"):
            plan()
    else:
        # Batch-major inputs of a model with the hook (e.g. text-only
        # Qwen3.5-MoE) plan normally.
        (execution_batch,) = plan()
        assert execution_batch.model_inputs["position_ids"].shape == (4, _SEQ_LEN)
    # The hook sees one microbatch's inputs, not the concatenated batch.
    assert model.seen_position_ids_shapes == [(2, _SEQ_LEN)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_pipeline_weight_exporter_with_packed_broadcast_producer(monkeypatch):
    """PipelineWeightExporter streams across PP stages into packed_broadcast_producer.

    Exercises multi-buffer packing, an oversized tensor that drains streams, and
    repeated refit rounds with updated weights.
    """
    stage_tensors_by_round = [
        [
            [
                (
                    "embed.weight",
                    torch.full((4,), 1.0, dtype=torch.bfloat16, device="cuda"),
                ),
                (
                    "layer0.weight",
                    torch.full((16,), 2.0, dtype=torch.bfloat16, device="cuda"),
                ),
            ],
            [
                (
                    "layer1.weight",
                    torch.full((6,), 3.0, dtype=torch.bfloat16, device="cuda"),
                ),
                (
                    "lm_head.weight",
                    torch.full((4,), 4.0, dtype=torch.bfloat16, device="cuda"),
                ),
            ],
        ],
        [
            [
                (
                    "embed.weight",
                    torch.full((4,), 5.0, dtype=torch.bfloat16, device="cuda"),
                ),
                (
                    "layer0.weight",
                    torch.full((16,), 6.0, dtype=torch.bfloat16, device="cuda"),
                ),
            ],
            [
                (
                    "layer1.weight",
                    torch.full((6,), 7.0, dtype=torch.bfloat16, device="cuda"),
                ),
                (
                    "lm_head.weight",
                    torch.full((4,), 8.0, dtype=torch.bfloat16, device="cuda"),
                ),
            ],
        ],
    ]
    current_round = 0

    fake_group = object()
    fake_pipeline = SimpleNamespace(
        pp_mesh=SimpleNamespace(get_group=lambda: fake_group)
    )

    def fake_all_gather_object(gathered, obj, group=None):
        assert group is fake_group
        for rank in range(2):
            gathered[rank] = [
                (name, tuple(tensor.shape), tensor.dtype)
                for name, tensor in stage_tensors_by_round[0][rank]
            ]

    stage_lookup_by_round = [
        {
            rank: {name: tensor for name, tensor in entries}
            for rank, entries in enumerate(round_entries)
        }
        for round_entries in stage_tensors_by_round
    ]
    broadcast_order = [
        name for entries in stage_tensors_by_round[0] for name, _ in entries
    ]
    broadcast_cursor = 0

    def fake_broadcast(tensor, src, group=None):
        nonlocal broadcast_cursor
        assert group is fake_group
        name = broadcast_order[broadcast_cursor % len(broadcast_order)]
        broadcast_cursor += 1
        expected = stage_lookup_by_round[current_round][src][name]
        tensor.copy_(expected)

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(
        torch.distributed, "get_global_rank", lambda group, group_rank: group_rank
    )
    monkeypatch.setattr(torch.distributed, "all_gather_object", fake_all_gather_object)
    monkeypatch.setattr(torch.distributed, "broadcast", fake_broadcast)

    exporter = PipelineWeightExporter(
        fake_pipeline,
        local_params=lambda: iter(stage_tensors_by_round[current_round][0]),
    )
    refit_info = exporter.refit_info()
    assert list(refit_info) == broadcast_order

    class _RecordingGroup:
        def __init__(self) -> None:
            self.chunks: list[torch.Tensor] = []

        def broadcast(self, tensor: torch.Tensor, src: int) -> None:
            assert src == 0
            # Clone on the caller's stream so alternating buffers can reuse storage.
            self.chunks.append(tensor.clone())

    for round_idx in range(2):
        current_round = round_idx
        recording_group = _RecordingGroup()
        # 16 bytes holds embed (8B) and splits before oversized layer0 (32B),
        # then packs layer1 (12B) + lm_head (8B) across alternating buffers.
        packed_broadcast_producer(
            iterator=exporter.iter_params(),
            group=recording_group,
            src=0,
            post_iter_func=lambda item: item[1],
            buffer_size_bytes=16,
            num_buffers=2,
        )
        received_bytes = torch.cat(recording_group.chunks, dim=0)
        offset = 0
        for name, (shape, dtype) in refit_info.items():
            nbytes = int(torch.empty(shape, dtype=dtype).numel()) * dtype.itemsize
            restored = (
                received_bytes[offset : offset + nbytes].view(dtype).reshape(shape)
            )
            offset += nbytes
            owner = 0 if name in stage_lookup_by_round[round_idx][0] else 1
            torch.testing.assert_close(
                restored, stage_lookup_by_round[round_idx][owner][name]
            )
        assert offset == received_bytes.numel()
