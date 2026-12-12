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

import warnings
from types import SimpleNamespace

import pytest
import torch
from torch import Tensor

from nemo_rl.algorithms.loss.draft import dflash_projected_vocab_parallel_soft_ce
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.megatron.draft.hidden_capture import CapturedStates
from nemo_rl.models.megatron.draft.sequence_layout import build_draft_sequence_layout
from nemo_rl.models.megatron.draft.training import (
    DFlashForwardOutput,
    _check_cp_boundary_exclusion,
    _embed_draft_mask_tokens,
    _embed_lilicorr_candidates,
    _validate_captured_sequence_layout,
    resolve_draft_speculator,
)
from nemo_rl.models.policy.draft_config import MegatronDFlashDraftConfig

pytestmark = pytest.mark.mcore


class _Target(torch.nn.Module):
    def __init__(self, *, hidden_size: int, vocab_size: int) -> None:
        super().__init__()
        self.embedding = SimpleNamespace(
            word_embeddings=torch.nn.Embedding(vocab_size, hidden_size)
        )
        self.output_layer = torch.nn.Linear(hidden_size, vocab_size, bias=False)
        self.share_embeddings_and_output_weights = False


class _Draft(torch.nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.5))
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.sequence_layout = None
        self.context_parallel_group = None

    def forward(
        self,
        *,
        target_taps: Tensor,
        block_embeddings: Tensor,
        plan: object,
        sequence_layout: object | None = None,
        context_parallel_group: object | None = None,
    ) -> Tensor:
        del target_taps, plan
        self.sequence_layout = sequence_layout
        self.context_parallel_group = context_parallel_group
        return block_embeddings * self.scale


def _provider():
    provider = resolve_draft_speculator(
        MegatronDFlashDraftConfig(
            enabled=True,
            gamma=2,
            anchors_per_sample=2,
            mask_token_id=7,
            target_hidden_state_layer_ids=[0, 2],
            num_layers=1,
            seed=13,
            vocab_tile_size=3,
            position_decay=0.5,
            max_cp_boundary_exclusion_fraction=1.0,
        )
    )
    assert provider is not None
    return provider


class _SequenceParallelEmbedding(torch.nn.Module):
    reduce_scatter_embeddings = True

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.seen_ids: Tensor | None = None

    def forward(self, input_ids: Tensor) -> Tensor:
        self.seen_ids = input_ids
        assert input_ids.shape[1] % 2 == 0
        local_sequence_length = input_ids.shape[1] // 2
        return torch.arange(
            local_sequence_length * input_ids.shape[0] * self.hidden_size,
            dtype=torch.float32,
        ).reshape(local_sequence_length, input_ids.shape[0], self.hidden_size)


@pytest.mark.parametrize("num_anchors", [0, 2])
def test_dflash_mask_embedding_pads_and_reconstructs_target_sp_gamma(
    monkeypatch: pytest.MonkeyPatch,
    num_anchors: int,
) -> None:
    embedding = _SequenceParallelEmbedding(hidden_size=3)
    mask_ids = torch.full((num_anchors, 5), 7, dtype=torch.int64)
    gathered_local: list[Tensor] = []

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)

    def gather(local: Tensor, *, gather_dim: int, group: object) -> Tensor:
        del group
        assert gather_dim == 0
        gathered_local.append(local)
        return torch.cat((local, local + 100), dim=0)

    monkeypatch.setattr(
        "nemo_rl.models.megatron.draft.training.all_gather_tensor_autograd",
        gather,
    )

    output = _embed_draft_mask_tokens(
        embedding,
        mask_ids,
        tensor_parallel_group=object(),
    )

    assert embedding.seen_ids is not None
    assert embedding.seen_ids.shape == (num_anchors, 6)
    torch.testing.assert_close(embedding.seen_ids[:, :5], mask_ids)
    assert output.shape == (num_anchors, 5, 3)
    expected = torch.cat((gathered_local[0], gathered_local[0] + 100), dim=0)[
        :5
    ].transpose(0, 1)
    torch.testing.assert_close(output, expected)


class _RealSequenceParallelEmbedding(torch.nn.Module):
    """Megatron-style SP embedding on TP rank 0 of 2: transpose, keep dim-0 half."""

    reduce_scatter_embeddings = True

    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.table = torch.nn.Embedding(vocab_size, hidden_size)
        self.full: Tensor | None = None

    def forward(self, input_ids: Tensor) -> Tensor:
        self.full = self.table(input_ids).transpose(0, 1).contiguous()
        return self.full[: self.full.shape[0] // 2]


@pytest.mark.parametrize("num_blocks", [0, 1, 3, 4])
def test_lilicorr_candidate_embedding_undoes_target_sequence_parallelism(
    monkeypatch: pytest.MonkeyPatch,
    num_blocks: int,
) -> None:
    """Every block gets its own candidates' embeddings, whatever the block count."""
    torch.manual_seed(0)
    embedding = _RealSequenceParallelEmbedding(vocab_size=50, hidden_size=4)
    token_ids = torch.randint(0, 50, (1, num_blocks, 3, 3))

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    monkeypatch.setattr(
        "nemo_rl.models.megatron.draft.training.all_gather_tensor_autograd",
        lambda local, *, gather_dim, group: embedding.full,
    )

    output = _embed_lilicorr_candidates(
        embedding, token_ids, tensor_parallel_group=object()
    )

    assert output.shape == (1, num_blocks, 3, 3, 4)
    torch.testing.assert_close(output, embedding.table(token_ids))


def test_dflash_provider_prepares_forward_and_raw_position_bins() -> None:
    torch.manual_seed(4)
    batch_size, sequence_length, hidden_size, vocab_size = 2, 8, 4, 8
    provider = _provider()
    target = _Target(hidden_size=hidden_size, vocab_size=vocab_size)
    draft = _Draft(hidden_size)
    data = BatchedDataDict(
        {
            "input_ids": torch.arange(batch_size * sequence_length).reshape(
                batch_size, sequence_length
            ),
            "input_lengths": torch.tensor([8, 7]),
            "draft_sample_ids": torch.tensor([101, 303], dtype=torch.int64),
            "token_mask": torch.ones(batch_size, sequence_length),
            "sample_mask": torch.ones(batch_size),
        }
    )
    captured = CapturedStates(
        hidden_states=torch.randn(sequence_length, batch_size, 2 * hidden_size),
        inputs_embeds=torch.randn(sequence_length, batch_size, hidden_size),
    )

    provider.forward(
        policy_model=target,
        draft_model=draft,
        captured_states=captured,
        input_ids_cp_local=data["input_ids"],
        attention_mask=None,
        data=data,
        optimizer_step=9,
        sequence_layout=None,
        packed_seq_params=None,
        context_parallel_group=None,
        tensor_parallel_group=None,
    )
    output = data["dflash_output"]
    assert isinstance(output, DFlashForwardOutput)
    assert output.hidden.shape == (4, 3, hidden_size)
    assert output.plan.anchor_positions.shape == (4,)

    teacher_logits = torch.randn(
        batch_size,
        sequence_length,
        vocab_size,
        requires_grad=True,
    )
    stats = provider.loss_stats(
        target_logits=teacher_logits,
        data=data,
        prepare_fn=lambda **_: None,
        vocab_parallel_rank=0,
        vocab_parallel_group=None,
        context_parallel_group=None,
    )

    assert stats.numerators.shape == (2,)
    assert torch.equal(stats.weights, torch.tensor([1.0, 0.5]))
    output = data["dflash_output"]
    assert output.sequence_layout is None
    assert output.selected_teacher_logits is None
    expected = dflash_projected_vocab_parallel_soft_ce(
        draft_hidden=output.hidden,
        output_weight=output.output_weight,
        teacher_logits=teacher_logits,
        sample_rows=output.plan.sample_rows,
        label_positions=output.plan.label_positions,
        loss_mask=provider._loss_mask(output.plan, data),
        position_decay=provider.config.position_decay,
        token_chunk_size=provider.config.vocab_tile_size,
        tp_group=None,
    )
    torch.testing.assert_close(stats.numerators, expected.numerators)
    stats.normalized(normalization_counts=stats.counts).backward()
    assert draft.scale.grad is not None
    assert teacher_logits.grad is None
    assert target.output_layer.weight.grad is None


def test_dflash_anchor_identity_is_stable_across_split_order() -> None:
    provider = _provider()
    base = BatchedDataDict(
        {
            "input_ids": torch.ones(2, 8, dtype=torch.int64),
            "input_lengths": torch.tensor([8, 8]),
            "draft_sample_ids": torch.tensor([101, 303], dtype=torch.int64),
        }
    )
    reverse = BatchedDataDict({name: tensor.flip(0) for name, tensor in base.items()})

    forward_plan = provider.prepare_batch(base, optimizer_step=9)
    reverse_plan = provider.prepare_batch(reverse, optimizer_step=9)
    assert forward_plan is not None
    assert reverse_plan is not None

    forward_by_id = {
        sample_id: forward_plan.anchor_positions[index * 2 : (index + 1) * 2]
        for index, sample_id in enumerate(base["draft_sample_ids"].tolist())
    }
    reverse_by_id = {
        sample_id: reverse_plan.anchor_positions[index * 2 : (index + 1) * 2]
        for index, sample_id in enumerate(reverse["draft_sample_ids"].tolist())
    }
    for sample_id in forward_by_id:
        torch.testing.assert_close(forward_by_id[sample_id], reverse_by_id[sample_id])


def test_dflash_provider_consumes_reconstructed_sp_captures_on_cp_owner() -> None:
    torch.manual_seed(5)
    hidden_size, vocab_size = 4, 8
    provider = _provider()
    target = _Target(hidden_size=hidden_size, vocab_size=vocab_size)
    draft = _Draft(hidden_size)
    data = BatchedDataDict(
        {
            "input_ids": torch.arange(16).reshape(2, 8),
            "input_lengths": torch.tensor([7, 5]),
            "draft_sample_ids": torch.tensor([101, 303], dtype=torch.int64),
            "token_mask": torch.ones(2, 8),
            "sample_mask": torch.ones(2),
        }
    )
    layout = build_draft_sequence_layout(
        logical_sample_ids=data["draft_sample_ids"],
        cu_seqlens_q=torch.tensor([0, 7, 12], dtype=torch.int64),
        cu_seqlens_q_padded=torch.tensor([0, 8, 16], dtype=torch.int64),
        cp_rank=1,
        cp_size=2,
        tp_rank=0,
        tp_size=2,
        device=torch.device("cpu"),
    )
    cp_local_length = layout.cp_global_positions.numel()
    captured = CapturedStates(
        hidden_states=torch.randn(cp_local_length, 1, 2 * hidden_size),
        inputs_embeds=torch.randn(cp_local_length, 1, hidden_size),
        output_hidden=torch.randn(cp_local_length, 1, hidden_size),
        sequence_layout=layout,
        sequence_is_reconstructed=True,
    )
    cp_group = object()

    provider.forward(
        policy_model=target,
        draft_model=draft,
        captured_states=captured,
        input_ids_cp_local=torch.ones(1, cp_local_length, dtype=torch.int64),
        attention_mask=None,
        data=data,
        optimizer_step=9,
        sequence_layout=layout,
        packed_seq_params=None,
        context_parallel_group=cp_group,
        tensor_parallel_group=object(),
    )

    output = data["dflash_output"]
    assert isinstance(output, DFlashForwardOutput)
    assert output.sequence_layout is layout
    assert output.plan.owner_cp_ranks.eq(layout.cp_rank).all()
    assert output.hidden.shape == (
        output.plan.sample_rows.numel(),
        3,
        hidden_size,
    )
    assert draft.sequence_layout is layout
    assert draft.context_parallel_group is cp_group
    data["token_mask"][
        output.plan.sample_rows[0],
        output.plan.packed_rope_positions[0, 1],
    ] = 0
    expected_loss_mask = (
        output.plan.loss_mask
        & data["token_mask"].to(torch.bool)[
            output.plan.sample_rows[:, None],
            output.plan.packed_rope_positions,
        ]
    )
    torch.testing.assert_close(
        provider._loss_mask(output.plan, data, layout),
        expected_loss_mask,
    )

    teacher_logits = torch.randn(
        cp_local_length // layout.tp_size,
        1,
        vocab_size,
        requires_grad=True,
    )
    stats = provider.loss_stats(
        target_logits=teacher_logits,
        data=data,
        prepare_fn=lambda **_: None,
        vocab_parallel_rank=0,
        vocab_parallel_group=None,
        context_parallel_group=None,
    )
    assert stats.counts.sum() > 0
    assert output.selected_teacher_logits is not None
    assert output.selected_teacher_logits.shape == (
        output.plan.sample_rows.numel(),
        provider.config.gamma,
        vocab_size,
    )
    local_counts = provider.normalization_counts(
        data,
        optimizer_step=9,
        sequence_layout=layout,
    )
    torch.testing.assert_close(local_counts, stats.counts)
    stats.normalized(normalization_counts=stats.counts).backward()
    assert draft.scale.grad is not None
    assert teacher_logits.grad is None


def _window_counts(*, excluded: int, eligible: int) -> SimpleNamespace:
    return SimpleNamespace(
        excluded_window_count=torch.tensor(excluded, dtype=torch.int64),
        eligible_window_count=torch.tensor(eligible, dtype=torch.int64),
    )


def test_cp_boundary_exclusion_warns_when_batch_has_no_windows() -> None:
    with pytest.warns(UserWarning, match="DSpark batch has no draft training"):
        _check_cp_boundary_exclusion(
            _window_counts(excluded=0, eligible=0),
            max_fraction=0.5,
            label="DSpark",
        )


@pytest.mark.parametrize(
    ("excluded", "eligible", "rejected"),
    [(3, 1, True), (2, 2, False), (1, 3, False), (0, 4, False)],
)
def test_cp_boundary_exclusion_rejects_only_fractions_above_limit(
    excluded: int, eligible: int, rejected: bool
) -> None:
    plan = _window_counts(excluded=excluded, eligible=eligible)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        if rejected:
            with pytest.raises(ValueError, match="DFlash CP boundary exclusion"):
                _check_cp_boundary_exclusion(plan, max_fraction=0.5, label="DFlash")
        else:
            _check_cp_boundary_exclusion(plan, max_fraction=0.5, label="DFlash")


@pytest.mark.parametrize("label", ["DFlash", "DSpark"])
def test_captured_layout_validation_rejects_mismatches_with_provider_label(
    label: str,
) -> None:
    def build_layout(total_length: int):
        return build_draft_sequence_layout(
            logical_sample_ids=torch.tensor([101, 303], dtype=torch.int64),
            cu_seqlens_q=torch.tensor([0, 7, total_length], dtype=torch.int64),
            cu_seqlens_q_padded=torch.tensor([0, 8, 16], dtype=torch.int64),
            cp_rank=1,
            cp_size=2,
            tp_rank=0,
            tp_size=2,
            device=torch.device("cpu"),
        )

    layout = build_layout(12)
    local_length = layout.cp_global_positions.numel()
    hidden = torch.randn(local_length, 1, 8)
    embeds = torch.randn(local_length, 1, 4)
    input_ids = torch.ones(1, local_length, dtype=torch.int64)
    cases = [
        (
            CapturedStates(inputs_embeds=embeds),
            layout,
            "did not capture target hidden states",
        ),
        (
            CapturedStates(hidden_states=hidden),
            layout,
            "did not capture target embeddings",
        ),
        (
            CapturedStates(hidden_states=hidden, inputs_embeds=embeds),
            layout,
            "packed target output hidden states were not captured",
        ),
        (
            CapturedStates(
                hidden_states=hidden, inputs_embeds=embeds, output_hidden=embeds
            ),
            layout,
            "different sequence layouts",
        ),
        (
            CapturedStates(
                hidden_states=hidden,
                inputs_embeds=embeds,
                output_hidden=embeds,
                sequence_layout=build_layout(11),
            ),
            layout,
            "different sequence layouts",
        ),
        (
            CapturedStates(
                hidden_states=hidden, inputs_embeds=embeds, sequence_layout=layout
            ),
            None,
            "different sequence layouts",
        ),
        (
            CapturedStates(
                hidden_states=hidden,
                inputs_embeds=embeds,
                output_hidden=embeds,
                sequence_layout=layout,
            ),
            layout,
            "sequence-parallel captures were not reconstructed",
        ),
    ]
    for captured, sequence_layout, message in cases:
        with pytest.raises(RuntimeError, match=f"{label} .*{message}"):
            _validate_captured_sequence_layout(
                captured_states=captured,
                sequence_layout=sequence_layout,
                input_ids_cp_local=input_ids,
                label=label,
            )
    with pytest.raises(ValueError, match=f"{label} packed input_ids_cp_local"):
        _validate_captured_sequence_layout(
            captured_states=CapturedStates(
                hidden_states=hidden,
                inputs_embeds=embeds,
                output_hidden=embeds,
                sequence_layout=layout,
                sequence_is_reconstructed=True,
            ),
            sequence_layout=layout,
            input_ids_cp_local=input_ids[:, :-1],
            label=label,
        )
    returned = _validate_captured_sequence_layout(
        captured_states=CapturedStates(
            hidden_states=hidden,
            inputs_embeds=embeds,
            output_hidden=embeds,
            sequence_layout=build_layout(12),
            sequence_is_reconstructed=True,
        ),
        sequence_layout=layout,
        input_ids_cp_local=input_ids,
        label=label,
    )
    assert returned[0] is hidden and returned[1] is embeds
    returned = _validate_captured_sequence_layout(
        captured_states=CapturedStates(hidden_states=hidden, inputs_embeds=embeds),
        sequence_layout=None,
        input_ids_cp_local=input_ids,
        label=label,
    )
    assert returned[0] is hidden and returned[1] is embeds
