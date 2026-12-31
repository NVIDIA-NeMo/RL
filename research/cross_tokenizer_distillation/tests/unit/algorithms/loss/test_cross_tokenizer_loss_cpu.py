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

import pytest
import torch

from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.model_utils import cp_shift_next
from cross_tokenizer_distillation.algorithms.loss.loss_utils import (
    build_exact_token_map,
    chunk_average_log_probs,
    localize_alignment,
    valid_chunk_mask,
)
from cross_tokenizer_distillation.algorithms.loss.projection_based import (
    CrossTokenizerDistillationLossConfig,
    CrossTokenizerDistillationLossFn,
)
from cross_tokenizer_distillation.worker_extension import prepare_cross_tokenizer_loss_input

# ---------------------------------------------------------------------------
# CrossTokenizerDistillationLossFn — CPU synthetic-tensor coverage for the
# gold path (KL on the exact-mapped common partition + L1 on the uncommon
# tail) and the next-token CE term. These run on CPU: the gold and CE paths
# use no GPU-pinned ops, and ``group_all_reduce_sum`` falls back to the local
# sum when torch.distributed is not initialized.
# ---------------------------------------------------------------------------

_CT_V_STUDENT = 6
_CT_V_TEACHER = 5
_CT_TOPK = 2
_CT_TEMPERATURE = 2.0


def _write_ct_projection(tmp_path):
    """Dense top-k projection with two strict exact maps (s0->t0, s5->t4).

    Strict exact-map rule: slot-0 weight 1.0 and a ``-1`` sentinel in slot 1.
    The four middle rows are fuzzy (0.7/0.3, both slots real) so they fall in
    the uncommon partition. Result: common student {0, 5} / teacher {0, 4};
    uncommon teacher {1, 2, 3}.
    """
    v_s, v_t, k = _CT_V_STUDENT, _CT_V_TEACHER, _CT_TOPK
    indices = torch.full((v_s, k), -1, dtype=torch.long)
    likelihoods = torch.zeros((v_s, k), dtype=torch.float32)
    indices[0, 0], likelihoods[0, 0] = 0, 1.0
    indices[v_s - 1, 0], likelihoods[v_s - 1, 0] = v_t - 1, 1.0
    for s, (t1, t2) in {1: (1, 2), 2: (2, 3), 3: (3, 1), 4: (1, 3)}.items():
        indices[s, 0], indices[s, 1] = t1, t2
        likelihoods[s, 0], likelihoods[s, 1] = 0.7, 0.3
    path = tmp_path / "ct_projection.pt"
    torch.save({"indices": indices, "likelihoods": likelihoods}, path)
    return str(path)


def _ct_loss_fn(projection_path, *, gold_loss, teacher_weights=(1.0,)):
    # Per-teacher metadata as ``setup`` passes it: parallel lists, one entry
    # per teacher (here a single teacher).
    return CrossTokenizerDistillationLossFn(
        CrossTokenizerDistillationLossConfig(
            gold_loss=gold_loss,
            xtoken_loss=False,
            temperature=_CT_TEMPERATURE,
            vocab_topk=4,
            uncommon_topk=8192,
            reverse_kl=False,
            exact_token_match_only=False,
            kl_loss_weight=1.0,
            ce_loss_scale=1.0,
            dynamic_loss_scaling=False,
            kd_loss_mode="sum",
            alpha=1.0,
            normalize_teacher_by_vocab=False,
        ),
        student_vocab_size=_CT_V_STUDENT,
        projection_matrix_paths=[projection_path],
        teacher_vocab_sizes=[_CT_V_TEACHER],
        teacher_weights=list(teacher_weights),
        teacher_gold_loss=[None],
        teacher_xtoken_loss=[None],
    )


def _ct_gold_data(student_chunk_id, teacher_chunk_id, pair_valid, sample_mask):
    """Flat CT loss data dict the gold path consumes.

    ``_ct_gold_prep`` reads the ``alignment_*`` keys via ``localize_alignment``
    plus ``sample_mask``. ``pair_is_correct`` is unused by the gold path, so
    it is filled with correctly shaped ones.
    """
    b, t_s = student_chunk_id.shape
    max_pairs = pair_valid.shape[1]
    return BatchedDataDict(
        {
            "input_ids": torch.zeros((b, t_s), dtype=torch.long),
            "input_lengths": torch.full((b,), t_s, dtype=torch.long),
            "token_mask": torch.ones((b, t_s)),
            "sample_mask": sample_mask,
            "alignment_pair_valid": pair_valid,
            "alignment_pair_is_correct": torch.ones((b, max_pairs), dtype=torch.bool),
            "alignment_student_chunk_id": student_chunk_id,
            "alignment_teacher_chunk_id": teacher_chunk_id,
        }
    )


def _ct_gold_prep(logits, teacher_logits, data):
    """Mirror ``prepare_cross_tokenizer_loss_input``'s shared prep for the
    single-rank (no-CP) gold path: student logits + localized, next-token-shifted align."""
    student_logits = logits
    align = localize_alignment(data, teacher_seq_len=teacher_logits.shape[1])
    align.student_chunk_id = cp_shift_next(align.student_chunk_id, None, fill=-1)
    align.teacher_chunk_id = cp_shift_next(align.teacher_chunk_id, None, fill=-1)
    return student_logits, align


def test_cross_tokenizer_gold_loss_matches_reference(tmp_path):
    """Gold path == (KL on common + L1 on uncommon) * T**2, with no CE term.

    Independently recomputes ``kl_common`` from the public helpers, pinning
    the next-token shift, chunk averaging, common-index slice, forward-KL
    direction, sample_mask gating, valid-chunk normalization, and the T**2
    combination.
    """
    torch.manual_seed(0)
    path = _write_ct_projection(tmp_path)
    loss_fn = _ct_loss_fn(path, gold_loss=True)

    student_chunk_id = torch.tensor([[0, 0, 1]], dtype=torch.long)
    teacher_chunk_id = torch.tensor([[0, 0, 1]], dtype=torch.long)
    pair_valid = torch.ones((1, 2), dtype=torch.bool)
    sample_mask = torch.tensor([1.0])
    data = _ct_gold_data(student_chunk_id, teacher_chunk_id, pair_valid, sample_mask)

    logits = torch.randn(1, 3, _CT_V_STUDENT)
    teacher_logits = torch.randn(1, 3, _CT_V_TEACHER)

    student_logits, align = _ct_gold_prep(logits, teacher_logits, data)
    loss, kl_common, l1_uncommon, n_valid, _ = loss_fn._compute_gold(
        student_logits,
        teacher_logits,
        align,
        projection_matrix_path=loss_fn.projection_matrix_paths[0],
        teacher_vocab_size=loss_fn.teacher_vocab_sizes[0],
        xtoken_loss=loss_fn.xtoken_loss,
    )

    assert torch.isfinite(loss)
    assert kl_common.item() >= 0.0
    assert l1_uncommon.item() >= 0.0
    assert n_valid.item() == 2

    # Combination + temperature**2 scaling (gold step 6); no CE term.
    T = _CT_TEMPERATURE
    assert torch.allclose(loss, (kl_common + l1_uncommon) * (T * T), atol=1e-6)

    # Reference recompute of kl_common from the public helpers.
    exact = build_exact_token_map(
        path, logits.device, xtoken_loss=False, teacher_vocab_size=_CT_V_TEACHER
    )
    assert exact["common_student"].tolist() == [0, 5]
    assert exact["common_teacher"].tolist() == [0, 4]

    s_lp = torch.log_softmax(logits.float() / T, dim=-1)[:, :-1]
    t_lp = torch.log_softmax(teacher_logits / T, dim=-1)[:, :-1]
    s_chunks, s_sizes = chunk_average_log_probs(s_lp, student_chunk_id[:, 1:], 2)
    t_chunks, t_sizes = chunk_average_log_probs(t_lp, teacher_chunk_id[:, 1:], 2)
    vc = valid_chunk_mask(s_sizes, t_sizes, pair_valid) & sample_mask.bool().unsqueeze(
        -1
    )
    sc = s_chunks[:, :, exact["common_student"]]
    tc = t_chunks[:, :, exact["common_teacher"]]
    per_chunk = (
        torch.nn.functional.kl_div(sc, tc, reduction="none", log_target=True).sum(
            dim=-1
        )
        * vc
    )
    expected_kl_common = per_chunk.sum() / vc.float().sum().clamp(min=1.0)
    assert torch.allclose(kl_common, expected_kl_common, atol=1e-5)


def test_cross_tokenizer_gold_loss_all_samples_masked_is_zero(tmp_path):
    """sample_mask all-zero -> zero loss and zero valid chunks (the gold path
    consults sample_mask, not just the geometric chunk mask)."""
    path = _write_ct_projection(tmp_path)
    loss_fn = _ct_loss_fn(path, gold_loss=True)

    student_chunk_id = torch.tensor([[0, 0, 1]], dtype=torch.long)
    data = _ct_gold_data(
        student_chunk_id,
        student_chunk_id.clone(),
        torch.ones((1, 2), dtype=torch.bool),
        torch.zeros(1),  # every sample masked out
    )
    logits = torch.randn(1, 3, _CT_V_STUDENT)
    teacher_logits = torch.randn(1, 3, _CT_V_TEACHER)

    student_logits, align = _ct_gold_prep(logits, teacher_logits, data)
    loss, _, _, n_valid, _ = loss_fn._compute_gold(
        student_logits,
        teacher_logits,
        align,
        projection_matrix_path=loss_fn.projection_matrix_paths[0],
        teacher_vocab_size=loss_fn.teacher_vocab_sizes[0],
        xtoken_loss=loss_fn.xtoken_loss,
    )
    assert n_valid.item() == 0
    assert torch.equal(loss.detach(), torch.zeros(()))


def test_cross_tokenizer_mismatched_per_teacher_lists_raises(tmp_path):
    """Unequal-length per-teacher lists fail loudly at construction."""
    # Two weights but a single entry in every other per-teacher list.
    with pytest.raises(ValueError, match="per-teacher lists must be equal length"):
        _ct_loss_fn(
            _write_ct_projection(tmp_path), gold_loss=False, teacher_weights=[1.0, 1.0]
        )


def test_cross_tokenizer_ce_uniform_logits_equals_log_vocab(tmp_path):
    """_compute_ce on uniform logits equals log(V_student) per valid token."""
    loss_fn = _ct_loss_fn(_write_ct_projection(tmp_path), gold_loss=False)
    b, t_s = 1, 5
    logits = torch.zeros(b, t_s, _CT_V_STUDENT)  # uniform -> CE == log(V)
    data = BatchedDataDict(
        {
            "input_ids": torch.randint(0, _CT_V_STUDENT, (b, t_s)),
            "token_mask": torch.ones(b, t_s),
            "sample_mask": torch.ones(b),
        }
    )
    gvt = (data["token_mask"][:, 1:] * data["sample_mask"].unsqueeze(-1)).sum()
    ce = loss_fn._compute_ce(logits, data, gvt)
    assert torch.allclose(ce, torch.log(torch.tensor(float(_CT_V_STUDENT))), atol=1e-5)


def test_cross_tokenizer_ce_respects_sample_mask(tmp_path):
    """A masked sample must not contribute to _compute_ce: the B=2 result with
    sample 1 masked equals the CE over sample 0 alone."""
    loss_fn = _ct_loss_fn(_write_ct_projection(tmp_path), gold_loss=False)
    b, t_s = 2, 5
    torch.manual_seed(0)
    logits = torch.randn(b, t_s, _CT_V_STUDENT)
    input_ids = torch.randint(0, _CT_V_STUDENT, (b, t_s))
    token_mask = torch.ones(b, t_s)

    data_masked = BatchedDataDict(
        {
            "input_ids": input_ids,
            "token_mask": token_mask,
            "sample_mask": torch.tensor([1.0, 0.0]),
        }
    )
    gvt_masked = (token_mask[:, 1:] * data_masked["sample_mask"].unsqueeze(-1)).sum()
    ce_masked = loss_fn._compute_ce(logits, data_masked, gvt_masked)

    data_single = BatchedDataDict(
        {
            "input_ids": input_ids[:1],
            "token_mask": token_mask[:1],
            "sample_mask": torch.tensor([1.0]),
        }
    )
    gvt_single = (token_mask[:1, 1:] * data_single["sample_mask"].unsqueeze(-1)).sum()
    ce_single = loss_fn._compute_ce(logits[:1], data_single, gvt_single)

    assert torch.allclose(ce_masked, ce_single, atol=1e-6)


def test_cross_tokenizer_prepare_loss_input_partitions_canonical_ce(
    tmp_path, monkeypatch
):
    """Automodel CP assigns one disjoint canonical CE window to each rank."""
    loss_fn = _ct_loss_fn(_write_ct_projection(tmp_path), gold_loss=False)
    full_logprobs = torch.tensor([[-1.0, -2.0, -3.0]], requires_grad=True)
    token_mask = torch.tensor([[1.0, 1.0, 0.0, 1.0]])
    cp_group = object()
    data = BatchedDataDict(
        {
            "input_ids": torch.tensor([[0, 1, 2, 3]]),
            "token_mask": token_mask,
            "sample_mask": torch.ones(1),
        }
    )

    monkeypatch.setattr(
        "cross_tokenizer_distillation.worker_extension.prepare_xtoken_cross_tokenizer_loss_input",
        lambda *args, **kwargs: (torch.empty(0), {}, {}, None, cp_group),
    )
    monkeypatch.setattr(
        "cross_tokenizer_distillation.worker_extension.get_cp_sharded_next_token_logprobs",
        lambda *args, **kwargs: full_logprobs,
    )
    monkeypatch.setattr("torch.distributed.get_world_size", lambda group: 2)
    monkeypatch.setattr("torch.distributed.get_rank", lambda group: 1)

    loss_input, prepared_data = prepare_cross_tokenizer_loss_input(
        torch.empty(0),
        data,
        loss_fn,
        context_parallel_group=cp_group,
        cp_sharder=object(),
    )

    torch.testing.assert_close(
        loss_input["student_next_token_logprobs"], torch.tensor([[-3.0, 0.0]])
    )
    torch.testing.assert_close(
        loss_input["student_next_token_mask"], torch.tensor([[1.0, 0.0]])
    )
    assert prepared_data is data


def test_cross_tokenizer_prepare_loss_input_rejects_nondivisible_cp_window(
    tmp_path, monkeypatch
):
    """Automodel CP rejects canonical CE windows that cannot partition evenly."""
    loss_fn = _ct_loss_fn(_write_ct_projection(tmp_path), gold_loss=False)
    next_token_logprobs = torch.tensor(
        [[-1.0, -2.0, -3.0, -4.0, -5.0]], requires_grad=True
    )
    cp_group = object()
    data = BatchedDataDict(
        {
            "input_ids": torch.zeros((1, 6), dtype=torch.long),
            "token_mask": torch.ones((1, 6)),
            "sample_mask": torch.ones(1),
        }
    )

    monkeypatch.setattr(
        "cross_tokenizer_distillation.worker_extension.prepare_xtoken_cross_tokenizer_loss_input",
        lambda *args, **kwargs: (torch.empty(0), {}, {}, None, cp_group),
    )
    monkeypatch.setattr(
        "cross_tokenizer_distillation.worker_extension.get_cp_sharded_next_token_logprobs",
        lambda *args, **kwargs: next_token_logprobs,
    )
    monkeypatch.setattr("torch.distributed.get_world_size", lambda group: 4)

    with pytest.raises(ValueError, match=r"sequence_length=6, cp_size=4"):
        prepare_cross_tokenizer_loss_input(
            torch.empty(0),
            data,
            loss_fn,
            context_parallel_group=cp_group,
            cp_sharder=object(),
        )


def test_cross_tokenizer_precomputed_ce_reduces_partitioned_cp_window(
    tmp_path, monkeypatch
):
    """Precomputed CE sums CP-window values while preserving local gradients."""
    loss_fn = _ct_loss_fn(_write_ct_projection(tmp_path), gold_loss=False)
    data = BatchedDataDict({"sample_mask": torch.ones(1)})
    next_token_logprobs = torch.tensor([[-1.0, -2.0]], requires_grad=True)
    next_token_mask = torch.ones_like(next_token_logprobs)
    cp_group = object()
    reduce_calls = []

    def reduce_sum(value, group):
        reduce_calls.append((value.detach().clone(), group))
        return value

    monkeypatch.setattr(
        "cross_tokenizer_distillation.algorithms.loss.projection_based.group_all_reduce_sum_with_grad",
        reduce_sum,
    )

    ce = loss_fn._compute_ce(
        torch.empty(0),
        data,
        torch.tensor(2.0),
        student_next_token_logprobs=next_token_logprobs,
        student_next_token_mask=next_token_mask,
        cp_group=cp_group,
    )

    torch.testing.assert_close(ce, torch.tensor(1.5))
    ce.backward()
    torch.testing.assert_close(
        next_token_logprobs.grad,
        torch.tensor([[-0.5, -0.5]]),
    )
    assert len(reduce_calls) == 1
    torch.testing.assert_close(reduce_calls[0][0], torch.tensor(1.5))
    assert reduce_calls[0][1] is cp_group


def test_cross_tokenizer_partitioned_cp_ce_matches_cp1_value_and_gradient(tmp_path):
    """Summed CP2 CE windows are numerically identical to the CP1 full CE."""
    loss_fn = _ct_loss_fn(_write_ct_projection(tmp_path), gold_loss=False)
    data = BatchedDataDict(
        {
            "token_mask": torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]]),
            "sample_mask": torch.tensor([1.0, 0.0]),
        }
    )
    global_valid_toks = torch.tensor(2.0)
    full_mask = data["token_mask"].roll(shifts=-1, dims=1)
    full_mask[:, -1] = 0

    cp1_logprobs = torch.tensor(
        [[-1.0, -2.0, -3.0], [-10.0, -20.0, -30.0]], requires_grad=True
    )
    cp1_loss = loss_fn._compute_ce(
        torch.empty(0),
        data,
        global_valid_toks,
        student_next_token_logprobs=cp1_logprobs,
        student_next_token_mask=full_mask[:, :-1],
        cp_group=None,
    )
    cp1_loss.backward()

    cp2_logprobs = cp1_logprobs.detach().clone().requires_grad_(True)
    cp2_padded = torch.cat([cp2_logprobs, torch.zeros_like(cp2_logprobs[:, :1])], dim=1)
    cp2_local_seq_len = cp2_padded.shape[1] // 2
    cp2_losses = []
    for cp_rank in range(2):
        seq_start = cp_rank * cp2_local_seq_len
        cp2_losses.append(
            loss_fn._compute_ce(
                torch.empty(0),
                data,
                global_valid_toks,
                student_next_token_logprobs=cp2_padded.narrow(
                    1, seq_start, cp2_local_seq_len
                ),
                student_next_token_mask=full_mask.narrow(
                    1, seq_start, cp2_local_seq_len
                ),
                cp_group=None,
            )
        )
    cp2_loss = sum(cp2_losses)
    cp2_loss.backward()

    torch.testing.assert_close(cp2_loss, cp1_loss)
    torch.testing.assert_close(cp2_logprobs.grad, cp1_logprobs.grad)
