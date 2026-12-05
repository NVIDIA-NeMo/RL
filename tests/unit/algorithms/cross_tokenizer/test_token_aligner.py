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
"""Unit tests for the offset-based cross-tokenizer ``TokenAligner``.

The aligner pairs student and teacher tokens by the character spans they cover
in the shared source text. These tests exercise the single-sample kernel
(:func:`align_by_offsets_cluster`) and the batched :meth:`TokenAligner.align`
entry point with hand-built offsets, plus the invariants downstream loss code
relies on (chunk-id sentinels for padding and correct token pairing).
"""

from __future__ import annotations

from dataclasses import fields as dc_fields
from dataclasses import is_dataclass
from unittest.mock import patch

import pytest
import torch

from nemo_rl.algorithms.loss.cross_tokenizer.loss_utils import (
    chunk_average_log_probs,
    valid_chunk_mask,
)
from nemo_rl.data.cross_tokenizer import token_aligner as ta
from nemo_rl.data.cross_tokenizer.token_aligner import (
    AlignmentBatch,
    AlignmentPair,
    TokenAligner,
    align_by_offsets_cluster,
)

# ---------------------------------------------------------------------------
# Test scaffolding — barebones tokenizer + aligner, no real HF / projection.
# ---------------------------------------------------------------------------


class _FakeTokenizer:
    """Minimal HF stand-in: id -> token string plus special-token role attrs.

    The offset kernel uses the ``*_token_id`` / ``all_special_ids`` attributes
    to classify ``(0, 0)``-offset positions by role. The aligner also converts
    token strings for offset normalization and decodes spans for validation.
    """

    def __init__(
        self,
        id_to_tok: dict[int, str],
        *,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
        pad_token_id: int | None = 0,
    ):
        self._id_to_tok = id_to_tok
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.unk_token_id = None
        self.sep_token_id = None
        self.cls_token_id = None
        self.mask_token_id = None
        self.all_special_ids = [
            i for i in (bos_token_id, eos_token_id, pad_token_id) if i is not None
        ]

    def convert_ids_to_tokens(self, ids):
        return [self._id_to_tok.get(int(i), f"<unk{i}>") for i in ids]

    def decode(
        self, ids, *, skip_special_tokens=False, clean_up_tokenization_spaces=False
    ):
        assert not skip_special_tokens
        assert not clean_up_tokenization_spaces
        return (
            "".join(self.convert_ids_to_tokens(ids)).replace("Ġ", " ").replace("▁", " ")
        )


def _make_aligner(
    student_vocab: dict[int, str],
    teacher_vocab: dict[int, str],
    *,
    bos_token_id: int | None = None,
    eos_token_id: int | None = None,
    pad_token_id: int | None = 0,
) -> TokenAligner:
    """Bypass projection loading and produce a TokenAligner for align()."""
    aligner = TokenAligner.__new__(TokenAligner)
    aligner.student_tokenizer = _FakeTokenizer(
        student_vocab,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
    )
    aligner.teacher_tokenizer = _FakeTokenizer(
        teacher_vocab,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
    )
    return aligner


# ---------------------------------------------------------------------------
# AlignmentPair dataclass shape (call sites read these fields by name).
# ---------------------------------------------------------------------------


EXPECTED_ALIGNMENT_PAIR_FIELDS = (
    "s_start",
    "s_end",
    "t_start",
    "t_end",
    "is_correct",
)


def test_alignment_pair_dataclass_has_expected_fields():
    """``AlignmentPair`` contains the five fields ``_pairs_to_batch`` reads."""
    assert is_dataclass(AlignmentPair)
    field_names = tuple(f.name for f in dc_fields(AlignmentPair))
    assert set(field_names) == set(EXPECTED_ALIGNMENT_PAIR_FIELDS), field_names


# ---------------------------------------------------------------------------
# Single-sample offset kernel.
# ---------------------------------------------------------------------------


def test_kernel_one_to_one_identical_tokenization():
    """Same tokenization on both sides → one 1-1 content pair per token."""
    tok = _FakeTokenizer({1: "Hello", 2: "Ġworld"})
    ids = [1, 2]
    offs = [(0, 5), (5, 11)]
    pairs = align_by_offsets_cluster(ids, offs, tok, ids, offs, tok)

    assert pairs == [
        AlignmentPair(s_start=0, s_end=1, t_start=0, t_end=1),
        AlignmentPair(s_start=1, s_end=2, t_start=1, t_end=2),
    ]
    # The kernel finds ranges; decoded-text validation belongs to the aligner.
    assert all(pair.is_correct is False for pair in pairs)


def test_kernel_many_student_tokens_to_one_teacher_token():
    """Student splits a word the teacher keeps whole → one N-to-1 group whose
    char spans reconcile (student ``[0,2)+[2,5)`` covers teacher ``[0,5)``).
    """
    s_tok = _FakeTokenizer({1: "He", 2: "llo"})
    t_tok = _FakeTokenizer({3: "Hello"})
    pairs = align_by_offsets_cluster(
        [1, 2], [(0, 2), (2, 5)], s_tok, [3], [(0, 5)], t_tok
    )

    assert pairs == [AlignmentPair(s_start=0, s_end=2, t_start=0, t_end=1)]


def test_kernel_coverage_divergence_emits_orphans():
    """When char coverage can't reconcile, each side is emitted as an orphan
    group (empty on the other side, ``is_correct=False``).
    """
    s_tok = _FakeTokenizer({1: "ab"})
    t_tok = _FakeTokenizer({2: "abc"})
    pairs = align_by_offsets_cluster([1], [(0, 2)], s_tok, [2], [(0, 3)], t_tok)

    assert len(pairs) == 2
    ranges = {(p.s_start, p.s_end, p.t_start, p.t_end) for p in pairs}
    assert ranges == {(0, 1, -1, -1), (-1, -1, 0, 1)}
    assert all(pair.is_correct is False for pair in pairs)


def test_kernel_leading_specials_paired_by_role():
    """Leading BOS tokens with different surface forms pair 1-1 by role."""
    s_tok = _FakeTokenizer({7: "<bos>", 1: "Hi"}, bos_token_id=7)
    t_tok = _FakeTokenizer({8: "<s>", 1: "Hi"}, bos_token_id=8)
    pairs = align_by_offsets_cluster(
        [7, 1], [(0, 0), (0, 2)], s_tok, [8, 1], [(0, 0), (0, 2)], t_tok
    )

    assert pairs == [
        AlignmentPair(s_start=0, s_end=1, t_start=0, t_end=1),
        AlignmentPair(s_start=1, s_end=2, t_start=1, t_end=2),
    ]


# ---------------------------------------------------------------------------
# Batched align(): shapes, padding sentinels, correct token pairing.
# ---------------------------------------------------------------------------


def test_align_end_to_end_shapes_are_consistent():
    """``align`` emits a fully-shaped :class:`AlignmentBatch` for trivial input."""
    vocab = {0: "<pad>", 1: "Hello", 2: "Ġworld", 3: "!"}
    aligner = _make_aligner(vocab, vocab, pad_token_id=0)
    student_ids = torch.tensor([[1, 2, 3, 0]], dtype=torch.long)
    teacher_ids = torch.tensor([[1, 2, 3, 0]], dtype=torch.long)
    offsets = torch.tensor([[[0, 5], [5, 11], [11, 12], [0, 0]]], dtype=torch.long)

    batch = aligner.align(
        student_ids,
        teacher_ids,
        student_offsets=offsets,
        teacher_offsets=offsets.clone(),
    )
    b, t_s = student_ids.shape
    _, t_t = teacher_ids.shape

    assert batch.student_chunk_id.shape == (b, t_s)
    assert batch.teacher_chunk_id.shape == (b, t_t)
    assert batch.pair_valid.dtype == torch.bool
    assert batch.pair_valid.shape == (b, 4)
    assert batch.pair_is_correct.shape == batch.pair_valid.shape


def test_align_marks_one_to_one_correct_pairs():
    """Identical tokenizations assign each content token a correct 1-1 pair."""
    vocab = {1: "Hello", 2: "Ġworld", 3: "!"}
    aligner = _make_aligner(vocab, vocab, pad_token_id=0)
    ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
    offsets = torch.tensor([[[0, 5], [5, 11], [11, 12]]], dtype=torch.long)

    batch = aligner.align(
        ids, ids.clone(), student_offsets=offsets, teacher_offsets=offsets.clone()
    )

    assert batch.pair_valid[0].tolist() == [True, True, True]
    assert batch.pair_is_correct[0].tolist() == [True, True, True]
    assert batch.student_chunk_id[0].tolist() == [0, 1, 2]
    assert batch.teacher_chunk_id[0].tolist() == [0, 1, 2]


def test_align_padding_positions_receive_sentinel_chunk_id():
    """Tail-padded positions must keep ``chunk_id == -1`` once the attention
    mask is supplied; real content is untouched, and no surviving chunk draws
    only from padding.
    """
    vocab = {0: "<pad>", 1: "Hello", 2: "Ġworld", 3: "!"}
    aligner = _make_aligner(vocab, vocab, pad_token_id=0)

    # Sample 0: 3 content + 3 pad. Sample 1: 6 content (no padding).
    student_ids = torch.tensor(
        [[1, 2, 3, 0, 0, 0], [1, 2, 3, 2, 3, 1]], dtype=torch.long
    )
    teacher_ids = student_ids.clone()
    content_offsets = [[0, 5], [5, 11], [11, 12], [12, 18], [18, 19], [19, 24]]
    pad_offsets = [[0, 5], [5, 11], [11, 12], [0, 0], [0, 0], [0, 0]]
    offsets = torch.tensor([pad_offsets, content_offsets], dtype=torch.long)
    attention_mask = torch.tensor(
        [[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long
    )

    masked = aligner.align(
        student_ids,
        teacher_ids,
        student_offsets=offsets,
        teacher_offsets=offsets.clone(),
        student_attention_mask=attention_mask,
        teacher_attention_mask=attention_mask,
    )

    # Pad positions of sample 0 are not-in-any-chunk on both sides.
    assert (masked.student_chunk_id[0, -3:] == -1).all(), masked.student_chunk_id[0]
    assert (masked.teacher_chunk_id[0, -3:] == -1).all(), masked.teacher_chunk_id[0]
    # Real content is untouched: sample 0's first 3 positions keep a chunk,
    # and the fully-real sample 1 is all-chunked.
    assert (masked.student_chunk_id[0, :3] != -1).all()
    assert (masked.student_chunk_id[1] != -1).all()

    # Downstream gate: no surviving chunk may draw only from padding.
    max_chunks = int(masked.pair_valid.shape[1])
    dummy = torch.zeros((2, student_ids.shape[1], 1))
    _, s_sizes = chunk_average_log_probs(dummy, masked.student_chunk_id, max_chunks)
    _, t_sizes = chunk_average_log_probs(dummy, masked.teacher_chunk_id, max_chunks)
    chunk_mask = valid_chunk_mask(s_sizes, t_sizes, masked.pair_valid)
    assert chunk_mask.sum() > 0
    assert bool((s_sizes[chunk_mask] > 0).all())
    assert bool((t_sizes[chunk_mask] > 0).all())


def test_align_pair_valid_drops_padding_pairs():
    """In a right-padded batch with rows of different lengths, the pairs over
    padding are invalid, while real two-sided pairs and the student-only
    start-of-text pair (one-sided by alignment) stay valid.
    """
    vocab = {0: "<pad>", 7: "<bos>", 1: "Hello", 2: "Ġworld", 3: "!"}
    aligner = _make_aligner(vocab, vocab, bos_token_id=7, pad_token_id=0)

    # Only the student starts with <bos>; row 1 is two tokens shorter.
    student_ids = torch.tensor([[7, 1, 2, 3], [7, 1, 0, 0]], dtype=torch.long)
    teacher_ids = torch.tensor([[1, 2, 3], [1, 0, 0]], dtype=torch.long)
    student_offsets = torch.tensor(
        [[[0, 0], [0, 5], [5, 11], [11, 12]], [[0, 0], [0, 5], [0, 0], [0, 0]]],
        dtype=torch.long,
    )
    teacher_offsets = torch.tensor(
        [[[0, 5], [5, 11], [11, 12]], [[0, 5], [0, 0], [0, 0]]], dtype=torch.long
    )

    batch = aligner.align(
        student_ids,
        teacher_ids,
        student_offsets=student_offsets,
        teacher_offsets=teacher_offsets,
        student_attention_mask=student_ids.ne(0),
        teacher_attention_mask=teacher_ids.ne(0),
    )

    # Pair 0 is <bos> alone; row 1's pairs 2-3 pair padding with padding.
    assert batch.student_chunk_id.tolist() == [[0, 1, 2, 3], [0, 1, -1, -1]]
    assert batch.teacher_chunk_id.tolist() == [[1, 2, 3], [1, -1, -1]]
    assert batch.pair_valid.tolist() == [
        [True, True, True, True],
        [True, True, False, False],
    ]


def test_align_pair_valid_drops_eos_paired_with_padding():
    """A real student end-of-text token that alignment pairs with teacher
    padding (``eos`` and ``pad`` match by role) gives a pair whose teacher
    tokens are all padding, so the pair is invalid.
    """
    vocab = {0: "<pad>", 9: "<eos>", 1: "Hello", 2: "Ġworld", 3: "!"}
    aligner = _make_aligner(vocab, vocab, eos_token_id=9, pad_token_id=0)

    # Only the student appends <eos>. Row 1 is longer, so row 0 is padded on
    # both sides and its <eos> meets the first teacher padding token.
    student_ids = torch.tensor(
        [[1, 2, 3, 9, 0, 0], [1, 2, 3, 2, 3, 9]], dtype=torch.long
    )
    teacher_ids = torch.tensor([[1, 2, 3, 0, 0], [1, 2, 3, 2, 3]], dtype=torch.long)
    content = [[0, 5], [5, 11], [11, 12], [12, 18], [18, 19]]
    student_offsets = torch.tensor(
        [content[:3] + [[0, 0]] * 3, content + [[0, 0]]], dtype=torch.long
    )
    teacher_offsets = torch.tensor(
        [content[:3] + [[0, 0]] * 2, content], dtype=torch.long
    )

    batch = aligner.align(
        student_ids,
        teacher_ids,
        student_offsets=student_offsets,
        teacher_offsets=teacher_offsets,
        student_attention_mask=student_ids.ne(0),
        teacher_attention_mask=teacher_ids.ne(0),
    )

    # Row 0: pair 3 is <eos> with teacher padding, pair 4 padding with padding.
    assert batch.student_chunk_id[0].tolist() == [0, 1, 2, 3, -1, -1]
    assert batch.teacher_chunk_id[0].tolist() == [0, 1, 2, -1, -1]
    assert batch.pair_valid.tolist() == [
        [True, True, True, False, False],
        [True, True, True, True, True],
    ]


def test_module_exposes_alignment_kernel():
    """The offset kernel is reachable from the package namespace (callers use
    it directly instead of poking at name-mangled internals).
    """
    assert hasattr(ta, "align_by_offsets_cluster")


# ---------------------------------------------------------------------------
# Chat path: align_one_offset_per_asst (per-assistant-message alignment).
# ---------------------------------------------------------------------------


def _chat_aligner(student_vocab, teacher_vocab):
    return _make_aligner(student_vocab, teacher_vocab)


def test_per_asst_whole_message_plus_eot():
    """One assistant turn: content tokens align (per-message rebased) and the
    end-of-turn marker gets a synthetic 1-1 pair. Positions are full-sequence.
    """
    aligner = _chat_aligner(
        {1: "<s>", 10: "Hello", 11: "Ġworld", 99: "<eot>"},
        {2: "<s>", 20: "Hello", 21: "Ġworld", 98: "<eot>"},
    )
    # scaffold [0,10) / Hello [10,15) / world [15,21) / eot [21,28)
    s_ids = [1, 10, 11, 99]
    s_off = [(0, 10), (10, 15), (15, 21), (21, 28)]
    # teacher renders in its own coordinates
    t_ids = [2, 20, 21, 98]
    t_off = [(0, 8), (8, 13), (13, 19), (19, 25)]

    pairs = aligner.align_one_offset_per_asst(
        s_ids,
        s_off,
        [(10, 21)],
        t_ids,
        t_off,
        [(8, 19)],
        student_asst_mask=[0, 1, 1, 1],
        teacher_asst_mask=[0, 1, 1, 1],
        student_eot_indices=[3],
        teacher_eot_indices=[3],
    )
    assert all(isinstance(pair, AlignmentPair) for pair in pairs)
    positions = [(p.s_start, p.s_end, p.t_start, p.t_end) for p in pairs]
    assert positions == [(1, 2, 1, 2), (2, 3, 2, 3), (3, 4, 3, 4)], positions
    assert pairs[-1].is_correct is True


def test_per_asst_uses_shared_strict_decoded_matcher():
    """The production per-assistant path owns slicing/rebasing and delegates
    each region's offset alignment and strict decoded comparison to the shared helper.
    """
    aligner = _chat_aligner(
        {10: "student_surface", 99: "<eot>"},
        {20: "teacher_surface", 98: "<eot>"},
    )
    aligner.student_tokenizer.decode = lambda *_args, **_kwargs: "e\u0301"
    aligner.teacher_tokenizer.decode = lambda *_args, **_kwargs: "\u00e9"

    with patch.object(
        aligner, "_align_one_offset", wraps=aligner._align_one_offset
    ) as helper:
        pairs = aligner.align_one_offset_per_asst(
            [10, 99],
            [(10, 11), (11, 12)],
            [(10, 11)],
            [20, 98],
            [(20, 21), (21, 22)],
            [(20, 21)],
            student_asst_mask=[1, 1],
            teacher_asst_mask=[1, 1],
            student_eot_indices=[1],
            teacher_eot_indices=[1],
        )

    helper.assert_called_once_with(
        student_ids=[10],
        teacher_ids=[20],
        student_offsets=[(0, 1)],
        teacher_offsets=[(0, 1)],
    )
    assert (pairs[0].s_start, pairs[0].s_end, pairs[0].t_start, pairs[0].t_end) == (
        0,
        1,
        0,
        1,
    )
    # NFC repair is reserved for native regions validated against source text.
    assert pairs[0].is_correct is False
    assert isinstance(pairs[0], AlignmentPair)


def test_per_asst_drop_first_content_pair():
    """``drop_first_content_pair`` removes the opener content pair, keeping the
    rest of the message (and the EOT) intact.
    """
    aligner = _chat_aligner(
        {1: "<s>", 10: "Hello", 11: "Ġworld", 99: "<eot>"},
        {2: "<s>", 20: "Hello", 21: "Ġworld", 98: "<eot>"},
    )
    s_ids = [1, 10, 11, 99]
    s_off = [(0, 10), (10, 15), (15, 21), (21, 28)]
    t_ids = [2, 20, 21, 98]
    t_off = [(0, 8), (8, 13), (13, 19), (19, 25)]

    pairs = aligner.align_one_offset_per_asst(
        s_ids,
        s_off,
        [(10, 21)],
        t_ids,
        t_off,
        [(8, 19)],
        student_asst_mask=[0, 1, 1, 1],
        teacher_asst_mask=[0, 1, 1, 1],
        student_eot_indices=[3],
        teacher_eot_indices=[3],
        drop_first_content_pair=True,
    )
    positions = [(p.s_start, p.s_end, p.t_start, p.t_end) for p in pairs]
    # first content pair (1,2,1,2) dropped; second content + EOT remain
    assert positions == [(2, 3, 2, 3), (3, 4, 3, 4)], positions


def test_per_asst_native_regions_and_included_regions():
    """Native reasoning/answer regions align independently; ``included_regions``
    restricts KD without touching the others.
    """
    aligner = _chat_aligner(
        {1: "<s>", 50: "R", 60: "A", 99: "<eot>"},
        {2: "<s>", 51: "R", 61: "A", 98: "<eot>"},
    )
    # scaffold [0,3) / R [3,4) / A [9,10) / eot [10,17)
    s_ids = [1, 50, 60, 99]
    s_off = [(0, 3), (3, 4), (9, 10), (10, 17)]
    t_ids = [2, 51, 61, 98]
    t_off = [(0, 2), (2, 3), (7, 8), (8, 15)]
    s_regions = [{"reasoning": (3, 4), "answer": (9, 10)}]
    t_regions = [{"reasoning": (2, 3), "answer": (7, 8)}]

    all_pairs = aligner.align_one_offset_per_asst(
        s_ids,
        s_off,
        [(3, 10)],
        t_ids,
        t_off,
        [(2, 8)],
        student_asst_mask=[0, 1, 1, 1],
        teacher_asst_mask=[0, 1, 1, 1],
        student_alignment_regions=s_regions,
        teacher_alignment_regions=t_regions,
        student_eot_indices=[3],
        teacher_eot_indices=[3],
    )
    assert [(p.s_start, p.s_end, p.t_start, p.t_end) for p in all_pairs] == [
        (1, 2, 1, 2),  # reasoning
        (2, 3, 2, 3),  # answer
        (3, 4, 3, 4),  # eot
    ]

    # Restrict KD to answer + eot: reasoning pair drops out.
    subset = aligner.align_one_offset_per_asst(
        s_ids,
        s_off,
        [(3, 10)],
        t_ids,
        t_off,
        [(2, 8)],
        student_asst_mask=[0, 1, 1, 1],
        teacher_asst_mask=[0, 1, 1, 1],
        student_alignment_regions=s_regions,
        teacher_alignment_regions=t_regions,
        student_eot_indices=[3],
        teacher_eot_indices=[3],
        included_regions=["answer", "eot"],
    )
    assert [(p.s_start, p.s_end, p.t_start, p.t_end) for p in subset] == [
        (2, 3, 2, 3),  # answer
        (3, 4, 3, 4),  # eot
    ]


@pytest.mark.parametrize("drop_first", [False, True])
def test_align_chat_batches_multiple_turns_with_different_template_offsets(
    drop_first: bool,
):
    """The public API rebases each turn, packs unequal pair counts, and pads.

    The first conversation has two turns and splits Hello only on the student.
    The second has one turn, with different header lengths on the two sides.
    """
    aligner = _chat_aligner(
        {0: "<pad>", 1: "<header>", 10: "He", 11: "llo", 12: "Bye", 99: "<eot>"},
        {0: "<pad>", 2: "<header>", 20: "Hello", 21: "Bye", 98: "<eot>"},
    )
    student_ids = torch.tensor(
        [[1, 10, 11, 99, 1, 12, 99, 0], [1, 12, 99, 0, 0, 0, 0, 0]]
    )
    teacher_ids = torch.tensor([[2, 20, 98, 2, 21, 98, 0], [2, 21, 98, 0, 0, 0, 0]])
    student_offsets = torch.tensor(
        [
            [(0, 5), (5, 7), (7, 10), (10, 15), (15, 20), (20, 23), (23, 28), (0, 0)],
            [(0, 9), (9, 12), (12, 17), *[(0, 0)] * 5],
        ]
    )
    teacher_offsets = torch.tensor(
        [
            [(0, 8), (8, 13), (13, 17), (17, 21), (21, 24), (24, 28), (0, 0)],
            [(0, 4), (4, 7), (7, 11), *[(0, 0)] * 4],
        ]
    )
    batch = aligner.align_chat(
        student_ids,
        teacher_ids,
        student_offsets=student_offsets,
        teacher_offsets=teacher_offsets,
        student_asst_char_spans=[[(5, 10), (20, 23)], [(9, 12)]],
        teacher_asst_char_spans=[[(8, 13), (21, 24)], [(4, 7)]],
        student_attention_mask=student_ids.ne(0),
        teacher_attention_mask=teacher_ids.ne(0),
        student_asst_mask=torch.tensor(
            [[0, 1, 1, 1, 0, 1, 1, 0], [0, 1, 1, 0, 0, 0, 0, 0]]
        ),
        teacher_asst_mask=torch.tensor([[0, 1, 1, 0, 1, 1, 0], [0, 1, 1, 0, 0, 0, 0]]),
        student_eot_indices=[[3, 6], [2]],
        teacher_eot_indices=[[2, 5], [2]],
        drop_first_content_pair=drop_first,
    )

    assert isinstance(batch, AlignmentBatch)
    assert batch.student_chunk_id.shape == student_ids.shape
    assert batch.teacher_chunk_id.shape == teacher_ids.shape
    assert batch.pair_valid.dtype == torch.bool
    assert batch.pair_is_correct.dtype == torch.bool
    assert batch.student_chunk_id.dtype == torch.long
    if drop_first:
        assert batch.student_chunk_id.tolist() == [
            [-1, -1, -1, 0, -1, -1, 1, -1],
            [-1, -1, 0, -1, -1, -1, -1, -1],
        ]
        assert batch.teacher_chunk_id.tolist() == [
            [-1, -1, 0, -1, -1, 1, -1],
            [-1, -1, 0, -1, -1, -1, -1],
        ]
        assert batch.pair_valid.tolist() == [[True, True], [True, False]]
    else:
        assert batch.student_chunk_id.tolist() == [
            [-1, 0, 0, 1, -1, 2, 3, -1],
            [-1, 0, 1, -1, -1, -1, -1, -1],
        ]
        assert batch.teacher_chunk_id.tolist() == [
            [-1, 0, 1, -1, 2, 3, -1],
            [-1, 0, 1, -1, -1, -1, -1],
        ]
        assert batch.pair_valid.tolist() == [
            [True, True, True, True],
            [True, True, False, False],
        ]
    assert torch.equal(batch.pair_is_correct, batch.pair_valid)


@pytest.mark.parametrize("teacher_missing_eot", [False, True])
def test_align_chat_explicit_eot_skips_whitespace_and_handles_missing_eot(
    teacher_missing_eot: bool,
):
    """Explicit EOT indices skip template whitespace and handle missing EOTs."""
    aligner = _chat_aligner(
        {1: "<header>", 10: "Hi", 11: " ", 99: "<eot>"},
        {2: "<header>", 20: "Hi", 21: "\n", 98: "<eot>"},
    )
    student_ids = torch.tensor([[1, 10, 11, 99]])
    teacher_ids = torch.tensor([[2, 20, 21, 98]])
    student_offsets = torch.tensor([[(0, 5), (5, 7), (7, 8), (8, 13)]])
    teacher_offsets = torch.tensor([[(0, 9), (9, 11), (11, 12), (12, 17)]])
    if teacher_missing_eot:
        teacher_ids = teacher_ids[:, :3]
        teacher_offsets = teacher_offsets[:, :3]
    batch = aligner.align_chat(
        student_ids,
        teacher_ids,
        student_offsets=student_offsets,
        teacher_offsets=teacher_offsets,
        student_asst_char_spans=[[(5, 7)]],
        teacher_asst_char_spans=[[(9, 11)]],
        student_asst_mask=torch.tensor([[0, 1, 0, 1]]),
        teacher_asst_mask=torch.tensor(
            [[0, 1, 0]] if teacher_missing_eot else [[0, 1, 0, 1]]
        ),
        student_eot_indices=[[3]],
        teacher_eot_indices=[[-1 if teacher_missing_eot else 3]],
    )
    assert batch.student_chunk_id.tolist() == [
        [-1, 0, -1, -1 if teacher_missing_eot else 1]
    ]
    assert batch.teacher_chunk_id.tolist() == (
        [[-1, 0, -1]] if teacher_missing_eot else [[-1, 0, -1, 1]]
    )
    assert batch.pair_valid.sum().item() == (1 if teacher_missing_eot else 2)


def test_align_chat_routes_semantic_regions_and_excludes_attention_masked_tokens():
    """Region filtering survives batching, and padding cannot contribute to KD."""
    aligner = _chat_aligner(
        {1: "R", 2: "A", 99: "<eot>"},
        {1: "R", 2: "A", 99: "<eot>"},
    )
    ids = torch.tensor([[1, 2, 99]])
    offsets = torch.tensor([[(3, 4), (9, 10), (10, 15)]])
    batch = aligner.align_chat(
        ids,
        ids,
        student_offsets=offsets,
        teacher_offsets=offsets,
        student_asst_char_spans=[[(3, 10)]],
        teacher_asst_char_spans=[[(3, 10)]],
        student_asst_mask=torch.tensor([[1, 1, 1]]),
        teacher_asst_mask=torch.tensor([[1, 1, 1]]),
        student_alignment_regions=[[{"reasoning": (3, 4), "answer": (9, 10)}]],
        teacher_alignment_regions=[[{"reasoning": (3, 4), "answer": (9, 10)}]],
        student_eot_indices=[[2]],
        teacher_eot_indices=[[2]],
        student_attention_mask=torch.tensor([[1, 1, 0]]),
        teacher_attention_mask=torch.tensor([[1, 1, 0]]),
        included_regions=["answer", "eot"],
    )
    assert batch.student_chunk_id.tolist() == [[-1, 0, -1]]
    assert batch.teacher_chunk_id.tolist() == [[-1, 0, -1]]
    _, student_sizes = chunk_average_log_probs(
        torch.zeros((1, 3, 1)), batch.student_chunk_id, batch.pair_valid.shape[1]
    )
    _, teacher_sizes = chunk_average_log_probs(
        torch.zeros((1, 3, 1)), batch.teacher_chunk_id, batch.pair_valid.shape[1]
    )
    assert valid_chunk_mask(
        student_sizes, teacher_sizes, batch.pair_valid
    ).tolist() == [[True, False]]


def test_align_chat_preserves_per_turn_validation():
    """A missing assistant turn is rejected through the public entry point."""
    aligner = _chat_aligner({1: "Hi"}, {1: "Hi"})
    ids = torch.tensor([[1]])
    offsets = torch.tensor([[(0, 2)]])
    with pytest.raises(ValueError, match="assistant-turn count mismatch"):
        aligner.align_chat(
            ids,
            ids,
            student_offsets=offsets,
            teacher_offsets=offsets,
            student_asst_char_spans=[[(0, 2)]],
            teacher_asst_char_spans=[[]],
            student_asst_mask=torch.tensor([[1]]),
            teacher_asst_mask=torch.tensor([[0]]),
            student_eot_indices=[[-1]],
            teacher_eot_indices=[[]],
        )


@pytest.mark.parametrize("side", ["student", "teacher"])
@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("asst_mask", torch.tensor([1]), "{side}_asst_mask must have shape"),
        ("asst_mask", torch.tensor([[1, 1]]), "{side}_asst_mask must have shape"),
        ("eot_indices", [[]], "EOT index count must match assistant turns"),
        (
            "eot_indices",
            [[-2]],
            "{side} EOT indices must be -1 or valid token positions",
        ),
        (
            "eot_indices",
            [[1]],
            "{side} EOT indices must be -1 or valid token positions",
        ),
    ],
    ids=["mask-rank", "mask-length", "eot-count", "eot-negative", "eot-range"],
)
def test_align_chat_rejects_invalid_required_metadata(
    side: str,
    field: str,
    value: torch.Tensor | list[list[int]],
    error: str,
) -> None:
    """Malformed masks and EOT positions fail before tokens can be misaligned."""
    aligner = _chat_aligner({1: "Hi"}, {1: "Hi"})
    ids = torch.tensor([[1]])
    offsets = torch.tensor([[(0, 2)]])
    metadata = {
        "student_asst_mask": torch.tensor([[1]]),
        "teacher_asst_mask": torch.tensor([[1]]),
        "student_eot_indices": [[-1]],
        "teacher_eot_indices": [[-1]],
    }
    metadata[f"{side}_{field}"] = value
    with pytest.raises(ValueError, match=error.format(side=side)):
        aligner.align_chat(
            ids,
            ids,
            student_offsets=offsets,
            teacher_offsets=offsets,
            student_asst_char_spans=[[(0, 2)]],
            teacher_asst_char_spans=[[(0, 2)]],
            **metadata,
        )


@pytest.mark.parametrize("side", ["student", "teacher"])
@pytest.mark.parametrize("mask", [[], [1, 1]], ids=["too-short", "too-long"])
def test_per_asst_rejects_mask_length_mismatch(side: str, mask: list[int]) -> None:
    """Direct per-sample callers must supply one mask value for every token."""
    aligner = _chat_aligner({1: "Hi"}, {1: "Hi"})
    masks = {"student_asst_mask": [1], "teacher_asst_mask": [1]}
    masks[f"{side}_asst_mask"] = mask
    with pytest.raises(
        ValueError, match=f"{side}_asst_mask must have one entry per token"
    ):
        aligner.align_one_offset_per_asst(
            [1],
            [(0, 2)],
            [(0, 2)],
            [1],
            [(0, 2)],
            [(0, 2)],
            student_eot_indices=[-1],
            teacher_eot_indices=[-1],
            **masks,
        )
