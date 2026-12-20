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
"""CPU regression tests for CSD table preparation and validation."""

import sys
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from tools.cross_tokenizer.csd.build_subtoks_table import (
    build_subtoks_table,
    load_tokenizer,
    tokenizer_fingerprint,
)
from tools.cross_tokenizer.csd.build_subtoks_table import (
    main as build_main,
)
from tools.cross_tokenizer.csd.validate_subtoks_tables import main as validate_main
from tools.cross_tokenizer.csd.validate_subtoks_tables import validate_table


def _byte_tokenizer(
    extra_tokens: list[str], merges: list[tuple[str, str]]
) -> PreTrainedTokenizerFast:
    surfaces = sorted(pre_tokenizers.ByteLevel.alphabet()) + extra_tokens
    backend = Tokenizer(
        models.BPE(
            vocab={surface: i for i, surface in enumerate(surfaces)}, merges=merges
        )
    )
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=backend)


def _save_table(
    path: Path, source: PreTrainedTokenizerFast, destination: PreTrainedTokenizerFast
) -> dict:
    subtoks, lengths = build_subtoks_table(
        source=source, destination=destination, max_subtokens=8
    )
    table = {
        "subtoks": subtoks,
        "lengths": lengths,
        "N_max": 8,
        "V_src": len(source),
        "V_dst": len(destination),
        "source_fingerprint": tokenizer_fingerprint(source),
        "destination_fingerprint": tokenizer_fingerprint(destination),
    }
    torch.save(table, path)
    return table


def test_forward_and_reverse_tables_include_complete_chains():
    student = _byte_tokenizer(["ab"], [("a", "b")])
    teacher = _byte_tokenizer(["xy"], [("x", "y")])
    for source, destination, word in (
        (student, teacher, "ab"),
        (teacher, student, "xy"),
    ):
        subtoks, lengths = build_subtoks_table(
            source=source, destination=destination, max_subtokens=8
        )
        source_id = source.convert_tokens_to_ids(word)
        assert lengths[source_id].item() == 2
        assert subtoks[source_id, :2].tolist() == destination.convert_tokens_to_ids(
            list(word)
        )
        assert subtoks[source_id, 2:].tolist() == [-1] * 6


def test_partial_utf8_is_preserved_as_bytes():
    source = _byte_tokenizer(["âĢ"], [("â", "Ģ")])
    destination = _byte_tokenizer(["ï¿", "ï¿½"], [("ï", "¿"), ("ï¿", "½")])
    source_id = source.convert_tokens_to_ids("âĢ")
    assert source.decode([source_id]) == "\ufffd"
    subtoks, lengths = build_subtoks_table(
        source=source, destination=destination, max_subtokens=8
    )
    assert lengths[source_id].item() == 2
    assert subtoks[source_id, :2].tolist() == destination.convert_tokens_to_ids(
        ["â", "Ģ"]
    )


def test_overflow_is_unmapped_instead_of_truncating_the_event():
    source = _byte_tokenizer(["ab"], [("a", "b")])
    destination = _byte_tokenizer([], [])
    subtoks, lengths = build_subtoks_table(
        source=source, destination=destination, max_subtokens=1
    )
    source_id = source.convert_tokens_to_ids("ab")
    assert lengths[source_id].item() == 0
    assert subtoks[source_id].tolist() == [-1]


def test_nonpositive_chain_limit_is_rejected():
    tokenizer = _byte_tokenizer([], [])
    with pytest.raises(ValueError, match="must be positive"):
        build_subtoks_table(source=tokenizer, destination=tokenizer, max_subtokens=0)


@pytest.mark.parametrize("unsupported_side", ["source", "destination"])
@pytest.mark.parametrize("decoder_family", ["metaspace", "wordpiece"])
def test_context_dependent_decoders_are_rejected_before_table_io(
    tmp_path: Path, unsupported_side: str, decoder_family: str
):
    if decoder_family == "metaspace":
        # BPE, so only the ByteLevel-decoder check can reject this tokenizer.
        backend = Tokenizer(models.BPE({"x": 0, "▁the": 1, "the": 2}, merges=[]))
        backend.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="always")
    else:
        backend = Tokenizer(models.WordPiece({"[UNK]": 0, "x": 1, "##the": 2}))
        backend.decoder = decoders.WordPiece(prefix="##")
    unsupported = PreTrainedTokenizerFast(tokenizer_object=backend)
    if decoder_family == "metaspace":
        # Isolated decoding loses the leading space, so a decoded-text-only
        # table would falsely equate this token with the byte-BPE token "the".
        assert unsupported.decode([1]) == "the"
        assert unsupported.decode([0, 1]) == "x the"
    byte_tokenizer = _byte_tokenizer([], [])
    source, destination = (
        (unsupported, byte_tokenizer)
        if unsupported_side == "source"
        else (byte_tokenizer, unsupported)
    )
    error = "BPE model and ByteLevel decoder"
    with pytest.raises(ValueError, match=error):
        build_subtoks_table(source=source, destination=destination, max_subtokens=8)
    with pytest.raises(ValueError, match=error):
        validate_table(tmp_path / "table.pt", source=source, destination=destination)

    snapshot = tmp_path / "unsupported_tokenizer"
    unsupported.save_pretrained(snapshot)
    with pytest.raises(ValueError, match=error):
        load_tokenizer(str(snapshot), revision=None)


def test_semantic_roles_precede_shared_spelling_and_missing_roles_are_unmapped():
    source = _byte_tokenizer([], [])
    source.add_special_tokens({"eos_token": "<shared>", "bos_token": "<begin>"})
    destination = _byte_tokenizer([], [])
    destination.add_special_tokens({"pad_token": "<shared>", "eos_token": "<end>"})
    subtoks, lengths = build_subtoks_table(
        source=source, destination=destination, max_subtokens=8
    )
    assert lengths[source.eos_token_id].item() == 1
    assert subtoks[source.eos_token_id, 0].item() == destination.eos_token_id
    assert lengths[source.bos_token_id].item() == 0


def test_ambiguous_role_alias_uses_compatible_exact_special_spelling():
    source = _byte_tokenizer([], [])
    # BOS, EOS and UNK share one token, as in GPT-NeoX-style tokenizers; only the
    # destination EOS has its spelling, so resolving by role order fails.
    source.add_special_tokens(
        {"bos_token": "<end>", "eos_token": "<end>", "unk_token": "<end>"}
    )
    destination = _byte_tokenizer([], [])
    destination.add_special_tokens(
        {"bos_token": "<begin>", "eos_token": "<end>", "unk_token": "<unk>"}
    )
    subtoks, lengths = build_subtoks_table(
        source=source, destination=destination, max_subtokens=8
    )
    assert lengths[source.eos_token_id].item() == 1
    assert subtoks[source.eos_token_id, 0].item() == destination.eos_token_id


def test_specials_map_only_to_compatible_destination_specials():
    source = _byte_tokenizer([], [])
    source.add_special_tokens({"eos_token": "<shared>"})
    # Special only in the backend, like Llama-3's reserved tokens.
    source.add_tokens(["<tool>", "<think>"], special_tokens=True)
    destination = _byte_tokenizer([], [])
    destination.add_special_tokens({"pad_token": "<shared>"})
    destination.add_tokens(["<think>"])
    _, lengths = build_subtoks_table(
        source=source, destination=destination, max_subtokens=8
    )
    # <shared> is EOS here but PAD there, <tool> has no destination special, and
    # <think> is an ordinary destination token: none of them may be mapped.
    for token in ("<shared>", "<tool>", "<think>"):
        assert lengths[source.convert_tokens_to_ids(token)].item() == 0, token


def test_destination_role_alias_leaves_both_source_roles_unmapped():
    source = _byte_tokenizer([], [])
    source.add_special_tokens({"bos_token": "<begin>", "eos_token": "<end>"})
    destination = _byte_tokenizer([], [])
    destination.add_special_tokens({"bos_token": "<eot>", "eos_token": "<eot>"})
    _, lengths = build_subtoks_table(
        source=source, destination=destination, max_subtokens=8
    )
    assert lengths[source.bos_token_id].item() == 0
    assert lengths[source.eos_token_id].item() == 0


def test_shared_spelling_cannot_claim_a_role_mapped_destination(tmp_path: Path):
    # Like SmolLM3 to Granite: a lower-ID hard special has the destination EOS
    # spelling, and the higher-ID source EOS is spelled differently.
    source = _byte_tokenizer([], [])
    source.add_tokens(["<|end_of_text|>"], special_tokens=True)
    source.add_special_tokens({"eos_token": "<|im_end|>"})
    destination = _byte_tokenizer([], [])
    destination.add_special_tokens({"eos_token": "<|end_of_text|>"})
    look_alike = source.convert_tokens_to_ids("<|end_of_text|>")
    assert look_alike < source.eos_token_id
    path = tmp_path / "table.pt"
    table = _save_table(path, source, destination)
    assert table["lengths"][source.eos_token_id].item() == 1
    assert table["subtoks"][source.eos_token_id, 0].item() == destination.eos_token_id
    assert table["lengths"][look_alike].item() == 0
    validate_table(path, source=source, destination=destination)

    table["lengths"][look_alike] = 1
    table["subtoks"][look_alike, 0] = destination.eos_token_id
    torch.save(table, path)
    with pytest.raises(ValueError, match="does not preserve its token event"):
        validate_table(path, source=source, destination=destination)


def test_ordinary_added_token_cannot_become_a_semantic_special():
    source = _byte_tokenizer([], [])
    source.add_tokens(["<end>"])
    destination = _byte_tokenizer([], [])
    destination.add_special_tokens({"eos_token": "<end>"})
    _, lengths = build_subtoks_table(
        source=source, destination=destination, max_subtokens=8
    )
    assert lengths[source.convert_tokens_to_ids("<end>")].item() == 0


def test_ordinary_added_token_maps_by_its_decoded_text():
    source = _byte_tokenizer([], [])
    # An added token that is not special, like Qwen3's <think>.
    source.add_tokens(["<think>"])
    destination = _byte_tokenizer([], [])
    subtoks, lengths = build_subtoks_table(
        source=source, destination=destination, max_subtokens=8
    )
    row = source.convert_tokens_to_ids("<think>")
    expected = destination.convert_tokens_to_ids(list("<think>"))
    assert lengths[row].item() == len(expected)
    assert subtoks[row, : len(expected)].tolist() == expected


@pytest.mark.parametrize(
    "corruption", ["event", "range", "padding", "fingerprint", "role"]
)
def test_validator_rejects_invalid_tables(tmp_path: Path, corruption: str):
    source = _byte_tokenizer(["ab"], [("a", "b")])
    destination = _byte_tokenizer([], [])
    source.add_special_tokens({"eos_token": "<source-end>"})
    destination.add_special_tokens({"eos_token": "<destination-end>"})
    path = tmp_path / "table.pt"
    table = _save_table(path, source, destination)
    validate_table(path, source=source, destination=destination)
    row = source.convert_tokens_to_ids("ab")
    if corruption == "event":
        table["subtoks"][row, 1] = destination.convert_tokens_to_ids("x")
    elif corruption == "range":
        table["subtoks"][row, 0] = len(destination)
    elif corruption == "padding":
        table["subtoks"][row, 7] = 0
    elif corruption == "fingerprint":
        table["source_fingerprint"] = "wrong-tokenizer"
    elif corruption == "role":
        # Unmap EOS. Only the role check sees this: the event check skips unmapped rows.
        table["lengths"][source.eos_token_id] = 0
        table["subtoks"][source.eos_token_id, 0] = -1
    torch.save(table, path)
    with pytest.raises(ValueError):
        validate_table(path, source=source, destination=destination)


def test_validator_requires_exact_ordinary_matches(tmp_path: Path):
    source = _byte_tokenizer(["ab"], [("a", "b")])
    # Unmappable control: its only destination spelling is a special token.
    source.add_tokens(["<end>"])
    destination = _byte_tokenizer(["xy", "ab"], [("x", "y"), ("a", "b")])
    destination.add_special_tokens({"eos_token": "<end>"})
    path = tmp_path / "table.pt"
    table = _save_table(path, source, destination)
    row = source.convert_tokens_to_ids("ab")
    assert table["lengths"][row].item() == 1
    assert table["subtoks"][row, 0].item() == destination.convert_tokens_to_ids("ab")
    assert table["lengths"][source.convert_tokens_to_ids("<end>")].item() == 0
    validate_table(path, source=source, destination=destination)

    table["lengths"][row] = 0
    table["subtoks"][row] = -1
    torch.save(table, path)
    with pytest.raises(ValueError, match="must map to its exact destination token"):
        validate_table(path, source=source, destination=destination)


def test_public_build_and_validate_cli_workflow(tmp_path: Path, monkeypatch):
    student = _byte_tokenizer(["ab"], [("a", "b")])
    teacher = _byte_tokenizer(["xy"], [("x", "y")])
    student_dir, teacher_dir = tmp_path / "student", tmp_path / "teacher"
    student.save_pretrained(student_dir)
    teacher.save_pretrained(teacher_dir)
    forward, reverse = (
        tmp_path / "student_to_teacher.pt",
        tmp_path / "teacher_to_student.pt",
    )
    for source, destination, output in (
        (student_dir, teacher_dir, forward),
        (teacher_dir, student_dir, reverse),
    ):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "build_subtoks_table",
                "--source-tokenizer",
                str(source),
                "--destination-tokenizer",
                str(destination),
                "--max-subtokens",
                "8",
                "--output",
                str(output),
            ],
        )
        build_main()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate_subtoks_tables",
            "--student-tokenizer",
            str(student_dir),
            "--teacher-tokenizer",
            str(teacher_dir),
            "--student-to-teacher",
            str(forward),
            "--teacher-to-student",
            str(reverse),
        ],
    )
    validate_main()
