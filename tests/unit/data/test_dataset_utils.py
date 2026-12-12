# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

import json
from pathlib import Path

import pytest

from nemo_rl.data.datasets.utils import (
    load_dataset_from_path,
    task_name_from_data_path,
)


def test_load_dataset_from_path_recognizes_megatron_jsonl_packed(
    tmp_path: Path,
) -> None:
    data_path = tmp_path / "sample.jsonl.packed"
    record = {
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "assistant", "content": "answer"},
        ]
    }
    data_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    dataset = load_dataset_from_path(str(data_path))

    assert len(dataset) == 1
    assert dataset[0] == record


def test_load_dataset_from_path_preserves_packed_jsonl_rows(
    tmp_path: Path,
) -> None:
    data_path = tmp_path / "sample.jsonl.packed"
    row = '{"messages": [{"role": "user", "content": "hello"}]}'
    data_path.write_text(row + "\n", encoding="utf-8")

    dataset = load_dataset_from_path(str(data_path), preserve_jsonl_rows=True)

    assert dataset[0]["text"] == row


@pytest.mark.parametrize(
    ("data_path", "expected"),
    [
        ("data/math/train.jsonl", "math-train"),
        ("train.jsonl", "train"),
        ("/train.jsonl", "train"),
        ("openai/gsm8k", "openai-gsm8k"),
        ("/data/run/train.jsonl.packed", "run-train"),
        ("data/v1.5/math.jsonl", "v1.5-math"),
        ("data/v1.5/code.jsonl", "v1.5-code"),
        ("/ckpt/Qwen2.5-sft/train.jsonl", "Qwen2.5-sft-train"),
    ],
)
def test_task_name_from_data_path(data_path: str, expected: str) -> None:
    assert task_name_from_data_path(data_path) == expected


def test_response_datasets_in_a_dotted_directory_keep_distinct_task_names(
    tmp_path: Path,
) -> None:
    from nemo_rl.data.datasets.response_datasets.response_dataset import (
        ResponseDataset,
    )

    dotted_dir = tmp_path / "v1.5"
    dotted_dir.mkdir()
    names = []
    for benchmark in ("math", "code"):
        data_path = dotted_dir / f"{benchmark}.jsonl"
        data_path.write_text(json.dumps({"input": "q", "output": "a"}) + "\n")
        names.append(ResponseDataset(str(data_path)).task_name)

    assert names == ["v1.5-math", "v1.5-code"]
