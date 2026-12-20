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

import json
import tempfile

import pytest

from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.data.chat_templates import COMMON_CHAT_TEMPLATES
from nemo_rl.data.datasets import load_response_dataset
from nemo_rl.data.datasets.response_datasets import OpenAIFormatDataset
from nemo_rl.data.datasets.response_datasets.response_dataset import (
    resolve_source_sample_id,
)


@pytest.fixture
def sample_data(request):
    chat_key = request.param[0]
    system_key = request.param[1]

    data = {
        chat_key: [
            {"role": "user", "content": "What is the capital of France?"},
            {"role": "assistant", "content": "The capital of France is Paris."},
        ],
    }

    if system_key is not None:
        data[system_key] = "You are a helpful assistant."

    # Create temporary files for train and validation data
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(data, f)
        data_path = f.name

    return data_path


@pytest.fixture(scope="function")
def tokenizer():
    """Initialize tokenizer for the test model."""
    tokenizer = get_tokenizer({"name": "Qwen/Qwen3-0.6B"})
    return tokenizer


@pytest.mark.parametrize("sample_data", [("messages", None)], indirect=True)
def test_dataset_initialization(sample_data):
    data_path = sample_data
    data_config = {
        "dataset_name": "openai_format",
        "data_path": data_path,
    }
    dataset = load_response_dataset(data_config)

    assert dataset.chat_key == "messages"
    assert len(dataset.dataset) == 1


@pytest.mark.parametrize("sample_data", [("conversations", None)], indirect=True)
def test_custom_keys(sample_data):
    data_path = sample_data
    data_config = {
        "dataset_name": "openai_format",
        "data_path": data_path,
        "chat_key": "conversations",
        "system_prompt": "You are a helpful assistant.",
    }
    dataset = load_response_dataset(data_config)

    assert dataset.chat_key == "conversations"
    assert dataset.system_prompt == "You are a helpful assistant."


@pytest.mark.parametrize("sample_data", [("messages", "system_key")], indirect=True)
def test_message_formatting(sample_data, tokenizer):
    # load the dataset
    data_path = sample_data
    dataset = OpenAIFormatDataset(
        data_path,
        chat_key="messages",
        system_key="system_key",
    )

    # check the first example
    first_example = dataset.dataset[0]

    assert "task_name" in first_example
    assert first_example["messages"][0]["role"] == "system"
    assert first_example["messages"][0]["content"] == "You are a helpful assistant."
    assert first_example["messages"][1]["role"] == "user"
    assert first_example["messages"][1]["content"] == "What is the capital of France?"
    assert first_example["messages"][2]["role"] == "assistant"
    assert first_example["messages"][2]["content"] == "The capital of France is Paris."

    # check the combined message
    chat_template = COMMON_CHAT_TEMPLATES.passthrough_prompt_response
    combined_message = tokenizer.apply_chat_template(
        first_example["messages"],
        chat_template=chat_template,
        tokenize=False,
        add_generation_prompt=False,
        add_special_tokens=False,
    )

    assert combined_message == "".join(
        message["content"] for message in first_example["messages"]
    )


@pytest.mark.parametrize(
    "row,expected",
    [
        ({"sample_id": "s", "id": "i", "uuid": "u"}, "s"),
        ({"id": "i", "uuid": "u"}, "i"),
        ({"sample_id": " ", "id": None, "uuid": "u"}, "u"),
        ({"id": 0}, "0"),
    ],
    ids=["sample_id-first", "id-before-uuid", "blank-and-none-skipped", "zero-kept"],
)
def test_resolve_source_sample_id_takes_first_non_blank_upstream_id(row, expected):
    sample_id = resolve_source_sample_id(
        row, 5, data_path="org/corpus", subset=None, split="train"
    )

    assert sample_id == expected


def test_resolve_source_sample_id_synthesized_format():
    sample_id = resolve_source_sample_id(
        {}, 7, data_path="org/corpus", subset="subset-a", split="train"
    )

    # The ID text is the row's identity: changing the format renames every row.
    assert sample_id == (
        "source-row:2530aa6d434b5f23234ecf4f166a5e911eb0e514f45017698cc6d68da110e949:7"
    )
    # split=None names the same namespace as an explicit "train".
    assert sample_id == resolve_source_sample_id(
        {}, 7, data_path="org/corpus", subset="subset-a", split=None
    )


@pytest.mark.parametrize("use_preserving_dataset", [False, True])
def test_identity_is_attached_before_both_openai_formatting_paths(
    tmp_path, use_preserving_dataset
):
    data_path = tmp_path / "chat.jsonl"
    records = [
        {
            "messages": [{"role": "assistant", "content": "sample-id"}],
            "sample_id": "native-sample-id",
        },
        {
            "messages": [{"role": "assistant", "content": "id"}],
            "id": "native-id",
        },
        {
            "messages": [{"role": "assistant", "content": "uuid"}],
            "uuid": "550e8400-e29b-41d4-a716-446655440000",
        },
        {"messages": [{"role": "assistant", "content": "synthesized"}]},
    ]
    data_path.write_text(
        "\n".join(json.dumps(record) for record in records), encoding="utf-8"
    )

    dataset = OpenAIFormatDataset(
        str(data_path), use_preserving_dataset=use_preserving_dataset
    )

    assert [row["sample_id"] for row in dataset.dataset] == [
        "native-sample-id",
        "native-id",
        "550e8400-e29b-41d4-a716-446655440000",
        resolve_source_sample_id(
            records[3],
            3,
            data_path=str(data_path),
            subset=None,
            split="train",
        ),
    ]


@pytest.mark.parametrize("use_preserving_dataset", [False, True])
@pytest.mark.parametrize("upstream_ids", [[7, 8], [1.5, 2.25]], ids=["int", "float"])
def test_numeric_upstream_sample_ids_are_strings_on_both_paths(
    tmp_path, use_preserving_dataset, upstream_ids
):
    # One number type per file: the JSON reader promotes a mixed int/float
    # column to float, so 7 would load as 7.0 on the Hugging Face path only.
    data_path = tmp_path / "numeric_ids.jsonl"
    data_path.write_text(
        "\n".join(
            json.dumps(
                {
                    "messages": [{"role": "assistant", "content": "answer"}],
                    "sample_id": upstream_id,
                }
            )
            for upstream_id in upstream_ids
        ),
        encoding="utf-8",
    )

    dataset = OpenAIFormatDataset(
        str(data_path), use_preserving_dataset=use_preserving_dataset
    )

    assert [row["sample_id"] for row in dataset.dataset] == [
        str(upstream_id) for upstream_id in upstream_ids
    ]
