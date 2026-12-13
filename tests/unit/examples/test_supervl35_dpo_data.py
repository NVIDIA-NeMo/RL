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

import importlib.util
import pickle
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest


class FakeTable:
    """Represent the external table operations used by the dataset adapter."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.column_names = list(rows[0]) if rows else []

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, key: str) -> list[Any]:
        return [row[key] for row in self.rows]

    def filter(self, predicate: Any) -> FakeTable:
        return FakeTable([row for row in self.rows if predicate(row)])

    def map(self, formatter: Any, *, remove_columns: list[str]) -> FakeTable:
        assert set(remove_columns) == set(self.column_names)
        return FakeTable([formatter(row) for row in self.rows])


class NativeFormatter:
    """Expose whether raw selected rows reach the inherited formatter intact."""

    def format_data(self, row: dict[str, Any]) -> dict[str, Any]:
        return {"native_formatted_row": row, "task_name": self.task_name}


class FakeProcessedDataset:
    """Provide processed pairs plus task/tokenizer metadata for loader tests."""

    def __init__(self, size: int) -> None:
        self.rows = [
            {
                "idx": index,
                "loss_multiplier": 1.0,
                "length_chosen": index + 2,
                "length_rejected": index + 3,
                "message_log_chosen": [{"token_ids": [index, 1]}],
                "message_log_rejected": [{"token_ids": [index, 2]}],
            }
            for index in range(size)
        ]
        self.task_data_processors = {"HelpSteer3Code": "native_processor"}
        self.tokenizer = "native_tokenizer"
        self.visited: list[int] = []

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        self.visited.append(index)
        return self.rows[index]


@pytest.fixture
def data_module(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Replace external services while loading the production helper module."""
    dataset_module = ModuleType("datasets")
    loader = Mock()
    dataset_module.load_dataset = loader
    native_module = ModuleType("nemo_rl.data.datasets.preference_datasets.helpsteer3")
    native_module.HelpSteer3Dataset = NativeFormatter
    monkeypatch.setitem(sys.modules, "datasets", dataset_module)
    monkeypatch.setitem(sys.modules, native_module.__name__, native_module)
    module_name = "_supervl35_data_test"
    source = Path(__file__).resolve().parents[3] / "examples/supervl35_dpo/data.py"
    spec = importlib.util.spec_from_file_location(module_name, source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return SimpleNamespace(module=module, loader=loader)


def _raw_row(index: int, domain: str, preference: int) -> dict[str, Any]:
    return {
        "id": index,
        "domain": domain,
        "context": [{"role": "user", "content": "Write a function."}],
        "response1": "first",
        "response2": "second",
        "overall_preference": preference,
    }


@pytest.fixture
def experiment_data_harness(
    data_module: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> SimpleNamespace:
    """Exercise driver coverage gates without loading a tokenizer or dataset."""
    monkeypatch.setitem(sys.modules, "examples.supervl35_dpo.data", data_module.module)
    algorithm_utils = ModuleType("nemo_rl.algorithms.utils")
    algorithm_utils.get_tokenizer = Mock(return_value="tokenizer")
    dataset_utils = ModuleType("nemo_rl.data.utils")
    dataset_utils.setup_preference_data = Mock(
        return_value=(FakeProcessedDataset(9), {"default": FakeProcessedDataset(3)})
    )
    monkeypatch.setitem(sys.modules, algorithm_utils.__name__, algorithm_utils)
    monkeypatch.setitem(sys.modules, dataset_utils.__name__, dataset_utils)
    source = Path(__file__).resolve().parents[3] / "examples/supervl35_dpo/run.py"
    monkeypatch.syspath_prepend(str(source.parent))
    spec = importlib.util.spec_from_file_location("_supervl35_run_test", source)
    assert spec is not None and spec.loader is not None
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    config = SimpleNamespace(
        policy={
            "tokenizer": {"name": "test"},
            "train_global_batch_size": 8,
            "make_sequence_length_divisible_by": 64,
        },
        data={},
        dpo=SimpleNamespace(
            max_num_epochs=1,
            max_num_steps=2,
            val_batches=-1,
            val_global_batch_size=8,
            val_at_start=True,
            val_at_end=True,
            val_period=250,
        ),
    )
    return SimpleNamespace(driver=driver, config=config)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"max_num_steps": 1}, "Complete epochs"),
        ({"val_batches": 2}, "val_batches"),
        (
            {"val_at_start": False, "val_at_end": False, "val_period": 0},
            "Enable validation",
        ),
    ],
)
def test_driver_rejects_incomplete_epoch_or_validation(
    experiment_data_harness: SimpleNamespace,
    overrides: dict[str, Any],
    message: str,
) -> None:
    harness = experiment_data_harness
    for name, value in overrides.items():
        setattr(harness.config.dpo, name, value)
    with pytest.raises(ValueError, match=message):
        harness.driver.prepare_experiment_data(harness.config)


def test_driver_allows_explicit_two_step_smoke(
    experiment_data_harness: SimpleNamespace,
) -> None:
    harness = experiment_data_harness
    harness.config.dpo.max_num_steps = 1
    harness.config.dpo.val_batches = 2
    harness.config.dpo.val_at_start = False
    harness.config.dpo.val_at_end = False
    harness.config.dpo.val_period = 0
    _, dataset, validation, coverage = harness.driver.prepare_experiment_data(
        harness.config, smoke=True
    )
    assert len(dataset) == 8
    assert len(validation["default"]) == 3
    assert coverage["training_steps_per_epoch"] == 1


def test_smoke_selects_longest_rejected_sequence_beyond_initial_batches(
    experiment_data_harness: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = experiment_data_harness
    source = FakeProcessedDataset(20)
    source.rows[19]["length_chosen"] = 7
    source.rows[19]["length_rejected"] = 6485
    monkeypatch.setattr(
        sys.modules["nemo_rl.data.utils"],
        "setup_preference_data",
        Mock(return_value=(source, {"default": FakeProcessedDataset(3)})),
    )
    _, dataset, validation, coverage = harness.driver.prepare_experiment_data(
        harness.config, smoke=True
    )
    selected = [row["source_index"] for row in coverage["smoke_selection"]]
    assert selected[0] == 19
    assert len(selected) == len(set(selected)) == 16
    assert [dataset[index]["idx"] for index in range(16)] == selected
    assert all(dataset[index]["loss_multiplier"] == 1 for index in range(16))
    assert coverage["full_train"]["real_pairs"] == 20
    assert coverage["train"]["real_pairs"] == 16
    assert coverage["training_steps_per_epoch"] == 2
    assert coverage["smoke_padded_sequence_length"] == 6528
    assert harness.config.data["shuffle"] is False
    assert len(validation["default"]) == 3


def test_selects_all_code_rows_before_native_formatting(
    data_module: SimpleNamespace,
) -> None:
    """Keep sign variants and ties in order, without selecting other domains."""
    rows = [
        _raw_row(0, "general", -1),
        _raw_row(1, "code", -1),
        _raw_row(2, "Code", 1),
        _raw_row(3, "code", 0),
        _raw_row(4, "code", 1),
    ]
    data_module.loader.return_value = {"train": FakeTable(rows)}
    dataset = data_module.module.HelpSteer3CodeDataset(split="train")

    assert dataset.code_pair_count == 3
    selected = dataset.dataset["native_formatted_row"]
    assert selected == [rows[1], rows[3], rows[4]]
    assert dataset.format_data.__func__ is NativeFormatter.format_data
    data_module.loader.assert_called_once_with("nvidia/HelpSteer3", "preference")


def test_uses_official_validation_split(data_module: SimpleNamespace) -> None:
    data_module.loader.return_value = {
        "train": FakeTable([_raw_row(0, "code", 1)]),
        "validation": FakeTable([_raw_row(1, "code", -1)]),
    }
    dataset = data_module.module.HelpSteer3CodeDataset(split="validation")
    assert dataset.dataset["native_formatted_row"][0]["id"] == 1


@pytest.mark.parametrize("split", ["train[:100]", "test", ""])
def test_rejects_partial_or_unknown_splits(
    data_module: SimpleNamespace, split: str
) -> None:
    with pytest.raises(ValueError, match="complete"):
        data_module.module.HelpSteer3CodeDataset(split=split)
    data_module.loader.assert_not_called()


@pytest.mark.parametrize(
    "missing", ["domain", "context", "response1", "response2", "overall_preference"]
)
def test_rejects_missing_raw_fields(data_module: SimpleNamespace, missing: str) -> None:
    row = _raw_row(0, "code", 1)
    del row[missing]
    data_module.loader.return_value = {"train": FakeTable([row])}
    with pytest.raises(ValueError, match="missing required columns"):
        data_module.module.HelpSteer3CodeDataset(split="train")


def test_rejects_empty_code_filter(data_module: SimpleNamespace) -> None:
    data_module.loader.return_value = {"train": FakeTable([_raw_row(0, "general", 1)])}
    with pytest.raises(ValueError, match="no domain == 'code'"):
        data_module.module.HelpSteer3CodeDataset(split="train")


def test_full_training_batches_keep_every_real_pair_once(
    data_module: SimpleNamespace,
) -> None:
    """An ordinary drop-last loader can consume every real row after padding."""
    source = FakeProcessedDataset(11)
    padded = data_module.module.CompletePreferenceDataset(source, 8)
    assert len(padded) == 16
    batches = [
        [padded[index] for index in range(start, start + 8)]
        for start in range(0, len(padded) - 7, 8)
    ]
    unmasked = [
        row["idx"] for batch in batches for row in batch if row["loss_multiplier"]
    ]
    masked = [row for batch in batches for row in batch if not row["loss_multiplier"]]
    assert unmasked == list(range(11))
    assert len(masked) == 5
    assert padded.real_pair_count == 11
    assert padded.padding_pair_count == 5
    assert padded.tokenizer == source.tokenizer
    assert padded.task_data_processors == source.task_data_processors


def test_padding_cannot_mutate_real_pair_content(data_module: SimpleNamespace) -> None:
    source = FakeProcessedDataset(3)
    padded = data_module.module.CompletePreferenceDataset(source, 8)
    synthetic = padded[3]
    synthetic["message_log_chosen"][0]["token_ids"][0] = 999
    assert source.rows[0]["loss_multiplier"] == 1.0
    assert source.rows[0]["idx"] == 0
    assert source.rows[0]["message_log_chosen"][0]["token_ids"][0] == 0


def test_loader_pickle_round_trip_preserves_metadata_and_masks(
    data_module: SimpleNamespace,
) -> None:
    padded = data_module.module.CompletePreferenceDataset(FakeProcessedDataset(3), 8)
    restored = pickle.loads(pickle.dumps(padded))
    assert len(restored) == 8
    assert restored.tokenizer == "native_tokenizer"
    assert restored[2]["loss_multiplier"] == 1.0
    assert restored[7]["loss_multiplier"] == 0.0


def test_batched_fetch_cannot_bypass_padding_masks(
    data_module: SimpleNamespace,
) -> None:
    source = FakeProcessedDataset(3)
    source.__getitems__ = lambda indices: [source[index] for index in indices]
    padded = data_module.module.CompletePreferenceDataset(source, 8)
    with pytest.raises(AttributeError):
        _ = padded.__getitems__
    assert [padded[index]["loss_multiplier"] for index in [2, 3]] == [1.0, 0.0]


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5])
def test_rejects_invalid_training_batch_size(
    data_module: SimpleNamespace, batch_size: Any
) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        data_module.module.CompletePreferenceDataset(
            FakeProcessedDataset(3), batch_size
        )


def test_does_not_add_padding_to_an_already_complete_batch(
    data_module: SimpleNamespace,
) -> None:
    padded = data_module.module.CompletePreferenceDataset(FakeProcessedDataset(8), 8)
    assert len(padded) == 8
    assert padded.padding_pair_count == 0
    assert padded[-1]["idx"] == 7
    with pytest.raises(IndexError):
        padded[8]


@pytest.mark.parametrize("padded", [False, True])
def test_audit_checks_all_real_rows_and_reports_only_real_coverage(
    data_module: SimpleNamespace, padded: bool
) -> None:
    source = FakeProcessedDataset(11)
    dataset = (
        data_module.module.CompletePreferenceDataset(source, 8) if padded else source
    )
    report = data_module.module.audit_complete_preference_dataset(dataset)
    assert report == {
        "real_pairs": 11,
        "synthetic_padding_pairs": 5 if padded else 0,
        "total_pairs": 16 if padded else 11,
        "max_sequence_length": 13,
    }
    assert source.visited == list(range(11))


@pytest.mark.parametrize("padded", [False, True])
def test_audit_rejects_a_masked_real_pair_before_training(
    data_module: SimpleNamespace, padded: bool
) -> None:
    source = FakeProcessedDataset(11)
    source.rows[10]["loss_multiplier"] = 0.0
    dataset = (
        data_module.module.CompletePreferenceDataset(source, 8) if padded else source
    )
    with pytest.raises(ValueError, match="Real preference pair 10 is masked"):
        data_module.module.audit_complete_preference_dataset(dataset)


@pytest.mark.parametrize("bad_length", [0, -1, True, 2.5])
def test_audit_rejects_invalid_sequence_lengths(
    data_module: SimpleNamespace, bad_length: Any
) -> None:
    source = FakeProcessedDataset(1)
    source.rows[0]["length_chosen"] = bad_length
    with pytest.raises(ValueError, match="invalid length_chosen"):
        data_module.module.audit_complete_preference_dataset(source)


def test_empty_training_or_validation_is_an_error(data_module: SimpleNamespace) -> None:
    source = FakeProcessedDataset(0)
    with pytest.raises(ValueError, match="nonempty"):
        data_module.module.CompletePreferenceDataset(source, 8)
    with pytest.raises(ValueError, match="nonempty"):
        data_module.module.audit_complete_preference_dataset(source)
