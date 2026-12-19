# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from examples import run_sft
from nemo_rl.algorithms.sft import SFTConfig
from nemo_rl.config import EntryPoint
from nemo_rl.config.validation.incompatible_checks import check_incompatible_config


@pytest.mark.parametrize(
    ("train", "validation", "split"),
    [
        ([{}, {}], None, "train"),
        ({}, [{}, {}], "validation"),
        ({"split_validation_size": 0.1}, {}, "validation"),
    ],
)
def test_rejects_duplicate_megatron_sft_packed_entries(train, validation, split):
    config = run_sft.MasterConfig.model_construct(
        policy={"megatron_cfg": {"enabled": True}},
        data={
            "default": {"dataset_name": "megatron_sft_packed"},
            "train": train,
            "validation": validation,
        },
    )
    with pytest.raises(
        ValueError, match=rf"data\.{split}.*multiple megatron_sft_packed"
    ):
        check_incompatible_config(config, entrypoint=EntryPoint.SFT)


def test_allows_one_megatron_sft_packed_dataset_per_split():
    config = run_sft.MasterConfig.model_construct(
        policy={"megatron_cfg": {"enabled": True}, "train_micro_batch_size": 1},
        sft=SFTConfig(),
        data={
            "train": {"dataset_name": "megatron_sft_packed"},
            "validation": {"dataset_name": "megatron_sft_packed"},
        },
    )
    check_incompatible_config(config, entrypoint=EntryPoint.SFT)


def test_setup_data_rejects_runtime_packed_task_name_collision(monkeypatch):
    dataset = SimpleNamespace(
        task_name="megatron_sft_packed", task_spec=object(), processor=Mock()
    )
    monkeypatch.setattr(run_sft, "load_response_dataset", Mock(return_value=dataset))
    data = {
        "train": [{"dataset_name": "custom.First"}, {"dataset_name": "custom.Second"}],
        "add_bos": False,
        "add_eos": False,
        "add_generation_prompt": False,
    }
    with pytest.raises(ValueError, match="multiple megatron_sft_packed datasets"):
        run_sft.setup_data(object(), data, {})


def test_setup_data_passes_policy_cp_only_to_packed_datasets(monkeypatch) -> None:
    packed_dataset = SimpleNamespace(
        dataset=[{"task_name": "megatron_sft_packed"}],
        val_dataset=None,
        task_name="megatron_sft_packed",
        task_spec=object(),
        processor=Mock(),
        preprocessor=None,
    )
    loader = Mock(return_value=packed_dataset)
    monkeypatch.setattr(run_sft, "load_response_dataset", loader)
    monkeypatch.setattr(run_sft, "merge_datasets", lambda datasets: datasets[0])
    monkeypatch.setattr(
        run_sft, "AllTaskProcessedDataset", lambda *args, **kwargs: [object()]
    )
    data_config = {
        "train": {
            "dataset_name": "megatron_sft_packed",
            "megatron_sft": {"prompt_format": "identity"},
        },
        "validation": None,
        "add_bos": False,
        "add_eos": False,
        "add_generation_prompt": False,
        "max_input_seq_length": 8,
    }

    run_sft.setup_data(
        object(),
        data_config,
        {"megatron_cfg": {"enabled": True, "context_parallel_size": 4}},
    )

    assert loader.call_args.kwargs == {"context_parallel_size": 4}


def test_setup_data_does_not_pass_context_size_to_regular_dataset(monkeypatch) -> None:
    regular_dataset = SimpleNamespace(
        dataset=[{"task_name": "squad"}],
        val_dataset=None,
        task_name="squad",
        task_spec=object(),
        processor=Mock(),
        preprocessor=None,
    )
    loader = Mock(return_value=regular_dataset)
    monkeypatch.setattr(run_sft, "load_response_dataset", loader)
    monkeypatch.setattr(run_sft, "merge_datasets", lambda datasets: datasets[0])
    monkeypatch.setattr(
        run_sft, "AllTaskProcessedDataset", lambda *args, **kwargs: [object()]
    )
    data_config = {
        "train": {"dataset_name": "squad"},
        "validation": None,
        "add_bos": False,
        "add_eos": False,
        "add_generation_prompt": False,
        "max_input_seq_length": 8,
    }

    run_sft.setup_data(
        object(),
        data_config,
        {"megatron_cfg": {"enabled": True, "context_parallel_size": 4}},
    )

    assert loader.call_args.kwargs == {}
