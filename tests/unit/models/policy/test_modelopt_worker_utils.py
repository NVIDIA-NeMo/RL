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

import importlib
import os
import sys
import types
from functools import partial

import pytest
import torch
from torch.utils.data import DataLoader


def _ensure_package(name):
    module = sys.modules.get(name)
    if module is None:
        module = types.ModuleType(name)
        module.__path__ = []
        sys.modules[name] = module
    parent_name, _, child_name = name.rpartition(".")
    if parent_name:
        parent = _ensure_package(parent_name)
        setattr(parent, child_name, module)
    return module


def _ensure_module(name):
    module = sys.modules.get(name)
    if module is None:
        module = types.ModuleType(name)
        sys.modules[name] = module
    parent_name, _, child_name = name.rpartition(".")
    if parent_name:
        parent = _ensure_package(parent_name)
        setattr(parent, child_name, module)
    return module


def _install_optional_dependency_stubs():
    modelopt_quant = _ensure_package("modelopt.torch.quantization")
    modelopt_quant.quantize = lambda model, cfg, forward_loop: model
    modelopt_quant.print_quant_summary = lambda model: None

    modelopt_config = _ensure_module("modelopt.torch.quantization.config")
    modelopt_config.need_calibration = lambda cfg: False

    dataset_utils = _ensure_module("modelopt.torch.utils.dataset_utils")
    dataset_utils.create_forward_loop = lambda dataloader: (
        lambda model: [model(batch) for batch in dataloader]
    )
    dataset_utils.get_dataset_dataloader = lambda **kwargs: DataLoader(
        _SimpleDataset({"input_ids": torch.ones(1, 1, dtype=torch.long)}),
        batch_size=1,
    )

    plugins = _ensure_module("modelopt.torch.utils.plugins")
    plugins.get_megatron_calibration_forward_loop = lambda tokenizer, **kwargs: (
        lambda model: None
    )
    plugins.megatron_prefill = lambda model, input_ids, skip_return_logits: None

    gpt_provider = _ensure_module("megatron.training.models.gpt")
    gpt_provider.default_layer_spec = object()

    mamba_provider = _ensure_module("megatron.core.models.hybrid.hybrid_layer_specs")
    hybrid_modelopt = _ensure_module(
        "megatron.core.post_training.modelopt.hybrid.model_specs"
    )
    hybrid_modelopt.get_hybrid_stack_modelopt_spec = lambda **kwargs: kwargs
    mamba_provider.hybrid_stack_spec = object()

    model_specs = _ensure_module("megatron.core.post_training.modelopt.gpt.model_specs")

    def fake_gpt_modelopt_spec(**kwargs):
        return kwargs

    model_specs.get_gpt_modelopt_spec = fake_gpt_modelopt_spec

    parallel_state = _ensure_module("megatron.core.parallel_state")
    parallel_state.get_context_parallel_world_size = lambda: 1


class _SimpleDataset(torch.utils.data.Dataset):
    def __init__(self, data):
        self.data = data

    def __getitem__(self, idx):
        return {key: val[idx] for key, val in self.data.items()}

    def __len__(self):
        return len(next(iter(self.data.values())))


try:
    worker_utils = importlib.import_module(
        "nemo_rl.modelopt.models.policy.workers.utils"
    )
except ImportError:
    _install_optional_dependency_stubs()
    sys.modules.pop("nemo_rl.modelopt.models.policy.workers.utils", None)
    worker_utils = importlib.import_module(
        "nemo_rl.modelopt.models.policy.workers.utils"
    )


def test_get_tokenizer_applies_modelopt_calibration_defaults(monkeypatch):
    tokenizer = types.SimpleNamespace(padding_side="right", model_max_length=0)
    monkeypatch.setattr(worker_utils, "_base_get_tokenizer", lambda cfg: tokenizer)

    result = worker_utils.get_tokenizer("checkpoint-path", max_seq_len=128)

    assert result is tokenizer
    assert tokenizer.padding_side == "left"
    assert tokenizer.model_max_length == 128


def test_get_forward_loop_func_prefills_random_megatron_data(monkeypatch):
    seen = []
    input_ids = torch.tensor([[1, 2, 3]])
    monkeypatch.setattr(
        worker_utils.parallel_state,
        "get_context_parallel_world_size",
        lambda: 1,
    )
    monkeypatch.setattr(
        worker_utils.torch,
        "randint",
        lambda *args, **kwargs: input_ids,
    )
    monkeypatch.setattr(
        worker_utils,
        "megatron_prefill",
        lambda model, input_ids, skip_return_logits: seen.append(
            (model, input_ids.clone(), skip_return_logits)
        ),
    )

    loop = worker_utils.get_forward_loop_func(
        is_megatron=True,
        tokenizer=types.SimpleNamespace(
            get_vocab=lambda: {str(i): i for i in range(4)},
            all_special_ids=[],
            added_tokens_decoder={},
        ),
        dataset_name="random",
        batch_size=1,
        num_samples=1,
        sample_length=3,
        device=torch.device("cpu"),
    )
    loop("model")

    assert seen[0][0] == "model"
    torch.testing.assert_close(seen[0][1], input_ids)
    assert seen[0][2] is True


def test_random_calibration_samples_sorted_ordinary_vocabulary(monkeypatch):
    seen = []
    vocab = {"text": 101, "image": 18, "alias": 101, "audio": 36, "word": 7}
    tokenizer = types.SimpleNamespace(
        get_vocab=lambda: vocab,
        all_special_ids=[18],
        added_tokens_decoder={
            36: types.SimpleNamespace(special=True),
            101: types.SimpleNamespace(special=False),
        },
    )
    monkeypatch.setattr(
        worker_utils.parallel_state, "get_context_parallel_world_size", lambda: 1
    )

    monkeypatch.setattr(
        worker_utils,
        "megatron_prefill",
        lambda model, input_ids, **kwargs: seen.append(input_ids.clone()),
    )
    results = []
    for vocab in (vocab, dict(reversed(list(vocab.items())))):
        seen.clear()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            loop = worker_utils.get_forward_loop_func(
                is_megatron=True,
                tokenizer=tokenizer,
                dataset_name="random",
                batch_size=2,
                num_samples=3,
                sample_length=16,
                device=torch.device("cpu"),
            )
        loop("model")
        assert [tuple(batch.shape) for batch in seen] == [(2, 16), (1, 16)]
        tokens = torch.cat(seen)
        assert set(tokens.flatten().tolist()) == {7, 101}
        assert tokens.dtype == torch.long and tokens.device.type == "cpu"
        results.append(tokens)
    torch.testing.assert_close(*results)


def test_random_calibration_requires_ordinary_vocabulary(monkeypatch):
    monkeypatch.setattr(
        worker_utils.parallel_state, "get_context_parallel_world_size", lambda: 1
    )
    tokenizer = types.SimpleNamespace(
        get_vocab=lambda: {"image": 18},
        all_special_ids=[18],
        added_tokens_decoder={},
    )
    with pytest.raises(ValueError, match="ordinary tokenizer IDs"):
        worker_utils.get_forward_loop_func(
            is_megatron=True,
            tokenizer=tokenizer,
            dataset_name="random",
            batch_size=1,
            num_samples=1,
            sample_length=3,
            device=torch.device("cpu"),
        )


def test_get_forward_loop_func_rejects_random_megatron_context_parallelism(
    monkeypatch,
):
    monkeypatch.setattr(
        worker_utils.parallel_state,
        "get_context_parallel_world_size",
        lambda: 2,
    )

    with pytest.raises(RuntimeError, match="context_parallel_size=1, got 2"):
        worker_utils.get_forward_loop_func(
            is_megatron=True,
            tokenizer="tokenizer",
            dataset_name="random",
            batch_size=1,
            num_samples=1,
            sample_length=16,
            device=torch.device("cpu"),
        )


def test_quantize_model_skips_forward_loop_for_weight_only_config(monkeypatch):
    model = torch.nn.Linear(1, 1)
    calls = []

    monkeypatch.setattr(
        worker_utils,
        "resolve_quant_cfg",
        lambda quant_cfg: {"quant_cfg": [{"name": quant_cfg}]},
    )
    monkeypatch.setattr(worker_utils, "need_calibration", lambda cfg: False)
    monkeypatch.setattr(
        worker_utils.mtq,
        "quantize",
        lambda model_arg, cfg, forward_loop: (
            calls.append((model_arg, cfg, forward_loop)) or model_arg
        ),
    )
    monkeypatch.setattr(
        worker_utils.mtq,
        "print_quant_summary",
        lambda model: None,
    )

    worker_utils.quantize_model(
        model,
        "NVFP4_DEFAULT_CFG",
        tokenizer=None,
        calib_size=8,
    )

    assert calls == [
        (model, {"quant_cfg": [{"name": "NVFP4_DEFAULT_CFG"}]}, None),
    ]


def test_quantize_model_requires_calibration_data(monkeypatch):
    model = torch.nn.Linear(1, 1)
    monkeypatch.setattr(worker_utils, "resolve_quant_cfg", lambda quant_cfg: {})
    monkeypatch.setattr(worker_utils, "need_calibration", lambda cfg: True)

    with pytest.raises(ValueError, match="policy.quant_calib_data"):
        worker_utils.quantize_model(
            model,
            "activation-cfg",
            tokenizer=None,
            calib_size=8,
            data=None,
        )


def test_quantize_model_delegates_calibration_loop_building(monkeypatch):
    model = torch.nn.Linear(1, 1)
    calls = []

    monkeypatch.setattr(worker_utils, "resolve_quant_cfg", lambda quant_cfg: {})
    monkeypatch.setattr(worker_utils, "need_calibration", lambda cfg: True)
    monkeypatch.setattr(
        worker_utils,
        "get_forward_loop_func",
        lambda **kwargs: calls.append(("loop", kwargs)) or "forward-loop",
    )
    monkeypatch.setattr(
        worker_utils.mtq,
        "quantize",
        lambda model_arg, cfg, forward_loop: (
            calls.append(("quantize", model_arg, cfg, forward_loop)) or model_arg
        ),
    )
    monkeypatch.setattr(
        worker_utils.mtq,
        "print_quant_summary",
        lambda model: None,
    )

    worker_utils.quantize_model(
        model,
        "activation-cfg",
        tokenizer=None,
        calib_size=8,
        batch_size=2,
        max_sample_length=16,
        is_megatron=True,
        data="random",
    )

    assert calls == [
        (
            "loop",
            {
                "is_megatron": True,
                "tokenizer": None,
                "dataset_name": "random",
                "batch_size": 2,
                "num_samples": 8,
                "sample_length": 16,
                "device": model.weight.device,
            },
        ),
        ("quantize", model, {}, "forward-loop"),
    ]


def test_get_forward_loop_func_uses_named_generic_dataset(monkeypatch):
    dataset = worker_utils._DictDataset(
        {"input_ids": torch.ones(2, 3, dtype=torch.long)}
    )
    dataloader = DataLoader(dataset, batch_size=2)
    calls = []

    monkeypatch.setattr(
        worker_utils,
        "get_dataset_dataloader",
        lambda **kwargs: calls.append(("dataset", kwargs)) or dataloader,
    )
    monkeypatch.setattr(
        worker_utils,
        "create_forward_loop",
        lambda **kwargs: calls.append(("loop", kwargs)) or "forward-loop",
    )

    result = worker_utils.get_forward_loop_func(
        is_megatron=False,
        tokenizer="tokenizer",
        dataset_name="cnn_dailymail",
        batch_size=4,
        num_samples=8,
        sample_length=16,
        device=torch.device("cpu"),
    )

    assert result == "forward-loop"
    assert calls == [
        (
            "dataset",
            {
                "dataset_name": "cnn_dailymail",
                "tokenizer": "tokenizer",
                "batch_size": 4,
                "num_samples": 8,
                "device": torch.device("cpu"),
                "include_labels": False,
                "max_sample_length": 16,
            },
        ),
        ("loop", {"dataloader": dataloader}),
    ]


def test_get_forward_loop_func_uses_modelopt_megatron_calibration_loop(monkeypatch):
    calls = []

    monkeypatch.setattr(
        worker_utils.parallel_state,
        "get_context_parallel_world_size",
        lambda: 2,
    )
    monkeypatch.setattr(
        worker_utils,
        "get_megatron_calibration_forward_loop",
        lambda tokenizer, **kwargs: (
            calls.append(("calibration", tokenizer, kwargs)) or "megatron-loop"
        ),
    )
    monkeypatch.setattr(
        worker_utils,
        "get_dataset_dataloader",
        lambda **kwargs: pytest.fail("Megatron calibration must use ModelOpt's helper"),
    )

    result = worker_utils.get_forward_loop_func(
        is_megatron=True,
        tokenizer="tokenizer",
        dataset_name="calibration.jsonl",
        batch_size=4,
        num_samples=8,
        sample_length=16,
        device=torch.device("cpu"),
    )

    assert result == "megatron-loop"
    assert calls == [
        (
            "calibration",
            "tokenizer",
            {
                "dataset_name": "calibration.jsonl",
                "batch_size": 4,
                "num_samples": 8,
                "seq_length": 16,
                "device": torch.device("cpu"),
                "apply_chat_template": False,
                "pack": True,
            },
        ),
    ]


def test_get_modelopt_checkpoint_dir_env_precedence(monkeypatch):
    monkeypatch.setenv("NRL_MODELOPT_CHECKPOINT_DIR", "/custom/modelopt")
    monkeypatch.setenv("HF_HOME", "/hf/home")

    assert worker_utils.get_modelopt_checkpoint_dir() == "/custom/modelopt"


def test_get_modelopt_checkpoint_dir_uses_hf_home(monkeypatch):
    monkeypatch.delenv("NRL_MODELOPT_CHECKPOINT_DIR", raising=False)
    monkeypatch.setenv("HF_HOME", "/hf/home")

    assert worker_utils.get_modelopt_checkpoint_dir() == os.path.join(
        "/hf/home", "nemo_rl"
    )


def test_get_modelopt_checkpoint_dir_falls_back_to_home(monkeypatch):
    monkeypatch.delenv("NRL_MODELOPT_CHECKPOINT_DIR", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setattr(worker_utils.os.path, "expanduser", lambda path: "/home/test")

    assert worker_utils.get_modelopt_checkpoint_dir() == os.path.join(
        "/home/test", ".cache", "huggingface", "nemo_rl"
    )


def test_get_quantization_layer_spec_can_be_disabled():
    assert worker_utils.get_quantization_layer_spec(True) is (
        worker_utils.default_layer_spec
    )


def test_get_quantization_layer_spec_returns_modelopt_partial():
    layer_spec = worker_utils.get_quantization_layer_spec(False)

    assert isinstance(layer_spec, partial)
    assert layer_spec.func is worker_utils.get_gpt_modelopt_spec
    assert layer_spec.keywords["real_quant_cfg"] == "None"
