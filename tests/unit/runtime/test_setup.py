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
"""CPU checks for independent component construction and lazy backend exports."""

from __future__ import annotations

import importlib.abc
import importlib.util
import os
import subprocess
import sys
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, call

import pytest

from nemo_rl.runtime.generation import build_generation, finish_deferred_generation
from nemo_rl.runtime.policy import build_trainer

ROOT = Path(__file__).resolve().parents[3]


class BlockImports(importlib.abc.MetaPathFinder):
    def __init__(self, prefixes: tuple[str, ...]) -> None:
        self.prefixes = prefixes

    def find_spec(
        self, fullname: str, path: Any = None, target: Any = None
    ) -> ModuleSpec | None:
        if any(fullname == p or fullname.startswith(p + ".") for p in self.prefixes):
            raise AssertionError(f"Unexpected component import: {fullname}")
        return None


def install_module(monkeypatch, name: str, **exports: Any) -> None:
    module = ModuleType(name)
    module.__dict__.update(exports)
    monkeypatch.setitem(sys.modules, name, module)


def test_factory_imports_need_no_frameworks() -> None:
    """A fresh driver can load factories before choosing either component."""
    script = """
import importlib.abc
import sys
import nemo_rl
class BlockFrameworks(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {
            'torch', 'ray', 'transformers', 'vllm', 'sglang',
            'megatron', 'nemo_automodel', 'transformer_engine',
        }:
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockFrameworks())
import nemo_rl.runtime.policy
import nemo_rl.runtime.generation
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("kl_penalty", [0.0, 0.1])
def test_policy_construction_preserves_arguments_without_inference(
    monkeypatch, kl_penalty: float
) -> None:
    policy = MagicMock()
    install_module(monkeypatch, "nemo_rl.models.policy.tq_policy", TQPolicy=policy)
    monkeypatch.setattr(
        sys,
        "meta_path",
        [
            BlockImports(
                (
                    "vllm",
                    "sglang",
                    "nemo_rl.models.generation",
                )
            ),
            *sys.meta_path,
        ],
    )
    config = SimpleNamespace(
        policy={"model_name": "test-model"},
        data_plane={"backend": "simple"},
        loss_fn=SimpleNamespace(reference_policy_kl_penalty=kl_penalty),
    )
    trainer, elapsed = build_trainer(
        "cluster",
        config,
        "tokenizer",
        "processor",
        weights_path=Path("weights"),
        optimizer_path=Path("optimizer"),
        checkpointing=True,
        storage_unit_node_ids=["storage"],
        reserved_http_server_ports={0: 8000},
    )
    assert trainer is policy.return_value
    assert elapsed >= 0
    policy.assert_called_once_with(
        cluster="cluster",
        config=config.policy,
        tokenizer="tokenizer",
        processor="processor",
        weights_path=Path("weights"),
        optimizer_path=Path("optimizer"),
        init_optimizer=True,
        init_reference_model=kl_penalty > 0,
        dp_cfg=config.data_plane,
        checkpointing=True,
        storage_unit_node_ids=["storage"],
        reserved_http_server_ports={0: 8000},
    )


@pytest.mark.parametrize("backend", ["vllm", "sglang", "megatron"])
@pytest.mark.parametrize("deferred", [False, True])
def test_generation_selects_only_its_backend(
    monkeypatch, backend: str, deferred: bool
) -> None:
    constructor = MagicMock()
    if backend == "vllm":
        install_module(
            monkeypatch, "nemo_rl.models.generation.vllm", VllmGeneration=constructor
        )
        configure = MagicMock()
        monkeypatch.setattr(
            "nemo_rl.runtime.generation.apply_vllm_generation_config", configure
        )
    elif backend == "sglang":
        install_module(
            monkeypatch,
            "nemo_rl.models.generation.sglang.sglang_generation",
            SGLangGeneration=constructor,
        )
    else:
        install_module(
            monkeypatch,
            "nemo_rl.models.generation.megatron",
            megatron_generation_cls=lambda cfg: constructor,
        )
    blocked = tuple(
        "nemo_rl.models.generation." + b
        for b in ("vllm", "sglang", "megatron")
        if b != backend
    ) + ("megatron", "nemo_automodel", "nemo_rl.models.policy.tq_policy")
    monkeypatch.setattr(sys, "meta_path", [BlockImports(blocked), *sys.meta_path])
    generation_config = {"backend": backend, "sglang_cfg": {}}
    config = SimpleNamespace(
        policy={"model_name": "test-model", "generation": generation_config}
    )
    kwargs = dict(
        defer_model_load=deferred,
        tokenizer="tokenizer",
        processor="processor",
        reserved_http_server_ports={0: 8000},
    )
    if deferred and backend != "vllm":
        with pytest.raises(AssertionError, match="only supported for the vllm backend"):
            build_generation("cluster", config, **kwargs)
        constructor.assert_not_called()
        return
    generation, elapsed = build_generation("cluster", config, **kwargs)
    assert generation is constructor.return_value
    assert elapsed >= 0
    assert generation_config["model_name"] == "test-model"
    if backend == "vllm":
        configure.assert_called_once_with(config)
        constructor.assert_called_once_with(
            cluster="cluster", config=generation_config, defer_model_load=deferred
        )
    elif backend == "sglang":
        assert generation_config["sglang_cfg"]["model_path"] == "test-model"
        constructor.assert_called_once_with(
            cluster="cluster", sglang_cfg=generation_config
        )
    else:
        constructor.assert_called_once_with(
            config=config.policy,
            tokenizer="tokenizer",
            cluster="cluster",
            reserved_http_server_ports={0: 8000},
            processor="processor",
            skip_weight_load=True,
        )
    if deferred:
        generation.finish_generation.assert_not_called()
    else:
        generation.finish_generation.assert_called_once_with()


def test_deferred_loading_finishes_before_standing_down() -> None:
    generation = MagicMock()
    result, elapsed = finish_deferred_generation(generation)
    assert result is generation
    assert elapsed >= 0
    assert generation.mock_calls == [call.load_and_start(), call.finish_generation()]


def test_unsupported_backend_fails_before_worker_construction() -> None:
    config = SimpleNamespace(
        policy={"model_name": "test-model", "generation": {"backend": "unsupported"}}
    )
    with pytest.raises(ValueError, match="got 'unsupported'"):
        build_generation("cluster", config)


def test_vllm_public_exports_load_only_the_requested_module(monkeypatch) -> None:
    """Loading a config export must not also import a worker implementation."""
    name = "nemo_rl.models.generation.vllm"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "nemo_rl/models/generation/vllm/__init__.py"
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    blocker = BlockImports(
        (
            name + ".vllm_worker",
            name + ".vllm_worker_async",
            name + ".vllm_generation",
            name + ".config",
        )
    )
    monkeypatch.setattr(sys, "meta_path", [blocker, *sys.meta_path])
    spec.loader.exec_module(module)
    exports = {
        "VllmConfig": "config",
        "VllmGeneration": "vllm_generation",
        "VllmGenerationWorker": "vllm_worker",
        "VllmAsyncGenerationWorker": "vllm_worker_async",
    }
    for symbol, leaf in exports.items():
        expected = object()
        install_module(monkeypatch, name + "." + leaf, **{symbol: expected})
        assert getattr(module, symbol) is expected
    with pytest.raises(AttributeError, match="missing_export"):
        getattr(module, "missing_export")


def test_generation_package_import_does_not_select_a_backend(monkeypatch) -> None:
    """Shared package imports must not execute optional backend initializers."""
    install_module(monkeypatch, "transformers", PreTrainedTokenizerBase=object)
    install_module(
        monkeypatch,
        "nemo_rl.models.generation.interfaces",
        GenerationConfig=dict,
        GenerationInterface=object,
    )
    # The real nemo_rl.config loads every backend's (framework-free) config module
    # for its checks; stand it in so this test sees only the package's own imports.
    install_module(
        monkeypatch, "nemo_rl.config.constants", VLLM_SPARSE_REFIT_TRANSPORTS=()
    )
    monkeypatch.setattr(
        sys,
        "meta_path",
        [
            BlockImports(
                (
                    "vllm",
                    "megatron",
                    "sglang",
                    "tensorrt_llm",
                    "nemo_rl.models.generation.vllm",
                    "nemo_rl.models.generation.megatron",
                    "nemo_rl.models.generation.sglang",
                    "nemo_rl.models.generation.trtllm",
                )
            ),
            *sys.meta_path,
        ],
    )
    name = "nemo_rl.models.generation"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "nemo_rl/models/generation/__init__.py"
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    # Importing succeeds with every backend blocked.
    spec.loader.exec_module(module)
    assert callable(module.configure_generation_config)
