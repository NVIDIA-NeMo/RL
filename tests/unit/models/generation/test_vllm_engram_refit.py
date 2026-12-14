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

"""CPU tests for DeepSeek V4.1's native Engram table refit."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import AutoConfig

from nemo_rl.models.generation.vllm.engram_refit import load_engram_rows
from nemo_rl.models.generation.vllm.speculator_runtime import (
    ModelUpdateCoverage,
    ModelUpdateManifest,
)
from nemo_rl.models.generation.vllm.vllm_worker import BaseVllmGenerationWorker
from nemo_rl.utils.packed_tensor import row_slice_name

TABLE = "layers.1.engram.embed.weight"
BIAS = "layers.1.ffn.gate.bias_vl"


@pytest.fixture
def model() -> torch.nn.Module:
    model = torch.nn.Module()
    model.load_weights = Mock()
    names = {TABLE: "embed_tokens.weight", BIAS: "gate.bias_vl"}
    model.hf_to_vllm_mapper = SimpleNamespace(
        apply_list=lambda keys: [names[key] for key in keys]
    )
    model.gate = torch.nn.Module()
    table = model.embed_tokens = torch.nn.Module()
    table.num_embeddings = 9
    table.vocab_start_idx, table.vocab_end_idx = 3, 7
    table.dim, table.block_size = 64, 32
    table.peer_rows = 0
    table.dp_shared_memory = False
    table.weight = torch.zeros(4, 64, dtype=torch.float8_e4m3fn)
    table.weight_scale_inv = torch.zeros(4, 2, dtype=torch.uint8)
    return model


@pytest.mark.vllm
@pytest.mark.parametrize("has_bias", [True, False])
def test_mixed_and_row_only_buckets(
    model: torch.nn.Module, monkeypatch: pytest.MonkeyPatch, has_bias: bool
) -> None:
    # Only the vLLM test environment supplies the backend and quantization kernel.
    from vllm.model_executor.layers.quantization.utils import mxfp8_utils

    from nemo_rl.models.generation.vllm.vllm_backend import VllmInternalWorkerExtension

    if has_bias:
        model.gate.bias_vl = torch.nn.Parameter(torch.ones(1))
    worker = VllmInternalWorkerExtension()
    worker.model_runner = SimpleNamespace(
        model=model,
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(architectures=["DeepseekV41ForCausalLM"]),
            quant_config=None,
        ),
    )
    packed = torch.empty(4 * 64 + 1, dtype=torch.bfloat16)
    left = packed[1:].view(4, 64)
    left.copy_(torch.arange(1, 5)[:, None])
    right = torch.arange(5, 9, dtype=torch.bfloat16)[:, None].repeat(1, 64)
    miss = (row_slice_name(TABLE, start=0, count=1), left[:1])
    mixed = [
        (row_slice_name(TABLE, start=1, count=4), left),
        (BIAS, torch.ones(1)),
        ("norm.weight", torch.ones(2)),
    ]
    last = (row_slice_name(TABLE, start=5, count=4), right)
    manifest = ModelUpdateManifest.from_state_dict_info(
        {key: (value.shape, value.dtype) for key, value in [miss, *mixed, last]},
        target_owner_ranks=(0,),
        draft_owner_ranks=(),
    )

    def quantize(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert rows.is_contiguous() and rows.data_ptr() % 16 == 0
        assert rows.shape == (2, 64)
        # Exercise vLLM's reference quantizer without requiring a CUDA kernel.
        return mxfp8_utils._mxfp8_e4m3_quantize_torch(rows)

    kernel = Mock(side_effect=quantize)
    monkeypatch.setattr(mxfp8_utils, "mxfp8_e4m3_quantize", kernel)
    coverage = ModelUpdateCoverage(manifest, rank=0)
    worker._load_weights([miss], coverage=coverage)
    worker._load_weights(mixed, coverage=coverage)
    worker._load_weights([last], coverage=coverage)
    coverage.require_complete()

    assert kernel.call_count == 2
    assert kernel.call_args.args[0].data_ptr() == right.data_ptr()
    model.load_weights.assert_called_once_with(
        weights=mixed[1:] if has_bias else mixed[2:]
    )
    restored = mxfp8_utils.dequant_mxfp8_to_bf16(
        model.embed_tokens.weight, model.embed_tokens.weight_scale_inv
    )
    expected = torch.arange(3, 7, dtype=torch.bfloat16)[:, None]
    torch.testing.assert_close(restored, expected.expand(4, 64))


@pytest.mark.parametrize(
    ("name", "error"),
    [
        (row_slice_name("norm.weight", start=0, count=2), "Unsupported DeepSeek"),
        (row_slice_name(TABLE, start=8, count=2), "bounds"),
        (row_slice_name(TABLE, start=0, count=1), "payload"),
    ],
)
def test_bad_row_slices_fail_even_off_rank(
    model: torch.nn.Module, name: str, error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        load_engram_rows(model, name, torch.zeros(2, 64, dtype=torch.bfloat16))


def test_unsupported_engram_storage(model: torch.nn.Module) -> None:
    payload = torch.ones(2, 64, dtype=torch.bfloat16)
    name = row_slice_name(TABLE, start=3, count=2)
    model.embed_tokens.peer_rows = 2
    with pytest.raises(ValueError, match="shard layout"):
        load_engram_rows(model, name, payload)
    model.embed_tokens.peer_rows = 0
    model.embed_tokens.weight_scale_inv = torch.zeros(4, 1, dtype=torch.uint8)
    with pytest.raises(ValueError, match="MXFP8 storage"):
        load_engram_rows(model, name, payload)


@pytest.mark.vllm
def test_dummy_worker_registers_v41_before_model_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VLLM_CACHE_ROOT", raising=False)
    monkeypatch.setattr(
        AutoConfig,
        "from_pretrained",
        lambda *args, **kwargs: AutoConfig.for_model(
            "deepseek_v41", architectures=["DeepseekV41ForCausalLM"]
        ),
    )
    overrides = {
        "expert_dtype": "bf16",
        "text_config": {"expert_dtype": "fp4", "num_hidden_layers": 2},
    }
    worker = SimpleNamespace(
        cfg={
            "vllm_cfg": {
                "load_format": "dummy",
                "precision": "bfloat16",
                "enable_prefix_caching": False,
                "skip_tokenizer_init": False,
                "enforce_eager": True,
                "max_model_len": 1024,
            },
            "vllm_kwargs": {"hf_overrides": overrides},
        },
        model_name="test-model",
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        expert_parallel_size=1,
        enable_expert_parallel=False,
        gpu_memory_utilization=0.7,
        precision="bfloat16",
        _create_engine=Mock(),
    )
    BaseVllmGenerationWorker._load_model(worker, bundle_indices=[], seed=42)
    kwargs = worker._create_engine.call_args.args[0]
    assert kwargs["load_format"] == "dummy"
    assert kwargs["hf_overrides"] == {"expert_dtype": "bf16", "num_hidden_layers": 2}
    assert "text_config" in overrides
