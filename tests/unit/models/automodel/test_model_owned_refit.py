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

"""CPU refit of owner-sharded Qwen3.8 and DeepSeek V4.1 embeddings."""

from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("nemo_automodel")

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from nemo_automodel.components._peft.lora import (
    PeftConfig,
    apply_lora_to_linear_modules,
)
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.deepseek_v41.config import DeepseekV41Config
from nemo_automodel.components.models.deepseek_v41.engram import DeepseekV41Engram
from nemo_automodel.components.models.deepseek_v41.state_dict_adapter import (
    DeepseekV41StateDictAdapter,
)
from nemo_automodel.components.models.qwen3_8_flash_next.config import (
    Qwen3_8_FlashNextTextConfig,
)
from nemo_automodel.components.models.qwen3_8_flash_next.engram import (
    Qwen3_8_FlashNextEngramTableConfig,
)
from nemo_automodel.components.models.qwen3_8_flash_next.state_dict_adapter import (
    Qwen3_8_FlashNextStateDictAdapter,
)
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.utils.model_utils import apply_parameter_freezing
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor

from nemo_rl.models.policy.workers.automodel_policy_worker import (
    AutomodelPolicyWorkerImpl,
    automodel_params_generator,
)

pytestmark = pytest.mark.automodel


def _check_deepseek_refit(rank: int) -> None:
    config = DeepseekV41Config(
        text_config={
            "engram_layer_ids": [1],
            "engram_num_embeddings": [7],
            "engram_head_dim": 32,
            "engram_n_heads": 1,
        }
    )
    backend = BackendConfig(linear="torch", attn="sdpa", rms_norm="torch")
    layer = nn.Module()
    layer.engram = DeepseekV41Engram(
        config.text_config, layer_idx=1, backend=backend, process_group=dist.group.WORLD
    )
    table = layer.engram.embed
    table.parallelize_weight(init_device_mesh("cpu", (2,)))
    layer.attn_hc = nn.Module()
    layer.attn_hc.fn = nn.Parameter(torch.tensor([1.001], dtype=torch.float32))
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([nn.Identity(), checkpoint_wrapper(layer)])
    model.state_dict_adapter = DeepseekV41StateDictAdapter(
        config=config,
        moe_config=Mock(
            spec=MoEConfig,
            n_routed_experts=config.text_config.n_routed_experts,
            moe_inter_dim=config.text_config.moe_intermediate_size,
        ),
        backend=backend,
    )
    worker = object.__new__(AutomodelPolicyWorkerImpl)
    worker.model = model
    worker._weight_exporter = None
    worker.dtype = torch.bfloat16
    worker.draft_model = None
    worker.lora_enabled = False

    prefix = "layers.1.engram.embed.weight.__nrl_rows_"
    keys = [prefix + suffix for suffix in ("0_2", "2_2", "4_2", "6_1")]
    with (
        patch.object(DTensor, "full_tensor", side_effect=AssertionError("full_tensor")),
        patch(
            "nemo_rl.models.policy.workers.automodel_policy_worker._REFIT_ROW_CHUNK_BYTES",
            128,
        ),
    ):
        for is_frozen in (False, True):
            selectors = [{"glob": "model.layers.*.engram.embed"}] if is_frozen else []
            apply_parameter_freezing(model, {"freeze_modules": selectors})
            assert table.weight.requires_grad != is_frozen
            assert layer.engram.wkv.weight.requires_grad
            info = worker.prepare_refit_info()
            assert [key for key in info if key.startswith(prefix)] == keys
            for step in range(2):
                rows = torch.arange(256).reshape(8, 32).bfloat16()
                if not is_frozen:
                    rows += step * 256
                with torch.no_grad():
                    table.weight.to_local().copy_(rows.chunk(2)[rank])
                stream = dict(automodel_params_generator(model, worker.dtype))
                assert list(stream) == list(info)
                assert info == {k: (v.shape, v.dtype) for k, v in stream.items()}
                torch.testing.assert_close(
                    torch.cat([stream[k] for k in keys]), rows[:7]
                )
                torch.testing.assert_close(
                    stream["layers.1.hc_attn_fn"], layer.attn_hc.fn
                )

        # A nonzero update distinguishes a real merge from exporting the frozen base.
        layer.attn = nn.Module()
        layer.attn.wq_a = nn.Linear(4, 4, bias=False, dtype=worker.dtype)
        apply_lora_to_linear_modules(
            model,
            PeftConfig(
                target_modules=["*.attn.wq_a"],
                dim=2,
                alpha=4,
                use_triton=False,
                lora_dtype=worker.dtype,
            ),
        )
        projection = layer.attn.wq_a
        nn.init.eye_(projection.weight)
        nn.init.eye_(projection.lora_A.weight)
        nn.init.constant_(projection.lora_B.weight, 0.5)
        worker.lora_enabled = True
        worker.lora_refit_mode = "merged"
        info = worker.prepare_refit_info()
        stream = dict(automodel_params_generator(model, worker.dtype))
        assert list(stream) == list(info)
        assert not any("lora_" in name for name in stream)
        identity = torch.eye(4, dtype=worker.dtype)
        torch.testing.assert_close(
            stream["layers.1.attn.wq_a.weight"], projection(identity).T
        )
        torch.testing.assert_close(projection.weight, identity)
        torch.testing.assert_close(torch.cat([stream[k] for k in keys]), rows[:7])


def _check_model_owned_refit(rank: int, init_method: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        table = Qwen3_8_FlashNextEngramTableConfig(
            num_embeddings=8, embedding_dim=3
        ).build(process_group=dist.group.WORLD, dtype=torch.float32)
        table.parallelize_weight(init_device_mesh("cpu", (2,)))
        layer = nn.Module()
        layer.ple = nn.Module()
        layer.ple.ple_embedding = nn.Module()
        layer.ple.ple_embedding.ngram_embedding = table
        model = nn.Module()
        # The adapter skips MTP, but named_parameters() would deduplicate the real PLE key.
        model.mtp = table
        model.model = nn.Module()
        model.model.language_model = nn.Module()
        model.model.language_model.layers = nn.ModuleList([checkpoint_wrapper(layer)])
        model.state_dict_adapter = Qwen3_8_FlashNextStateDictAdapter(
            config=Qwen3_8_FlashNextTextConfig(ple_layer_ids=[1], split_ngram_parts=4),
            moe_config=Mock(spec=MoEConfig),
            backend=BackendConfig(linear="torch", attn="sdpa", rms_norm="torch"),
            engram_table=table,
        )
        worker = object.__new__(AutomodelPolicyWorkerImpl)
        worker.model = model
        worker._weight_exporter = None
        worker.dtype = torch.bfloat16
        worker.draft_model = None
        worker.lora_enabled = False

        prefix = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding"
        expected_names = [f"{prefix}.shard_{i}.weight" for i in range(4)]
        with patch.object(
            DTensor, "full_tensor", side_effect=AssertionError("full_tensor")
        ):
            info = worker.prepare_refit_info()
            assert list(info) == expected_names
            for step in range(2):
                weights = torch.arange(24, dtype=torch.float32).view(8, 3) + 24 * step
                with torch.no_grad():
                    table.weight.to_local().copy_(weights.chunk(2)[rank])
                streamed = list(automodel_params_generator(model, worker.dtype))
                assert [name for name, _ in streamed] == expected_names
                for (name, view), expected in zip(
                    streamed, weights.chunk(4), strict=True
                ):
                    assert info[name] == (view.shape, view.dtype)
                    assert view.is_contiguous() and not view.requires_grad
                    torch.testing.assert_close(view, expected.bfloat16())

        model.state_dict_adapter = Mock()
        model.state_dict_adapter.convert_single_tensor_to_hf.return_value = [
            ("duplicate.weight", table.weight.to_local())
        ]
        with pytest.raises(ValueError, match="Duplicate model-owned HF refit key"):
            worker.prepare_refit_info()
        with pytest.raises(ValueError, match="Duplicate model-owned HF refit key"):
            list(automodel_params_generator(model, worker.dtype))

        model.state_dict_adapter = None
        with pytest.raises(TypeError, match="rank-local tensors"):
            list(automodel_params_generator(model, worker.dtype))

        _check_deepseek_refit(rank)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required")
def test_model_owned_refit(tmp_path: Path) -> None:
    mp.spawn(
        _check_model_owned_refit, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=2
    )
