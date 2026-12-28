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
"""CPU coverage of SGLang online NVFP4 setup and refit requests."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from omegaconf import OmegaConf

from nemo_rl.algorithms.single_controller_utils.config import MasterConfig
from nemo_rl.algorithms.single_controller_utils.simulator import (
    reject_online_quantization,
)
from nemo_rl.config import EntryPoint, validate_config
from nemo_rl.config.validation.unsupported_checks import generation as unsupported
from nemo_rl.models.generation.nvfp4_pertoken_config import (
    NvFp4PerTokenRolloutConfig,
    normalize_nvfp4_pertoken_policy_config,
)
from nemo_rl.models.generation.sglang import sglang_generation, sglang_worker
from nemo_rl.utils.config import load_config, register_omegaconf_resolvers
from tests.unit.models.generation.config_validation import (
    check_single_controller_generation,
    single_controller_config,
)


@pytest.fixture
def recipe() -> dict[str, Any]:
    """Use the same TE policy, placement and layer boundaries for both engines."""
    register_omegaconf_resolvers()
    configs = Path(__file__).resolve().parents[5] / "examples/configs"
    config = load_config(
        configs
        / "recipes/llm/grpo-qwen3-30ba3b-base-8n4g-megatron-te-nvfp4-pertoken-single-controller.yaml"
    )
    sglang = load_config(configs / "grpo_math_1B_sglang_single_controller.yaml")
    config.policy.generation.sglang_cfg = sglang.policy.generation.sglang_cfg
    config.policy.generation.sglang_cfg.sglang_server_config.num_gpus = 16
    config.policy.generation.sglang_cfg.context_length = (
        config.policy.max_total_sequence_length
    )
    config.policy.generation.backend = "sglang"
    config.policy.router_replay.enabled = False
    config.async_rl.generation_fleet_health = {"refit_timeout_s": None}
    return OmegaConf.to_container(config, resolve=True)


@pytest.mark.parametrize("backend", ["sglang", "vllm"])
@pytest.mark.parametrize(
    "setting,value,match",
    [
        ("megatron_cfg.fp4_cfg.enabled", False, "fp4_cfg"),
        ("megatron_cfg.fp4_cfg.fp4_param", True, "fp4_param"),
        ("megatron_cfg.env_vars.NVTE_NVFP4_DISABLE_RHT", "0", "NVTE_NVFP4_DISABLE_RHT"),
        ("megatron_cfg.te_precision_config_file", "", "precision recipe"),
        ("generation.real_quant", True, "mutually exclusive"),
        ("generation.refit_transport", "nixl", "refit_transport=null"),
        ("generation.nvfp4_pertoken_rollout.misspelled", True, "misspelled"),
        (
            "generation.nvfp4_pertoken_rollout.additional_ignore",
            ["layers.1"],
            "complete expert layers",
        ),
    ],
)
def test_shared_training_contract(
    recipe: dict[str, Any], backend: str, setting: str, value: Any, match: str
) -> None:
    recipe["policy"]["generation"]["backend"] = backend
    obj = recipe["policy"]
    *parents, key = setting.split(".")
    for field in parents:
        obj = obj[field]
    obj[key] = value
    with pytest.raises(ValueError, match=match):
        validate_config(
            recipe, entrypoint=EntryPoint.SINGLE_CONTROLLER, config_type=MasterConfig
        )


@pytest.mark.parametrize("backend", ["sglang", "vllm"])
def test_normalization_parity(recipe: dict[str, Any], backend: str) -> None:
    recipe["policy"]["generation"]["backend"] = backend
    config = validate_config(
        recipe, entrypoint=EntryPoint.SINGLE_CONTROLLER, config_type=MasterConfig
    )
    policy = config.policy
    rollout = policy["generation"]["nvfp4_pertoken_rollout"]
    expected = [f"*.layers.{i}.mlp.experts*" for i in (0, 1, 44, 45, 46, 47)]
    with patch(
        "transformers.AutoConfig.from_pretrained",
        return_value=SimpleNamespace(num_hidden_layers=48, num_experts=128),
    ):
        normalize_nvfp4_pertoken_policy_config(policy, entry_point="single_controller")
        assert rollout["additional_ignore"] == expected
        rollout["additional_ignore"] = list(reversed(expected))
        normalize_nvfp4_pertoken_policy_config(policy, entry_point="single_controller")
        assert rollout["additional_ignore"] == expected
        rollout["additional_ignore"] = []
        with pytest.raises(ValueError, match="effective Megatron"):
            normalize_nvfp4_pertoken_policy_config(
                policy, entry_point="single_controller"
            )


@pytest.fixture
def generation() -> dict[str, Any]:
    return {
        "backend": "sglang",
        "colocated": {"enabled": False},
        "nvfp4_pertoken_rollout": {"enabled": True},
        "sglang_cfg": {
            "quantization": {"scheme": "bf16"},
            "model_path": "test-moe",
            "tp_size": 1,
            "pp_size": 1,
            "ep_size": 1,
            "dp_size": 1,
            "random_seed": 42,
            "skip_server_warmup": True,
            "sglang_server_config": {
                "num_gpus_per_engine": 1,
                "needs_offload": False,
                "cpu_weight_backup": False,
            },
        },
    }


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"moe_runner_backend": "triton"}, "flashinfer_trtllm"),
        ({"kv_cache_dtype": "fp8_e4m3"}, "kv_cache_dtype=auto"),
        ({"dtype": "float16"}, "dtype=bfloat16"),
        ({"quantization": {"scheme": "nvfp4_online"}}, "scheme must be 'bf16'"),
        (
            {"quantization": {"scheme": "bf16", "additional_ignore": []}},
            "limited to scheme",
        ),
        ({"model_path": "other-moe"}, "policy.model_name"),
        (
            {"sglang_server_config": {"pause_generation_mode": "in_place"}},
            "pause_generation_mode",
        ),
        ({"ep_size": 2}, "ep_size=1"),
        ({"pp_size": 2}, "pp_size=1"),
        ({"dp_size": 2}, "dp_size=1"),
        ({"enable_lora": True}, "adapters"),
    ],
)
def test_incompatible_sglang_settings(
    generation: dict[str, Any], changes: dict[str, Any], match: str
) -> None:
    generation["sglang_cfg"].update(changes)
    mc = single_controller_config({"model_name": "test-moe", "generation": generation})
    mc.async_rl.generation_fleet_health.refit_timeout_s = None
    with pytest.raises(ValueError, match=match):
        check_single_controller_generation(mc)


@pytest.mark.parametrize(
    "entrypoint,colocated,match",
    [
        (EntryPoint.GRPO, False, "outside SingleController"),
        (EntryPoint.SINGLE_CONTROLLER, True, "colocated.enabled=false"),
        (EntryPoint.SINGLE_CONTROLLER, None, "colocated.enabled=false"),
    ],
)
def test_sglang_requires_distributed_sc(
    generation: dict[str, Any],
    entrypoint: EntryPoint,
    colocated: bool | None,
    match: str,
) -> None:
    if colocated is None:
        generation.pop("colocated")
    else:
        generation["colocated"]["enabled"] = colocated
    mc = single_controller_config({"generation": generation})
    with pytest.raises(ValueError, match=match):
        unsupported.check_generation(mc, entrypoint=entrypoint)


def test_no_sglang_online_overrides_or_simulator(generation: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="simulator"):
        reject_online_quantization(generation)
    generation["sglang_kwargs"] = {"quantization": "fp8"}
    mc = single_controller_config({"generation": generation})
    with pytest.raises(ValueError, match="remove sglang_kwargs"):
        unsupported.check_generation(mc, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize(
    "hf,match",
    [
        ({"num_experts": 0}, "routed experts"),
        ({"quantization_config": {"quant_method": "fp8"}}, "BF16 source"),
        ({"hidden_act": "relu2"}, "gated"),
        ({"moe_intermediate_size": 160}, "unpadded"),
        ({"hidden_size": 101}, "unpadded"),
        ({"num_hidden_layers": 2}, "no layers"),
    ],
)
def test_sglang_rejects_incompatible_experts(
    generation: dict[str, Any], hf: dict[str, Any], match: str
) -> None:
    model = SimpleNamespace(**({"num_experts": 8, "num_hidden_layers": 12} | hf))
    with (
        patch("transformers.AutoConfig.from_pretrained", return_value=model),
        pytest.warns(UserWarning, match="SGLang per-token NVFP4"),
        pytest.raises(ValueError, match=match),
    ):
        normalize_nvfp4_pertoken_policy_config(
            {
                "generation": generation,
                "model_name": "test-moe",
                "megatron_cfg": {"first_last_layers_bf16": True},
            },
            entry_point="single_controller",
        )


def _worker(generation: dict[str, Any]) -> Any:
    worker_class = sglang_worker.SGLangGenerationWorker.__ray_metadata__.modified_class
    with patch.object(sglang_worker, "_apply_sglang_compat_patches"):
        worker = worker_class(
            gpus_per_node=1, sglang_cfg=generation, rank=0, base_gpu_id=0
        )
    worker.node_rank = 0
    return worker


def test_typed_rollout_uses_megatron_defaults(generation: dict[str, Any]) -> None:
    rollout = NvFp4PerTokenRolloutConfig(enabled=True)
    generation["nvfp4_pertoken_rollout"] = rollout
    policy = {
        "model_name": "test-moe",
        "generation": generation,
        "megatron_cfg": {"first_last_layers_bf16": True},
    }
    with (
        patch(
            "transformers.AutoConfig.from_pretrained",
            return_value=SimpleNamespace(num_experts=8, num_hidden_layers=12),
        ),
        pytest.warns(UserWarning, match="SGLang per-token NVFP4"),
    ):
        normalize_nvfp4_pertoken_policy_config(policy, entry_point="single_controller")
    assert rollout.additional_ignore == [
        "*.layers.0.mlp.experts*",
        "*.layers.11.mlp.experts*",
    ]


def test_sglang_rejects_policy_only_layer_override(recipe: dict[str, Any]) -> None:
    recipe["policy"]["hf_config_overrides"] = {"num_hidden_layers": 4}
    with pytest.raises(ValueError, match="original checkpoint layout"):
        validate_config(
            recipe, entrypoint=EntryPoint.SINGLE_CONTROLLER, config_type=MasterConfig
        )


def test_mixed_precision_requires_routed_runner(recipe: dict[str, Any]) -> None:
    recipe["policy"]["generation"]["sglang_cfg"]["moe_runner_backend"] = (
        "flashinfer_trtllm"
    )
    with pytest.raises(ValueError, match="BF16 boundary layers require"):
        validate_config(
            recipe, entrypoint=EntryPoint.SINGLE_CONTROLLER, config_type=MasterConfig
        )


def test_bf16_boundary_uses_routed_runner(generation: dict[str, Any]) -> None:
    generation["nvfp4_pertoken_rollout"]["additional_ignore"] = [
        "*.layers.0.mlp.experts*"
    ]
    args = _worker(generation)._compute_server_args(
        "127.0.0.1:1500", 1501, "127.0.0.1", 1502
    )
    assert args["quantization"] == "nvfp4_online"
    assert args["moe_runner_backend"] == "flashinfer_trtllm_routed"


@pytest.mark.parametrize("enabled", [True, False])
def test_server_args(generation: dict[str, Any], enabled: bool) -> None:
    generation["nvfp4_pertoken_rollout"]["enabled"] = enabled
    generation["sglang_cfg"]["moe_runner_backend"] = "auto"
    args = _worker(generation)._compute_server_args(
        "127.0.0.1:1500", 1501, "127.0.0.1", 1502
    )
    assert args["model_path"] == "test-moe"
    assert "use_per_token_activation" not in args
    assert "additional_ignore" not in args
    if enabled:
        assert args["quantization"] == "nvfp4_online"
        assert args["moe_runner_backend"] == "flashinfer_trtllm"
        assert args["dtype"] == "bfloat16"
        assert args["kv_cache_dtype"] == "auto"
    else:
        assert "quantization" not in args
        assert args["moe_runner_backend"] == "auto"


@pytest.mark.parametrize(
    "enabled,layers,expected",
    [
        (True, [10, 1, 0], "layers.0,layers.1,layers.10"),
        (True, [], ""),
        (False, [], "inherited"),
    ],
)
def test_engine_environment(
    generation: dict[str, Any], enabled: bool, layers: list[int], expected: str
) -> None:
    generation["nvfp4_pertoken_rollout"] = {
        "enabled": enabled,
        "additional_ignore": [f"*.layers.{i}.mlp.experts*" for i in layers],
    }
    engine = SimpleNamespace(
        sglang_cfg=generation,
        all_engines=[None],
        num_gpus_per_engine=1,
        num_gpus_per_node=1,
        pg=MagicMock(),
        pg_reordered_bundle_indices=[0],
        pg_reordered_gpu_ids=[0],
        rank_offset=0,
        gpu_offset=0,
        _engine_urls=[None],
        cluster=SimpleNamespace(max_colocated_worker_groups=1),
        router_ip="localhost",
        router_port=1500,
    )
    with (
        patch.object(
            sglang_generation,
            "make_actor_runtime_env",
            return_value={"env_vars": {"SGLANG_FP4_IGNORED_LAYERS": "inherited"}},
        ),
        patch.object(sglang_generation, "PlacementGroupSchedulingStrategy"),
        patch.object(sglang_generation, "SGLangGenerationWorker") as worker,
        patch.object(
            sglang_generation,
            "_allocate_rollout_engine_addr_and_ports_normal",
            return_value=({0: {"host": "localhost", "port": 1501}}, {}),
        ),
    ):
        sglang_generation.SGLangGeneration._start_engines(engine, {})
    env = worker.options.call_args.kwargs["runtime_env"]["env_vars"]
    assert env["SGLANG_FP4_IGNORED_LAYERS"] == expected
    assert env.get("FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH") == (
        "1" if enabled else None
    )


def test_worker_refit_uses_hf_loader_and_propagates_errors(
    generation: dict[str, Any],
) -> None:
    worker = _worker(generation)
    worker._make_request = MagicMock(return_value={"success": True})
    worker.update_weights_from_tensor(["serialized"])
    assert worker._make_request.call_args.args[1]["load_format"] is None
    with pytest.raises(ValueError, match="bypasses"):
        worker.update_weights_from_tensor(["serialized"], load_format="direct")
    names = ["model.layers.1.mlp.experts.0.gate_proj.weight"]
    worker.update_weights_from_distributed(
        names, [torch.bfloat16], [[128, 256]], "policy"
    )
    worker._make_request.assert_called_with(
        "update_weights_from_distributed",
        {
            "names": names,
            "dtypes": ["bfloat16"],
            "shapes": [[128, 256]],
            "group_name": "policy",
            "flush_cache": False,
        },
    )
    worker._make_request.return_value = {"success": False, "message": "failed to pack"}
    with pytest.raises(RuntimeError, match="failed to pack"):
        worker.end_weight_update()
    worker._make_request.return_value = {}
    with pytest.raises(RuntimeError, match="begin_weight_update"):
        worker.begin_weight_update()
    worker.node_rank = 1
    worker._make_request.return_value = None
    assert worker.end_weight_update() is None
