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

"""Pure-CPU unit tests for the nccl_reshard refit metadata builders.

Covers the metadata/placement logic in ``nemo_rl/weight_sync/nccl_reshard_utils.py``
that runs on the train side to build the shared ``nccl_reshard_refit_info``:
mesh construction, placement rules, expert grouping, and the top-level
``build_nccl_reshard_refit_info``. The manifest agreement test uses two CPU ranks
with the Gloo backend.
"""

import pickle

import pytest
import torch
import torch.distributed as dist
from torch.distributed.tensor.placement_types import Replicate, Shard

from nemo_rl.config import EntryPoint
from nemo_rl.config.validation.incompatible_checks.cross_section import (
    check_cross_section,
)
from nemo_rl.config.validation.incompatible_checks.generation import check_generation
from nemo_rl.config.validation.unsupported_checks.cross_section import (
    check_cross_section as check_cross_section_support,
)
from nemo_rl.config.validation.unsupported_checks.generation import (
    check_generation as check_generation_support,
)
from nemo_rl.weight_sync.nccl_reshard_utils import (
    LocalParamSpec,
    MeshInfo,
    RefitCtx,
    _extract_layer_name,
    assert_refit_weight_manifest_rank_agreement,
    build_mesh_info,
    build_nccl_reshard_refit_info,
    get_placements,
    get_tp_shard_dim,
    group_expert_params_in_metadata,
    is_expert_param,
    is_nccl_reshard_param,
    make_nccl_reshard_refit_info_wire_safe,
    restore_refit_info_placements,
)
from tests.unit.models.generation.config_validation import GenerationTestConfig


def test_local_param_spec_defaults_to_bf16():
    base = torch.ones(2, dtype=torch.bfloat16)
    spec = LocalParamSpec(base=base)

    assert spec.wire_dtype == torch.bfloat16
    assert spec.materialize().buf is base


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_local_param_spec_preserves_explicit_wire_dtype(dtype):
    base = torch.ones(2, dtype=dtype)
    spec = LocalParamSpec(base=base, wire_dtype=dtype)

    assert spec.materialize().buf is base


@pytest.mark.parametrize("with_hook", [False, True])
def test_local_param_spec_rejects_buffer_dtype_mismatch(with_hook):
    base = torch.ones(2, dtype=torch.float32)
    spec = LocalParamSpec(
        base=base,
        pre=(lambda tensor: RefitCtx(buf=tensor)) if with_hook else None,
    )

    with pytest.raises(ValueError, match="torch.float32.*wire_dtype torch.bfloat16"):
        spec.materialize()
    assert base.dtype == torch.float32


def test_local_param_spec_runs_pre_fresh_and_leaves_commit_to_caller():
    base = torch.ones(2, dtype=torch.float32)
    commits = []

    def pre(tensor):
        return RefitCtx(buf=tensor.to(torch.bfloat16), extra={"base": tensor})

    # Keep existing positional base/pre/post construction compatible.
    spec = LocalParamSpec(base, pre, commits.append)
    first = spec.materialize()
    base.fill_(3)
    second = spec.materialize()

    assert not commits
    assert second.extra["base"] is base
    torch.testing.assert_close(first.buf, torch.ones(2, dtype=torch.bfloat16))
    torch.testing.assert_close(second.buf, torch.full((2,), 3, dtype=torch.bfloat16))
    assert spec.post is not None
    spec.post(second)
    assert commits == [second]


# --------------------------------------------------------------------------
# nccl_reshard startup config validation
# --------------------------------------------------------------------------
def _valid_nccl_reshard_config() -> GenerationTestConfig:
    return GenerationTestConfig(
        policy={
            "precision": "bfloat16",
            "generation": {
                "backend": "vllm",
                "refit_transport": "nccl_reshard",
                "colocated": {"enabled": False},
                "vllm_cfg": {},
            },
            "megatron_cfg": {"enabled": True},
            "automodel_cfg": {"enabled": False},
        }
    )


def test_check_nccl_reshard_refit_support_accepts_valid_config() -> None:
    config = _valid_nccl_reshard_config()
    check_cross_section(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    check_cross_section_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize("transport", ["nccl_reshard", "nixl", "plugin:RefitEngine"])
def test_rejects_unsupported_cotrained_draft_transports(transport: str) -> None:
    config = _valid_nccl_reshard_config()
    config.policy["draft"] = {"enabled": True, "model_name": "test/draft"}
    config.policy["generation"]["refit_transport"] = transport
    with pytest.raises(ValueError, match="co-training a draft model"):
        check_cross_section_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_sglang_rejects_online_draft_refit() -> None:
    config = _valid_nccl_reshard_config()
    config.policy["draft"] = {"enabled": True, "model_name": "test/draft"}
    config.policy["generation"] = {"backend": "sglang", "refit_transport": None}

    with pytest.raises(ValueError, match="backend=sglang.*co-training"):
        check_cross_section_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_skip_nccl_reshard_for_other_transports() -> None:
    config = _valid_nccl_reshard_config()
    generation = config.policy["generation"]
    generation["refit_transport"] = None
    generation["colocated"]["enabled"] = True
    config.policy["megatron_cfg"]["fp8_cfg"] = {"fp8_param": True}

    check_cross_section(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    check_cross_section_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_nccl_reshard_runs_common_checks_without_an_entrypoint() -> None:
    config = _valid_nccl_reshard_config()
    config.policy["megatron_cfg"]["fp8_cfg"] = {"fp8_param": True}
    with pytest.raises(ValueError, match="fp8_param=True requires"):
        check_cross_section(config, entrypoint=EntryPoint.NONE)

    config.policy["generation"]["colocated"]["enabled"] = True
    with pytest.raises(ValueError, match="nccl_reshard refit.*colocated generation"):
        check_cross_section_support(config, entrypoint=EntryPoint.NONE)


def test_nccl_reshard_rejects_legacy_ppo() -> None:
    config = _valid_nccl_reshard_config()
    with pytest.raises(ValueError, match="refit_transport=nccl_reshard.*legacy PPO"):
        check_cross_section_support(config, entrypoint=EntryPoint.PPO)


def test_nccl_reshard_rejects_standalone_eval() -> None:
    config = GenerationTestConfig(
        generation=_valid_nccl_reshard_config().policy["generation"]
    )
    with pytest.raises(ValueError, match="nccl_reshard refit.*using eval"):
        check_cross_section_support(config, entrypoint=EntryPoint.EVAL)


def test_nccl_reshard_distillation_requires_policy_offload() -> None:
    config = _valid_nccl_reshard_config()
    config.policy["offload_policy_before_refit"] = False
    with pytest.raises(
        ValueError, match="distillation.*offload_policy_before_refit=true"
    ):
        check_cross_section_support(config, entrypoint=EntryPoint.DISTILLATION)

    config.policy["offload_policy_before_refit"] = True
    check_cross_section_support(config, entrypoint=EntryPoint.DISTILLATION)


@pytest.mark.parametrize("method", ["dflash", "dspark", "eagle3"])
def test_nccl_reshard_allows_static_draft(method: str) -> None:
    config = _valid_nccl_reshard_config()
    config.policy["generation"]["vllm_kwargs"] = {
        "speculative_config": {
            "method": method,
            "model": "draft",
            "num_speculative_tokens": 3,
        }
    }
    check_cross_section_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize("section", ["vllm_cfg", "vllm_kwargs"])
@pytest.mark.parametrize(
    "key", ["decode_context_parallel_size", "prefill_context_parallel_size"]
)
def test_check_nccl_reshard_refit_support_rejects_generation_context_parallelism(
    section: str, key: str
) -> None:
    config = _valid_nccl_reshard_config()
    config.policy["generation"].setdefault(section, {})[key] = 2

    with pytest.raises(
        ValueError, match=rf"policy\.generation\.{section}\.{key}=2.*nccl_reshard"
    ):
        check_cross_section_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_check_nccl_reshard_refit_support_accepts_unit_context_parallelism() -> None:
    config = _valid_nccl_reshard_config()
    config.policy["generation"]["vllm_kwargs"] = {
        "decode_context_parallel_size": 1,
        "prefill_context_parallel_size": 1,
    }

    check_cross_section_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize("tensor_parallel_size,expert_parallel_size", [(1, 4), (2, 16)])
def test_check_nccl_reshard_refit_support_accepts_vllm_native_dp(
    tensor_parallel_size: int, expert_parallel_size: int
) -> None:
    config = _valid_nccl_reshard_config()
    config.policy["generation"]["vllm_cfg"].update(
        {
            "tensor_parallel_size": tensor_parallel_size,
            "expert_parallel_size": expert_parallel_size,
        }
    )

    check_cross_section(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    check_cross_section_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize("tensor_parallel_size,expert_parallel_size", [(2, 3), (4, 2)])
def test_check_nccl_reshard_refit_support_rejects_invalid_vllm_native_dp(
    tensor_parallel_size: int, expert_parallel_size: int
) -> None:
    config = _valid_nccl_reshard_config()
    config.policy["generation"]["vllm_cfg"].update(
        {
            "tensor_parallel_size": tensor_parallel_size,
            "expert_parallel_size": expert_parallel_size,
        }
    )

    with pytest.raises(ValueError, match="EP must be a multiple of TP"):
        check_generation(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize(
    ("trainer", "generation", "expected"),
    [
        (
            {"pipeline_model_parallel_layout": "custom"},
            {},
            "pipeline_model_parallel_layout",
        ),
        (
            {"virtual_pipeline_model_parallel_size": 2},
            {},
            "virtual_pipeline_model_parallel_size",
        ),
        (
            {"account_for_embedding_in_pipeline_split": True},
            {},
            "account_for_embedding_in_pipeline_split",
        ),
        (
            {"account_for_loss_in_pipeline_split": True},
            {},
            "account_for_loss_in_pipeline_split",
        ),
        ({}, {"vllm_kwargs": {"enable_eplb": True}}, "enable_eplb"),
        (
            {},
            {"vllm_cfg": {"pipeline_parallel_size": 2}},
            "vllm_cfg.pipeline_parallel_size",
        ),
        ({}, {"vllm_cfg": {"precision": "int8"}}, "vllm_cfg.precision=int8"),
        ({}, {"real_quant": True}, "generation.real_quant"),
    ],
)
def test_nccl_reshard_rejects_unsupported_features(trainer, generation, expected):
    config = _valid_nccl_reshard_config()
    config.policy["megatron_cfg"].update(trainer)
    config.policy["generation"].update(generation)
    check_cross_section(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    with pytest.raises(ValueError, match=expected):
        check_cross_section_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_nccl_reshard_rejects_automodel_training():
    config = _valid_nccl_reshard_config()
    config.policy["megatron_cfg"]["enabled"] = False
    config.policy["automodel_cfg"]["enabled"] = True
    with pytest.raises(
        ValueError, match="nccl_reshard refit.*training without Megatron"
    ):
        check_cross_section_support(config, entrypoint=EntryPoint.GRPO)


def test_check_nccl_reshard_refit_support_rejects_megatron_etp_with_vllm() -> None:
    config = _valid_nccl_reshard_config()
    config.policy["megatron_cfg"]["expert_tensor_parallel_size"] = 2

    with pytest.raises(ValueError, match="expert_tensor_parallel_size=2.*nccl_reshard"):
        check_cross_section_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_check_nccl_reshard_refit_support_rejects_reload_api() -> None:
    config = _valid_nccl_reshard_config()
    config.policy["generation"]["vllm_cfg"]["refit_with_reload_api"] = True

    with pytest.raises(ValueError, match="refit_with_reload_api=true.*nccl_reshard"):
        check_generation_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_nccl_reshard_rejects_sglang_without_vllm_cfg() -> None:
    config = _valid_nccl_reshard_config()
    config.policy["generation"]["backend"] = "sglang"
    config.policy["generation"].pop("vllm_cfg")

    with pytest.raises(ValueError) as exc_info:
        check_cross_section_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    assert "policy.generation.backend=sglang" in str(exc_info.value)


@pytest.mark.parametrize("trainer_precision", ["float16", "float32", "bfloat16"])
@pytest.mark.parametrize("gen_precision", ["float16", "float32", "bfloat16", "fp8"])
@pytest.mark.parametrize("source_recipe", [None, "mxfp8"])
@pytest.mark.parametrize("is_mx", [False, True])
def test_check_nccl_reshard_checks_independent_storage_precisions(
    trainer_precision, gen_precision, source_recipe, is_mx
) -> None:
    config = _valid_nccl_reshard_config()
    config.policy["precision"] = trainer_precision
    config.policy["generation"]["vllm_cfg"].update(
        {"precision": gen_precision, "is_mx": is_mx}
    )
    config.policy["megatron_cfg"]["fp8_cfg"] = {
        "enabled": source_recipe is not None,
        "fp8_param": source_recipe is not None,
        "fp8_recipe": source_recipe,
    }
    if (
        trainer_precision == "float32"
        and gen_precision == "fp8"
        and is_mx
        and source_recipe is None
    ):
        with pytest.raises(ValueError, match="rejects FP32 wire buffers"):
            check_cross_section(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
        return
    check_cross_section(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    check_cross_section_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize(
    "gen_precision",
    [None, "auto", "bf16", "bfloat16", "half", "float16", "float", "float32", "fp8"],
)
@pytest.mark.parametrize("is_mx", [False, True])
def test_blockwise_physical_misc_requires_matching_vllm_storage(gen_precision, is_mx):
    config = _valid_nccl_reshard_config()
    config.policy["megatron_cfg"]["fp8_cfg"] = {
        "enabled": True,
        "fp8_param": True,
        "fp8_recipe": "blockwise",
    }
    config.policy["generation"]["vllm_cfg"].update(
        {"precision": gen_precision, "is_mx": is_mx}
    )
    if gen_precision == "fp8" and not is_mx:
        check_cross_section(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
        check_cross_section_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    else:
        with pytest.raises(ValueError, match="unchanged misc refit stream"):
            check_cross_section(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize("gen_precision", ["bfloat16", "float16", "float32", "fp8"])
@pytest.mark.parametrize("is_mx", [False, True])
def test_blockwise_compute_without_fp8_storage_keeps_logical_misc(gen_precision, is_mx):
    config = _valid_nccl_reshard_config()
    config.policy["megatron_cfg"]["fp8_cfg"] = {
        "enabled": True,
        "fp8_param": False,
        "fp8_recipe": "blockwise",
    }
    config.policy["generation"]["vllm_cfg"].update(
        {"precision": gen_precision, "is_mx": is_mx}
    )
    check_cross_section(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    check_cross_section_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize(
    ("generation_update", "expected_violation"),
    [
        (
            {"colocated": {"enabled": True}},
            "policy.generation.colocated.enabled=false",
        ),
        (
            {"backend": "sglang"},
            "policy.generation.backend=sglang",
        ),
    ],
)
def test_check_nccl_reshard_refit_support_rejects_invalid_config(
    generation_update: dict[str, object], expected_violation: str
) -> None:
    config = _valid_nccl_reshard_config()
    config.policy["generation"].update(generation_update)

    with pytest.raises(ValueError) as exc_info:
        check_cross_section_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    assert expected_violation in str(exc_info.value)


@pytest.mark.parametrize(
    ("policy_update", "generation_update", "expected_violation"),
    [
        ({"quant_cfg": "NVFP4_DEFAULT_CFG"}, {}, "policy.quant_cfg=null"),
        (
            {},
            {"quant_cfg": "NVFP4_DEFAULT_CFG"},
            "policy.generation.quant_cfg=null",
        ),
    ],
)
def test_check_nccl_reshard_refit_support_rejects_modelopt_fake_quant(
    policy_update: dict[str, object],
    generation_update: dict[str, object],
    expected_violation: str,
) -> None:
    config = _valid_nccl_reshard_config()
    config.policy.update(policy_update)
    config.policy["generation"].update(generation_update)

    with pytest.raises(ValueError) as exc_info:
        check_cross_section_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)

    assert expected_violation in str(exc_info.value)


@pytest.mark.parametrize(
    ("train_fp8_cfg", "generation_fp8_cfg"),
    [
        ({"enabled": False}, {"enabled": False}),
        (
            {"enabled": True, "fp8_recipe": "mxfp8", "fp8_param": True},
            {"enabled": True, "fp8_recipe": "mxfp8"},
        ),
    ],
)
def test_check_nccl_reshard_refit_support_accepts_megatron_bf16_and_mxfp8(
    train_fp8_cfg: dict[str, object], generation_fp8_cfg: dict[str, object]
) -> None:
    config = _valid_nccl_reshard_config()
    config.policy["precision"] = "bfloat16"
    config.policy["megatron_cfg"]["expert_tensor_parallel_size"] = 2
    config.policy["megatron_cfg"]["fp8_cfg"] = train_fp8_cfg
    config.policy["generation"] = {
        "backend": "megatron",
        "refit_transport": "nccl_reshard",
        "colocated": {"enabled": False},
        "mcore_generation_config": {
            "expert_model_parallel_size": 2,
            "expert_tensor_parallel_size": 2,
            "pipeline_model_parallel_size": 1,
            # Any grouped-GEMM backend stores MXFP8 destinations the same way;
            # torch is the MCore fused-MoE fallback the functional test uses.
            "inference_grouped_gemm_backend": "torch",
            # _prepare_mxfp8_refit only installs MXFP8 destinations for
            # inference_optimized cores; this mirrors the functional test.
            "transformer_impl": "inference_optimized",
            "fp8_cfg": generation_fp8_cfg,
        },
    }

    check_cross_section(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    check_cross_section_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_check_nccl_reshard_accepts_blockwise_megatron_source() -> None:
    config = _valid_nccl_reshard_config()
    config.policy["precision"] = "bfloat16"
    config.policy["megatron_cfg"]["fp8_cfg"] = {
        "enabled": True,
        "fp8_recipe": "blockwise",
        "fp8_param": True,
    }
    config.policy["generation"] = {
        "backend": "megatron",
        "refit_transport": "nccl_reshard",
        "colocated": {"enabled": False},
        "mcore_generation_config": {
            "expert_tensor_parallel_size": 1,
            "pipeline_model_parallel_size": 1,
            "fp8_cfg": {"enabled": False},
        },
    }

    check_cross_section(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    check_cross_section_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_check_nccl_reshard_refit_support_accepts_megatron_transport() -> None:
    config = _valid_nccl_reshard_config()
    config.policy["precision"] = "bfloat16"
    config.policy["generation"] = {
        "backend": "megatron",
        "refit_transport": "nccl_reshard",
        "colocated": {"enabled": False},
        "mcore_generation_config": {
            "refit_backend": "nvshmem",
            "pipeline_model_parallel_size": 1,
        },
    }

    check_cross_section(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    check_cross_section_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize("gemm_backend", ["torch", "flashinfer", "vllm", None])
def test_check_nccl_reshard_accepts_every_grouped_gemm_backend_for_mxfp8(
    gemm_backend: str | None,
) -> None:
    """MCore stores MXFP8 experts identically for all three backends.

    Only flashinfer reaches the TRT-LLM MXFP8 kernels; torch and vllm run MXFP8
    layers through the MCore fused-MoE path. An omitted key resolves to MCore's
    default (vllm) and is therefore valid too.
    """
    config = _valid_nccl_reshard_config()
    config.policy["precision"] = "bfloat16"
    mcore_generation_config = {
        "pipeline_model_parallel_size": 1,
        "transformer_impl": "inference_optimized",
        "fp8_cfg": {"enabled": True, "fp8_recipe": "mxfp8"},
    }
    if gemm_backend is not None:
        mcore_generation_config["inference_grouped_gemm_backend"] = gemm_backend
    config.policy["generation"] = {
        "backend": "megatron",
        "refit_transport": "nccl_reshard",
        "colocated": {"enabled": False},
        "mcore_generation_config": mcore_generation_config,
    }

    check_cross_section(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    check_cross_section_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def _megatron_gen_config(*, policy_updates=None, **mcore_generation_config):
    config = _valid_nccl_reshard_config()
    config.policy["precision"] = "bfloat16"
    config.policy.update(policy_updates or {})
    config.policy["generation"] = {
        "backend": "megatron",
        "refit_transport": "nccl_reshard",
        "colocated": {"enabled": False},
        "mcore_generation_config": {
            "pipeline_model_parallel_size": 1,
            **mcore_generation_config,
        },
    }
    return config


@pytest.mark.parametrize(
    ("mcore", "expected"),
    [
        ({"pipeline_model_parallel_size": 2}, "pipeline_model_parallel_size=1"),
        ({"fp8_cfg": {"enabled": True, "fp8_recipe": "delayed"}}, "fp8_recipe=delayed"),
    ],
)
def test_check_nccl_reshard_rejects_unsupported_megatron_generation(mcore, expected):
    config = _megatron_gen_config(**mcore)
    check_cross_section(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    with pytest.raises(ValueError, match=expected):
        check_cross_section_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_nccl_reshard_requires_fp8_training_for_fp8_storage():
    config = _megatron_gen_config(
        policy_updates={
            "megatron_cfg": {"enabled": True, "fp8_cfg": {"fp8_param": True}}
        }
    )
    with pytest.raises(ValueError, match="fp8_cfg.enabled=True"):
        check_cross_section(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_nccl_reshard_requires_transformer_engine_for_blockwise_fp8():
    config = _megatron_gen_config(
        fp8_cfg={"enabled": True, "fp8_recipe": "blockwise"},
        transformer_impl="inference_optimized",
    )
    with pytest.raises(
        ValueError,
        match="Blockwise FP8 Megatron destinations require Transformer Engine",
    ):
        check_cross_section(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize("recipe", ["blockwise", "mxfp8"])
@pytest.mark.parametrize("inherited", [False, True])
@pytest.mark.parametrize("disable_parameter_transpose_cache", [False, True])
def test_check_nccl_reshard_rejects_cached_te_fp8_compute(
    recipe: str, inherited: bool, disable_parameter_transpose_cache: bool
) -> None:
    megatron_cfg = {
        "fp8_cfg": {"enabled": True, "fp8_recipe": recipe, "fp8_param": False},
        # This top-level key is not applied to the inference provider.
        "disable_parameter_transpose_cache": disable_parameter_transpose_cache,
    }
    config = _megatron_gen_config(
        policy_updates={"megatron_cfg": {"enabled": True, **megatron_cfg}}
        if inherited
        else None,
        **({} if inherited else megatron_cfg),
    )

    with pytest.raises(ValueError, match="reuse stale cached FP8 weights"):
        check_cross_section(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize("recipe", ["blockwise", "mxfp8"])
def test_check_nccl_reshard_accepts_te_quantized_megatron_destination(recipe):
    config = _megatron_gen_config(
        transformer_impl="transformer_engine",
        fp8_cfg={"enabled": True, "fp8_recipe": recipe, "fp8_param": True},
    )

    check_cross_section(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    check_cross_section_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize("recipe", ["blockwise", "mxfp8"])
@pytest.mark.parametrize("inherited", [False, True])
def test_check_nccl_reshard_accepts_te_fp8_with_cache_disabled(
    recipe: str, inherited: bool
) -> None:
    model_overrides = {"disable_parameter_transpose_cache": True}
    config = _megatron_gen_config(
        fp8_cfg={"enabled": True, "fp8_recipe": recipe, "fp8_param": False},
        policy_updates={
            "megatron_cfg": {"enabled": True, "model_overrides": model_overrides}
        }
        if inherited
        else None,
        **({} if inherited else {"model_overrides": model_overrides}),
    )

    check_cross_section(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    check_cross_section_support(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


# --------------------------------------------------------------------------
# MeshInfo
# --------------------------------------------------------------------------
def test_mesh_info_exposes_rank_grid():
    grid = torch.arange(8).reshape(2, 4)
    mesh = MeshInfo(grid)
    assert mesh.ndim == 2
    assert torch.equal(mesh.mesh, grid)
    assert torch.equal(mesh._mesh, grid)  # duck-typed alias xferdtensor reads


# --------------------------------------------------------------------------
# build_mesh_info
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "num_gpus,rank_offset,tp,ep,cp,pp,exp_shape,exp_dim_map",
    [
        # TP4 + DP2 (non-expert mesh): emit (tp, dp) -> reversed (dp, tp).
        (8, 0, 4, 1, 1, 1, (2, 4), {"dp": 0, "tp": 1}),
        # EP4 + DP2 (expert mesh).
        (8, 0, 1, 4, 1, 1, (2, 4), {"dp": 0, "ep": 1}),
        # TP2 + EP4, DP1 (both >1, dp dropped): reversed (ep, tp).
        (8, 0, 2, 4, 1, 1, (4, 2), {"ep": 0, "tp": 1}),
        # PP2 + DP2.
        (4, 0, 1, 1, 1, 2, (2, 2), {"pp": 0, "dp": 1}),
        # TP8 only, 1-D mesh, with a rank offset (gen side starts after train).
        (8, 8, 8, 1, 1, 1, (8,), {"tp": 0}),
        # CP is between DP/EP and TP in the row-major (PP, DP, EP, CP, TP) mesh.
        (8, 0, 2, 1, 2, 1, (2, 2, 2), {"dp": 0, "cp": 1, "tp": 2}),
        (8, 0, 1, 2, 2, 1, (2, 2, 2), {"dp": 0, "ep": 1, "cp": 2}),
        (8, 0, 2, 1, 2, 2, (2, 2, 2), {"pp": 0, "cp": 1, "tp": 2}),
    ],
)
def test_build_mesh_info_shape_and_dim_map(
    num_gpus, rank_offset, tp, ep, cp, pp, exp_shape, exp_dim_map
):
    mesh, dim_map = build_mesh_info(
        num_gpus, rank_offset, tp_size=tp, ep_size=ep, cp_size=cp, pp_size=pp
    )
    assert tuple(mesh.mesh.shape) == exp_shape
    assert dim_map == exp_dim_map
    # Ranks are a contiguous row-major interval [offset, offset + num_gpus).
    assert mesh.mesh.flatten().tolist() == list(
        range(rank_offset, rank_offset + num_gpus)
    )


def test_build_mesh_info_preserves_positional_pipeline_size() -> None:
    _, dims = build_mesh_info(8, 0, 2, 1, 2)
    assert dims == {"pp": 0, "dp": 1, "tp": 2}


def test_build_mesh_info_dp_only():
    # tp=ep=pp=1 with >1 GPU -> all GPUs are DP; single "dp" mesh axis.
    mesh, dim_map = build_mesh_info(4, 0, tp_size=1, ep_size=1, pp_size=1)
    assert dim_map == {"dp": 0}
    assert tuple(mesh.mesh.shape) == (4,)
    assert mesh.mesh.flatten().tolist() == [0, 1, 2, 3]


def test_build_mesh_info_single_gpu_empty_dim_map():
    # The only case with no active dims (all sizes 1) is a 1-GPU mesh.
    mesh, dim_map = build_mesh_info(1, 0, tp_size=1, ep_size=1, pp_size=1)
    assert dim_map == {}
    assert mesh.mesh.flatten().tolist() == [0]


def test_build_mesh_info_rank_offset_disjoint_from_train():
    # Gen mesh placed after the train world (disaggregated layout).
    mesh, _ = build_mesh_info(8, rank_offset=16, tp_size=4)
    assert int(mesh.mesh.min()) == 16
    assert int(mesh.mesh.max()) == 23


def test_build_mesh_info_indivisible_raises():
    with pytest.raises(ValueError, match="TP=3.*EP=1.*CP=2.*PP=1"):
        build_mesh_info(8, 0, tp_size=3, cp_size=2)  # 8 not divisible by 6


# --------------------------------------------------------------------------
# is_expert_param / get_tp_shard_dim
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "name,expected",
    [
        ("model.layers.0.mlp.experts.0.gate_proj.weight", True),
        ("model.layers.3.mlp.experts.17.down_proj.weight", True),
        ("model.layers.0.mlp.gate_proj.weight", False),
        ("model.layers.0.self_attn.q_proj.weight", False),
    ],
)
def test_is_expert_param(name, expected):
    assert is_expert_param(name) is expected


@pytest.mark.parametrize(
    "name,expected",
    [
        ("model.layers.0.mlp.gate_proj.weight", 0),  # FFN column-parallel
        ("model.layers.0.mlp.up_proj.weight", 0),  # FFN column-parallel
        ("model.layers.0.mlp.down_proj.weight", 1),  # FFN row-parallel
        ("model.layers.0.mlp.gate.weight", None),  # MoE router (misc)
        ("model.layers.0.mlp.experts.0.gate_proj.weight", None),  # EP, not TP
        ("model.layers.0.input_layernorm.weight", None),  # non-FFN (misc)
        ("model.layers.0.self_attn.q_proj.weight", None),  # attention -> misc
    ],
)
def test_get_tp_shard_dim(name, expected):
    assert get_tp_shard_dim(name) == expected


@pytest.mark.parametrize(
    "name,expected",
    [
        # conventional gate/up/down (dense + per-expert) -> bulk
        ("model.layers.0.mlp.gate_proj.weight", True),
        ("model.layers.0.mlp.up_proj.weight", True),
        ("model.layers.0.mlp.down_proj.weight", True),
        ("model.layers.0.mlp.experts.3.gate_proj.weight", True),
        ("model.language_model.layers.7.mlp.experts.3.up_proj.weight", True),
        ("model.layers.0.mlp.experts.3.up_proj.weight_scale_inv", False),
        # shared experts are FFN-named but fuse differently -> misc
        ("model.layers.0.mlp.shared_expert.gate_proj.weight", False),
        ("model.language_model.layers.1.mlp.shared_expert.down_proj.weight", False),
        # non-FFN params -> misc
        ("model.layers.0.self_attn.q_proj.weight", False),
        ("model.embed_tokens.weight", False),
        ("model.layers.0.mlp.gate.weight", False),  # MoE router
    ],
)
def test_is_nccl_reshard_param(name, expected):
    assert is_nccl_reshard_param(name) is expected


@pytest.mark.parametrize(
    "name,expected",
    [
        ("model.layers.0.mlp.gate_proj.weight", "model.layers.0"),
        (
            "model.language_model.layers.7.mlp.experts.3.up_proj.weight",
            "model.language_model.layers.7",
        ),
        ("backbone.layers.3.mlp.down_proj.weight", "backbone.layers.3"),
        ("layers.2.mlp.down_proj.weight", "layers.2"),
    ],
)
def test_extract_layer_name_handles_prefixes(name, expected):
    assert _extract_layer_name(name) == expected


# --------------------------------------------------------------------------
# get_placements
# --------------------------------------------------------------------------
def _shard_dim_at(placements, dim_map, axis):
    """Return the Shard.dim at the given dim_map axis, or None if Replicate."""
    p = placements[dim_map[axis]]
    return p.dim if isinstance(p, Shard) else None


def test_get_placements_tp_only_mesh():
    dm = {"tp": 0}
    # FFN column-parallel -> Shard(0)
    assert _shard_dim_at(get_placements("a.mlp.gate_proj.weight", dm, 2), dm, "tp") == 0
    # FFN row-parallel -> Shard(1)
    assert _shard_dim_at(get_placements("a.mlp.down_proj.weight", dm, 2), dm, "tp") == 1
    # non-FFN (attention) -> Replicate (takes the misc path, not bulk-sharded)
    assert all(
        isinstance(p, Replicate)
        for p in get_placements("a.self_attn.q_proj.weight", dm, 2)
    )
    # router gate -> Replicate
    assert all(
        isinstance(p, Replicate) for p in get_placements("a.mlp.gate.weight", dm, 2)
    )
    # 1-D param -> all Replicate regardless of rule
    assert all(
        isinstance(p, Replicate)
        for p in get_placements("a.mlp.gate_proj.weight", dm, 1)
    )


def test_get_placements_2d_mesh_shards_only_tp_axis():
    dm = {"dp": 0, "tp": 1}
    placements = get_placements("a.mlp.gate_proj.weight", dm, 2)
    assert len(placements) == 2
    assert isinstance(placements[dm["dp"]], Replicate)
    assert isinstance(placements[dm["tp"]], Shard) and placements[dm["tp"]].dim == 0


@pytest.mark.parametrize(
    "dim_map",
    [
        {"dp": 0, "cp": 1, "tp": 2},
        {"dp": 0, "ep": 1, "cp": 2},
        {"pp": 0, "cp": 1, "tp": 2},
    ],
)
def test_get_placements_replicates_context_parallel_axis(dim_map):
    placements = get_placements("a.mlp.gate_proj.weight", dim_map, 2)
    assert isinstance(placements[dim_map["cp"]], Replicate)


def test_get_placements_expert_ep_shards_expert_dim0():
    # Grouped expert param [E, inter, hidden]; EP shards the leading expert dim.
    dm = {"dp": 0, "ep": 1}
    placements = get_placements("a.mlp.experts.gate_proj.weight", dm, 3)
    assert _shard_dim_at(placements, dm, "ep") == 0


def test_get_placements_expert_tp_shifts_by_one():
    # No EP axis: experts fall back to TP with the shard dim shifted +1 for the
    # prepended expert dim. gate_proj (col, dim0) -> Shard(1); down_proj (row,
    # dim1) -> Shard(2).
    dm = {"tp": 0}
    assert (
        _shard_dim_at(get_placements("a.mlp.experts.gate_proj.weight", dm, 3), dm, "tp")
        == 1
    )
    assert (
        _shard_dim_at(get_placements("a.mlp.experts.down_proj.weight", dm, 3), dm, "tp")
        == 2
    )


def test_get_placements_expert_ep_and_etp_shard_distinct_axes():
    # Megatron generation activates EP and expert-TP in the SAME mesh (the layout
    # build_mesh_info emits for etp>1, ep>1). EP must own the expert dim and ETP
    # the shifted projection dim; asserting per-axis rather than on the set of
    # shard dims is what catches the two being swapped.
    dm = {"ep": 0, "tp": 1}
    gate = get_placements("a.mlp.experts.gate_proj.weight", dm, 3)
    down = get_placements("a.mlp.experts.down_proj.weight", dm, 3)
    assert _shard_dim_at(gate, dm, "ep") == 0
    assert _shard_dim_at(gate, dm, "tp") == 1
    assert _shard_dim_at(down, dm, "ep") == 0
    assert _shard_dim_at(down, dm, "tp") == 2
    # The router gate is not an expert param: it stays replicated on both axes.
    assert all(
        isinstance(p, Replicate) for p in get_placements("a.mlp.gate.weight", dm, 2)
    )


# --------------------------------------------------------------------------
# group_expert_params_in_metadata
# --------------------------------------------------------------------------
def _moe_metadata(num_experts=2, inter=1536, hidden=4096):
    md = {}
    for e in range(num_experts):
        p = f"model.layers.0.mlp.experts.{e}"
        md[f"{p}.gate_proj.weight"] = {
            "shape": [inter, hidden],
            "dtype": "torch.bfloat16",
        }
        md[f"{p}.up_proj.weight"] = {
            "shape": [inter, hidden],
            "dtype": "torch.bfloat16",
        }
        md[f"{p}.down_proj.weight"] = {
            "shape": [hidden, inter],
            "dtype": "torch.bfloat16",
        }
    md["model.layers.0.self_attn.q_proj.weight"] = {
        "shape": [hidden, hidden],
        "dtype": "torch.bfloat16",
    }
    return md


def test_group_expert_params_collapses_to_grouped_hf_entries():
    md = _moe_metadata(num_experts=2, inter=1536, hidden=4096)
    grouped = group_expert_params_in_metadata(md)

    base = "model.layers.0.mlp.experts"
    assert grouped[f"{base}.gate_proj.weight"]["shape"] == [2, 1536, 4096]
    assert grouped[f"{base}.gate_proj.weight"]["grouped_expert_proj"] == "gate_proj"
    assert grouped[f"{base}.up_proj.weight"]["shape"] == [2, 1536, 4096]
    assert grouped[f"{base}.down_proj.weight"]["shape"] == [2, 4096, 1536]
    assert grouped[f"{base}.down_proj.weight"]["grouped_expert_proj"] == "down_proj"

    # Per-expert numeric-index entries are gone; non-expert passes through.
    assert not any(".experts.0." in k or ".experts.1." in k for k in grouped)
    assert "model.layers.0.self_attn.q_proj.weight" in grouped
    assert (
        "grouped_expert_proj" not in grouped["model.layers.0.self_attn.q_proj.weight"]
    )


def test_group_expert_params_canonicalizes_qwen35_grouped_slabs():
    base = "model.language_model.layers.0.mlp.experts"
    metadata = {
        f"{base}.gate_up_proj": {
            "shape": [256, 1024, 2048],
            "dtype": "torch.bfloat16",
        },
        f"{base}.down_proj": {
            "shape": [256, 2048, 512],
            "dtype": "torch.bfloat16",
        },
        "model.visual.proj.weight": {
            "shape": [2048, 2048],
            "dtype": "torch.bfloat16",
        },
    }

    grouped = group_expert_params_in_metadata(metadata)

    assert grouped[f"{base}.gate_proj.weight"] == {
        "shape": [256, 512, 2048],
        "dtype": "torch.bfloat16",
        "grouped_expert_proj": "gate_proj",
    }
    assert grouped[f"{base}.up_proj.weight"] == {
        "shape": [256, 512, 2048],
        "dtype": "torch.bfloat16",
        "grouped_expert_proj": "up_proj",
    }
    assert grouped[f"{base}.down_proj.weight"] == {
        "shape": [256, 2048, 512],
        "dtype": "torch.bfloat16",
        "grouped_expert_proj": "down_proj",
    }
    assert f"{base}.gate_up_proj" not in grouped
    assert f"{base}.down_proj" not in grouped
    assert grouped["model.visual.proj.weight"] == metadata["model.visual.proj.weight"]


def test_group_expert_params_no_experts_is_identity():
    md = {
        "model.layers.0.self_attn.q_proj.weight": {
            "shape": [8, 8],
            "dtype": "torch.bfloat16",
        }
    }
    assert group_expert_params_in_metadata(md) == md


# --------------------------------------------------------------------------
# build_nccl_reshard_refit_info
# --------------------------------------------------------------------------
def _dense_metadata(hidden=32, inter=64):
    # FFN-only: the bulk path carries just gate/up/down (everything else -> misc).
    return {
        "model.layers.0.mlp.gate_proj.weight": {
            "shape": [inter, hidden],
            "dtype": "torch.bfloat16",
        },
        "model.layers.0.mlp.up_proj.weight": {
            "shape": [inter, hidden],
            "dtype": "torch.bfloat16",
        },
        "model.layers.0.mlp.down_proj.weight": {
            "shape": [hidden, inter],
            "dtype": "torch.bfloat16",
        },
    }


def _find(info, name):
    for layer in info["layer_names"]:
        for p in info["per_layer_params"][layer]:
            if p["name"] == name:
                return p
    raise AssertionError(f"{name} not in refit_info")


def test_build_refit_info_top_level_and_param_fields():
    info = build_nccl_reshard_refit_info(
        _dense_metadata(),
        train_parallelism={"tp_size": 2, "ep_size": 1, "pp_size": 1},
        gen_parallelism={"tp_size": 4, "ep_size": 1, "pp_size": 1},
        train_world_size=2,
        gen_world_size=4,
    )
    assert set(info) >= {
        "layer_names",
        "per_layer_params",
        "train_world_size",
        "gen_world_size",
        "pp_size",
        "gen_tp_size",
    }
    assert info["train_world_size"] == 2
    assert info["gen_world_size"] == 4
    assert info["pp_size"] == 1
    assert info["gen_tp_size"] == 4

    # Every param carries the canonical fields; no pp_stage when pp_size == 1.
    for layer in info["layer_names"]:
        for p in info["per_layer_params"][layer]:
            assert {
                "name",
                "global_shape",
                "dtype",
                "src_mesh_info",
                "src_placements",
                "dst_mesh_info",
                "dst_placements",
            } <= set(p)
            assert "pp_stage" not in p
            assert isinstance(p["src_mesh_info"], MeshInfo)
            assert isinstance(p["dst_mesh_info"], MeshInfo)

    # gate_proj is column-parallel -> Shard(0) on both train (TP2) and gen (TP4).
    g = _find(info, "model.layers.0.mlp.gate_proj.weight")
    assert g["global_shape"] == (64, 32)
    assert any(isinstance(p, Shard) and p.dim == 0 for p in g["src_placements"])
    assert any(isinstance(p, Shard) and p.dim == 0 for p in g["dst_placements"])
    # down_proj is row-parallel -> Shard(1) on both sides.
    d = _find(info, "model.layers.0.mlp.down_proj.weight")
    assert any(isinstance(p, Shard) and p.dim == 1 for p in d["src_placements"])
    assert any(isinstance(p, Shard) and p.dim == 1 for p in d["dst_placements"])


def test_build_refit_info_sets_pp_stage_when_pp_gt_1():
    md = {
        "model.layers.0.mlp.gate_proj.weight": {
            "shape": [64, 32],
            "dtype": "torch.bfloat16",
        },
        "model.layers.0.mlp.down_proj.weight": {
            "shape": [32, 64],
            "dtype": "torch.bfloat16",
        },
        "model.layers.1.mlp.gate_proj.weight": {
            "shape": [64, 32],
            "dtype": "torch.bfloat16",
        },
        "model.layers.1.mlp.down_proj.weight": {
            "shape": [32, 64],
            "dtype": "torch.bfloat16",
        },
    }
    layer_to_pp_stage = {
        "model.layers.0": 0,
        "model.layers.1": 1,
    }
    info = build_nccl_reshard_refit_info(
        md,
        train_parallelism={"tp_size": 1, "ep_size": 1, "pp_size": 2},
        gen_parallelism={"tp_size": 2, "ep_size": 1, "pp_size": 1},
        train_world_size=2,
        gen_world_size=2,
        layer_to_pp_stage=layer_to_pp_stage,
    )
    assert info["pp_size"] == 2
    for layer in info["layer_names"]:
        for p in info["per_layer_params"][layer]:
            assert p["pp_stage"] == layer_to_pp_stage[layer]


def test_build_refit_info_rejects_train_world_not_divisible_by_pp():
    with pytest.raises(
        ValueError,
        match="train_world_size=14.*TP=1.*EP=1.*CP=2.*PP=3",
    ):
        build_nccl_reshard_refit_info(
            _dense_metadata(),
            train_parallelism={"tp_size": 1, "ep_size": 1, "cp_size": 2, "pp_size": 3},
            gen_parallelism={"tp_size": 1, "ep_size": 1, "cp_size": 1, "pp_size": 1},
            train_world_size=14,
            gen_world_size=1,
            layer_to_pp_stage={"model.layers.0": 0},
        )


def test_build_refit_info_groups_experts_and_tags_them():
    info = build_nccl_reshard_refit_info(
        _moe_metadata(num_experts=2),
        train_parallelism={"tp_size": 1, "ep_size": 2, "pp_size": 1},
        gen_parallelism={"tp_size": 2, "ep_size": 1, "pp_size": 1},
        train_world_size=2,
        gen_world_size=2,
    )
    gate = _find(info, "model.layers.0.mlp.experts.gate_proj.weight")
    assert gate["grouped_expert_proj"] == "gate_proj"
    assert gate["global_shape"][0] == 2  # grouped leading expert dim E=2
    # Train shards the expert dim (EP=2) -> Shard(0) somewhere in src placements.
    assert any(isinstance(p, Shard) and p.dim == 0 for p in gate["src_placements"])
    # No raw per-expert numeric entries survived grouping.
    assert not any(
        ".experts.0." in p["name"] or ".experts.1." in p["name"]
        for layer in info["layer_names"]
        for p in info["per_layer_params"][layer]
    )


def test_build_refit_info_replicates_train_context_parallelism():
    info = build_nccl_reshard_refit_info(
        {**_dense_metadata(), **_moe_metadata(num_experts=2)},
        train_parallelism={"tp_size": 2, "ep_size": 2, "cp_size": 2, "pp_size": 1},
        gen_parallelism={"tp_size": 2, "ep_size": 1, "cp_size": 1, "pp_size": 1},
        train_world_size=8,
        gen_world_size=2,
    )

    dense = _find(info, "model.layers.0.mlp.gate_proj.weight")
    expert = _find(info, "model.layers.0.mlp.experts.gate_proj.weight")
    # Non-expert mesh keeps the CP axis (dp, cp, tp) and replicates along it.
    assert tuple(dense["src_mesh_info"].mesh.shape) == (2, 2, 2)
    assert isinstance(dense["src_placements"][1], Replicate)
    # The expert mesh carries no CP axis: MCore's expert rank generator runs
    # with cp=1 and folds the CP ranks into the expert DP dim.  So the mesh is
    # (dp=4, ep=2) with EP innermost, and rank r owns expert coord r % 2 -
    # matching MCore's [0, 1, 0, 1, ...] expert layout.
    assert tuple(expert["src_mesh_info"].mesh.shape) == (4, 2)
    assert expert["src_mesh_info"].mesh.flatten().tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
    assert isinstance(expert["src_placements"][0], Replicate)
    assert expert["src_placements"][1] == Shard(0)


def test_build_refit_info_tp2_pp2_cp2_stage_mesh_keeps_both_cp_replicas():
    metadata = {
        **_dense_metadata(),
        "model.layers.1.mlp.gate_proj.weight": {
            "shape": [64, 32],
            "dtype": "torch.bfloat16",
        },
    }
    info = build_nccl_reshard_refit_info(
        metadata,
        train_parallelism={"tp_size": 2, "ep_size": 1, "cp_size": 2, "pp_size": 2},
        gen_parallelism={"tp_size": 2, "ep_size": 1, "cp_size": 1, "pp_size": 1},
        train_world_size=8,
        gen_world_size=2,
        layer_to_pp_stage={"model.layers.0": 0, "model.layers.1": 1},
    )

    assert info["pp_size"] == 2
    for layer_name in ("model.layers.0", "model.layers.1"):
        parameter = info["per_layer_params"][layer_name][0]
        assert tuple(parameter["src_mesh_info"].mesh.shape) == (2, 2)
        assert parameter["src_mesh_info"].mesh.flatten().tolist() == [0, 1, 2, 3]
        assert isinstance(parameter["src_placements"][0], Replicate)


@pytest.mark.parametrize(
    "gen_world_size,gen_tp_size,gen_ep_size,train_world_size",
    [(8, 1, 4, 8), (32, 2, 16, 16)],
)
def test_build_refit_info_places_native_dp_experts_across_instances(
    gen_world_size: int,
    gen_tp_size: int,
    gen_ep_size: int,
    train_world_size: int,
) -> None:
    info = build_nccl_reshard_refit_info(
        _moe_metadata(num_experts=16),
        train_parallelism={"tp_size": 1, "ep_size": 4, "pp_size": 1},
        gen_parallelism={
            "tp_size": gen_tp_size,
            "ep_size": gen_ep_size,
            "etp_size": 1,
            "pp_size": 1,
        },
        train_world_size=train_world_size,
        gen_world_size=gen_world_size,
    )
    expert = _find(info, "model.layers.0.mlp.experts.gate_proj.weight")

    assert tuple(expert["dst_mesh_info"].mesh.shape) == (
        gen_world_size // gen_ep_size,
        gen_ep_size,
    )
    assert expert["dst_mesh_info"].mesh.flatten().tolist() == list(
        range(train_world_size, train_world_size + gen_world_size)
    )
    assert isinstance(expert["dst_placements"][1], Shard)
    assert expert["dst_placements"][1].dim == 0


def test_build_refit_info_replicates_megatron_experts_when_etp_is_one():
    info = build_nccl_reshard_refit_info(
        _moe_metadata(num_experts=2),
        train_parallelism={"tp_size": 1, "ep_size": 2, "pp_size": 1},
        gen_parallelism={
            "tp_size": 2,
            "ep_size": 1,
            "etp_size": 1,
            "pp_size": 1,
        },
        train_world_size=2,
        gen_world_size=2,
    )

    gate = _find(info, "model.layers.0.mlp.experts.gate_proj.weight")
    assert all(isinstance(placement, Replicate) for placement in gate["dst_placements"])


def test_build_refit_info_shards_megatron_experts_across_ep_and_etp():
    info = build_nccl_reshard_refit_info(
        _moe_metadata(num_experts=2),
        train_parallelism={
            "tp_size": 1,
            "ep_size": 2,
            "etp_size": 2,
            "pp_size": 1,
        },
        gen_parallelism={
            "tp_size": 2,
            "ep_size": 2,
            "etp_size": 2,
            "pp_size": 1,
        },
        train_world_size=4,
        gen_world_size=4,
    )

    gate = _find(info, "model.layers.0.mlp.experts.gate_proj.weight")
    down = _find(info, "model.layers.0.mlp.experts.down_proj.weight")
    assert {
        placement.dim
        for placement in gate["src_placements"]
        if isinstance(placement, Shard)
    } == {0, 1}
    assert {
        placement.dim
        for placement in down["src_placements"]
        if isinstance(placement, Shard)
    } == {0, 2}
    assert any(
        isinstance(placement, Shard) and placement.dim == 0
        for placement in gate["dst_placements"]
    )
    assert any(
        isinstance(placement, Shard) and placement.dim == 1
        for placement in gate["dst_placements"]
    )
    assert any(
        isinstance(placement, Shard) and placement.dim == 0
        for placement in down["dst_placements"]
    )
    assert any(
        isinstance(placement, Shard) and placement.dim == 2
        for placement in down["dst_placements"]
    )


# --------------------------------------------------------------------------
# make_nccl_reshard_refit_info_wire_safe / restore_refit_info_placements
# --------------------------------------------------------------------------
def _contains_tensor(obj) -> bool:
    if isinstance(obj, torch.Tensor):
        return True
    if isinstance(obj, dict):
        return any(_contains_tensor(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_contains_tensor(v) for v in obj)
    if hasattr(obj, "__dict__"):  # e.g. MeshInfo wrapping its rank tensor
        return any(_contains_tensor(v) for v in vars(obj).values())
    return False


def _refit_info_for_wire() -> dict:
    return build_nccl_reshard_refit_info(
        _dense_metadata(),
        train_parallelism={"tp_size": 2, "ep_size": 1, "pp_size": 1},
        gen_parallelism={"tp_size": 4, "ep_size": 1, "pp_size": 1},
        train_world_size=2,
        gen_world_size=4,
    )


def test_wire_safe_refit_info_carries_no_tensors_and_pickles_plainly():
    # MeshInfo holds a rank tensor; a tensor pickled in a megatron-importing
    # process needs `import megatron` at unpickle time, so the wire form must
    # be tensor-free end to end (the invariant this function exists for).
    info = _refit_info_for_wire()
    assert _contains_tensor(info)

    wire = make_nccl_reshard_refit_info_wire_safe(info)

    assert not _contains_tensor(wire)
    # Placements are encoded exactly as restore expects: Shard -> {"dim": d},
    # Replicate -> {}.
    for params in wire["per_layer_params"].values():
        for p in params:
            assert isinstance(p["src_mesh_info"], dict)
            assert isinstance(p["dst_mesh_info"], dict)
            for placement in p["src_placements"] + p["dst_placements"]:
                assert isinstance(placement, dict)
    pickle.loads(pickle.dumps(wire))


def test_wire_safe_does_not_mutate_the_train_side_refit_info():
    info = _refit_info_for_wire()

    make_nccl_reshard_refit_info_wire_safe(info)

    for layer in info["layer_names"]:
        for p in info["per_layer_params"][layer]:
            assert isinstance(p["src_mesh_info"], MeshInfo)
            assert isinstance(p["dst_mesh_info"], MeshInfo)
            for placement in p["src_placements"] + p["dst_placements"]:
                assert isinstance(placement, (Shard, Replicate))


def test_wire_safe_then_restore_reproduces_placements_and_meshes():
    info = _refit_info_for_wire()

    wire = pickle.loads(pickle.dumps(make_nccl_reshard_refit_info_wire_safe(info)))
    restored = restore_refit_info_placements(wire)

    assert restored["layer_names"] == info["layer_names"]
    for layer in info["layer_names"]:
        original = {p["name"]: p for p in info["per_layer_params"][layer]}
        assert len(restored["per_layer_params"][layer]) == len(original)
        for p in restored["per_layer_params"][layer]:
            o = original[p["name"]]
            for key in ("src_mesh_info", "dst_mesh_info"):
                assert isinstance(p[key], MeshInfo)
                assert torch.equal(p[key].mesh, o[key].mesh)
            for key in ("src_placements", "dst_placements"):
                assert p[key] == o[key]


def test_wire_safe_pickle_is_independent_of_a_patched_storage_loader(monkeypatch):
    # megatron.core replaces torch.storage._load_from_bytes at import time; a
    # tensor pickled under the patch records the patcher's module path and
    # cannot be unpickled without it. Mimic the patch with a dummy module and
    # assert only the raw form references it — the invariant the wire-safe
    # conversion exists to guarantee.
    import io
    import sys
    import types

    dummy = types.ModuleType("dummy_unpickler_module")

    def _dummy_load_from_bytes(b):
        return torch.load(io.BytesIO(b), weights_only=True)

    _dummy_load_from_bytes.__module__ = "dummy_unpickler_module"
    _dummy_load_from_bytes.__qualname__ = "_dummy_load_from_bytes"
    dummy._dummy_load_from_bytes = _dummy_load_from_bytes
    monkeypatch.setitem(sys.modules, "dummy_unpickler_module", dummy)
    monkeypatch.setattr(torch.storage, "_load_from_bytes", _dummy_load_from_bytes)

    info = _refit_info_for_wire()
    wire = make_nccl_reshard_refit_info_wire_safe(info)

    assert b"dummy_unpickler_module" in pickle.dumps(info)
    assert b"dummy_unpickler_module" not in pickle.dumps(wire)


def _manifest(shape: tuple[int, ...]) -> list[tuple[str, str, tuple[int, ...], str]]:
    return [("misc", "draft.w", shape, "torch.float32")]


@pytest.mark.parametrize("ranks_agree", [True, False])
def test_manifest_rank_agreement_in_pytest_process(
    monkeypatch: pytest.MonkeyPatch, ranks_agree: bool
) -> None:
    group = object()
    ops: list[object] = []

    def all_reduce(tensor: torch.Tensor, *, op: object, group: object) -> None:
        assert group is expected_group
        assert tensor.dtype == torch.int64 and tensor.device.type == "cpu"
        ops.append(op)
        # A peer rank with a different manifest moves only the MAX result.
        if not ranks_agree and op == dist.ReduceOp.MAX:
            tensor[-1] += 1

    expected_group = group
    monkeypatch.setattr(dist, "get_backend", lambda _group: "gloo")
    monkeypatch.setattr(dist, "get_rank", lambda _group: 3)
    monkeypatch.setattr(dist, "all_reduce", all_reduce)

    if ranks_agree:
        assert_refit_weight_manifest_rank_agreement(_manifest((2,)), group=group)
    else:
        with pytest.raises(
            ValueError,
            match=r"differs across ranks: rank=3, entries=1, digest=[0-9a-f]{16}",
        ):
            assert_refit_weight_manifest_rank_agreement(_manifest((2,)), group=group)
    assert ops == [dist.ReduceOp.MIN, dist.ReduceOp.MAX]


def _run_manifest_rank_agreement(rank: int, world_size: int) -> None:
    assert world_size == 2
    group = dist.new_group([0, 1], backend="gloo")
    assert_refit_weight_manifest_rank_agreement(_manifest((2, 3)), group=group)
    with pytest.raises(ValueError, match="differs across ranks"):
        assert_refit_weight_manifest_rank_agreement(
            _manifest((2, 3 + rank)), group=group
        )


def test_manifest_rank_agreement_two_ranks(distributed_test_runner) -> None:
    distributed_test_runner(_run_manifest_rank_agreement, world_size=2, backend="gloo")
