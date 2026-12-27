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

import pytest

from nemo_rl.config import EntryPoint
from nemo_rl.config.validation.incompatible_checks.policy import (
    check_policy as check_policy_compatibility,
)
from nemo_rl.config.validation.unsupported_checks.cross_section import (
    check_cross_section,
)
from nemo_rl.config.validation.unsupported_checks.policy import check_policy
from nemo_rl.models.policy.draft_config import (
    DraftOptimizerConfig,
    DSparkDraftConfig,
    Eagle3DraftConfig,
    MegatronDFlashDraftConfig,
    MegatronDSparkDraftConfig,
)
from tests.unit.models.generation.config_validation import (
    GenerationTestConfig,
    check_generation,
)


def _draft_config(
    context_parallel_size=1,
    pipeline_model_parallel_size=1,
    sequence_packing_enabled=True,
    use_fused_linear_logprobs=False,
):
    return {
        "megatron_cfg": {
            "enabled": True,
            "context_parallel_size": context_parallel_size,
            "pipeline_model_parallel_size": pipeline_model_parallel_size,
            "use_fused_linear_logprobs": use_fused_linear_logprobs,
        },
        "automodel_cfg": {"enabled": False},
        "draft": Eagle3DraftConfig(enabled=True),
        "sequence_packing": {"enabled": sequence_packing_enabled},
    }


def _check_draft_policy(policy):
    config = GenerationTestConfig(policy=policy)
    check_policy(config, entrypoint=EntryPoint.GRPO)


def test_draft_with_packing_and_pipeline_parallelism_is_rejected():
    """Packed draft training requires the target captures and draft on one stage."""
    with pytest.raises(ValueError, match="pipeline parallelism"):
        _check_draft_policy(_draft_config(pipeline_model_parallel_size=2))


def test_draft_without_packing_allows_pipeline_parallelism():
    config = _draft_config(
        pipeline_model_parallel_size=2, sequence_packing_enabled=False
    )
    _check_draft_policy(config)


@pytest.mark.parametrize("sequence_packing_enabled", [True, False])
def test_draft_with_fused_linear_logprobs_is_rejected(sequence_packing_enabled):
    """Draft training must reject use_fused_linear_logprobs in both layouts:
    the fused path never materializes the teacher's full next-token logits."""
    with pytest.raises(ValueError, match="use_fused_linear_logprobs"):
        _check_draft_policy(
            _draft_config(
                sequence_packing_enabled=sequence_packing_enabled,
                use_fused_linear_logprobs=True,
            )
        )


def test_automodel_dspark_draft_config_passes_backend_guards():
    policy = {
        "megatron_cfg": {"enabled": False},
        "automodel_cfg": {
            "enabled": True,
            "context_parallel_size": 1,
            "cpu_offload": False,
        },
        "draft": DSparkDraftConfig(
            enabled=True, model_name="deepseek-ai/dspark_qwen3_8b_block7"
        ),
        "sequence_packing": {"enabled": False},
    }
    _check_draft_policy(policy)


@pytest.fixture(params=["dflash", "dspark"])
def block_draft(
    request: pytest.FixtureRequest,
) -> MegatronDFlashDraftConfig | MegatronDSparkDraftConfig:
    if request.param == "dflash":
        return MegatronDFlashDraftConfig(
            enabled=True,
            gamma=5,
            anchors_per_sample=2,
            mask_token_id=151669,
            target_hidden_state_layer_ids=[1, 9],
        )
    return MegatronDSparkDraftConfig(
        enabled=True,
        block_size=7,
        anchors_per_sample=2,
        mask_token_id=151669,
        target_hidden_state_layer_ids=[1, 9],
    )


@pytest.mark.parametrize("entrypoint", [EntryPoint.SFT, EntryPoint.PPO])
def test_block_draft_requires_sample_ids_even_at_cp1(
    block_draft: MegatronDFlashDraftConfig | MegatronDSparkDraftConfig,
    entrypoint: EntryPoint,
) -> None:
    policy = _draft_config()
    policy["draft"] = block_draft
    with pytest.raises(ValueError, match="sample IDs"):
        check_policy(GenerationTestConfig(policy=policy), entrypoint=entrypoint)


@pytest.mark.parametrize(
    ("method", "tokens"),
    [
        (None, None),
        ("eagle3", 3),
        ("matching", 0),
        ("matching", -1),
        ("matching", None),
    ],
)
def test_block_draft_requires_active_matching_vllm_speculation(
    block_draft: MegatronDFlashDraftConfig | MegatronDSparkDraftConfig,
    method: str | None,
    tokens: int | None,
) -> None:
    generation = {"backend": "vllm", "vllm_cfg": {}, "vllm_kwargs": {}}
    if method is not None:
        generation["vllm_kwargs"]["speculative_config"] = {
            "method": block_draft.speculator_type if method == "matching" else method,
            "num_speculative_tokens": tokens,
        }
    with pytest.raises(ValueError, match="speculative_config"):
        check_generation(generation, draft=block_draft, megatron_cfg={"enabled": True})


@pytest.mark.parametrize(
    "key", ["decode_context_parallel_size", "prefill_context_parallel_size"]
)
def test_block_draft_keeps_vllm_at_cp1_during_packed_cp_training(
    block_draft: MegatronDFlashDraftConfig | MegatronDSparkDraftConfig,
    key: str,
) -> None:
    policy = _draft_config(context_parallel_size=2)
    policy["draft"] = block_draft
    generation = {
        "backend": "vllm",
        "vllm_cfg": {},
        "vllm_kwargs": {
            "speculative_config": {
                "method": block_draft.speculator_type,
                "num_speculative_tokens": 3,
            },
            key: 1,
        },
    }
    check_generation(generation, **policy)
    generation["vllm_kwargs"][key] = 2
    with pytest.raises(ValueError, match=key):
        check_generation(generation, **policy)


def test_block_draft_rejects_vllm_pipeline_parallelism(
    block_draft: MegatronDFlashDraftConfig | MegatronDSparkDraftConfig,
) -> None:
    generation = {
        "backend": "vllm",
        "vllm_cfg": {"pipeline_parallel_size": 2, "async_engine": True},
        "vllm_kwargs": {
            "speculative_config": {
                "method": block_draft.speculator_type,
                "num_speculative_tokens": 3,
            }
        },
    }
    with pytest.raises(ValueError, match="pipeline_parallel_size"):
        check_generation(generation, draft=block_draft, megatron_cfg={"enabled": True})


def test_block_draft_rejects_sglang_online_refit(
    block_draft: MegatronDFlashDraftConfig | MegatronDSparkDraftConfig,
) -> None:
    policy = _draft_config()
    policy["generation"] = {"backend": "sglang"}
    policy["draft"] = block_draft
    with pytest.raises(ValueError, match="backend=sglang"):
        check_cross_section(
            GenerationTestConfig(policy=policy), entrypoint=EntryPoint.GRPO
        )
    policy["draft"] = block_draft.model_copy(update={"enabled": False})
    check_cross_section(GenerationTestConfig(policy=policy), entrypoint=EntryPoint.GRPO)


def test_block_draft_rejects_min_lr_above_learning_rate(
    block_draft: MegatronDFlashDraftConfig | MegatronDSparkDraftConfig,
) -> None:
    draft = block_draft.model_copy(
        update={"optimizer": DraftOptimizerConfig(lr=1e-5, min_lr=2e-5)}
    )
    config = GenerationTestConfig(
        policy={"megatron_cfg": {"enabled": True}, "draft": draft}
    )
    with pytest.raises(ValueError, match="draft.optimizer.min_lr must not exceed lr"):
        check_policy_compatibility(config, entrypoint=EntryPoint.GRPO)


def test_packed_block_draft_requires_split_training(
    block_draft: MegatronDFlashDraftConfig | MegatronDSparkDraftConfig,
) -> None:
    policy = _draft_config(context_parallel_size=2)
    policy["megatron_cfg"]["sequence_parallel"] = True
    policy["draft"] = block_draft
    config = GenerationTestConfig(policy=policy)

    check_policy(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    with pytest.raises(ValueError, match="SingleController"):
        check_policy(config, entrypoint=EntryPoint.GRPO)
    config.policy["sequence_packing"]["enabled"] = False
    with pytest.raises(ValueError, match="packing"):
        check_policy(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_megatron_draft_rejects_automodel(
    block_draft: MegatronDFlashDraftConfig | MegatronDSparkDraftConfig,
) -> None:
    policy = _draft_config(sequence_packing_enabled=False)
    policy["megatron_cfg"] = {"enabled": False}
    policy["automodel_cfg"] = {
        "enabled": True,
        "context_parallel_size": 1,
        "cpu_offload": False,
    }
    policy["draft"] = block_draft
    with pytest.raises(ValueError, match="target_hidden_state_layer_ids"):
        _check_draft_policy(policy)


def test_automodel_draft_rejects_megatron() -> None:
    policy = _draft_config()
    policy["draft"] = DSparkDraftConfig(enabled=True, model_name="test/draft")
    with pytest.raises(ValueError, match="Automodel"):
        _check_draft_policy(policy)


def test_eagle3_rejects_sequence_parallel_shards() -> None:
    policy = _draft_config()
    policy["megatron_cfg"]["sequence_parallel"] = True
    with pytest.raises(ValueError, match="sequence parallelism"):
        _check_draft_policy(policy)
