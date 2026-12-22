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

from nemo_rl.algorithms.grpo import MasterConfig
from nemo_rl.config import EntryPoint
from nemo_rl.config.validation.unsupported_checks.policy import check_policy
from nemo_rl.models.policy.draft_config import DSparkDraftConfig, Eagle3DraftConfig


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
            "sequence_parallel": False,
            "pipeline_model_parallel_size": pipeline_model_parallel_size,
            "use_fused_linear_logprobs": use_fused_linear_logprobs,
        },
        "automodel_cfg": {"enabled": False},
        "draft": Eagle3DraftConfig(enabled=True, ttt_steps=1),
        "sequence_packing": {"enabled": sequence_packing_enabled},
    }


def _check_draft_policy(policy):
    config = MasterConfig.model_construct(policy=policy)
    check_policy(config, entrypoint=EntryPoint.GRPO)


def test_draft_with_packing_and_pipeline_parallelism_is_rejected():
    """Packed draft training must reject PP>1: the re-embed of the shifted
    token ids needs the model embedding, which MCore constructs only on the
    first pipeline stage while the draft runs on the last."""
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


@pytest.mark.parametrize("packing, sp", [(True, False), (False, True)])
def test_ttt_requires_unpacked_full_sequences(packing: bool, sp: bool) -> None:
    policy = _draft_config(sequence_packing_enabled=packing)
    policy["megatron_cfg"]["sequence_parallel"] = sp
    _check_draft_policy(policy)
    policy["draft"] = Eagle3DraftConfig(enabled=True, ttt_steps=2)
    with pytest.raises(ValueError, match="ttt_steps"):
        _check_draft_policy(policy)


@pytest.mark.parametrize(
    "entrypoint", [EntryPoint.SINGLE_CONTROLLER, EntryPoint.SFT_V2]
)
def test_split_training_requires_single_pass(entrypoint):
    policy = _draft_config(sequence_packing_enabled=False)
    policy["draft"] = Eagle3DraftConfig(enabled=True)
    config = MasterConfig.model_construct(policy=policy)
    with pytest.raises(ValueError, match="ttt_steps=1"):
        check_policy(config, entrypoint=entrypoint)
    config.policy["draft"] = Eagle3DraftConfig(enabled=True, ttt_steps=1)
    check_policy(config, entrypoint=entrypoint)
