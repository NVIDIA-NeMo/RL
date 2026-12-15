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

from unittest.mock import MagicMock

import pytest

from nemo_rl.models.policy.lm_policy import Policy


def _draft_config(
    context_parallel_size=1,
    pipeline_model_parallel_size=1,
    sequence_packing_enabled=True,
    use_fused_linear_logprobs=False,
    sequence_parallel=False,
):
    return {
        "megatron_cfg": {
            "enabled": True,
            "context_parallel_size": context_parallel_size,
            "pipeline_model_parallel_size": pipeline_model_parallel_size,
            "use_fused_linear_logprobs": use_fused_linear_logprobs,
            "sequence_parallel": sequence_parallel,
        },
        "automodel_cfg": {"enabled": False},
        "draft": {"enabled": True, "speculator_type": "eagle3"},
        "sequence_packing": {"enabled": sequence_packing_enabled},
    }


def _init_policy(config):
    return Policy(
        cluster=MagicMock(),
        config=config,
        tokenizer=MagicMock(),
    )


def test_draft_with_context_parallelism_is_rejected():
    """Online draft training must reject CP>1 at setup."""
    with pytest.raises(ValueError, match="context parallelism"):
        _init_policy(_draft_config(context_parallel_size=2))


@pytest.mark.parametrize("sequence_packing_enabled", [True, False])
def test_draft_with_target_sequence_parallelism_is_rejected(sequence_packing_enabled):
    """EAGLE-3 shifts its captured target states as whole sequences, so it
    must reject target SP in both layouts."""
    with pytest.raises(ValueError, match="target sequence parallelism"):
        _init_policy(
            _draft_config(
                sequence_packing_enabled=sequence_packing_enabled,
                sequence_parallel=True,
            )
        )


def test_draft_with_packing_and_pipeline_parallelism_is_rejected():
    """Packed EAGLE-3 training is not validated at PP>1 yet."""
    with pytest.raises(ValueError, match="pipeline parallelism"):
        _init_policy(_draft_config(pipeline_model_parallel_size=2))


def test_draft_without_packing_allows_pipeline_parallelism_past_guard():
    """PP>1 without packing must not trip the packed-PP guard (it fails later
    on unrelated config plumbing, not with the guard's ValueError)."""
    config = _draft_config(
        pipeline_model_parallel_size=2, sequence_packing_enabled=False
    )
    try:
        _init_policy(config)
    except ValueError as e:
        assert "pipeline parallelism" not in str(e)
    except Exception:
        # Reaching config plumbing beyond the draft guards is sufficient.
        pass


@pytest.mark.parametrize("sequence_packing_enabled", [True, False])
def test_draft_with_fused_linear_logprobs_is_rejected(sequence_packing_enabled):
    """Draft training must reject use_fused_linear_logprobs in both layouts:
    the fused path never materializes the teacher's full next-token logits."""
    with pytest.raises(ValueError, match="use_fused_linear_logprobs"):
        _init_policy(
            _draft_config(
                sequence_packing_enabled=sequence_packing_enabled,
                use_fused_linear_logprobs=True,
            )
        )


def _automodel_dspark_config():
    return {
        "megatron_cfg": {"enabled": False},
        "automodel_cfg": {"enabled": True},
        "draft": {
            "enabled": True,
            "speculator_type": "dspark",
            "model_name": "deepseek-ai/dspark_qwen3_8b_block7",
        },
        "sequence_packing": {"enabled": False},
    }


def test_automodel_dspark_draft_config_passes_backend_guards():
    """dspark on the Automodel backend must clear the
    "requires the Automodel backend" guard in lm_policy.py -- every other test
    in this file only covers the Megatron backend, so a regression like
    automodel_enabled silently keying off a removed/renamed config field
    (which made this guard reject every valid Automodel draft config) would
    not have been caught here."""
    try:
        _init_policy(_automodel_dspark_config())
    except ValueError as e:
        assert "requires the Automodel backend" not in str(e)
    except Exception:
        # Reaching config plumbing beyond the draft guards is sufficient.
        pass


@pytest.mark.parametrize("speculator_type", ["dflash", "dspark", "lilicorr"])
def test_megatron_block_draft_on_automodel_is_rejected(speculator_type):
    """target_hidden_state_layer_ids (or lilicorr) selects the Megatron provider,
    which must not reach the Automodel backend."""
    config = _automodel_dspark_config()
    if speculator_type == "lilicorr":
        config["draft"] = {
            "enabled": True,
            "speculator_type": "lilicorr",
            "model_name": "test/lilicorr",
        }
    else:
        config["draft"] = {
            "enabled": True,
            "speculator_type": speculator_type,
            "anchors_per_sample": 2,
            "mask_token_id": 1,
            "target_hidden_state_layer_ids": [1, 3],
            **({"gamma": 5} if speculator_type == "dflash" else {"block_size": 6}),
        }
    with pytest.raises(ValueError, match="selects the Megatron draft provider"):
        _init_policy(config)


@pytest.mark.parametrize("speculator_type", ["dflash", "dspark"])
def test_automodel_block_draft_on_megatron_is_rejected(speculator_type):
    """A block draft without target taps selects the Automodel provider."""
    config = _draft_config(sequence_packing_enabled=False)
    config["draft"] = {
        "enabled": True,
        "speculator_type": speculator_type,
        "model_name": "test/draft",
    }
    with pytest.raises(ValueError, match="requires the Automodel backend"):
        _init_policy(config)


def test_draft_with_nccl_reshard_refit_is_rejected():
    """Draft weights are not refit over nccl_reshard; setup must say so."""
    config = _draft_config()
    config["generation"] = {"backend": "vllm", "refit_transport": "nccl_reshard"}
    with pytest.raises(ValueError, match="refit_transport='nccl_reshard'"):
        _init_policy(config)
