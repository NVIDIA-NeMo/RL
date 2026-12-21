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

"""Check that vLLM's own RADIO loader maps every name NeMo RL refits.

NeMo RL used to patch vLLM's RADIO loader so it accepted transformers-native
names. vLLM 0.35 maps them itself through ``RadioModel.hf_to_vllm_mapper``, so
the patch is gone. These tests fail if a later vLLM stops mapping a name the
Automodel policy sends at refit, which would otherwise drop the vision weights
without an error.
"""

import pytest

pytestmark = pytest.mark.vllm


@pytest.fixture(scope="module")
def mapper():
    from vllm.model_executor.models.radio import RadioModel

    return RadioModel.hf_to_vllm_mapper


@pytest.mark.parametrize(
    ("checkpoint_name", "vllm_name", "shard_id"),
    [
        # Automodel main: transformers-native names.
        (
            "encoder.layer.0.attention.attention.query.weight",
            "encoder.layer.0.attention.qkv.weight",
            "q",
        ),
        (
            "encoder.layer.0.attention.attention.key.weight",
            "encoder.layer.0.attention.qkv.weight",
            "k",
        ),
        (
            "encoder.layer.0.attention.attention.value.weight",
            "encoder.layer.0.attention.qkv.weight",
            "v",
        ),
        (
            "encoder.layer.0.attention.output.dense.weight",
            "encoder.layer.0.attention.proj.weight",
            None,
        ),
        (
            "encoder.layer.0.layer_scale1.lambda1",
            "encoder.layer.0.layer_scale1.lambda1",
            None,
        ),
        (
            "embeddings.patch_projection.weight",
            "embeddings.patch_projection.weight",
            None,
        ),
        # Automodel r0.6.0: native suffixes under the legacy block prefix.
        (
            "radio_model.model.blocks.0.attention.attention.query.weight",
            "encoder.layer.0.attention.qkv.weight",
            "q",
        ),
        (
            "radio_model.model.blocks.0.attn.proj.weight",
            "encoder.layer.0.attention.proj.weight",
            None,
        ),
        (
            "radio_model.model.blocks.0.layer_scale2.lambda1",
            "encoder.layer.0.layer_scale2.lambda1",
            None,
        ),
        # Legacy remote-code names.
        (
            "radio_model.model.blocks.0.attn.qkv.weight",
            "encoder.layer.0.attention.qkv.weight",
            None,
        ),
        (
            "radio_model.model.blocks.0.ls1",
            "encoder.layer.0.layer_scale1.lambda1",
            None,
        ),
        (
            "radio_model.model.patch_generator.pos_embed",
            "embeddings.position_embedding",
            None,
        ),
    ],
)
def test_vllm_radio_mapper_maps_refit_names(
    mapper, checkpoint_name, vllm_name, shard_id
):
    assert mapper._map_name_with_shard(checkpoint_name) == (vllm_name, shard_id)


@pytest.mark.parametrize(
    "checkpoint_name", ["radio_model.input_conditioner.norm_mean", "summary_idxs"]
)
def test_vllm_radio_mapper_drops_processor_only_names(mapper, checkpoint_name):
    assert mapper._map_name_with_shard(checkpoint_name) is None
