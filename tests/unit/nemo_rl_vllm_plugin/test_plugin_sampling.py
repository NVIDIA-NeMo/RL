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
"""EOS ids from generation_config.json join the stop set the scheduler checks."""

import inspect

import pytest
from nemo_rl_vllm_plugin import sampling
from nemo_rl_vllm_plugin.patching import ORIGINAL_ATTR
from nemo_rl_vllm_plugin.versions import implementation

pytestmark = pytest.mark.vllm


@pytest.fixture
def sampling_params(monkeypatch):
    """vLLM's SamplingParams with its own update_from_generation_config, restored after."""
    from vllm.sampling_params import SamplingParams

    current = SamplingParams.update_from_generation_config
    monkeypatch.setattr(
        SamplingParams,
        "update_from_generation_config",
        getattr(current, ORIGINAL_ATTR, current),
    )
    if implementation(sampling.CHANGES[0]) is None:
        pytest.skip("this vLLM checks stop_token_ids itself")
    return SamplingParams


def test_wraps_update_from_generation_config_once(sampling_params):
    original = sampling_params.update_from_generation_config
    assert list(inspect.signature(original).parameters)[:3] == [
        "self",
        "generation_config",
        "eos_token_id",
    ]
    implementation(sampling.CHANGES[0])()
    wrapper = sampling_params.update_from_generation_config
    assert getattr(wrapper, ORIGINAL_ATTR) is original
    implementation(sampling.CHANGES[0])()
    assert sampling_params.update_from_generation_config is wrapper


def test_generation_config_eos_joins_the_stop_set(sampling_params):
    """An EOS id only in generation_config.json must stop generation (vLLM #69815)."""
    params = sampling_params(max_tokens=4, stop_token_ids=[3])
    params.update_from_generation_config({"eos_token_id": [7, 9]}, None)
    assert params.stop_token_ids_set == {3}, (
        "vLLM now refreshes the stop set itself: map this version to None in "
        "nemo_rl_vllm_plugin.sampling and delete the fix if no range needs it."
    )

    sampling.refresh_stop_set_from_generation_config()
    params = sampling_params(max_tokens=4, stop_token_ids=[3])
    params.update_from_generation_config({"eos_token_id": [7, 9]}, None)
    assert params.stop_token_ids_set == {3, 7, 9}
