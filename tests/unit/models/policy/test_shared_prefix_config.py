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
"""Policy-level sequence packing config wiring for shared prefixes."""

from typing import Any

import pytest

from tests.unit.models.policy.test_policy_validation import (
    construct_policy_with_mocks,
    create_megatron_config,
)


@pytest.mark.parametrize(
    "share_prefixes, megatron_cfg, halo",
    [
        (False, {"mtp_num_layers": 2}, None),
        (True, {}, 1),
        (True, {"mtp_num_layers": None}, 1),
        (True, {"mtp_num_layers": 2}, 3),
    ],
    ids=["option_off", "no_mtp_key", "mtp_null", "mtp_depth_2"],
)
def test_policy_passes_a_halo_of_mtp_depth_plus_one_with_the_option(
    share_prefixes: bool, megatron_cfg: dict[str, Any], halo: int | None
) -> None:
    config = create_megatron_config("test-model", tp=1)
    config["megatron_cfg"].update(megatron_cfg)
    config["dynamic_batching"]["enabled"] = False
    config["make_sequence_length_divisible_by"] = 1
    config["sequence_packing"] = {
        "enabled": True,
        "algorithm": "modified_first_fit_decreasing",
        "train_mb_tokens": 256,
        "logprob_mb_tokens": 256,
        "share_prefixes": share_prefixes,
    }

    policy = construct_policy_with_mocks(config)

    assert policy.sequence_packing_args.get("shared_prefix_halo") == halo


@pytest.mark.parametrize("max_depth", [None, 8])
def test_policy_passes_the_max_depth_with_the_option(max_depth: int | None) -> None:
    config = create_megatron_config("test-model", tp=1)
    config["dynamic_batching"]["enabled"] = False
    config["make_sequence_length_divisible_by"] = 1
    config["sequence_packing"] = {
        "enabled": True,
        "algorithm": "modified_first_fit_decreasing",
        "train_mb_tokens": 256,
        "logprob_mb_tokens": 256,
        "share_prefixes": True,
    }
    if max_depth is not None:
        config["sequence_packing"]["share_prefixes_max_depth"] = max_depth

    policy = construct_policy_with_mocks(config)

    assert policy.sequence_packing_args["shared_prefix_max_depth"] == (max_depth or 1)
