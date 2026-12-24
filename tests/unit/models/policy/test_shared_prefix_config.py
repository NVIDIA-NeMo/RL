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
"""Policy-level config wiring, validation guards, and token scatter for shared prefixes."""

from typing import Any

import pytest
import torch

from nemo_rl.algorithms.loss import ClippedPGLossConfig
from nemo_rl.algorithms.single_controller_utils.config import (
    MasterConfig,
    TokenCaptureConfig,
)
from nemo_rl.data_plane.worker_mixin import _scatter_token_rows
from nemo_rl.models.policy.shared_prefix import validate_shared_prefix_config
from tests.unit.models.policy.test_policy_validation import (
    construct_policy_with_mocks,
    create_megatron_config,
)


def _packing_policy_config(
    *,
    share_prefixes: bool = True,
    megatron_cfg: dict[str, Any] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    config = create_megatron_config("test-model", tp=1)
    if megatron_cfg:
        config["megatron_cfg"].update(megatron_cfg)
    config["dynamic_batching"]["enabled"] = False
    config["make_sequence_length_divisible_by"] = 1
    config["sequence_packing"] = {
        "enabled": True,
        "algorithm": "modified_first_fit_decreasing",
        "train_mb_tokens": 256,
        "logprob_mb_tokens": 256,
        "share_prefixes": share_prefixes,
        **extra,
    }
    return config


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
    policy = construct_policy_with_mocks(
        _packing_policy_config(share_prefixes=share_prefixes, megatron_cfg=megatron_cfg)
    )
    assert policy.sequence_packing_args.get("shared_prefix_halo") == halo


@pytest.mark.parametrize("max_depth", [None, 8])
def test_policy_passes_the_max_depth_with_the_option(max_depth: int | None) -> None:
    extra = {"share_prefixes_max_depth": max_depth} if max_depth is not None else {}
    policy = construct_policy_with_mocks(_packing_policy_config(**extra))
    assert policy.sequence_packing_args["shared_prefix_max_depth"] == (max_depth or 1)


@pytest.mark.parametrize(
    "sp_overrides, match",
    [
        ({}, None),
        ({"share_prefixes_max_depth": 1}, None),
        ({"share_prefixes_max_depth": 8, "share_prefixes_max_reads": 1 << 20}, None),
        (
            {"share_prefixes_max_depth": 8},
            "requires policy.sequence_packing.share_prefixes_max_reads",
        ),
        ({"share_prefixes_max_depth": 0}, "an integer of at least 1"),
        ({"pair_grouping_key": "pair_index"}, "pair_grouping_key"),
        ({"share_prefixes_max_depth": True}, "max_depth"),
        ({"share_prefixes_min_saving": 1.0}, "min_saving"),
        ({"share_prefixes_min_saving": -0.1}, "min_saving"),
        ({"share_prefixes_max_reads": 128}, "max_reads"),
        ({"logprob_mb_tokens": 512, "share_prefixes_max_reads": 256}, "max_reads"),
    ],
)
def test_validate_shared_prefix_config_guards(
    sp_overrides: dict[str, Any], match: str | None
) -> None:
    cfg = MasterConfig.model_construct(
        policy={
            "sequence_packing": {
                "enabled": True,
                "train_mb_tokens": 256,
                "logprob_mb_tokens": 256,
                "share_prefixes": True,
                **sp_overrides,
            },
            "megatron_cfg": {
                "enabled": True,
                "pipeline_model_parallel_size": 1,
                "moe_router_load_balancing_type": "aux_loss",
                "moe_token_dispatcher_type": "alltoall",
            },
        },
        value=None,
        token_capture=TokenCaptureConfig.model_construct(enabled=True),
        loss_fn=ClippedPGLossConfig(),
    )
    if match is None:
        validate_shared_prefix_config(cfg)
    else:
        with pytest.raises(ValueError, match=match):
            validate_shared_prefix_config(cfg)


def test_scatter_token_rows_unshifts_dependent_rows() -> None:
    rows = [
        torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]),
        torch.tensor([10.0, 20.0]),
    ]
    out = _scatter_token_rows(
        rows,
        torch.tensor([1, 0]),
        seq_shape=(2, 6),
        name="curr_logprobs",
        shifts=torch.tensor([0, 3]),
    )
    assert out[1].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert out[0].tolist() == [0.0, 0.0, 0.0, 0.0, 10.0, 20.0]
