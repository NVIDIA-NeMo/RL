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
"""Driver-side packing must not require the optional Megatron backend.

The driver packs rows for every backend, with and without shared prefixes, and
checks the ``share_prefixes`` config before any worker starts. This module
deliberately has no Megatron import and no ``mcore`` marker, so it runs in the
default lane where the guarantee matters.
"""

import subprocess
import sys
from pathlib import Path


def test_driver_packing_does_not_import_megatron() -> None:
    repo = Path(__file__).resolve().parents[4]
    code = """
import importlib.abc
import sys
sys.path.insert(0, sys.argv[1])
class NoMegatron(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "megatron" or fullname.startswith("megatron."):
            raise AssertionError("Driver-side packing unexpectedly loaded Megatron")
sys.meta_path.insert(0, NoMegatron())
from nemo_rl.algorithms.loss import ClippedPGLossConfig
from nemo_rl.algorithms.single_controller_utils.config import (
    MasterConfig,
    TokenCaptureConfig,
)
from nemo_rl.data.packing import get_packer
from nemo_rl.data_plane import KVBatchMeta
from nemo_rl.data_plane.preshard import shard_meta_for_dp
from nemo_rl.data_plane.schema import (
    PROMPT_DIGEST_TAG,
    PROMPT_LENGTH_TAG,
    SHARED_PREFIX,
)
from nemo_rl.models.policy.shared_prefix import validate_shared_prefix_config
meta = KVBatchMeta(
    partition_id="train",
    task_name="train",
    sample_ids=["a", "b"],
    sequence_lengths=[6, 7],
    tags=[{PROMPT_LENGTH_TAG: 4, PROMPT_DIGEST_TAG: 1}] * 2,
)
(shard,) = shard_meta_for_dp(
    meta,
    dp_world=1,
    sequence_packing_args={
        "algorithm": "first_fit_decreasing",
        "input_key": "input_ids",
        "input_lengths_key": "input_lengths",
        "max_tokens_per_microbatch": 16,
        "sequence_length_pad_multiple": 1,
        "shared_prefix_halo": 1,
    },
)
assert shard.extra_info[SHARED_PREFIX] == [0, 3]
# This config passes every rule, so the check evaluates all of them. The value block
# and the flex dispatcher make the first and the last rule read both of their keys.
validate_shared_prefix_config(
    MasterConfig.model_construct(
        value={"sequence_packing": {"enabled": True}},
        policy={
            "sequence_packing": {"enabled": True, "share_prefixes": True},
            "megatron_cfg": {
                "enabled": True,
                "pipeline_model_parallel_size": 1,
                "moe_token_dispatcher_type": "flex",
                "moe_flex_dispatcher_backend": "deepep",
                "moe_router_load_balancing_type": "aux_loss",
            },
        },
        loss_fn=ClippedPGLossConfig(),
        token_capture=TokenCaptureConfig(enabled=True),
    )
)
assert not any(k == "megatron" or k.startswith("megatron.") for k in sys.modules)
"""
    subprocess.run([sys.executable, "-c", code, str(repo)], check=True)
