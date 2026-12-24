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
default lane where the guarantee matters. The builders that the driver-side test
files share are imported under the same check.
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
from nemo_rl.data_plane.preshard import shard_meta_for_dp
from nemo_rl.data_plane.schema import SHARED_PREFIX
from nemo_rl.models.policy.shared_prefix import validate_shared_prefix_config
from tests.unit.models.megatron.shared_prefix_builders import (
    packing_args,
    tagged_meta,
)
(shard,), _ = shard_meta_for_dp(
    tagged_meta([6, 7], [(4, 1)] * 2),
    dp_world=1,
    sequence_packing_args=packing_args(max_tokens=16, halo=1),
)
# The rows went through the packer mode that shares prompts.
assert SHARED_PREFIX in shard.extra_info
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
