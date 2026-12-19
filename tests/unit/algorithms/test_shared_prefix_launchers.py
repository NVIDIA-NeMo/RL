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
"""The startup check of legacy GRPO and PPO rejects ``share_prefixes``."""

from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from omegaconf import OmegaConf

from nemo_rl.algorithms import grpo, ppo
from nemo_rl.config import EntryPoint
from nemo_rl.config.validation.unsupported_checks import check_unsupported_feature
from nemo_rl.utils.config import load_config, register_omegaconf_resolvers

pytestmark = pytest.mark.parametrize(
    ("launcher", "entrypoint", "example"),
    [
        (grpo, EntryPoint.GRPO, "examples/configs/grpo_math_1B.yaml"),
        (ppo, EntryPoint.PPO, "examples/configs/ppo_math_1B.yaml"),
    ],
    ids=["grpo", "ppo"],
)


def _example_config(example: str) -> dict[str, Any]:
    register_omegaconf_resolvers()
    repo_root = Path(__file__).resolve().parents[3]
    return OmegaConf.to_container(load_config(str(repo_root / example)), resolve=True)


def test_startup_check_rejects_share_prefixes(
    launcher: ModuleType, entrypoint: EntryPoint, example: str
) -> None:
    config = _example_config(example)
    config["policy"]["sequence_packing"]["share_prefixes"] = True
    master_config = launcher.MasterConfig(**config)

    with pytest.raises(
        ValueError,
        match=f"share_prefixes is not supported when using legacy {entrypoint.name}",
    ):
        check_unsupported_feature(master_config, entrypoint=entrypoint)
