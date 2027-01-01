# Copyright (c) 2027, NVIDIA CORPORATION.  All rights reserved.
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
"""Check OSWorld evaluation actors before the GRPO training entrypoint starts."""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from omegaconf import DictConfig

from nemo_rl.environments.nemo_gym_shards import (
    NEMO_RL_DICT_CONFIG_KEYS,
    SHARDING_CONFIG_KEYS,
    apply_shard_overlay,
    build_route_shard_map,
    parse_shard_plan,
)


def _check_venv(gym: Mapping[str, Any], location: str) -> None:
    # An explicit recipe root wins over the prepared OSWorld component environments.
    if "uv_venv_dir" not in gym:
        return
    configured = gym["uv_venv_dir"]
    prepared = os.environ["NEMO_GYM_VENV_DIR"]
    if (
        not isinstance(configured, str)
        or not Path(configured).is_absolute()
        or Path(configured).resolve() != Path(prepared).resolve()
    ):
        raise ValueError(
            f"{location}.uv_venv_dir={configured!r} must be an absolute path matching "
            f"NEMO_GYM_VENV_DIR={prepared!r}. Omit the key and use OSWORLD_GYM_VENV_DIR."
        )


def _check_reward(agent: Mapping[str, Any], location: str) -> None:
    # Signed rewards can put accuracy below the initial validation stop threshold.
    if agent.get("reward_mode") != "binary":
        raise ValueError(
            f"OSWorld evaluation requires explicit reward_mode=binary for {location}"
        )


def check_eval_gym(gym: Mapping[str, Any]) -> None:
    """Require prepared venvs and binary rewards on every OSWorld evaluation actor."""
    plan = parse_shard_plan(gym)
    if plan is None:
        _check_venv(gym, "env.nemo_gym")
        # Without a recipe override Gym can inherit OSWORLD_REWARD_MODE.
        agent = gym["osworld_nano_omni_agent"]["responses_api_agents"]["osworld_agent"]
        _check_reward(agent, "env.nemo_gym.osworld_nano_omni_agent")
        return

    # Only shard discovery needs Gym's optional config parser.
    from nemo_gym.config.global_config import (
        NEMO_GYM_RESERVED_TOP_LEVEL_KEYS,
        GlobalConfigDictParser,
        GlobalConfigDictParserConfig,
    )

    parser = GlobalConfigDictParser()
    base = {key: value for key, value in gym.items() if key not in SHARDING_CONFIG_KEYS}
    entries_by_shard = {}
    found_osworld = False
    for shard in plan.shards:
        location = f"env.nemo_gym.shards[{shard.name!r}]"
        effective = apply_shard_overlay(base, plan, shard)

        # A shard with no inline agent can still load one through nested config_paths.
        initial = {
            key: value
            for key, value in effective.items()
            if key not in NEMO_RL_DICT_CONFIG_KEYS and key != "is_trajectory_collection"
        }
        # RL supplies the prepared root before Gym merges files and applies inheritance.
        initial.setdefault("uv_venv_dir", os.environ["NEMO_GYM_VENV_DIR"])
        resolved = parser.parse(
            GlobalConfigDictParserConfig(
                initial_global_config_dict=DictConfig(initial),
                dotenv_path=Path(os.environ["OSWORLD_RL_ROOT"]) / "nemo_gym_env.yaml",
                skip_load_from_cli=True,
                offline=True,
            )
        )
        _check_venv(resolved, location)
        entries = {
            server.name: [server.SERVER_TYPE]
            for server in parser.filter_for_server_instance_configs(resolved)
        }
        if not entries:
            raise ValueError(f"No runnable Gym entries resolved for {location}")
        entries_by_shard[shard.name] = entries
        for name, entry in resolved.items():
            if (
                name in NEMO_GYM_RESERVED_TOP_LEVEL_KEYS
                or not isinstance(entry, DictConfig)
                or "responses_api_agents" not in entry
            ):
                continue
            if entries.get(name) != ["responses_api_agents"]:
                raise ValueError(f"Cannot resolve the agent at {location}.{name}")
            agents = entry["responses_api_agents"]
            if "osworld_agent" in agents:
                _check_reward(agents["osworld_agent"], f"{location}.{name}")
                found_osworld = True

    build_route_shard_map(entries_by_shard, plan.allowed_duplicate_entries)
    if not found_osworld:
        raise ValueError(
            "OSWorld evaluation requires a Gym shard hosting osworld_agent"
        )
