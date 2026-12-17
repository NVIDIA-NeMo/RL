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

"""Rollout Routing Replay (R3) package.

Importing this package never pulls in optional backend dependencies such as
``megatron.core`` or ``nemo_automodel``.
"""

from nemo_rl.router_replay.config import (
    RouterReplayConfig,
    RouterReplayConfigDisabled,
    configure_vllm_for_router_replay,
    router_replay_enabled,
    validate_router_replay_config,
)

__all__ = [
    "RouterReplayConfig",
    "RouterReplayConfigDisabled",
    "configure_vllm_for_router_replay",
    "router_replay_enabled",
    "validate_router_replay_config",
]
