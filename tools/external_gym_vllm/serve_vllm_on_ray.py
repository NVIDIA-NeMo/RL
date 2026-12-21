#!/usr/bin/env python3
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

"""Run an external Gym vLLM CLI with its Python propagated to Ray workers."""

from __future__ import annotations

import sys

import ray

# The serving image needs NeMo RL's vLLM plugin installed (not NeMo RL itself); vLLM
# then applies NeMo RL's changes in every process it starts.
INSTALL_PLUGIN = (
    "Install it in this image: pip install --no-deps "
    "<NeMo RL checkout>/workspaces/vllm_plugins/vllm_0_35"
)

try:
    from nemo_rl_vllm_plugin import check_loaded_by_vllm
    from nemo_rl_vllm_plugin.actor import (
        forward_env_vars_to_ray_workers,
        register_flint_config,
    )
except ImportError as e:
    # A stock vLLM image without the plugin fails here, before check_loaded_by_vllm.
    raise SystemExit(
        f"NeMo RL's vLLM plugin is not installed for {sys.executable}. {INSTALL_PLUGIN}"
    ) from e


def main() -> None:
    """Connect to the private cluster and start the requested vLLM command."""
    worker_python = sys.executable
    check_loaded_by_vllm(fix=INSTALL_PLUGIN)
    forward_env_vars_to_ray_workers(None)
    register_flint_config()
    ray.init(address="auto", runtime_env={"py_executable": worker_python})

    # vLLM is available only in the generation worker environment.
    from vllm.entrypoints.cli.main import main as vllm_main

    vllm_main()


if __name__ == "__main__":
    main()
