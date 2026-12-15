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

"""NeMo RL's vLLM plugin. vLLM calls register() in every process it starts."""


def register() -> None:
    """Entry point ``nemo_rl`` of vLLM's ``vllm.general_plugins`` group."""
    # Each installer does nothing unless its feature is on, and is safe to call twice.
    import os

    from nemo_rl.utils.vllm_nsight_plugin import register_nsight_inner_worker_profiling

    register_nsight_inner_worker_profiling()
    if os.environ.get("NRL_TRACE_LAYERS", "").strip():
        from nemo_rl.models.generation.vllm.quantization.trace_capture import (
            register_vllm_plugin,
        )

        register_vllm_plugin()
