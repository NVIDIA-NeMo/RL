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

import os

# Keep this module free of NeMo RL imports, including lazy ones inside
# functions: tools/external_gym_vllm/serve_vllm_on_ray.py loads it by path and
# calls _apply_vllm_patches in serving containers that do not install NeMo RL.


def _forward_env_vars_to_ray_workers(extra_env_vars: list[str] | None) -> None:
    """Forward extra env vars to vLLM's Ray workers.

    Uses vLLM's additive VLLM_RAY_EXTRA_ENV_VARS_TO_COPY hook. NCCL_*, HF_*, and
    HUGGING_FACE_* vars are already copied by vLLM's default prefix list (this
    includes the NCCL_CUMEM_ENABLE/NCCL_NVLS_ENABLE workaround from
    https://github.com/NVIDIA-NeMo/RL/pull/898).

    The workers' interpreter needs no patch: RayExecutorV2 creates them with a
    ``runtime_env`` that omits ``py_executable``, so they inherit the value the
    parent NeMo-RL actor set.
    """
    env_vars_to_copy = ["RAY_ENABLE_UV_RUN_RUNTIME_ENV", *(extra_env_vars or [])]
    existing = os.environ.get("VLLM_RAY_EXTRA_ENV_VARS_TO_COPY", "")
    merged = {
        var.strip() for var in (*existing.split(","), *env_vars_to_copy) if var.strip()
    }
    os.environ["VLLM_RAY_EXTRA_ENV_VARS_TO_COPY"] = ",".join(sorted(merged))


def _apply_vllm_patches(*, extra_env_vars: list[str] | None = None) -> None:
    """Prepare this process for a vLLM engine: forward env vars, register Flint's config.

    NeMo RL's changes to vLLM's code are applied by its vLLM plugin
    (workspaces/nemo_rl_vllm_plugin), which vLLM loads in every process it starts.
    """
    # Keep the generation environment's dependencies out of worker module imports.
    from transformers import CONFIG_MAPPING, AutoConfig

    _forward_env_vars_to_ray_workers(extra_env_vars)

    # ModelFlag calls AutoConfig before vLLM registers Flint. Remove when the
    # vLLM environment uses Transformers >= 5.21.0 (huggingface/transformers#49824).
    if "flint" not in CONFIG_MAPPING:
        from vllm.transformers_utils import configs

        # External Gym pools can use older vLLM images without Flint support.
        if hasattr(configs, "FlintConfig"):
            AutoConfig.register("flint", configs.FlintConfig)
