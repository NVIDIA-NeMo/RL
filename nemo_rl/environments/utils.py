# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
from typing import Any, Dict, NotRequired, Optional, TypedDict

import ray
from hydra.utils import get_object

from nemo_rl.config.utils import uses_vllm_reward_model
from nemo_rl.config.validation.unsupported_checks.other import check_vllm_reward_model
from nemo_rl.distributed.ray_actor_environment_registry import get_actor_python_env
from nemo_rl.environments.interfaces import EnvironmentInterface
from nemo_rl.utils.venvs import (
    create_local_venv_on_each_node,
    driver_env_for_workers,
)

# Teardown must be bounded: it runs in a finally block, so a hung shutdown would
# replace a real training error with an indefinite hang.
DEFAULT_ENV_SHUTDOWN_TIMEOUT_SECONDS = 10.0


# Environment registry entry schema.
class EnvRegistryEntry(TypedDict, total=False):
    actor_class_fqn: str
    default_processor: NotRequired[str]


# Environment registry. Key is the env name, value is a dictionary with the actor class FQN and optional default processor.
ENV_REGISTRY: Dict[str, EnvRegistryEntry] = {
    "math_default": {
        "actor_class_fqn": "nemo_rl.environments.math_environment.MathEnvironment",
    },
    "math": {
        "actor_class_fqn": "nemo_rl.environments.math_environment.MathEnvironment",
    },
    "math_multi_reward": {
        "actor_class_fqn": "nemo_rl.environments.math_environment.MathMultiRewardEnvironment",
    },
    "code": {
        "actor_class_fqn": "nemo_rl.environments.code_environment.CodeEnvironment",
    },
    "reward_model": {
        "actor_class_fqn": "nemo_rl.environments.reward_model_environment.RewardModelEnvironment",
    },
    "code_jaccard": {
        "actor_class_fqn": "nemo_rl.environments.code_jaccard_environment.CodeJaccardEnvironment",
    },
    "vlm": {
        "actor_class_fqn": "nemo_rl.environments.vlm_environment.VLMEnvironment",
    },
    "nemo_gym": {
        "actor_class_fqn": "nemo_rl.environments.nemo_gym.NemoGym",
    },
}


def chunk_list_to_workers(to_chunk: list[Any], num_workers: int) -> list[list[Any]]:
    """Chunk a list into a list of lists, where each sublist is assigned to a worker. Keeps ordering of elements.

    If the list is not divisible by the number of workers, the last worker may have fewer elements.
    If there are more workers than elements, the first len(list) workers will have a single element each,
    and the remaining workers will have empty lists.

    Args:
        list: The list to be chunked.
        num_workers: The number of workers to distribute the list to.

    Returns:
        A list of lists, where each sublist contains elements assigned to a worker.

    Examples:
    ```{doctest}
    >>> from nemo_rl.environments.utils import chunk_list_to_workers
    >>> chunk_list_to_workers([1, 2, 3, 4, 5], 3)
    [[1, 2], [3, 4], [5]]
    ```
    """
    if not to_chunk:
        return [[] for _ in range(num_workers)]

    # Handle case where we have more workers than elements
    if len(to_chunk) <= num_workers:
        result = [[item] for item in to_chunk]
        # Add empty lists for remaining workers
        result.extend([[] for _ in range(num_workers - len(to_chunk))])
        return result

    # Calculate chunk size (ceiling division to ensure all elements are covered)
    chunk_size = (len(to_chunk) + num_workers - 1) // num_workers

    # Create chunks
    chunks = []
    for i in range(0, len(to_chunk), chunk_size):
        chunks.append(to_chunk[i : i + chunk_size])

    # If we somehow ended up with more chunks than workers (shouldn't happen with ceiling division)
    # merge the last chunks
    if len(chunks) > num_workers:
        chunks[num_workers - 1 :] = [sum(chunks[num_workers - 1 :], [])]

    return chunks


def create_env(env_name: str, env_config: dict) -> EnvironmentInterface:
    """Create a Ray environment, validating vLLM reward settings and enabling concurrent scoring."""
    assert env_name in ENV_REGISTRY, (
        f"Env name {env_name} is not registered in ENV_REGISTRY. Please call register_env() to register the environment."
    )
    # Custom drivers may create environments without a training config.
    options = {}
    if env_name == "reward_model" and uses_vllm_reward_model(env_config):
        check_vllm_reward_model(env_config)
        # AutoModel needs serialized collectives. vLLM batches overlapping calls.
        options["max_concurrency"] = 32

    actor_class_fqn = ENV_REGISTRY[env_name]["actor_class_fqn"]
    actor_class = get_object(actor_class_fqn)
    actor_py_exec = get_actor_python_env(actor_class_fqn)
    extra_env_vars = {}
    if actor_py_exec.startswith("uv"):
        actor_py_exec = create_local_venv_on_each_node(
            actor_py_exec,
            actor_class_fqn,
        )
        actor_py_venv = os.path.dirname(
            os.path.dirname(actor_py_exec)
        )  # to remove the "bin/python" suffix
        extra_env_vars = {
            "VIRTUAL_ENV": actor_py_venv,
            "UV_PROJECT_ENVIRONMENT": actor_py_venv,
        }
    env = actor_class.options(  # type: ignore # it's wrapped with ray.remote
        **options,
        runtime_env={
            "py_executable": actor_py_exec,
            "env_vars": {**driver_env_for_workers(), **extra_env_vars},
        },
    ).remote(env_config)
    return env


def register_env(env_name: str, actor_class_fqn: str) -> None:
    if env_name in ENV_REGISTRY:
        raise ValueError(f"Env name {env_name} already registered")

    ENV_REGISTRY[env_name] = {"actor_class_fqn": actor_class_fqn}


def shutdown_environments(
    *env_maps: Optional[Dict[str, EnvironmentInterface]],
    timeout: float | None = DEFAULT_ENV_SHUTDOWN_TIMEOUT_SECONDS,
) -> None:
    """Gracefully shut down every distinct environment actor in the given maps.

    Runners commonly bind the same actor — often the very same mapping — to
    both training and validation, so each handle is asked to stop once no
    matter how many maps contain it.

    Environments must be torn down before generation workers: they may have
    in-flight HTTP requests to the vLLM endpoints, and killing generation first
    leaves them retrying dead connections.

    An entry is either a Ray actor handle or a local object that owns actors of
    its own (a NeMo-Gym shard set); the latter is asked to shut itself down
    rather than killed, since only it knows what it holds.

    Args:
        env_maps: Task-name to environment mappings. ``None`` and empty
            mappings are skipped.
        timeout: Seconds to wait for each actor's ``shutdown()`` before killing
            it. ``None`` waits until graceful shutdown finishes.
    """
    seen: set[int] = set()
    for env_map in env_maps:
        if not env_map:
            continue
        for task_name, env in env_map.items():
            if id(env) in seen:
                continue
            seen.add(id(env))
            print(f"🛑 Shutting down environment {task_name}...")
            is_actor_handle = isinstance(env, ray.actor.ActorHandle)
            try:
                if is_actor_handle:
                    ray.get(env.shutdown.remote(), timeout=timeout)
                else:
                    env.shutdown(timeout=timeout)
            except Exception as e:
                print(f"Graceful shutdown of environment {task_name} failed: {e}")
                if not is_actor_handle:
                    # Nothing to kill: the failure came from an owner object
                    # that already tried, and reported, its own teardown.
                    continue
                try:
                    ray.kill(env)
                except Exception as kill_error:
                    print(
                        f"Error killing environment {task_name}: {kill_error}",
                    )
