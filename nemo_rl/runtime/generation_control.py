# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
"""JSON metadata boundary for the existing async generation lifecycle."""

from dataclasses import asdict
from typing import Any

import ray
import torch
from pydantic import TypeAdapter

from nemo_rl.data_plane.interfaces import DataPlaneConfig
from nemo_rl.runtime.generation_protocol import RefitTensor


def generation_control_operations(
    generation: Any, config: Any, cluster: Any
) -> dict[str, Any]:
    """Expose backend operations whose network results contain no Ray references."""

    def describe() -> dict[str, Any]:
        return {
            "client_base_urls": generation.client_base_urls,
            "inference_world_size": generation.get_inference_world_size()
            or cluster.world_size(),
            "collective_sender_spec": asdict(generation.get_collective_sender_spec()),
            "async_engine": config.policy["generation"]["vllm_cfg"]["async_engine"],
        }

    def setup_token_capture(
        dp_cfg: dict, staging_partition: str, **kwargs: Any
    ) -> None:
        parsed = TypeAdapter(DataPlaneConfig).validate_python(dp_cfg)
        if parsed.get("connection") is None:
            raise ValueError(
                "Remote capture requires the owning TQ deployment's connection"
            )
        if kwargs.get("capture_media"):
            raise NotImplementedError("Remote capture currently supports text only")
        result = generation.setup_token_capture(parsed, staging_partition, **kwargs)
        if result is not None:
            raise RuntimeError("Text-only capture unexpectedly returned media columns")

    def prepare_refit_info(state_dict_info: dict) -> list[str] | None:
        tensors = TypeAdapter(dict[str, RefitTensor]).validate_python(state_dict_info)
        dtypes = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
            "float64": torch.float64,
        }
        return generation.prepare_refit_info(
            {
                name: (torch.Size(info.shape), dtypes[info.dtype])
                for name, info in tensors.items()
            }
        )

    def init_collective(
        ip: str, port: int, world_size: int, *, train_world_size: int
    ) -> bool:
        ray.get(
            generation.init_collective(
                ip, port, world_size, train_world_size=train_world_size
            )
        )
        return True

    def update_weights_from_collective(refit_timeout_s: float | None = None) -> bool:
        results = ray.get(
            generation.update_weights_from_collective(refit_timeout_s=refit_timeout_s)
        )
        return all(value for value in results if value is not None)

    return {
        "describe": describe,
        "setup_token_capture": setup_token_capture,
        "prepare_refit_info": prepare_refit_info,
        "init_collective": init_collective,
        "update_weights_from_collective": update_weights_from_collective,
        "set_rollout_weight_version": generation.set_rollout_weight_version,
        "prepare_for_generation": generation.prepare_for_generation,
        "finish_generation": generation.finish_generation,
        "invalidate_kv_cache": generation.invalidate_kv_cache,
        "pause_generation_for_refit": generation.pause_generation_for_refit,
        "resume_generation_after_refit": generation.resume_generation_after_refit,
        "captured_call_progress": generation.captured_call_progress,
        "get_generation_prefix_counts": generation.get_generation_prefix_counts,
        "snapshot_step_metrics": generation.snapshot_step_metrics,
        "get_step_metrics": generation.get_step_metrics,
        "drain_latest_logger_metrics": generation.drain_latest_logger_metrics,
    }
