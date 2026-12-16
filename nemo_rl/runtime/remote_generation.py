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
"""SingleController generation interface for an independent HTTP deployment."""

import os
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import ray
from pydantic import TypeAdapter

from nemo_rl.data_plane.interfaces import DataPlaneConfig
from nemo_rl.models.generation.interfaces import (
    CollectiveSenderSpec,
    GenerationInterface,
)
from nemo_rl.runtime.generation import apply_vllm_generation_config
from nemo_rl.runtime.generation_client import HttpGenerationClient
from nemo_rl.runtime.generation_protocol import (
    ControlOperation,
    GenerationDescription,
    GenerationInfo,
)

if TYPE_CHECKING:
    from nemo_rl.weight_sync.interfaces import WeightSynchronizer


@dataclass(frozen=True)
class RemoteGenerationSettings:
    """CLI-selected peer deployment; credentials stay in the process environment."""

    endpoint: str
    run_id: str
    timeout_s: float
    api_key_env: str | None


def _open_client(
    settings: RemoteGenerationSettings,
    *,
    model_name: str,
    tokenizer_name: str,
    expected_instance: str | None,
) -> HttpGenerationClient:
    key = None if settings.api_key_env is None else os.environ[settings.api_key_env]
    with ExitStack() as cleanup:
        client = HttpGenerationClient(
            settings.endpoint, timeout_s=settings.timeout_s, api_key=key
        )
        cleanup.callback(client.close)
        info = client.bootstrap(
            expected_run_id=settings.run_id,
            expected_model_name=model_name,
            expected_tokenizer_name=tokenizer_name,
        )
        if expected_instance is not None and info.instance_id != expected_instance:
            raise ValueError("Generation deployment changed after controller bootstrap")
        cleanup.pop_all()
        return client


@ray.remote(num_cpus=0, max_retries=0)
def _collective_control(
    settings: RemoteGenerationSettings,
    info: GenerationInfo,
    operation: ControlOperation,
    inputs: dict,
) -> bool:  # pragma: no cover
    """Keep asynchronous refit futures in the policy Ray cluster."""
    with _open_client(
        settings,
        model_name=info.model_name,
        tokenizer_name=info.tokenizer_name,
        expected_instance=info.instance_id,
    ) as client:
        result = client.control(operation, inputs)
        if not isinstance(result, bool):
            raise ValueError(
                "Collective control returned no completion acknowledgement"
            )
        return result


def validate_remote_generation(config: Any) -> None:
    """Reject unsupported remote lifecycles before allocating GPU resources."""
    generation = config.policy["generation"]
    if (
        config.ppo is not None
        or config.on_policy_distillation is not None
        or config.policy.get("is_vlm")
        or not (config.policy.get("megatron_cfg") or {}).get("enabled")
        or generation["backend"] != "vllm"
        or generation["colocated"]["enabled"]
        or not generation["vllm_cfg"]["async_engine"]
        or not generation["vllm_cfg"]["expose_http_server"]
        or not config.token_capture.enabled
        or not config.env.get("should_use_nemo_gym")
        or config.data_plane["backend"] != "simple"
    ):
        raise ValueError(
            "Remote SingleController currently requires text GRPO, Megatron policy, "
            "non-colocated async vLLM HTTP, NeMo-Gym token capture and simple TQ storage"
        )
    if (
        config.checkpointing.enabled
        or config.rollout_checkpointing.snapshot_attempt_interval_s is not None
        or config.async_rl.generation_fleet_health.enabled
        or config.async_rl.refit_actor.enabled
        or generation.get("refit_transport") is not None
        or generation["vllm_cfg"]["precision"] not in ("bfloat16", "float16")
        or generation["vllm_cfg"].get("http_server_api_key_required")
    ):
        raise ValueError(
            "Remote SingleController currently supports fresh BF16/FP16 collective refit "
            "without checkpointing, media capture, fleet recovery or a refit actor"
        )


class RemoteGeneration(GenerationInterface):
    """Forward lifecycle commands while Gym uses the native captured HTTP endpoint."""

    def __init__(self, settings: RemoteGenerationSettings, config: Any) -> None:
        validate_remote_generation(config)
        apply_vllm_generation_config(config)
        self.settings = settings
        self.cfg = config.policy["generation"]
        self.weight_synchronizer: "WeightSynchronizer | None" = None
        self._client: HttpGenerationClient | None = _open_client(
            settings,
            model_name=config.policy["model_name"],
            tokenizer_name=config.policy["tokenizer"]["name"],
            expected_instance=None,
        )
        self._info = self._client.info
        description = TypeAdapter(GenerationDescription).validate_python(
            self._client.control("describe", {})
        )
        self.client_base_urls = description.client_base_urls
        self.dp_openai_server_base_urls = self.client_base_urls
        self.http_server_api_key = None
        self._world_size = description.inference_world_size
        self._sender_spec = CollectiveSenderSpec(
            **asdict(description.collective_sender_spec)
        )
        self._closed = False

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_client"] = None
        return state

    def _http(self) -> HttpGenerationClient:
        if self._client is None:
            self._client = _open_client(
                self.settings,
                model_name=self._info.model_name,
                tokenizer_name=self._info.tokenizer_name,
                expected_instance=self._info.instance_id,
            )
        return self._client

    def _call(self, operation: ControlOperation, **inputs: Any) -> Any:
        return self._http().control(operation, inputs)

    def generate(self, data: Any, greedy: bool) -> Any:
        raise NotImplementedError(
            "Remote captured rollouts use NeMo-Gym's native HTTP path"
        )

    def prepare_for_generation(self, **kwargs: Any) -> bool:
        return self._call("prepare_for_generation", **kwargs)

    def finish_generation(self, **kwargs: Any) -> bool:
        return self._call("finish_generation", **kwargs)

    def invalidate_kv_cache(self) -> bool:
        return self._call("invalidate_kv_cache")

    def get_collective_sender_spec(self) -> CollectiveSenderSpec:
        return self._sender_spec

    def get_inference_world_size(self) -> int:
        return self._world_size

    def prepare_refit_info(self, state_dict_info: dict | None) -> list[str] | None:
        if state_dict_info is None:
            return None
        return self._call(
            "prepare_refit_info",
            state_dict_info={
                name: {"shape": list(shape), "dtype": str(dtype).removeprefix("torch.")}
                for name, (shape, dtype) in state_dict_info.items()
            },
        )

    def init_collective(
        self, ip: str, port: int, world_size: int, *, train_world_size: int
    ) -> list[ray.ObjectRef]:
        return [
            _collective_control.remote(
                self.settings,
                self._info,
                "init_collective",
                {
                    "ip": ip,
                    "port": port,
                    "world_size": world_size,
                    "train_world_size": train_world_size,
                },
            )
        ]

    def update_weights_from_collective(
        self, refit_timeout_s: float | None = None
    ) -> list[ray.ObjectRef]:
        return [
            _collective_control.remote(
                self.settings,
                self._info,
                "update_weights_from_collective",
                {"refit_timeout_s": refit_timeout_s},
            )
        ]

    def setup_token_capture(
        self, dp_cfg: Any, staging_partition: str, **kwargs: Any
    ) -> None:
        # TQ is initialized in the policy deployment before the remote workers attach.
        from nemo_rl.data_plane.adapters.transfer_queue import export_tq_connection

        remote_cfg: DataPlaneConfig = dp_cfg.copy()
        remote_cfg["connection"] = export_tq_connection()
        encoded = TypeAdapter(DataPlaneConfig).dump_python(remote_cfg, mode="json")
        self._call(
            "setup_token_capture",
            dp_cfg=encoded,
            staging_partition=staging_partition,
            **kwargs,
        )

    def set_rollout_weight_version(self, version: int) -> None:
        self._call("set_rollout_weight_version", version=version)

    def pause_generation_for_refit(
        self, *, clear_cache: bool, timeout_s: float | None = None
    ) -> bool:
        return self._call(
            "pause_generation_for_refit", clear_cache=clear_cache, timeout_s=timeout_s
        )

    def resume_generation_after_refit(self, *, timeout_s: float | None = None) -> bool:
        return self._call("resume_generation_after_refit", timeout_s=timeout_s)

    def captured_call_progress(self, *, timeout_s: float | None = None) -> list[dict]:
        return self._call("captured_call_progress", timeout_s=timeout_s)

    def get_generation_prefix_counts(self) -> dict[str, int]:
        return self._call("get_generation_prefix_counts")

    def shutdown(self) -> bool:
        if self._closed:
            return True
        if self.weight_synchronizer is not None:
            self.weight_synchronizer.shutdown()
        client = self._http()
        try:
            client.shutdown()
        finally:
            client.close()
            self._closed = True
        return True
