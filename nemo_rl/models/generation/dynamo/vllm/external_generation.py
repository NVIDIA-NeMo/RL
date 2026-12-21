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

"""Generate training samples through an externally deployed Dynamo frontend."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, AsyncGenerator

import torch

from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.generation.dynamo.config import ExternalDynamoConfig, dynamo_cfg
from nemo_rl.models.generation.dynamo.external_workers import ExternalDynamoWorkers
from nemo_rl.models.generation.dynamo.rollout_client import (
    parse_external_rollout_response,
    post_completion,
)
from nemo_rl.models.generation.interfaces import (
    GenerationDatumSpec,
    GenerationInterface,
    GenerationOutputSpec,
    GenerationSamplingParams,
    verify_right_padding,
)
from nemo_rl.models.generation.vllm.output_limits import _context_capped_max_new_tokens

if TYPE_CHECKING:
    from nemo_rl.models.generation.vllm.config import VllmConfig
    from nemo_rl.weight_sync.interfaces import WeightSynchronizer


class ExternalDynamoGeneration(GenerationInterface):
    """Serve text rollouts from a dedicated, provider-managed vLLM pool."""

    def __init__(self, cfg: VllmConfig, *, external: ExternalDynamoConfig) -> None:
        self.cfg = cfg
        self.external = external
        self.weight_synchronizer: WeightSynchronizer | None = None
        self._model = cfg["model_name"]
        self._pad_token_id = cfg["_pad_token_id"]
        self._completion_url = (
            str(external.frontend_url).rstrip("/") + "/v1/completions"
        )
        self._request_timeout_s = dynamo_cfg(cfg).request_timeout_s
        self.workers = ExternalDynamoWorkers(
            discovery_url=str(external.discovery_url),
            namespace=external.namespace,
            model=self._model,
            worker_count=external.worker_count,
            timeout_s=external.control_timeout_s,
        )

    def init_collective(self, *args: Any, **kwargs: Any) -> list:
        raise NotImplementedError("External Dynamo refits use a shared HF checkpoint")

    def prepare_for_generation(self, *args: Any, **kwargs: Any) -> bool:
        return True

    def finish_generation(self, *args: Any, **kwargs: Any) -> bool:
        return True

    def shutdown(self) -> bool:
        return True

    def pause_generation_for_refit(
        self, *, clear_cache: bool, timeout_s: float | None = None
    ) -> bool:
        self.workers.pause()
        return True

    def resume_generation_after_refit(self, *, timeout_s: float | None = None) -> bool:
        self.workers.resume()
        return True

    def _completion_payload(
        self,
        prompt: list[int],
        *,
        greedy: bool,
        sampling: GenerationSamplingParams,
        stop: list[str] | None,
        output_cap: int | None,
    ) -> dict[str, Any]:
        configured_max = self.cfg["max_new_tokens"]
        if output_cap is not None:
            if output_cap <= 0:
                raise ValueError(
                    "External Dynamo per-sample output caps must be positive"
                )
            configured_max = min(configured_max, output_cap)
        max_model_len = self.cfg["vllm_cfg"]["max_model_len"]
        if max_model_len is None:
            raise ValueError(
                "External Dynamo needs policy.generation.vllm_cfg.max_model_len"
            )
        payload: dict[str, Any] = {
            "model": self._model,
            "prompt": prompt,
            "temperature": 0.0 if greedy else sampling.temperature,
            "top_p": 1.0 if greedy else sampling.top_p,
            "top_k": -1 if greedy or sampling.top_k is None else sampling.top_k,
            "max_tokens": _context_capped_max_new_tokens(
                configured_max_new_tokens=configured_max,
                input_length=len(prompt),
                max_model_len=max_model_len,
            ),
            "logprobs": 0,
            "nvext": {
                "extra_fields": [
                    "prompt_token_ids",
                    "completion_token_ids",
                    "worker_id",
                ]
            },
        }
        if stop:
            payload["stop"] = stop
        if self.cfg["stop_token_ids"]:
            payload["stop_token_ids"] = self.cfg["stop_token_ids"]
        if self.cfg.get("ignore_eos"):
            payload["ignore_eos"] = True
        return payload

    async def _generate_one(
        self,
        data: BatchedDataDict[GenerationDatumSpec],
        index: int,
        *,
        version: str,
        greedy: bool,
    ) -> tuple[int, BatchedDataDict[GenerationOutputSpec]]:
        prompt_length = int(data["input_lengths"][index].item())
        prompt = data["input_ids"][index, :prompt_length].tolist()
        overrides = data.get("sampling_params")
        sampling = (
            overrides[index]
            if overrides is not None
            else GenerationSamplingParams.from_generation_config(self.cfg)
        )
        stops = data.get("stop_strings")
        caps = data.get("max_new_tokens_for_sample")
        payload = self._completion_payload(
            prompt,
            greedy=greedy,
            sampling=sampling,
            stop=stops[index] if stops is not None else self.cfg["stop_strings"],
            output_cap=caps[index] if caps is not None else None,
        )
        response = await post_completion(
            self._completion_url, payload, self._request_timeout_s
        )
        result = parse_external_rollout_response(
            response, model=self._model, prompt_token_ids=prompt
        )
        if not self.workers.contains(result.worker_id):
            raise RuntimeError(
                f"Rollout from unverified Dynamo worker {result.worker_id!r}"
            )
        if self.workers.active_version != version:
            raise RuntimeError("External Dynamo changed policy during a rollout")
        count = len(result.token_ids)
        if count > payload["max_tokens"]:
            raise RuntimeError("External Dynamo exceeded the rollout token limit")
        return index, BatchedDataDict(
            {
                "output_ids": torch.tensor(
                    [prompt + result.token_ids], dtype=torch.long
                ),
                "generation_lengths": torch.tensor([count], dtype=torch.long),
                "unpadded_sequence_lengths": torch.tensor(
                    [prompt_length + count], dtype=torch.long
                ),
                "logprobs": torch.tensor(
                    [[0.0] * prompt_length + result.logprobs], dtype=torch.float32
                ),
                "truncated": torch.tensor([result.truncated], dtype=torch.bool),
            }
        )

    async def generate_async(
        self, data: BatchedDataDict[GenerationDatumSpec], greedy: bool = False
    ) -> AsyncGenerator[tuple[int, BatchedDataDict[GenerationOutputSpec]], None]:
        if len(data["input_ids"]) == 0:
            return
        version = self.workers.active_version
        if version is None:
            raise RuntimeError(
                "External Dynamo has no verified weight version for rollouts"
            )
        if data.get_multimodal_dict(as_tensors=False):
            raise ValueError("External Dynamo generation supports text-only rollouts")
        verify_right_padding(data, pad_value=self._pad_token_id)
        tasks = [
            asyncio.create_task(
                self._generate_one(data, index, version=version, greedy=greedy)
            )
            for index in range(len(data["input_ids"]))
        ]
        try:
            for completed in asyncio.as_completed(tasks):
                yield await completed
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    def generate(
        self, data: BatchedDataDict[GenerationDatumSpec], greedy: bool
    ) -> BatchedDataDict[GenerationOutputSpec]:
        async def generate_batch():
            rows = {
                index: output
                async for index, output in self.generate_async(data, greedy)
            }
            return BatchedDataDict.from_batches(
                [rows[index] for index in range(len(rows))],
                pad_value_dict={"output_ids": self._pad_token_id},
            )

        return asyncio.run(generate_batch())
