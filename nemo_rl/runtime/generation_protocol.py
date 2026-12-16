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
"""Validated JSON contracts shared by independent generation runtimes."""

from typing import Annotated, Literal

from pydantic import ConfigDict, Field, JsonValue, TypeAdapter, model_validator
from pydantic.dataclasses import dataclass

G_PROTOCOL_VERSION = "nemo-rl-generation-v1"
G_MAX_BODY_BYTES = 8 * 1024 * 1024
G_MAX_REQUESTS = 1024
G_MAX_BATCH_SIZE = 128
G_WIRE_CONFIG = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)
TokenId = Annotated[int, Field(strict=True, ge=0)]
Identity = Annotated[str, Field(strict=True, min_length=1, max_length=256)]


@dataclass(config=G_WIRE_CONFIG)
class GenerationInfo:
    """Immutable deployment identity and fixed-checkpoint generation limits."""

    protocol_version: Literal["nemo-rl-generation-v1"]
    run_id: Identity
    instance_id: Identity
    model_name: str
    tokenizer_name: str
    config_digest: str
    vocab_size: Annotated[int, Field(strict=True, gt=0)]
    pad_token_id: TokenId
    max_model_len: Annotated[int, Field(strict=True, gt=0)]
    max_new_tokens: Annotated[int, Field(strict=True, gt=0)]
    max_batch_size: Annotated[int, Field(strict=True, gt=0)]

    @model_validator(mode="after")
    def validate_limits(self) -> "GenerationInfo":
        if (
            self.pad_token_id >= self.vocab_size
            or self.max_new_tokens >= self.max_model_len
        ):
            raise ValueError("Inconsistent remote vocabulary/context limits")
        return self


@dataclass(config=G_WIRE_CONFIG)
class RequestIdentity:
    """Bind an operation to a logical run and one live deployment."""

    protocol_version: Literal["nemo-rl-generation-v1"]
    run_id: Identity
    instance_id: Identity
    request_id: Identity


@dataclass(config=G_WIRE_CONFIG)
class GenerateRequest(RequestIdentity):
    """A batch of unpadded text token IDs using server-configured sampling."""

    prompts: Annotated[
        list[Annotated[list[TokenId], Field(min_length=1)]],
        Field(min_length=1, max_length=G_MAX_BATCH_SIZE),
    ]
    greedy: Annotated[bool, Field(strict=True)]


@dataclass(config=G_WIRE_CONFIG)
class GeneratedSample:
    """New tokens and their aligned sampled-token log probabilities."""

    token_ids: list[TokenId]
    logprobs: list[float]
    truncated: Annotated[bool, Field(strict=True)]

    @model_validator(mode="after")
    def validate_alignment(self) -> "GeneratedSample":
        if len(self.token_ids) != len(self.logprobs):
            raise ValueError("Each generated token requires one logprob")
        return self


@dataclass(config=G_WIRE_CONFIG)
class GenerateResponse(RequestIdentity):
    """Correlated results in the same order as the request prompts."""

    samples: list[GeneratedSample]


@dataclass(config=G_WIRE_CONFIG)
class ShutdownResponse(RequestIdentity):
    """A shutdown admission acknowledgement; teardown completes afterward."""

    state: Literal["stopping"]


ControlOperation = Literal[
    "describe",
    "setup_token_capture",
    "set_rollout_weight_version",
    "prepare_for_generation",
    "finish_generation",
    "invalidate_kv_cache",
    "pause_generation_for_refit",
    "resume_generation_after_refit",
    "captured_call_progress",
    "get_generation_prefix_counts",
    "prepare_refit_info",
    "init_collective",
    "update_weights_from_collective",
    "snapshot_step_metrics",
    "get_step_metrics",
    "drain_latest_logger_metrics",
]


@dataclass(config=G_WIRE_CONFIG)
class RefitTensor:
    """Tensor layout negotiated before an existing collective refit."""

    shape: list[Annotated[int, Field(strict=True, ge=0)]]
    dtype: Literal["float16", "bfloat16", "float32", "float64"]


@dataclass(config=G_WIRE_CONFIG)
class CollectiveProtocol:
    """Sender protocol used by the existing NCCL weight synchronizer."""

    nccl_peer: Literal["nemo", "vllm"]
    buffer_size_bytes: Annotated[int, Field(strict=True, gt=0)] | None
    num_buffers: Annotated[int, Field(strict=True, gt=0)] | None
    use_legacy_packing: Annotated[bool, Field(strict=True)]


@dataclass(config=G_WIRE_CONFIG)
class GenerationDescription:
    """Capabilities required before SingleController can initialize its peer."""

    client_base_urls: Annotated[list[str], Field(min_length=1)]
    inference_world_size: Annotated[int, Field(strict=True, gt=0)]
    collective_sender_spec: CollectiveProtocol
    async_engine: Literal[True]


@dataclass(config=G_WIRE_CONFIG)
class ControlRequest(RequestIdentity):
    """Allowlisted lifecycle/capture/refit command carrying JSON metadata."""

    operation: ControlOperation
    inputs: dict[str, JsonValue]


@dataclass(config=G_WIRE_CONFIG)
class ControlResponse(RequestIdentity):
    """Correlated JSON result; weights and captured tensors use their own transports."""

    result: JsonValue


G_INFO_ADAPTER = TypeAdapter(GenerationInfo)
G_REQUEST_ADAPTER = TypeAdapter(GenerateRequest)
G_IDENTITY_ADAPTER = TypeAdapter(RequestIdentity)
G_RESPONSE_ADAPTER = TypeAdapter(GenerateResponse)
G_SHUTDOWN_ADAPTER = TypeAdapter(ShutdownResponse)
G_CONTROL_REQUEST_ADAPTER = TypeAdapter(ControlRequest)
G_CONTROL_RESPONSE_ADAPTER = TypeAdapter(ControlResponse)
