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
"""Token-in/token-out request and response contract."""

from typing import Annotated, Any

from pydantic import BaseModel, Field, PositiveInt, StrictInt

TITO_GENERATE_ROUTE = "/v1/tito/generate"


class TitoRootRejected(ValueError):
    """A call would start a root for a reason the server is configured to reject."""

    code = "tito_root_rejected"

    def __init__(self, reason: str) -> None:
        super().__init__(
            f"The call would start a new root ({reason}), which "
            "vllm_cfg.tito_reject_root_reasons rejects"
        )


class TitoGenerateRequest(BaseModel, extra="forbid"):
    """One token-in/token-out model call.

    The engine prompt is the parent's prompt and generated tokens followed by
    ``token_ids``. ``ng_capture`` is Gym's capture admission: a ``token_in``
    admission names the parent, a ``text`` admission starts a root. Without
    ``ng_capture`` the call is not recorded and ``token_ids`` is the full prompt.
    """

    token_ids: list[Annotated[StrictInt, Field(ge=0)]] = Field(min_length=1)
    ng_capture: dict[str, Any] | None = None
    temperature: float
    top_p: float
    top_k: int | None = None
    max_tokens: PositiveInt | None = None
    seed: int | None = None

    def build_prompt(self, parent_token_ids: list[int]) -> list[int]:
        """Append the submitted tokens to the resolved captured parent."""
        return parent_token_ids + self.token_ids


class TitoGenerateResponse(BaseModel):
    """Tokens the engine sampled for one :class:`TitoGenerateRequest`."""

    call_id: str | None
    prompt_token_count: int
    token_ids: list[int]
    logprobs: list[float]
    finish_reason: str | None
    stop_reason: int | str | None
    ng_commit_coords: dict[str, Any] | None
