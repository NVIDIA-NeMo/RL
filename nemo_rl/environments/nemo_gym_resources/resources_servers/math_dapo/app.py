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
"""NeMo-Gym resources server for the DAPO math verifier.

Delegates scoring directly to ``nemo_rl/environments/dapo_math_verifier.py``
(last 300 characters, ``Answer:`` line extraction, Minerva-style normalization,
exact string equality) so Gym runs match NeMo-RL's native
``math_verify_impl: dapo_math_verify`` reward without duplicating verifier code.
"""

import importlib.util
from pathlib import Path
from typing import Any, Callable, ClassVar, Optional

from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseRunRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint

_VERIFIER_PATH = Path(__file__).resolve().parents[3] / "dapo_math_verifier.py"


def _load_dapo_compute_score() -> Callable[[str, str], dict[str, Any]]:
    """Load ``compute_score`` from NeMo-RL's standalone ``dapo_math_verifier.py``."""
    if not _VERIFIER_PATH.is_file():
        raise FileNotFoundError(
            f"Expected NeMo RL DAPO math verifier at {_VERIFIER_PATH}"
        )
    spec = importlib.util.spec_from_file_location(
        "nemo_rl_dapo_math_verifier", _VERIFIER_PATH
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec from {_VERIFIER_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compute_score


compute_score = _load_dapo_compute_score()


class MathDapoResourcesServerConfig(BaseResourcesServerConfig):
    """Configuration for the stateless DAPO math verifier server."""

    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS


class MathDapoRunRequest(BaseRunRequest):
    """Per-problem inputs passed to the DAPO math verifier."""

    expected_answer: str
    question: Optional[str] = None


class MathDapoVerifyRequest(MathDapoRunRequest, BaseVerifyRequest):
    """Verification payload containing the rollout response and reference answer."""

    pass


class MathDapoVerifyResponse(BaseVerifyResponse):
    """Verification result echoing the expected and extracted answers."""

    expected_answer: str
    extracted_answer: Optional[str]


def _extract_last_assistant_text(body: BaseVerifyRequest) -> str:
    """Concatenate assistant text content from the response output items."""
    texts: list[str] = []
    for item in body.response.output:
        if (
            getattr(item, "type", None) == "message"
            and getattr(item, "role", None) == "assistant"
        ):
            content = getattr(item, "content", None)
            if isinstance(content, list):
                for part in content:
                    text = getattr(part, "text", None)
                    if isinstance(text, str):
                        texts.append(text)
            elif isinstance(content, str):
                texts.append(content)
    return "\n".join(texts).strip()


def score_response(response: str, expected_answer: str) -> tuple[float, Optional[str]]:
    """Return ``(reward, extracted_answer)`` using the native DAPO verifier."""
    try:
        result = compute_score(response, expected_answer)
        return float(result["score"]), result["pred"]
    except Exception:
        return 0.0, None


class MathDapoResourcesServer(SimpleResourcesServer):
    """Stateless NeMo-Gym resources server for ``dapo_math_verify``."""

    checkpoint_mode = "stateless"
    checkpoint_verify = "replay"
    config: MathDapoResourcesServerConfig

    async def verify(self, body: MathDapoVerifyRequest) -> MathDapoVerifyResponse:
        """Score a rollout response against ``body.expected_answer``."""
        reward, extracted = score_response(
            _extract_last_assistant_text(body), body.expected_answer
        )
        return MathDapoVerifyResponse(
            **body.model_dump(exclude={"expected_answer", "extracted_answer"}),
            reward=reward,
            expected_answer=body.expected_answer,
            extracted_answer=extracted,
        )


if __name__ == "__main__":
    MathDapoResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = MathDapoResourcesServer.run_webserver()  # noqa: F401
