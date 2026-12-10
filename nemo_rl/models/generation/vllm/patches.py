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

import functools
import importlib.metadata
import os
import weakref
from typing import Any, Callable

from packaging.version import Version

# Keep this module free of NeMo RL imports, including lazy ones inside
# functions: tools/external_gym_vllm/serve_vllm_on_ray.py loads it by path and
# calls _apply_vllm_patches in serving containers that do not install NeMo RL.

# PackedCaptureLogprobs replaces private OutputProcessor/LogprobsProcessor state
# that was checked on this vLLM release.
_PACKED_CAPTURE_VLLM_RELEASE = (0, 33)


class PackedCaptureLogprobs:
    """Install packed histories for captured FINAL_ONLY requests, with or without top-k."""

    def __init__(
        self,
        processor: Any,
        is_captured: Callable[[], bool],
        *,
        history_factory: Callable[..., Any],
    ) -> None:
        installed = importlib.metadata.version("vllm")
        if Version(installed).release[:2] != _PACKED_CAPTURE_VLLM_RELEASE:
            expected = ".".join(map(str, _PACKED_CAPTURE_VLLM_RELEASE))
            raise RuntimeError(
                "packed_capture_logprobs replaces vLLM's private request state, "
                f"checked on vLLM {expected}.x; vLLM {installed} is installed. "
                "Re-check nemo_rl.models.generation.vllm.patches.PackedCaptureLogprobs."
            )
        # vLLM is optional outside the generation worker's environment.
        from vllm.logprobs import FlatLogprobs, Logprob
        from vllm.sampling_params import RequestOutputKind

        self._processor = processor
        self._original = processor.add_request
        self._closed = False

        @functools.wraps(self._original)
        def add_request(request: Any, *args: Any, **kwargs: Any) -> Any:
            result = self._original(request, *args, **kwargs)
            if not is_captured():
                return result
            state = processor.request_states[request.request_id]
            lp = state.logprobs_processor
            if (
                lp is None
                or not isinstance(lp.logprobs, FlatLogprobs)
                # -1 asks for every vocabulary entry; packing keeps fixed-width rows.
                or lp.num_logprobs < 0
                or lp.num_prompt_logprobs is not None
                or state.output_kind != RequestOutputKind.FINAL_ONLY
            ):
                return result
            if len(lp.logprobs):
                raise RuntimeError("Install packed capture before the first token")
            width = lp.num_logprobs + 1
            history = history_factory(Logprob, width=width)
            lp.logprobs = history
            reference = weakref.ref(lp)

            def update(lists: Any) -> None:
                current = reference()
                if current is None:
                    raise RuntimeError("Captured logprob processor was released")
                token_ids, values, ranks, _ = lists
                before = len(history)
                # vLLM pads every row to the step's widest top-k; native vLLM keeps
                # the sampled token and this request's own top-k, the first columns.
                history.append_arrays(token_ids[:, :width], values[:, :width], ranks)
                current.cumulative_logprob = history.cumulative_after(
                    current.cumulative_logprob, start=before
                )

            lp._update_sample_logprobs = update
            return result

        self._wrapper = add_request
        processor.add_request = add_request

    def close(self) -> None:
        if not self._closed and self._processor.add_request is self._wrapper:
            self._processor.add_request = self._original
        self._closed = True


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
    """Prepare this process for a vLLM engine: forward env vars to its Ray workers.

    NeMo RL's changes to vLLM's code are applied by its vLLM plugin
    (workspaces/nemo_rl_vllm_plugin), which vLLM loads in every process it starts.
    """
    _forward_env_vars_to_ray_workers(extra_env_vars)
