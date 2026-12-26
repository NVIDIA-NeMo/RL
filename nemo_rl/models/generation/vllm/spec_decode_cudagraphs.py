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

"""The CUDA-graph modes a speculative vLLM engine's target and drafter run in."""

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from nemo_rl.models.generation.vllm.speculator_runtime import DRAFTER_OWNER_ATTRS

logger = logging.getLogger(__name__)


def _mode_name(mode: Any) -> str:
    return "UNKNOWN" if mode is None else getattr(mode, "name", str(mode))


def speculative_decoding_configured(vllm_kwargs: Mapping[str, Any] | None) -> bool:
    """Whether ``vllm_kwargs`` starts a drafter.

    The worker drops a ``speculative_config`` with ``num_speculative_tokens: 0``.
    """
    speculative_config = (vllm_kwargs or {}).get("speculative_config")
    return (
        isinstance(speculative_config, Mapping)
        and bool(speculative_config)
        and speculative_config.get("num_speculative_tokens") != 0
    )


def report_cudagraph_modes(model_runner: Any) -> dict[str, str]:
    """Name the CUDA-graph mode of the target and of each drafter graph manager.

    The target's mode is its graph manager's resolved mode, else the requested
    ``compilation_config.cudagraph_mode`` (``NONE`` under ``enforce_eager``).
    """
    target_mode = getattr(
        getattr(model_runner, "cudagraph_manager", None), "cudagraph_mode", None
    )
    if target_mode is None:
        vllm_config = getattr(model_runner, "vllm_config", None)
        compilation_config = getattr(vllm_config, "compilation_config", None)
        target_mode = getattr(compilation_config, "cudagraph_mode", None)
    modes = {"target": _mode_name(target_mode)}
    for owner_attr, _ in DRAFTER_OWNER_ATTRS:
        owner = getattr(model_runner, owner_attr, None)
        # Each vLLM speculator names its graph managers differently (DFlash
        # query_, autoregressive prefill_/decode_, MTP plain), so scan for them.
        for name, manager in sorted(getattr(owner, "__dict__", {}).items()):
            mode = getattr(manager, "cudagraph_mode", None)
            if name.endswith("cudagraph_manager") and mode is not None:
                modes[f"{owner_attr}.{name}"] = _mode_name(mode)
    return modes


def log_spec_decode_cudagraph_modes(
    per_rank_modes: Sequence[Mapping[str, str] | None],
) -> None:
    """Log each distinct rank report, and warn when the target runs without graphs."""
    distinct: list[Mapping[str, str]] = []
    for modes in per_rank_modes:
        if modes and modes not in distinct:
            distinct.append(modes)
    for modes in distinct:
        logger.info(
            "Speculative decoding CUDA-graph modes: %s",
            ", ".join(f"{name}={mode}" for name, mode in modes.items()),
        )
    if any(modes.get("target") == "NONE" for modes in distinct):
        logger.warning(
            "Speculative decoding runs its target without CUDA graphs. A 35B-A3B "
            "DFlash engine at TP 2 measured 4.1x fewer tokens/s this way at the same "
            "acceptance length, so throughput and draft-length comparisons made "
            "eager do not carry over. Set policy.generation.vllm_cfg.enforce_eager="
            "false unless CUDA graphs fail for this model."
        )
