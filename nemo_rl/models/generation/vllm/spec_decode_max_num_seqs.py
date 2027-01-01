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

"""``max_num_seqs`` for speculative vLLM engines, sized by rollout concurrency."""

import logging
from collections.abc import Mapping
from typing import Any

logger = logging.getLogger(__name__)

# vLLM's default max_num_seqs for the synchronous engine on GPUs with at least
# 70 GiB other than A100 and GB10.
VLLM_SYNC_DEFAULT_MAX_NUM_SEQS = 1024
# vLLM's CUDA-graph batch sizes are multiples of 8.
MAX_NUM_SEQS_ALIGNMENT = 8
# An explicit max_num_seqs above this multiple of the derived value warns.
MAX_NUM_SEQS_WARNING_FACTOR = 2


def rollouts_per_engine(
    rollouts_per_generate_call: int | None, *, num_engines: int, async_engine: bool
) -> int | None:
    """Most rollouts one engine runs at once, or None when that is unknown.

    The synchronous engine splits each generate call over its engines; the
    async engine has no fixed in-flight count.
    """
    if rollouts_per_generate_call is None or async_engine:
        return None
    return -(-rollouts_per_generate_call // num_engines)


def draft_logits_cache_gib(
    max_num_seqs: int,
    *,
    num_speculative_tokens: int,
    vocab_size: int,
    head_dtype_bytes: int,
) -> float:
    """Size of vLLM's probabilistic draft-logits cache, ``[max_num_seqs, K, vocab]``."""
    return max_num_seqs * num_speculative_tokens * vocab_size * head_dtype_bytes / 2**30


def _draft_logits_memory(
    max_num_seqs: int,
    num_speculative_tokens: int,
    vllm_kwargs: Mapping[str, Any],
    hf_config: Any,
) -> str:
    """Describe vLLM's draft logits at ``max_num_seqs``, sized if the vocab is known."""
    vocab_size = getattr(hf_config.get_text_config(), "vocab_size", None)
    if vocab_size is None:
        return "vLLM keeps draft logits for every slot"
    head_dtype = (vllm_kwargs.get("hf_overrides") or {}).get("head_dtype")
    gib = draft_logits_cache_gib(
        max_num_seqs,
        num_speculative_tokens=num_speculative_tokens,
        vocab_size=vocab_size,
        head_dtype_bytes=4 if head_dtype == "float32" else 2,
    )
    return f"vLLM keeps about {gib:.2f} GiB of draft logits"


def spec_decode_max_num_seqs(
    vllm_kwargs: Mapping[str, Any], *, rollouts_per_engine: int | None, hf_config: Any
) -> dict[str, int]:
    """Engine kwargs that size ``max_num_seqs`` by rollout concurrency when speculating.

    Uses the per-engine rollout count rounded up to a multiple of 8. A
    ``max_num_seqs`` key in ``vllm_kwargs`` always wins, even when null: nothing
    is returned, and a warning gives the draft-logits memory it keeps when large.

    Args:
        vllm_kwargs: The engine's ``vllm_kwargs`` after NeMo RL's own overrides.
        rollouts_per_engine: Most rollouts one engine runs at once, or None.
        hf_config: The target's HF config; its text vocabulary sizes the warnings.

    Returns:
        ``{"max_num_seqs": n}``, or an empty dict to keep the user's or vLLM's value.
    """
    speculative_config = vllm_kwargs.get("speculative_config")
    if not isinstance(speculative_config, Mapping) or not speculative_config:
        return {}
    derived = None
    if rollouts_per_engine is not None:
        derived = max(
            MAX_NUM_SEQS_ALIGNMENT,
            -(-rollouts_per_engine // MAX_NUM_SEQS_ALIGNMENT) * MAX_NUM_SEQS_ALIGNMENT,
        )
    if "max_num_seqs" not in vllm_kwargs and derived is not None:
        logger.info(
            "Speculative decoding: max_num_seqs=%d for %d rollouts per engine; set "
            "policy.generation.vllm_kwargs.max_num_seqs to override.",
            derived,
            rollouts_per_engine,
        )
        return {"max_num_seqs": derived}

    # Only probabilistic drafting keeps vLLM's per-slot draft-logits cache.
    num_speculative_tokens = speculative_config.get("num_speculative_tokens")
    if (
        speculative_config.get("draft_sample_method") != "probabilistic"
        or num_speculative_tokens is None
    ):
        return {}
    user_max_num_seqs = vllm_kwargs.get("max_num_seqs")
    if user_max_num_seqs is None:
        logger.warning(
            "Speculative decoding with probabilistic drafts and no max_num_seqs "
            "(unset with an unknown per-engine rollout count, as with the async "
            "engine or a non-GRPO entrypoint, or set to null), so vLLM's default "
            "applies. At %d slots (the synchronous engine's default on GPUs with at "
            "least 70 GiB other than A100 and GB10; the async engine's is 128) %s, "
            "plus a profiling transient of the same size, that the KV cache could "
            "use. Set "
            "policy.generation.vllm_kwargs.max_num_seqs to the most requests one "
            "engine runs at once.",
            VLLM_SYNC_DEFAULT_MAX_NUM_SEQS,
            _draft_logits_memory(
                VLLM_SYNC_DEFAULT_MAX_NUM_SEQS,
                num_speculative_tokens,
                vllm_kwargs,
                hf_config,
            ),
        )
    elif (
        derived is not None
        and user_max_num_seqs > MAX_NUM_SEQS_WARNING_FACTOR * derived
    ):
        logger.warning(
            "policy.generation.vllm_kwargs.max_num_seqs=%d is more than %dx the %d "
            "this engine needs for %d rollouts. With probabilistic drafts %s for "
            "it, plus a profiling transient of the same size, that the KV cache "
            "could use.",
            user_max_num_seqs,
            MAX_NUM_SEQS_WARNING_FACTOR,
            derived,
            rollouts_per_engine,
            _draft_logits_memory(
                user_max_num_seqs, num_speculative_tokens, vllm_kwargs, hf_config
            ),
        )
    return {}
