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

"""vLLM request preparation and sample extraction for score centering.

The current strategy collects the top-k head. Future strategies must keep
request preparation, validation and extraction consistent, and return the same
pair of sampler token IDs and their sampler logprobs. Staging consumes this
tensor contract regardless of how the candidates were selected.
"""

import math
from collections.abc import Sequence
from numbers import Real
from types import SimpleNamespace
from typing import Any, TypedDict

import torch

# Allow tiny positive log probabilities from floating-point rounding.
MAX_SAMPLER_LOGPROB = 1e-5
VLLM_LOGPROB_FLOOR = -9999.0


class ScoreCenteringRequestOverrides(TypedDict):
    """HTTP request fields used by the current top-k collection strategy."""

    logprobs: bool
    top_logprobs: int


def build_score_centering_request_overrides(
    *, num_candidates: int
) -> ScoreCenteringRequestOverrides:
    """Build request overrides for collecting score-centering candidates.

    Gym applies these fields to each outgoing policy request. Extend this
    function together with validation and extraction for another selection
    strategy, keeping the HTTP request consistent with engine sampling.

    Args:
        num_candidates: Number of sampler candidates to collect per token.

    Returns:
        HTTP request overrides. Callers merge them with other request settings.
    """
    if num_candidates <= 0:
        raise ValueError("Score-centering candidate count must be positive")
    return {"logprobs": True, "top_logprobs": num_candidates}


def validate_score_centering_request(request: Any, *, num_candidates: int) -> None:
    """Check that the HTTP request advertises the configured collection strategy.

    Args:
        request: Resolved OpenAI-compatible chat request on the vLLM worker.
        num_candidates: Candidate count configured for capture.
    """
    if getattr(request, "logprob_token_ids", None):
        raise ValueError(
            "Score-centering requests must omit logprob_token_ids: vLLM would "
            "return specific IDs instead of the sampler's top-k head."
        )
    expected = build_score_centering_request_overrides(num_candidates=num_candidates)
    if any(getattr(request, key, None) != value for key, value in expected.items()):
        raise ValueError(
            "Captured score-centering requests must set logprobs=true and "
            f"top_logprobs={num_candidates} over HTTP. "
            "Use a Gym capture adapter that preserves top_logprobs."
        )


def extract_score_centering_samples(
    output: Any, *, num_candidates: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract sampler candidate IDs and logprobs from one vLLM completion.

    The current strategy takes the lowest-ranked candidates from each engine
    logprob mapping, excluding an extra sampled token outside the top-k head.
    Candidate logprobs retain their original mass rather than being normalized
    over the selected set. Candidates the sampler filtered out (top-k, top-p)
    keep their ``-inf`` processed logprob.

    Args:
        output: One engine CompletionOutput, including per-position logprobs.
        num_candidates: Number of sampler candidates to retain per position.

    Returns:
        CPU ``(sampler_ids, sampler_logprobs)`` tensors, both shaped
        ``[generated_len, num_candidates]``, with int32 IDs and float32
        logprobs. Callers retain the existing ``sampler_topk_token_ids`` and
        ``sampler_topk_logprobs`` transport fields.
    """
    if num_candidates <= 0:
        raise ValueError("Score-centering candidate count must be positive")
    if len(output.logprobs or []) != len(output.token_ids):
        raise RuntimeError("Sampler top-k rows must match the generated token count")
    max_token_id = torch.iinfo(torch.int32).max
    min_logprob = torch.finfo(torch.float32).min
    for position in output.logprobs or []:
        for token_id, entry in position.items():
            lp = entry.logprob
            if (
                type(token_id) is not int
                or not 0 <= token_id <= max_token_id
                or isinstance(lp, bool)
                or not isinstance(lp, Real)
                or math.isnan(lp)
                or (float(lp) < min_logprob and lp != -math.inf)
                or float(lp) > MAX_SAMPLER_LOGPROB
            ):
                raise ValueError("Invalid sampler top-k token id or log probability")
    ranked = [
        sorted(position.items(), key=lambda item: item[1].rank)[:num_candidates]
        for position in output.logprobs or []
    ]
    if any(len(row) != num_candidates for row in ranked):
        raise RuntimeError(
            "vLLM returned fewer than top_k log-probs for a generated position "
            f"while extracting score-centering samples: choice_idx={output.index}, "
            f"top_k={num_candidates}."
        )
    for row in ranked:
        if len({token_id for token_id, _ in row}) != num_candidates:
            raise ValueError("Sampler top-k token ids must be unique")
        if sum(math.exp(entry.logprob) for _, entry in row) > 1.0001:
            raise ValueError("Sampler top-k probabilities exceed unit mass")
    sampler_ids = torch.tensor(
        [[token_id for token_id, _ in row] for row in ranked],
        dtype=torch.int32,
        device="cpu",
    ).reshape(-1, num_candidates)
    sampler_logprobs = torch.tensor(
        [[float(entry.logprob) for _, entry in row] for row in ranked],
        dtype=torch.float32,
        device="cpu",
    ).reshape(-1, num_candidates)
    return sampler_ids, sampler_logprobs


def extract_flat_score_centering_samples(
    output: Any, *, num_candidates: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized ``extract_score_centering_samples`` for vLLM ``FlatLogprobs``.

    With flat logprobs vLLM stores ``num_candidates + 1`` entries per generated
    position: the sampled token first, then the top-k head by rank (a sampled
    token inside the head appears twice). Reshaping the flat lists replaces the
    per-position dict walk and applies the same checks to whole tensors.

    Args:
        output: One engine CompletionOutput whose ``logprobs`` is a
            ``vllm.logprobs.FlatLogprobs``.
        num_candidates: Number of sampler candidates to retain per position.

    Returns:
        CPU ``(sampler_ids, sampler_logprobs)`` tensors, both shaped
        ``[generated_len, num_candidates]``, with int32 IDs and float32
        logprobs, matching ``extract_score_centering_samples``.
    """
    if num_candidates <= 0:
        raise ValueError("Score-centering candidate count must be positive")
    flat = output.logprobs
    num_generated = len(output.token_ids)
    width = num_candidates + 1
    if (
        len(flat.start_indices) != num_generated
        or len(flat.token_ids) != num_generated * width
    ):
        raise RuntimeError(
            "vLLM returned a log-prob row other than the sampled token plus top_k "
            "while extracting score-centering samples: "
            f"choice_idx={output.index}, top_k={num_candidates}."
        )
    # A full slice reads each column in one call: vLLM 0.35's columns are
    # sequence views that would otherwise convert element by element.
    token_ids = torch.tensor(flat.token_ids[:], dtype=torch.int64, device="cpu").view(
        num_generated, width
    )
    logprobs = torch.tensor(flat.logprobs[:], dtype=torch.float32, device="cpu").view(
        num_generated, width
    )
    return _sampler_head(token_ids, logprobs, output.token_ids)


def extract_packed_score_centering_samples(
    token_ids: Sequence[int], logprobs: Any, *, start: int, num_candidates: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``extract_flat_score_centering_samples`` for a packed vLLM history.

    Reads the positions of ``token_ids``, from ``start`` on, out of a
    ``PackedSelectedLogprobs`` (``packed_capture_logprobs``), which stores each
    position's sampled token and top-k as one fixed-width row.

    Returns:
        CPU ``(sampler_ids, sampler_logprobs)`` tensors, both shaped
        ``[len(token_ids), num_candidates]``, matching
        ``extract_flat_score_centering_samples``.
    """
    if num_candidates <= 0:
        raise ValueError("Score-centering candidate count must be positive")
    if logprobs.width != num_candidates + 1:
        raise RuntimeError(
            "vLLM returned a log-prob row other than the sampled token plus top_k "
            f"while extracting score-centering samples: top_k={num_candidates}, "
            f"row_width={logprobs.width}."
        )
    ids, values = logprobs.rows(start, start + len(token_ids))
    return _sampler_head(
        torch.from_numpy(ids),
        torch.from_numpy(values).to(torch.float32),
        token_ids,
    )


def _sampler_head(
    token_ids: torch.Tensor, logprobs: torch.Tensor, sampled_token_ids: Sequence[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Check ``[n, top_k + 1]`` rows, sampled token first, and return their top-k head."""
    if (
        (token_ids < 0).any()
        or (token_ids > torch.iinfo(torch.int32).max).any()
        or logprobs.isnan().any()
        or (logprobs > MAX_SAMPLER_LOGPROB).any()
    ):
        raise ValueError("Invalid sampler top-k token id or log probability")
    if not torch.equal(
        token_ids[:, 0],
        torch.tensor(sampled_token_ids, dtype=torch.int64, device="cpu"),
    ):
        raise RuntimeError("vLLM logprob rows do not start with the sampled tokens")
    head_ids = token_ids[:, 1:]
    head_logprobs = logprobs[:, 1:]
    return validate_sampler_head(head_ids, head_logprobs)


def validate_sampler_head(
    head_ids: torch.Tensor, head_logprobs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Check unique candidate IDs and probability mass without renormalizing."""
    sorted_ids = head_ids.sort(dim=1).values
    if (sorted_ids[:, 1:] == sorted_ids[:, :-1]).any():
        raise ValueError("Sampler top-k token ids must be unique")
    if (head_logprobs.exp().sum(dim=1) > 1.0001).any():
        raise ValueError("Sampler top-k probabilities exceed unit mass")
    return head_ids.to(torch.int32), head_logprobs


def extract_output_score_centering_samples(
    output: Any, *, num_candidates: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score-centering samples from one finished output, whatever its container.

    vLLM stores sample logprobs as a list of per-position mappings, as
    ``FlatLogprobs`` (``flat_logprobs``), or packed (``packed_capture_logprobs``).
    """
    logprobs = output.logprobs
    if logprobs is None or isinstance(logprobs, list):
        return extract_score_centering_samples(output, num_candidates=num_candidates)
    if isinstance(logprobs, _packed_logprobs_type()):
        if len(logprobs) != len(output.token_ids):
            raise RuntimeError(
                "Sampler top-k rows must match the generated token count"
            )
        return extract_packed_score_centering_samples(
            output.token_ids, logprobs, start=0, num_candidates=num_candidates
        )
    return extract_flat_score_centering_samples(output, num_candidates=num_candidates)


def _packed_logprobs_type() -> type:
    # Deferred to break a circular import: the vllm package imports this module.
    from nemo_rl.models.generation.vllm.packed_logprobs import PackedSelectedLogprobs

    return PackedSelectedLogprobs


def extract_score_centering_slice(
    token_ids: Sequence[int], logprobs: Any, *, start: int, num_candidates: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract sampler candidates for the generated positions ``start`` onward.

    ``logprobs`` may be vLLM's live, append-only container for a request that
    is still decoding: a list of per-position mappings, ``FlatLogprobs``, or a
    packed history.
    Only the positions of ``token_ids`` are read, which the caller must have
    seen published. Both layouts go through the same extractor as a finished
    output, so a staged slice matches what the final response would carry.

    Returns:
        CPU ``(sampler_ids, sampler_logprobs)`` tensors, both shaped
        ``[len(token_ids), num_candidates]``.
    """
    end = start + len(token_ids)
    if logprobs is None or len(logprobs) < end:
        raise RuntimeError(
            "vLLM has not published sampler top-k for every generated position: "
            f"need {end}, have {0 if logprobs is None else len(logprobs)}"
        )
    if isinstance(logprobs, _packed_logprobs_type()):
        return extract_packed_score_centering_samples(
            token_ids, logprobs, start=start, num_candidates=num_candidates
        )
    view = SimpleNamespace(
        index=0, token_ids=list(token_ids), logprobs=logprobs[start:end]
    )
    if isinstance(view.logprobs, list):
        return extract_score_centering_samples(view, num_candidates=num_candidates)
    return extract_flat_score_centering_samples(view, num_candidates=num_candidates)
