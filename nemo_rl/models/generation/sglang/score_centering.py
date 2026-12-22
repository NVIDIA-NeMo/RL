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

"""Sampler candidates from SGLang's native /generate endpoint."""

from typing import Any

import torch

from nemo_rl.models.generation.score_centering import (
    MAX_SAMPLER_LOGPROB,
    validate_sampler_head,
)


def extract_sampler_topk(
    rows: list[Any], *, num_generated: int, num_candidates: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read SGLang's (logprob, token ID, text) triples, one row per generated token."""
    if num_candidates <= 0:
        raise ValueError(f"Expected a positive candidate count, got {num_candidates}")
    if len(rows) != num_generated:
        raise ValueError(f"SGLang got {len(rows)} rows, expected {num_generated}")
    max_token_id = torch.iinfo(torch.int32).max
    min_logprob = torch.finfo(torch.float32).min
    ids, values = [], []
    for index, row in enumerate(rows):
        if not row or len(row) != num_candidates:
            raise ValueError(
                f"SGLang row {index} got {len(row or [])} candidates, expected {num_candidates}"
            )
        for column, (logprob, token_id, _) in enumerate(row):
            if (
                type(token_id) is not int
                or not 0 <= token_id <= max_token_id
                or type(logprob) not in (int, float)
                or not min_logprob <= logprob <= MAX_SAMPLER_LOGPROB
            ):
                raise ValueError(
                    f"Invalid SGLang token ID or log probability at row {index}, candidate {column}"
                )
            ids.append(token_id)
            values.append(logprob)
    shape = (num_generated, num_candidates)
    return validate_sampler_head(
        torch.tensor(ids, dtype=torch.int32, device="cpu").view(shape),
        torch.tensor(values, dtype=torch.float32, device="cpu").view(shape),
    )
