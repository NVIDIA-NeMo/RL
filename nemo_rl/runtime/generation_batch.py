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
"""Convert the text-only HTTP batch contract inside a generation component."""

from typing import Any

from nemo_rl.runtime.generation_protocol import GeneratedSample


def generate_token_batch(
    generation: Any, *, prompts: list[list[int]], greedy: bool, pad_token_id: int
) -> list[GeneratedSample]:
    """Generate a batch and strip padding from tokens and sampled logprobs."""
    # Tensor construction stays in the component owning the generation backend.
    import torch

    from nemo_rl.distributed.batched_data_dict import BatchedDataDict

    width = max(map(len, prompts))
    ids = torch.full((len(prompts), width), pad_token_id, dtype=torch.long)
    for index, prompt in enumerate(prompts):
        ids[index, : len(prompt)] = torch.tensor(prompt, dtype=torch.long)
    batch = BatchedDataDict(
        {
            "input_ids": ids,
            "input_lengths": torch.tensor(list(map(len, prompts)), dtype=torch.int32),
        }
    )
    if not generation.prepare_for_generation():
        raise RuntimeError("Generation preparation failed")
    output = generation.generate(batch, greedy=greedy)
    samples = []
    for index, prompt in enumerate(prompts):
        start = len(prompt)
        count = int(output["generation_lengths"][index])
        samples.append(
            GeneratedSample(
                token_ids=output["output_ids"][index, start : start + count].tolist(),
                logprobs=output["logprobs"][index, start : start + count].tolist(),
                truncated=bool(output["truncated"][index]),
            )
        )
    return samples
