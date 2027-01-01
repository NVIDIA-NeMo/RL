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
"""Generate from a Nemotron 4 Shortcut checkpoint with vLLM alone, before any RL.

Run it with the vLLM worker environment's Python, one node, for Lightning:
    python vllm_check.py <checkpoint dir> --tp 4 --expert-parallel --max-tokens 1024

For a model that needs more than one node, use vllm_check_multinode.sh, which starts Ray and passes --ray.
"""

import argparse
import time

from vllm import LLM, SamplingParams

PROMPTS = [
    "What is 17*23?",
    "Name three prime numbers greater than 50.",
    "Write one sentence about the sea.",
    "Solve x+5=12.",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--expert-parallel", action="store_true")
    parser.add_argument("--eager", action="store_true", help="skip CUDA graph capture")
    parser.add_argument(
        "--ray", action="store_true", help="use the Ray executor, for several nodes"
    )
    parser.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args()

    start = time.time()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        enable_expert_parallel=args.expert_parallel,
        distributed_executor_backend="ray" if args.ray else None,
        enforce_eager=args.eager,
        max_model_len=4096,
        limit_mm_per_prompt={"image": 0, "video": 0},
        gpu_memory_utilization=0.85,
        trust_remote_code=True,
    )
    print("LOAD_SECONDS", round(time.time() - start, 1), flush=True)
    outputs = llm.chat(
        [[{"role": "user", "content": q}] for q in PROMPTS],
        SamplingParams(temperature=0.0, max_tokens=args.max_tokens),
    )
    for output in outputs:
        completion = output.outputs[0]
        print(
            "OUT>>",
            repr(completion.text[:300]),
            "tokens",
            len(completion.token_ids),
            flush=True,
        )
    print("VLLM_CHECK_OK")


if __name__ == "__main__":
    main()
