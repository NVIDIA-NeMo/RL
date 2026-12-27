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

import pytest

from tools.compare_grpo_spec_decode import STEP_TIME, Metrics, compare


def _metrics(*times: float) -> Metrics:
    def series(value: int) -> dict[str, float]:
        return {str(i): value for i in range(1, len(times) + 1)}

    return {
        STEP_TIME: {str(i): v for i, v in enumerate(times, 1)},
        "timing/train/generation": series(1),
        "train/global_valid_toks": series(80),
        "train/vllm/prompt_tokens": series(10),
        "train/vllm/generations_ok": series(2),
        "train/vllm/generations_failed": series(0),
        "train/vllm/generation_tokens": series(100),
        "train/vllm/spec_num_draft_tokens": series(0),
        "train/vllm/spec_num_accepted_tokens": series(0),
        "train/vllm/preemptions": series(0),
        "train/reward": series(1),
    }


def test_selection_excludes_warmup_and_evaluation() -> None:
    base = _metrics(1, 5, 3, 3)
    dynamic = _metrics(30, 4, 2, 8)
    dynamic["train/vllm/spec_num_draft_tokens"].update({"3": 10, "4": 90})
    dynamic["train/vllm/spec_num_accepted_tokens"].update({"3": 9, "4": 9})
    dynamic["train/vllm/preemptions"]["3"] = 1
    name, summaries = compare(
        {"base": base, "dynamic": dynamic}, warmup=1, calibration_steps=1, gpus=2
    )
    assert name == "dynamic"
    assert summaries["base"].acceptance_rate is None
    result = summaries[name]
    assert result.step_s == 5
    assert result.speedup_vs_first == pytest.approx(0.6)
    assert result.acceptance_rate == pytest.approx(0.18)
    assert result.generated_tokens_per_s_per_gpu == 10
    assert result.valid_tokens_per_s_per_gpu == 8
    assert result.preemptions == 1


@pytest.mark.parametrize(
    ("tag", "value", "match"),
    [
        (STEP_TIME, float("nan"), "invalid"),
        ("train/vllm/prompt_tokens", 12, "different"),
        ("train/vllm/generations_ok", 1, "different"),
        ("train/vllm/generations_failed", 1, "Failed"),
        ("train/vllm/spec_num_accepted_tokens", 1, "Inconsistent"),
        ("timing/train/generation", 5, "Inconsistent"),
        ("train/global_valid_toks", -1, "Inconsistent"),
    ],
)
def test_rejects_incompatible_steps(tag: str, value: float, match: str) -> None:
    other = _metrics(2, 2)
    other[tag]["2"] = value
    with pytest.raises(ValueError, match=match):
        compare(
            {"base": _metrics(2, 2), "other": other},
            warmup=0,
            calibration_steps=1,
            gpus=1,
        )


def test_requires_aligned_evaluation_steps() -> None:
    cases = {"base": _metrics(3, 4), "short": _metrics(3)}
    with pytest.raises(ValueError, match="contiguous"):
        compare(cases, warmup=0, calibration_steps=1, gpus=1)
    with pytest.raises(ValueError, match="evaluation"):
        compare(cases, warmup=1, calibration_steps=1, gpus=1)


def test_valid_throughput_uses_ratio_of_totals() -> None:
    short = _metrics(1, 3, 2)
    short["train/global_valid_toks"].update({"1": 80.5, "2": 10})
    cases = {"short": short, "long": _metrics(3, 3, 3)}
    selected, results = compare(
        cases, warmup=0, calibration_steps=2, gpus=1, objective="valid-tokens"
    )
    assert selected == "long"
    assert results["short"].calibration_valid_tokens_per_s_per_gpu == pytest.approx(
        90.5 / 4
    )
    assert results["long"].calibration_valid_tokens_per_s_per_gpu == pytest.approx(
        160 / 6
    )
