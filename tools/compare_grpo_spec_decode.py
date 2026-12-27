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

"""Select a speculative decoding configuration on early GRPO steps and evaluate it on later steps."""

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

STEP_TIME = "timing/train/total_step_time"
Metrics = dict[str, dict[str, float]]


@dataclass(frozen=True)
class Sample:
    seconds: float
    generation_seconds: float
    prompt_tokens: int
    completions: int
    generated: int
    valid: float
    drafted: int
    accepted: int
    preemptions: int
    reward: float


def read_step(metrics: Metrics, step: int) -> Sample:
    """Require complete synchronous GRPO steps with successful vLLM requests."""

    def value(tag: str) -> float:
        series = metrics.get(tag, {})
        x = series.get(str(step))
        if (
            not isinstance(x, (int, float))
            or isinstance(x, bool)
            or not math.isfinite(x)
        ):
            raise ValueError(f"Missing or invalid {tag} at step {step}")
        return x

    def count(tag: str) -> int:
        x = value(tag)
        if x < 0 or int(x) != x:
            raise ValueError(f"Invalid count for {tag} at step {step}")
        return int(x)

    if count("train/vllm/generations_failed"):
        raise ValueError(f"Failed generations at step {step}")
    sample = Sample(
        seconds=value(STEP_TIME),
        generation_seconds=value("timing/train/generation"),
        prompt_tokens=count("train/vllm/prompt_tokens"),
        completions=count("train/vllm/generations_ok"),
        generated=count("train/vllm/generation_tokens"),
        # GRPO averages this scalar over optimizer batches within a step.
        valid=value("train/global_valid_toks"),
        drafted=count("train/vllm/spec_num_draft_tokens"),
        accepted=count("train/vllm/spec_num_accepted_tokens"),
        preemptions=count("train/vllm/preemptions"),
        reward=value("train/reward"),
    )
    if not (
        0 < sample.generation_seconds <= sample.seconds
        and sample.completions
        and sample.generated
        and sample.valid >= 0
        and sample.accepted <= sample.drafted
    ):
        raise ValueError(f"Inconsistent timing or token counts at step {step}")
    return sample


@dataclass(frozen=True)
class Summary:
    calibration_step_s: float
    calibration_valid_tokens_per_s_per_gpu: float
    step_s: float
    speedup_vs_first: float
    generation_s: float
    generated_tokens: int
    generated_tokens_per_s_per_gpu: float
    valid_tokens_per_s_per_gpu: float
    acceptance_rate: float | None
    preemptions: int
    mean_reward: float


def compare(
    cases: dict[str, Metrics],
    *,
    warmup: int,
    calibration_steps: int,
    gpus: int,
    objective: str = "step-time",
) -> tuple[str, dict[str, Summary]]:
    """Select on calibration steps and pool evaluation counters over the remaining steps."""
    if objective not in ("step-time", "valid-tokens"):
        raise ValueError(f"Unknown objective {objective}")
    if len(cases) < 2 or warmup < 0 or calibration_steps < 1 or gpus < 1:
        raise ValueError(
            "Supply at least two runs, nonnegative warmup, positive calibration steps and GPU count"
        )
    reference = next(iter(cases.values()))
    last = len(reference.get(STEP_TIME, {}))
    split = warmup + calibration_steps
    if last <= split:
        raise ValueError(
            "Need at least one evaluation step after warmup and calibration"
        )
    steps = {str(i) for i in range(1, last + 1)}
    workload: dict[int, tuple[int, int]] = {}
    summaries: dict[str, Summary] = {}
    baseline_seconds = None
    for name, metrics in cases.items():
        if set(metrics.get(STEP_TIME, {})) != steps:
            raise ValueError(f"{name} needs matching contiguous steps 1 through {last}")
        rows = []
        for step in range(warmup + 1, last + 1):
            row = read_step(metrics, step)
            counts = row.prompt_tokens, row.completions
            if workload.setdefault(step, counts) != counts:
                raise ValueError(
                    f"{name} has different prompt token or completion counts at step {step}"
                )
            rows.append(row)
        calibration = rows[:calibration_steps]
        evaluation = rows[calibration_steps:]
        seconds = sum(x.seconds for x in evaluation)
        if baseline_seconds is None:
            baseline_seconds = seconds
        generated = sum(x.generated for x in evaluation)
        drafted = sum(x.drafted for x in evaluation)
        calibration_seconds = sum(x.seconds for x in calibration)
        summaries[name] = Summary(
            calibration_step_s=calibration_seconds / calibration_steps,
            calibration_valid_tokens_per_s_per_gpu=sum(x.valid for x in calibration)
            / (calibration_seconds * gpus),
            step_s=seconds / len(evaluation),
            speedup_vs_first=baseline_seconds / seconds,
            generation_s=sum(x.generation_seconds for x in evaluation)
            / len(evaluation),
            generated_tokens=generated,
            generated_tokens_per_s_per_gpu=generated / (seconds * gpus),
            valid_tokens_per_s_per_gpu=sum(x.valid for x in evaluation)
            / (seconds * gpus),
            acceptance_rate=sum(x.accepted for x in evaluation) / drafted
            if drafted
            else None,
            preemptions=sum(x.preemptions for x in evaluation),
            mean_reward=sum(x.reward for x in evaluation) / len(evaluation),
        )
    if objective == "valid-tokens":
        selected = max(
            summaries,
            key=lambda name: summaries[name].calibration_valid_tokens_per_s_per_gpu,
        )
        if not summaries[selected].calibration_valid_tokens_per_s_per_gpu:
            raise ValueError("No valid calibration tokens")
    else:
        selected = min(summaries, key=lambda name: summaries[name].calibration_step_s)
    return selected, summaries


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use synchronous vLLM GRPO with matched hardware, policy, batch sizes, data order, seeds, validation and checkpoint intervals. Token counts cannot verify prompt identity. Check output length and reward before interpreting speedup.",
    )
    parser.add_argument(
        "--case",
        nargs=2,
        action="append",
        required=True,
        metavar=("NAME", "METRICS_JSON"),
        help="Repeat for each run exported by tests/json_dump_tb_logs.py. The first run is the speedup reference.",
    )
    parser.add_argument(
        "--warmup", type=int, default=0, help="Initial steps to exclude"
    )
    parser.add_argument(
        "--calibration-steps",
        type=int,
        required=True,
        help="Steps after warmup used for selection",
    )
    parser.add_argument(
        "--gpus", type=int, required=True, help="Total GPU count per run"
    )
    parser.add_argument(
        "--objective",
        choices=("step-time", "valid-tokens"),
        default="step-time",
        help="Minimize mean step time (default) or maximize valid tokens per second per GPU on calibration steps.",
    )
    args = parser.parse_args()
    cases: dict[str, Metrics] = {}
    for name, path in args.case:
        if name in cases:
            parser.error(f"Duplicate case {name}")
        cases[name] = json.loads(Path(path).read_text())
    selected, summaries = compare(
        cases,
        warmup=args.warmup,
        calibration_steps=args.calibration_steps,
        gpus=args.gpus,
        objective=args.objective,
    )
    print(
        json.dumps(
            dict(
                selected=selected,
                objective=args.objective,
                warmup=args.warmup,
                calibration_steps=args.calibration_steps,
                reference=next(iter(cases)),
                gpus=args.gpus,
                first_evaluation_step=args.warmup + args.calibration_steps + 1,
                last_evaluation_step=len(cases[selected][STEP_TIME]),
                cases={name: asdict(s) for name, s in summaries.items()},
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
