# /// script
# dependencies = ["matplotlib==3.8.0", "numpy<2"]
# ///
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
"""Plot the Nemotron 4 Shortcut reference runs: nine result panels and a step-timing figure for each."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

COLOR = "#2a78d6"
STEP = "nemo_rl/step"
STEP_TIME = "timing/train/total_step_time"
VAL_TIME = "timing/validation/total_validation_time"
PANELS = [
    ("validation", "validation/accuracy", "AIME 2024 accuracy", "Accuracy", "percent"),
    (
        "validation",
        "validation/avg_length",
        "AIME mean response length",
        "Tokens",
        "zero",
    ),
    ("training", "train/grad_norm", "Gradient norm", "Norm · log scale", "log"),
    ("training", "train/reward", "Training reward", "Mean reward", "unit"),
    (
        "training",
        "train/truncation_rate",
        "Training truncation rate",
        "Truncated responses",
        "percent",
    ),
    (
        "training",
        "train/mean_gen_tokens_per_sample",
        "Training mean response length",
        "Tokens",
        "zero",
    ),
    ("training", "train/gen_kl_error", "Generation KL", "KL", "zero"),
    ("training", "train/policy_kl_error", "Policy KL", "KL · log scale", "log"),
    ("training", "train/approx_entropy", "Approximate entropy", "Entropy", "zero"),
]
# Stacked bottom to top; "Other" is the remainder of the step.
PHASES = [
    ("timing/train/weight_sync", "Weight sync to vLLM", "#2a78d6"),
    ("timing/train/exposed_generation", "Waiting for generation", "#eb6834"),
    ("timing/train/policy_training", "Policy training", "#1baf7a"),
    (
        "timing/train/policy_and_reference_logprobs",
        "Log-probabilities",
        "#eda100",
    ),
]
OTHER = ("Other", "#94a3b8")


def style_axis(ax, title: str, ylabel: str, xmax: int) -> None:
    ax.set_title(title, loc="left", fontweight="bold", pad=12)
    ax.set_xlabel("GRPO step")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, xmax)
    ax.grid(True, alpha=0.18, color="#64748b")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#cbd5e1")


def header(fig, title: str, subtitle: str, top: float, sub: float) -> None:
    fig.text(
        0.055, top, title, fontsize=21, fontweight="bold", color="#0f172a", va="top"
    )
    fig.text(0.055, sub, subtitle, color="#475569", fontsize=11, va="top")


def save(fig, directory: Path, stem: str) -> None:
    for suffix in ["png", "svg"]:
        fig.savefig(
            directory / f"{stem}.{suffix}",
            dpi=180,
            facecolor=fig.get_facecolor(),
            metadata={"Creator": "NeMo RL Nemotron 4 Shortcut results plot"},
        )
    svg = directory / f"{stem}.svg"
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
    )
    plt.close(fig)


def plot_results(exp: dict, directory: Path, xmax: int, meta: dict) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(15, 11.5))
    fig.patch.set_facecolor("#fcfcfb")
    for ax, (group, key, title, ylabel, scale) in zip(axes.flat, PANELS):
        rows = [r for r in exp[group] if key in r]
        steps = [r[STEP] for r in rows]
        values = [r[key] for r in rows]
        validation = group == "validation"
        ax.plot(
            steps,
            values,
            color=COLOR,
            linewidth=2,
            marker="o" if validation else None,
            markersize=6,
            clip_on=not validation,
        )
        style_axis(ax, title, ylabel, xmax)
        if scale == "percent":
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_ylim(0, 1)
        elif scale == "unit":
            ax.set_ylim(0, 1)
        elif scale == "log":
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=0, top=max(values) * 1.15)
        if validation and values:
            rising = values[-1] > values[0]
            for index in {0, len(values) - 1}:
                text = (
                    f"{values[index]:.1%}"
                    if scale == "percent"
                    else f"{values[index]:,.0f}"
                )
                ax.annotate(
                    text,
                    (steps[index], values[index]),
                    xytext=(
                        6 if index == 0 else 0,
                        -17 if index == 0 and rising else 9,
                    ),
                    textcoords="offset points",
                    ha="left" if index == 0 else "center",
                    fontsize=9.5,
                    color="#0f172a",
                )
    header(
        fig,
        f"Nemotron 4 Shortcut {meta['model']} GRPO · DAPO-Math-17k",
        "Full-parameter GRPO, vLLM BF16 with Router Replay  ·  "
        "3,072 response / 4,096 total tokens  ·  LR 1e−6  ·  "
        f"32 prompts × 8 responses  ·  {meta['nodes']} GB200 nodes",
        0.985,
        0.948,
    )
    fig.text(
        0.055,
        0.018,
        f"Raw values, no smoothing; one seed, {meta['job']}.\n"
        "AIME: 256 of the 960 rows, one response each, every 10 steps; there is no step-0 evaluation.\n"
        "AIME truncation is not logged, so the third top-row panel shows the training gradient norm.",
        color="#475569",
        fontsize=10,
        linespacing=1.6,
    )
    fig.subplots_adjust(
        left=0.065, right=0.98, top=0.875, bottom=0.115, wspace=0.30, hspace=0.55
    )
    save(fig, directory, f"{meta['stem']}-nine-panels")


def plot_step_time(exp: dict, directory: Path, xmax: int, meta: dict) -> None:
    """Where each step's time goes, and AIME validation time."""
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [2, 1]}
    )
    fig.patch.set_facecolor("#fcfcfb")
    rows = [r for r in exp["training"] if STEP_TIME in r]
    steps = [r[STEP] for r in rows]
    base = [0.0] * len(rows)
    for key, label, color in PHASES:
        values = [r.get(key, 0.0) for r in rows]
        left.bar(steps, values, 0.8, bottom=base, color=color, label=label)
        base = [b + v for b, v in zip(base, values)]
    left.bar(
        steps,
        [max(r[STEP_TIME] - b, 0.0) for r, b in zip(rows, base)],
        0.8,
        bottom=base,
        color=OTHER[1],
        label=f"{OTHER[0]} (validation, checkpoints)",
    )
    style_axis(left, "Step time by phase", "Seconds", xmax + 1)
    val = [r for r in exp["validation"] if VAL_TIME in r]
    right.plot(
        [r[STEP] for r in val],
        [r[VAL_TIME] for r in val],
        color=COLOR,
        linewidth=2,
        marker="o",
        markersize=6,
        clip_on=False,
    )
    style_axis(right, "AIME validation time", "Seconds", xmax)
    right.set_ylim(bottom=0)
    handles, labels = left.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.048, 0.86),
        ncol=5,
        frameon=False,
        fontsize=10.5,
    )
    header(
        fig,
        f"Nemotron 4 Shortcut {meta['model']} GRPO · step timing",
        f"{meta['nodes']} GB200 nodes: {meta['gpus']}, non-colocated",
        0.975,
        0.895,
    )
    fig.subplots_adjust(left=0.065, right=0.98, top=0.70, bottom=0.12, wspace=0.17)
    save(fig, directory, f"{meta['stem']}-step-time")


# Per-model text for the figures. The Lightning file names are the stem alone.
MODELS = {
    "lightning-5n4g": {
        "model": "Lightning",
        "stem": "nemotron4-shortcut",
        "nodes": "5",
        "gpus": "16 training GPUs and 4 generation GPUs",
        "job": "one 5 h 40 min job",
    },
    "super-18n4g": {
        "model": "Super",
        "stem": "nemotron4-shortcut-super",
        "nodes": "18",
        "gpus": "64 training GPUs and 8 generation GPUs",
        "job": "one 7 h 54 min job, stopped at step 110 by scheduler preemption",
    },
}


def main() -> None:
    directory = Path(__file__).resolve().parent
    data = json.loads((directory / "nemotron4-shortcut.json").read_text())[
        "experiments"
    ]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "svg.fonttype": "none",
            "svg.hashsalt": "nemotron4-shortcut",
        }
    )
    for key, meta in MODELS.items():
        exp = data[key]
        last_step = max(row[STEP] for row in exp["training"])
        xmax = 10 * ((last_step + 9) // 10)
        plot_results(exp, directory, xmax, meta)
        plot_step_time(exp, directory, xmax, meta)


if __name__ == "__main__":
    main()
