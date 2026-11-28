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
"""Render the Super VL Workplace Assistant comparison from retained CSV data."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
PREFIX = "nemotron-3.5-super-vl-workplace-ppo-b360"
COLORS = {"ppo": "#a82e82", "grpo": "#007d77"}
LABELS = {
    "ppo": "PPO · batch 360 · Megatron",
    "grpo": "Published GRPO · batch 1,024 · Automodel",
}


def read_rows(name: str) -> list[dict[str, str]]:
    """Read one normalized, provenance-labelled metric table."""
    with (ROOT / f"{PREFIX}-{name}-metrics.csv").open() as source:
        return list(csv.DictReader(source))


def decorate(ax: Axes, *, title: str, ylabel: str) -> None:
    """Apply shared step axes and mark the PPO critic-only interval."""
    ax.set(title=title, xlabel="Controller step", ylabel=ylabel, xlim=(0, 102))
    ax.axvspan(0, 20, color="#dfe5eb", alpha=0.45, zorder=0)
    ax.set_xticks(range(0, 101, 20))
    ax.grid(color="#dee4e8", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#a5afb9")


def draw_training(
    ax: Axes,
    rows: list[dict[str, str]],
    *,
    metric: str,
    smooth: bool,
) -> None:
    """Plot observed steps only, retaining faint raw values when smoothing."""
    for algorithm in ("grpo", "ppo"):
        selected = sorted(
            (r for r in rows if r["algorithm"] == algorithm and r["metric"] == metric),
            key=lambda r: int(r["step"]),
        )
        steps = [int(r["step"]) for r in selected]
        values = [float(r["value"]) for r in selected]
        if smooth:
            ax.plot(steps, values, color=COLORS[algorithm], alpha=0.25, lw=0.9)
            values = [sum(values[i - 4 : i + 1]) / 5 for i in range(4, len(values))]
            steps = steps[4:]
        ax.plot(steps, values, color=COLORS[algorithm], lw=2.1)


def finish(fig: Figure, *, suffix: str, title: str, note: str) -> None:
    """Save a figure with source-quality and comparison qualifications."""
    fig.suptitle(title, x=0.06, ha="left", fontsize=17, fontweight="bold", y=0.98)
    fig.legend(
        [Line2D([0], [0], color=COLORS[a], lw=2.4) for a in ("ppo", "grpo")],
        [LABELS[a] for a in ("ppo", "grpo")],
        loc="upper left",
        bbox_to_anchor=(0.055, 0.925),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    fig.text(0.06, 0.065, note, fontsize=9, color="#435363")
    fig.text(
        0.06,
        0.025,
        "Gray: PPO critic-only steps 1–20. Equal steps do not match rollout counts, policy updates or compute.",
        fontsize=9,
        color="#435363",
    )
    fig.savefig(ROOT / f"{PREFIX}-{suffix}.png", dpi=180, facecolor="white")
    plt.close(fig)


def main() -> None:
    """Render learning curves and generation/trainer diagnostics."""
    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold"})
    training = read_rows("training")
    validation = read_rows("validation")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.subplots_adjust(left=0.065, right=0.97, top=0.79, bottom=0.23, wspace=0.23)
    decorate(axes[0], title="Training reward", ylabel="Mean task reward")
    draw_training(axes[0], training, metric="train/total_reward/mean", smooth=True)
    decorate(axes[1], title="Held-out success · 545 tasks", ylabel="Task success rate")
    for algorithm in ("grpo", "ppo"):
        selected = sorted(
            (r for r in validation if r["algorithm"] == algorithm),
            key=lambda r: int(r["step"]),
        )
        steps = [int(r["step"]) for r in selected]
        rates = [float(r["success_rate"]) for r in selected]
        axes[1].plot(steps, rates, "o-", color=COLORS[algorithm], lw=2.1, ms=4.5)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set_ylim(0.78, 0.955)
    axes[1].annotate(
        "504/545 = 92.48%",
        (100, 504 / 545),
        (-5, 12),
        textcoords="offset points",
        ha="right",
        color=COLORS["ppo"],
    )
    axes[1].annotate(
        "91.6% (published)",
        (40, 0.916),
        (8, -14),
        textcoords="offset points",
        color=COLORS["grpo"],
    )
    finish(
        fig,
        suffix="learning-curves",
        title="Nemotron 3.5 Super VL · Workplace Assistant",
        note="Training: bold trailing 5-step means; faint raw points. GRPO training is digitized; GRPO validation uses rounded figure labels.",
    )
    fig, panels = plt.subplots(2, 2, figsize=(13.5, 8.5))
    fig.subplots_adjust(
        left=0.075, right=0.97, top=0.84, bottom=0.16, wspace=0.23, hspace=0.48
    )
    specs = [
        (
            "Generated tokens per trajectory",
            "Tokens",
            "train/gen_tokens_per_sample/mean",
            True,
        ),
        (
            "Assistant turns per trajectory",
            "Turns",
            "train/turns_per_sample/mean",
            True,
        ),
        ("Generation–trainer KL error", "KL error", "train/gen_kl_error", False),
        ("Token probability mismatch", "Ratio", "train/token_mult_prob_error", False),
    ]
    for ax, (title, ylabel, metric, smooth) in zip(panels.flat, specs):
        decorate(ax, title=title, ylabel=ylabel)
        draw_training(ax, training, metric=metric, smooth=smooth)
    finish(
        fig,
        suffix="diagnostics",
        title="Nemotron 3.5 Super VL · Training diagnostics",
        note="Tokens/turns: trailing 5-step means plus faint raw points. KL/ratio: raw points; PPO starts at 21. GRPO values are digitized.",
    )


if __name__ == "__main__":
    main()
