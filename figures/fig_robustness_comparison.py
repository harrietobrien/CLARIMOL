"""
Figure: Multi-model robustness comparison (LLaMA-8B vs Mistral-7B).

Panel A -- Connected dot plot (canonical -> randomized) with both models.
LLaMA in orange, Mistral in blue. Each model gets a line per task colored
by TASK_COLOR_MAP, with model distinguished by marker style (circle vs square).

Panel B -- Side-by-side bars comparing the accuracy drop (pp) per task for
each model. Directly shows the three-regime pattern is architecture-independent.

Usage: python figures/fig_robustness_comparison.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from style import (
    TASKS,
    TASK_COLOR_MAP,
    DOUBLE_COL,
    PALETTE,
    apply_style,
)

LLAMA_PATH = Path(__file__).resolve().parent.parent / "output" / "robustness" / "robustness_results.json"
MISTRAL_PATH = Path(__file__).resolve().parent.parent / "output" / "robustness_mistral" / "robustness_results.json"
OUT_DIR = Path(__file__).resolve().parent

TASK_ABBREV = ["FG", "RC", "CL", "CA", "FA"]

MODEL_LLAMA = "LLaMA-8B"
MODEL_MISTRAL = "Mistral-7B"
COLOR_LLAMA = "#05F140"
COLOR_MISTRAL = "#AFB3F7"


def load_results(path):
    if not path.exists():
        print(f"Missing data: {path}")
        sys.exit(1)
    with open(path) as f:
        return json.load(f)


def main():
    apply_style()

    llama = load_results(LLAMA_PATH)
    mistral = load_results(MISTRAL_PATH)

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2,
        figsize=(DOUBLE_COL * 1.2, 2.8),
        gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.3},
    )

    n_tasks = len(TASKS)
    y_positions = np.arange(n_tasks)[::-1]

    # Panel A: Connected dot plot with both models

    y_offset_llama = 0.12
    y_offset_mistral = -0.12

    for i, (task, abbrev) in enumerate(zip(TASKS, TASK_ABBREV)):
        y = y_positions[i]
        color = TASK_COLOR_MAP[task]

        # LLaMA
        if task in llama and llama[task].get("canonical_accuracy") is not None:
            canon_l = llama[task]["canonical_accuracy"]
            rand_l = llama[task]["randomized_accuracy"]
            yl = y + y_offset_llama

            ax_a.plot(
                [canon_l, rand_l], [yl, yl],
                color=COLOR_LLAMA, linewidth=2.5, alpha=0.8, zorder=3,
            )
            ax_a.scatter(
                canon_l, yl, marker="o", s=50, facecolors=COLOR_LLAMA,
                edgecolors="white", linewidths=0.5, zorder=4,
            )
            ax_a.scatter(
                rand_l, yl, marker="o", s=50, facecolors="white",
                edgecolors=COLOR_LLAMA, linewidths=1.2, zorder=4,
            )

        # Mistral
        if task in mistral and mistral[task].get("canonical_accuracy") is not None:
            canon_m = mistral[task]["canonical_accuracy"]
            rand_m = mistral[task]["randomized_accuracy"]
            ym = y + y_offset_mistral

            ax_a.plot(
                [canon_m, rand_m], [ym, ym],
                color=COLOR_MISTRAL, linewidth=2.5, alpha=0.8, linestyle="--", zorder=3,
            )
            ax_a.scatter(
                canon_m, ym, marker="s", s=45, facecolors=COLOR_MISTRAL,
                edgecolors="white", linewidths=0.5, zorder=4,
            )
            ax_a.scatter(
                rand_m, ym, marker="s", s=45, facecolors="white",
                edgecolors=COLOR_MISTRAL, linewidths=1.2, zorder=4,
            )

    ax_a.set_yticks(y_positions)
    ax_a.set_yticklabels(TASK_ABBREV, fontsize=9)
    ax_a.set_xlabel("Accuracy", fontsize=9)
    ax_a.set_xlim(-0.05, 1.05)
    ax_a.set_ylim(-0.6, n_tasks - 0.4)
    ax_a.set_title("A.  Canonical vs. Randomized", loc="left", fontweight="bold", fontsize=9)

    # Legend for Panel A
    legend_elements = [
        plt.Line2D([0, 1], [0, 0], marker="o", color=COLOR_LLAMA, linewidth=2.5,
                    markerfacecolor=COLOR_LLAMA, markeredgecolor="white", markersize=6,
                    label=f"{MODEL_LLAMA} (solid)"),
        plt.Line2D([0, 1], [0, 0], marker="s", color=COLOR_MISTRAL, linewidth=2.5,
                    linestyle="--", markerfacecolor=COLOR_MISTRAL, markeredgecolor="white",
                    markersize=6, label=f"{MODEL_MISTRAL} (dashed)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="gray",
                    markeredgecolor="gray", markersize=5, label="Canonical"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
                    markeredgecolor="gray", markersize=5, markeredgewidth=0.7,
                    label="Randomized"),
    ]
    ax_a.legend(handles=legend_elements, loc="upper left", fontsize=8,
                handlelength=3.5)

    # Panel B: Side-by-side bars of drop (pp)

    x = np.arange(n_tasks)
    bar_w = 0.32

    llama_drops = []
    mistral_drops = []
    for task in TASKS:
        # LLaMA drop
        if task in llama and "accuracy_drop" in llama[task]:
            llama_drops.append(-llama[task]["accuracy_drop"] * 100)
        else:
            canon = llama[task]["canonical_accuracy"]
            rand = llama[task]["randomized_accuracy"]
            llama_drops.append(-(canon - rand) * 100)

        # Mistral drop
        if "drop_pp" in mistral[task]:
            mistral_drops.append(mistral[task]["drop_pp"])
        else:
            canon = mistral[task]["canonical_accuracy"]
            rand = mistral[task]["randomized_accuracy"]
            mistral_drops.append(-(canon - rand) * 100)

    llama_drops = np.array(llama_drops)
    mistral_drops = np.array(mistral_drops)

    ax_b.bar(
        x - bar_w / 2, llama_drops, bar_w,
        color=COLOR_LLAMA, edgecolor="none", alpha=0.85,
        label=MODEL_LLAMA,
    )
    ax_b.bar(
        x + bar_w / 2, mistral_drops, bar_w,
        color=COLOR_MISTRAL, edgecolor="none", alpha=0.85,
        label=MODEL_MISTRAL,
    )

    ax_b.axhline(0, color="k", linewidth=0.4, zorder=0)

    # Annotations removed for cleaner presentation

    ax_b.set_xticks(x)
    ax_b.set_xticklabels(TASK_ABBREV, fontsize=9)
    ax_b.set_xlabel("Parsing Task", fontsize=9)
    ax_b.set_ylabel("Accuracy Drop (pp)", fontsize=9)
    ax_b.set_title("B.  Drop per Task", loc="left", fontweight="bold", fontsize=9)
    ax_b.legend(fontsize=7, loc="lower left")

    fig.savefig(OUT_DIR / "fig_robustness_comparison.png")
    fig.savefig(OUT_DIR / "fig_robustness_comparison.svg")
    plt.close(fig)
    print(f"Saved: {OUT_DIR / 'fig_robustness_comparison.png'}")
    print(f"Saved: {OUT_DIR / 'fig_robustness_comparison.svg'}")


if __name__ == "__main__":
    main()
