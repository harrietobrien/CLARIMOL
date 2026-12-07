"""
Figure: Causal head ablation analysis.

Panel A -- Grouped bar chart showing intact vs ring-ablated vs random-control
accuracy per task. Ring-ablated bars in red/orange, random control as gray with
error bars. The RC bar is annotated with the -10.0 pp delta.

Panel B -- Delta plot showing (ring_ablation_drop - random_control_drop) per
task, isolating the causal effect. RC has the largest negative bar, confirming
functional specialization of ring-circuit heads.

Key finding: RC drops 10 pp under ring ablation vs 1.7 pp under random control,
a 6x differential. FG is barely affected (-0.4 pp).

Usage: python figures/fig_causal_ablation.py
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
    SINGLE_COL,
    PALETTE,
    apply_style,
)

DATA_PATH = Path(__file__).resolve().parent.parent / "output" / "ablation_heads" / "ablation_results.json"
OUT_DIR = Path(__file__).resolve().parent

TASK_ABBREV = ["FG", "RC", "CL", "CA", "FA"]


def load_data():
    if not DATA_PATH.exists():
        print(f"Missing data: {DATA_PATH}")
        sys.exit(1)
    with open(DATA_PATH) as f:
        return json.load(f)


def main():
    apply_style()
    data = load_data()

    intact_acc = []
    ring_acc = []
    rand_mean = []
    rand_std = []

    for task in TASKS:
        intact_acc.append(data["no_ablation"][task]["accuracy"])
        ring_acc.append(data["ring_circuit"][task]["accuracy"])
        rand_mean.append(data["random_controls"][task]["accuracy_mean"])
        rand_std.append(data["random_controls"][task]["accuracy_std"])

    intact_acc = np.array(intact_acc)
    ring_acc = np.array(ring_acc)
    rand_mean = np.array(rand_mean)
    rand_std = np.array(rand_std)

    ring_drop = (ring_acc - intact_acc) * 100
    rand_drop = (rand_mean - intact_acc) * 100
    causal_effect = ring_drop - rand_drop

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2,
        figsize=(SINGLE_COL * 2, 2.4),
        gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.40},
    )

    # Panel A: Grouped bar chart

    n_tasks = len(TASKS)
    x = np.arange(n_tasks)
    bar_w = 0.24

    bars_intact = ax_a.bar(
        x - bar_w, intact_acc, bar_w,
        color="#00CC66", edgecolor="none", alpha=0.85,
        label="Intact",
    )
    bars_ring = ax_a.bar(
        x, ring_acc, bar_w,
        color="#FF6B6B", edgecolor="none", alpha=0.85,
        label="Ring-ablated",
    )
    bars_rand = ax_a.bar(
        x + bar_w, rand_mean, bar_w,
        yerr=rand_std, capsize=2, error_kw={"linewidth": 0.6, "capthick": 0.6},
        color="#56B4E9", edgecolor="none", alpha=0.85,
        label="Random ctrl",
    )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(TASK_ABBREV)
    ax_a.set_xlabel("Parsing Task")
    ax_a.set_ylabel("Accuracy")
    ax_a.set_ylim(0.70, 1.02)
    ax_a.legend(fontsize=5.5, loc="upper right", ncol=1)
    ax_a.set_title("A   Ablation Accuracy", loc="left", fontweight="bold")

    # Panel B: Causal effect (differential drop)

    bar_colors = [TASK_COLOR_MAP[t] for t in TASKS]

    bars_causal = ax_b.bar(
        x, causal_effect, 0.55,
        color=bar_colors, edgecolor="none", alpha=0.85,
    )

    ax_b.axhline(0, color="k", linewidth=0.4, zorder=0)

    for i, (val, abbrev) in enumerate(zip(causal_effect, TASK_ABBREV)):
        va = "top" if val < 0 else "bottom"
        offset = -0.4 if val < 0 else 0.4
        ax_b.text(
            i, val + offset, f"{val:+.1f}",
            fontsize=5.5, ha="center", va=va, fontweight="bold",
        )

    ax_b.set_xticks(x)
    ax_b.set_xticklabels(TASK_ABBREV)
    ax_b.set_xlabel("Parsing Task")
    ax_b.set_ylabel("Causal Effect (pp)")
    ax_b.set_title("B   Ring vs. Random DFRN", loc="left", fontweight="bold")

    y_min = min(causal_effect) - 2
    y_max = max(causal_effect) + 2
    ax_b.set_ylim(y_min, y_max)

    fig.savefig(OUT_DIR / "fig_causal_ablation.png")
    fig.savefig(OUT_DIR / "fig_causal_ablation.svg")
    plt.close(fig)
    print(f"Saved: {OUT_DIR / 'fig_causal_ablation.png'}")
    print(f"Saved: {OUT_DIR / 'fig_causal_ablation.svg'}")


if __name__ == "__main__":
    main()
