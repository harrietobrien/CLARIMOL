"""
Figure 6: Learning rate effect by task difficulty.
Line plot showing how harder tasks benefit disproportionately from higher LR.

Usage: python figures/fig6_lr_by_task.py --results-dir output/ablation_lr
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from style import TASKS, TASK_LABELS, TASK_COLOR_MAP, TASK_MARKERS, DOUBLE_COL, apply_style

LRS = ["lr_1e-4", "lr_2e-4", "lr_5e-4"]
LR_LABELS = ["1e-4", "2e-4", "5e-4"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("output/ablation_lr"))
    parser.add_argument("--output", type=Path, default=Path("figures/fig6_lr_by_task.png"))
    args = parser.parse_args()

    apply_style()

    data = {}
    for lr in LRS:
        rp = args.results_dir / lr / "results.json"
        if rp.exists():
            data[lr] = json.load(open(rp))

    if not data:
        print(f"No results in {args.results_dir}")
        return

    fig, ax = plt.subplots(figsize=(DOUBLE_COL, DOUBLE_COL * 0.6))

    x = np.arange(len(LRS))
    for i, (task, label) in enumerate(zip(TASKS, TASK_LABELS)):
        vals = [data[lr][task]["accuracy"] for lr in LRS if lr in data and task in data[lr]]
        ax.plot(x[:len(vals)], vals, color=TASK_COLOR_MAP[task], marker="o",
                markersize=6, linewidth=3.0, label=label)

    ax.set_xticks(x)
    ax.set_xticklabels(LR_LABELS, fontsize=9)
    ax.set_xlabel("Learning Rate", fontsize=9)
    ax.set_ylabel("Accuracy", fontsize=9)
    ax.set_ylim(0.80, 1.0)
    ax.tick_params(labelsize=8)

    # Legend as a single horizontal row beneath the plot
    leg = ax.legend(fontsize=8, loc="lower center", ncol=3,
                    bbox_to_anchor=(0.5, 0.02), frameon=True, facecolor="white",
                    edgecolor="#cccccc", columnspacing=1.0)
    for line in leg.get_lines():
        line.set_linewidth(3.0)

    # Annotate the canonicalization improvement
    if "lr_1e-4" in data and "lr_5e-4" in data:
        c1 = data["lr_1e-4"]["canonicalization"]["accuracy"]
        c5 = data["lr_5e-4"]["canonicalization"]["accuracy"]
        delta = (c5 - c1) * 100
        # Place annotation directly beneath the data point
        ax.annotate(f"+{delta:.1f} pp", xy=(2, c5), xytext=(2, c5 - 0.025),
                    fontsize=8, color=TASK_COLOR_MAP["canonicalization"],
                    ha="center", va="top",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="0.6", lw=0.5),
                    arrowprops=dict(arrowstyle="-", color=TASK_COLOR_MAP["canonicalization"], lw=0.5))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".svg"), bbox_inches="tight")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
