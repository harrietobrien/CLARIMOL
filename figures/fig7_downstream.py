"""
Figure 7: Downstream transfer — dumbbell plot comparing conditions.
Color-coded by metric (Exact Match, BLEU, Validity).
Each task is a row; dots show Pre-trained vs Fine-tune.

Usage: python figures/fig7_downstream.py \
       --pretrained output/downstream_pretrained \
       --baseline output/baselines
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import SINGLE_COL, apply_style

DOWNSTREAM_TASKS = ["retrosynthesis", "forward_reaction_prediction", "reagent_prediction"]
TASK_LABELS = ["Retro-\nsynthesis", "Forward\nReaction", "Reagent\nPrediction"]
METRICS = ["exact_match", "bleu", "validity"]
METRIC_LABELS = ["Exact Match", "BLEU", "Validity"]

# Color pairs: (pretrained, fine-tune) per metric
METRIC_COLORS = {
    "exact_match": ("#00AA55", "#7FDFB0"),   # dark/light green (Intact palette)
    "bleu":        ("#E04040", "#FF9999"),    # dark/light pink (Ring-ablated palette)
    "validity":    ("#3A8FCC", "#9DD4F0"),    # dark/light blue (Random ctrl palette)
}


def load_downstream(results_dir, prefix=""):
    data = {}
    for task in DOWNSTREAM_TASKS:
        rp = results_dir / f"{prefix}{task}" / "results.json"
        if not rp.exists():
            rp = results_dir / task / "results.json"
        if rp.exists():
            d = json.load(open(rp))
            if task in d:
                data[task] = d[task]
            else:
                data[task] = d
    return data


def get_metric(data, task, metric):
    if task not in data:
        return 0
    d = data[task]
    if metric in d:
        return d[metric]
    alt = {"exact_match": "exact", "bleu": "bleu_score"}.get(metric, metric)
    return d.get(alt, 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained", type=Path, default=Path("output/downstream_pretrained"))
    parser.add_argument("--baseline", type=Path, default=Path("output/baselines"))
    parser.add_argument("--output", type=Path, default=Path("figures/fig7_downstream.png"))
    args = parser.parse_args()

    apply_style()

    pretrained = load_downstream(args.pretrained)
    direct = load_downstream(args.baseline, prefix="downstream_only_")

    if not pretrained and not direct:
        print("No downstream results found")
        return

    n_tasks = len(DOWNSTREAM_TASKS)
    n_metrics = len(METRICS)

    fig, ax = plt.subplots(figsize=(SINGLE_COL * 1.4, 2.8))

    # Each task gets a y-position; metrics are offset vertically within each task
    metric_offsets = [-0.2, 0.0, 0.2]

    for ti, (task, tlabel) in enumerate(zip(DOWNSTREAM_TASKS, TASK_LABELS)):
        for mi, (metric, mlabel) in enumerate(zip(METRICS, METRIC_LABELS)):
            pval = get_metric(pretrained, task, metric)
            dval = get_metric(direct, task, metric)
            y = ti + metric_offsets[mi]
            c_pre, c_ft = METRIC_COLORS[metric]

            # Connecting line
            ax.plot([pval, dval], [y, y], color="#CCCCCC", linewidth=1.2, zorder=1)

            # Pre-trained (filled)
            ax.scatter(pval, y, color=c_pre, s=35, zorder=3,
                       edgecolor="black", linewidth=0.4)
            # Fine-tune (lighter shade)
            ax.scatter(dval, y, color=c_ft, s=35, zorder=3,
                       edgecolor="black", linewidth=0.4)

            # Delta annotation
            delta = dval - pval
            if abs(delta) > 0.003:
                mid_x = max(pval, dval) + 0.02
                ax.text(mid_x, y, f"+{delta:.3f}", fontsize=6,
                        va="center", ha="left", color="black")

    ax.set_yticks(range(n_tasks))
    ax.set_yticklabels(TASK_LABELS, fontsize=8)
    ax.set_ylim(n_tasks - 0.5, -0.5)
    ax.set_xlim(0, 1.18)
    ax.set_xlabel("Score", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.axvline(x=0, color="#E0E0E0", linewidth=0.6, linestyle="--", zorder=0)

    # Legend: 3 metric color pairs × 2 conditions
    legend_elements = []
    for metric, mlabel in zip(METRICS, METRIC_LABELS):
        c_pre, c_ft = METRIC_COLORS[metric]
        legend_elements.append(
            Line2D([0], [0], marker="o", color="w", markerfacecolor=c_pre,
                   markeredgecolor="black", markeredgewidth=0.4,
                   markersize=6, label=f"{mlabel} (pre-trained)")
        )
        legend_elements.append(
            Line2D([0], [0], marker="o", color="w", markerfacecolor=c_ft,
                   markeredgecolor="black", markeredgewidth=0.4,
                   markersize=6, label=f"{mlabel} (fine-tune)")
        )

    ax.legend(handles=legend_elements, fontsize=6, loc="lower center",
              bbox_to_anchor=(0.5, 1.12), ncol=3, frameon=False,
              columnspacing=0.8)

    plt.tight_layout(rect=[0, 0, 1, 0.88])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".svg"), bbox_inches="tight")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
