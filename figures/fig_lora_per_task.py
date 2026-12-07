"""
Per-task LoRA rank/alpha sensitivity analysis.

Panel A: accuracy vs effective learning rate (eta_eff = lr * alpha / rank) per task.
Panel B: per-task accuracy range across all LoRA configs (sensitivity bar chart).

Prints a summary table with optimal eta_eff, accuracy range, and Spearman
correlation between eta_eff and accuracy for each task.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from style import (
    TASKS,
    TASK_LABELS,
    TASK_COLOR_MAP,
    TASK_MARKERS,
    DOUBLE_COL,
    apply_style,
)

BASE_LR = 1e-4
DATA_DIR = Path(__file__).parent.parent / "output" / "ablation_lora"
OUT_PATH = Path(__file__).parent / "fig_lora_per_task.png"


def load_results() -> list[dict]:
    """Load all available LoRA ablation results."""
    records = []
    for config_dir in sorted(DATA_DIR.iterdir()):
        results_file = config_dir / "results.json"
        if not results_file.exists():
            continue
        name = config_dir.name
        parts = name.split("_")
        rank = int(parts[0][1:])
        alpha = int(parts[1][1:])
        eta_eff = BASE_LR * alpha / rank

        with open(results_file) as f:
            data = json.load(f)

        record = {"rank": rank, "alpha": alpha, "eta_eff": eta_eff, "name": name}
        for task in TASKS:
            record[task] = data[task]["accuracy"]
        records.append(record)
    return records


def main():
    apply_style()
    records = load_results()
    if not records:
        print("No results found.")
        return

    n = len(records)
    print(f"Loaded {n} LoRA configurations.\n")

    eta_effs = np.array([r["eta_eff"] for r in records])
    sort_idx = np.argsort(eta_effs)
    eta_sorted = eta_effs[sort_idx]

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(DOUBLE_COL, 2.6),
        gridspec_kw={"width_ratios": [2.2, 1], "wspace": 0.35},
    )

    # Panel A: per-task accuracy vs eta_eff
    for i, task in enumerate(TASKS):
        accs = np.array([r[task] for r in records])
        accs_sorted = accs[sort_idx]
        color = TASK_COLOR_MAP[task]
        marker = TASK_MARKERS[i]

        ax_a.scatter(
            eta_sorted, accs_sorted,
            color=color, marker=marker, s=22, zorder=3,
            linewidths=0.4, edgecolors="k", alpha=0.85,
        )
        ax_a.plot(
            eta_sorted, accs_sorted,
            color=color, linewidth=1.0, alpha=0.5, zorder=2,
        )

    ax_a.set_xscale("log")
    ax_a.set_xlabel(r"Effective Learning Rate $\eta_{\mathrm{eff}} = \mathrm{lr} \times \alpha / r$",
                     fontsize=9)
    ax_a.set_ylabel("Accuracy", fontsize=9)
    ax_a.set_ylim(None, 1.005)
    ax_a.tick_params(labelsize=8)

    handles = [
        plt.Line2D([0], [0], color=TASK_COLOR_MAP[t], marker=TASK_MARKERS[i],
                    markersize=5, linewidth=3.0, label=TASK_LABELS[i])
        for i, t in enumerate(TASKS)
    ]
    ax_a.legend(handles=handles, loc="upper left", fontsize=8, ncol=1)
    ax_a.set_title("A.", loc="left", fontweight="bold", fontsize=10)

    # Panel B: per-task accuracy range (max - min) as horizontal bar
    ranges = []
    for task in TASKS:
        accs = [r[task] for r in records]
        ranges.append(max(accs) - min(accs))

    y_pos = np.arange(len(TASKS))
    colors = [TASK_COLOR_MAP[t] for t in TASKS]
    bars = ax_b.barh(y_pos, ranges, color=colors, edgecolor="k", linewidth=0.4, height=0.6)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(TASK_LABELS, fontsize=9)
    ax_b.set_xlabel("Accuracy Range (max \u2212 min)", fontsize=9)
    ax_b.set_ylabel("Parsing Task", fontsize=9)
    ax_b.set_title("B.", loc="left", fontweight="bold", fontsize=10)
    ax_b.tick_params(labelsize=8)
    ax_b.invert_yaxis()

    # Annotate bars with values
    for bar, val in zip(bars, ranges):
        ax_b.text(
            bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va="center", fontsize=8,
        )

    fig.savefig(OUT_PATH)
    fig.savefig(OUT_PATH.with_suffix(".svg"))
    print(f"Figure saved to {OUT_PATH}\n")
    plt.close(fig)

    # Summary table
    header = f"{'Task':<20} {'Best eta_eff':>12} {'Best r/a':>10} {'Max acc':>9} {'Min acc':>9} {'Range':>8} {'Spearman r':>11} {'p-value':>9}"
    print(header)
    print("-" * len(header))

    for i, task in enumerate(TASKS):
        accs = np.array([r[task] for r in records])
        best_idx = np.argmax(accs)
        best_rec = records[best_idx]
        acc_range = accs.max() - accs.min()
        rho, pval = stats.spearmanr(eta_effs, accs)

        print(
            f"{TASK_LABELS[i]:<20} {best_rec['eta_eff']:>12.6f} "
            f"r{best_rec['rank']}/a{best_rec['alpha']:>3} "
            f"{accs.max():>9.4f} {accs.min():>9.4f} {acc_range:>8.4f} "
            f"{rho:>+11.3f} {pval:>9.4f}"
        )

    # Additional: variance analysis
    print("\nVariance of accuracy across configs:")
    for i, task in enumerate(TASKS):
        accs = [r[task] for r in records]
        print(f"  {TASK_LABELS[i]:<20} var={np.var(accs):.6f}  std={np.std(accs):.4f}")


if __name__ == "__main__":
    main()
