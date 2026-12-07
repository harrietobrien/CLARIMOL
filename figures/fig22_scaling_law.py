"""Dataset size scaling with power-law fits per task."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from style import apply_style, SINGLE_COL, TASKS, TASK_LABELS, TASK_COLOR_MAP, TASK_MARKERS

BASE = Path(__file__).resolve().parent.parent / "output" / "ablation_dataset_size"
SIZES = [10000, 25000, 50000, 100000, 250000]


def load_scaling_data():
    """Load accuracy per task per dataset size."""
    data = {task: [] for task in TASKS}
    valid_sizes = []

    for size in SIZES:
        fp = BASE / f"size_{size}" / "results.json"
        if not fp.exists():
            continue
        with open(fp) as f:
            results = json.load(f)
        valid_sizes.append(size)
        for task in TASKS:
            data[task].append(results[task]["accuracy"])

    return valid_sizes, data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="fig22_scaling_law")
    args = parser.parse_args()

    apply_style()
    sizes, data = load_scaling_data()

    fig, ax = plt.subplots(figsize=(SINGLE_COL * 1.3, SINGLE_COL * 1.0))

    log_sizes = np.log10(sizes)
    fit_info = []
    task_colors = [TASK_COLOR_MAP[t] for t in TASKS]

    ABBREVS = ["FG", "RC", "CL", "CA", "FA"]
    for i, (task, abbrev) in enumerate(zip(TASKS, ABBREVS)):
        accs = np.array(data[task])
        # Error rate = 1 - accuracy (avoid log(0) by clipping)
        errors = np.clip(1.0 - accs, 1e-4, 1.0)
        log_errors = np.log10(errors)

        # Plot data points
        ax.scatter(sizes, errors, marker="o", s=50,
                   color=task_colors[i], zorder=3, edgecolors="black", linewidths=0.3)

        # Fit power law: log(error) = slope * log(size) + intercept
        coeffs = np.polyfit(log_sizes, log_errors, 1)
        slope = coeffs[0]

        # Compute R-squared
        predicted = np.polyval(coeffs, log_sizes)
        ss_res = np.sum((log_errors - predicted) ** 2)
        ss_tot = np.sum((log_errors - np.mean(log_errors)) ** 2)
        r_sq = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        fit_info.append((abbrev, slope, r_sq))

        # Plot fit line (extend slightly)
        x_fit = np.linspace(np.log10(6000), np.log10(400000), 50)
        y_fit = np.polyval(coeffs, x_fit)
        ax.plot(10**x_fit, 10**y_fit, "-", color=task_colors[i], linewidth=1,
                label=f"{abbrev} (slope={slope:.2f})", alpha=0.8)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Training Set Size", fontsize=11)
    ax.set_ylabel("Error Rate (1 - Accuracy)", fontsize=11)
    ax.legend(loc="lower left", fontsize=9, ncol=1, handler_map={plt.Line2D: plt.matplotlib.legend_handler.HandlerLine2D(numpoints=1)})
    # Thicken legend lines
    leg = ax.get_legend()
    for line in leg.get_lines():
        line.set_linewidth(3.0)
    ax.set_title("Scaling Laws: Error Rate vs. Data Size", fontsize=11)

    # Set reasonable limits with extra room
    ax.set_xlim(6000, 400000)
    ax.set_ylim(0.003, 1.0)

    plt.tight_layout()
    out = Path(__file__).parent / args.output
    plt.savefig(f"{out}.png")
    plt.savefig(f"{out}.svg")
    plt.close()
    print(f"Saved {out}.png")

    # Print fit details
    print("Power-law exponents (slope of log-error vs. log-size):")
    for label, slope, r_sq in fit_info:
        print(f"  {label}: slope={slope:.3f}, R^2={r_sq:.3f}")
    print()

    caption = (
        "Figure 22: Scaling behavior per task on a log-log plot of error rate (1 - accuracy) "
        "vs. training set size. Lines: fitted power laws. Steeper negative slopes indicate "
        "greater data dependence. Canonicalization and fragment assembly show the steepest "
        "improvement with data, while functional group identification saturates earliest."
    )
    print(caption)


if __name__ == "__main__":
    main()
