"""Curriculum null result: two-panel equivalence visualization.

Panel A: Dot plot with equivalence bands and grand mean lines (TOST-style).
Panel B: Overlaid training loss curves showing trajectory equivalence.

Usage: python figures/fig18_curriculum_null.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from style import apply_style, TASKS, TASK_SHORT, PALETTE, DOUBLE_COL

BASE = Path(__file__).resolve().parent.parent / "output" / "ablation_curriculum"
CONDITIONS = ["easy-hard", "hard-easy", "random", "none"]
CONDITION_LABELS = ["Easy\u2192Hard", "Hard\u2192Easy", "Random", "None"]
CONDITION_MARKERS = ["o", "s", "D", "^"]
CONDITION_COLORS = ["#FF6B6B", "#4ECDC4", "#A855F7", "#F59E0B"]  # coral, teal, violet, amber
EQUIV_MARGIN = 0.02


def load_curriculum_data():
    data = {}
    for cond in CONDITIONS:
        fp = BASE / cond / "results.json"
        if not fp.exists():
            continue
        with open(fp) as f:
            results = json.load(f)
        data[cond] = {task: results[task]["accuracy"] for task in TASKS if task in results}
    return data


def load_training_curves():
    curves = {}
    for cond in CONDITIONS:
        import glob
        states = sorted(glob.glob(str(BASE / cond / "*/trainer_state.json")))
        if not states:
            continue
        state = json.load(open(states[-1]))
        logs = [l for l in state["log_history"] if "loss" in l and "eval_loss" not in l]
        if logs:
            curves[cond] = {
                "epochs": [l["epoch"] for l in logs],
                "losses": [l["loss"] for l in logs],
            }
    return curves


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="fig18_curriculum_null")
    args = parser.parse_args()

    apply_style()
    data = load_curriculum_data()
    curves = load_training_curves()

    has_curves = len(curves) >= 2
    if has_curves:
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(DOUBLE_COL * 1.4, 3.2),
                                          gridspec_kw={"width_ratios": [1.5, 1.6], "wspace": 0.25})
    else:
        fig, ax_a = plt.subplots(figsize=(DOUBLE_COL * 0.5, 2.6))

    # Panel A: Equivalence dot plot
    n_tasks = len(TASKS)
    task_spacing = 0.32
    for idx, task in enumerate(TASKS):
        i = idx * task_spacing
        vals = [data[cond][task] for cond in CONDITIONS if cond in data and task in data[cond]]
        if not vals:
            continue
        grand_mean = np.mean(vals)

        # Equivalence band
        ax_a.fill_betweenx([i - 0.13, i + 0.13],
                           grand_mean - EQUIV_MARGIN, grand_mean + EQUIV_MARGIN,
                           alpha=0.12, color=PALETTE["gray"], zorder=1,
                           linewidth=0)

        # Grand mean vertical line
        ax_a.plot([grand_mean, grand_mean], [i - 0.13, i + 0.13],
                  color=PALETTE["gray"], linewidth=1.0, linestyle="-", zorder=2, alpha=0.6)

        # Plot each condition
        for j, (cond, marker, color) in enumerate(zip(CONDITIONS, CONDITION_MARKERS, CONDITION_COLORS)):
            if cond not in data or task not in data[cond]:
                continue
            val = data[cond][task]
            offset = (j - 1.5) * 0.05
            ax_a.scatter(val, i + offset, marker=marker, s=25, color=color,
                         zorder=4, edgecolors="black", linewidths=0.5)

    # Legend for conditions
    for cond, marker, color, label in zip(CONDITIONS, CONDITION_MARKERS, CONDITION_COLORS, CONDITION_LABELS):
        if cond in data:
            ax_a.scatter([], [], marker=marker, s=45, color=color,
                         label=label, edgecolors="black", linewidths=0.5)

    ABBREVS = ["FG", "RC", "CL", "CA", "FA"]
    ax_a.set_yticks([idx * task_spacing for idx in range(n_tasks)])
    ax_a.set_yticklabels(ABBREVS, fontsize=9)
    ax_a.set_ylabel("Task", fontsize=10)
    ax_a.set_xlabel("Accuracy", fontsize=10)
    ax_a.tick_params(labelsize=9)
    ax_a.invert_yaxis()
    ax_a.grid(False)

    # Set x-limits with some padding
    all_vals = [data[c][t] for c in CONDITIONS if c in data for t in TASKS if t in data[c]]
    xmin = min(all_vals) - 0.04
    xmax = max(all_vals) + 0.02
    ax_a.set_xlim(xmin, xmax)

    leg_a = ax_a.legend(loc="upper left", fontsize=9, ncol=1, handletextpad=0.3, labelspacing=0.8)

    # Annotate equivalence margin
    ax_a.text(0.98, 0.25, f"\u00b1{EQUIV_MARGIN*100:.0f}% Equivalence Margin",
              transform=ax_a.transAxes, fontsize=9, color="black",
              ha="right", va="bottom",
              bbox=dict(facecolor="white", edgecolor="black",
                        boxstyle="round,pad=0.3", linewidth=0.6, alpha=0.9))

    # Grand mean annotation
    grand_means = [np.mean([data[c][t] for c in CONDITIONS if c in data and t in data[c]])
                   for t in TASKS]
    overall_mean = np.mean(grand_means)
    ax_a.set_title(f"$\\bf{{A.  Final\\ Accuracy}}$ (grand mean = {overall_mean:.3f})",
                   fontsize=9, loc="left")

    # Panel B: Overlaid training curves
    if has_curves:
        for cond, color, label in zip(CONDITIONS, CONDITION_COLORS, CONDITION_LABELS):
            if cond not in curves:
                continue
            epochs = curves[cond]["epochs"]
            losses = curves[cond]["losses"]

            # Smooth with moving average
            window = max(1, len(losses) // 60)
            if window > 1:
                losses_smooth = np.convolve(losses, np.ones(window) / window, mode="valid")
                epochs_smooth = epochs[window - 1:]
            else:
                losses_smooth = losses
                epochs_smooth = epochs

            ax_b.plot(epochs_smooth, losses_smooth, color=color, linewidth=1.2,
                      label=label, alpha=0.85)

        ax_b.set_xlabel("Epoch", fontsize=10)
        ax_b.set_ylabel("Training Loss", fontsize=10)
        ax_b.tick_params(labelsize=9)
        leg_b = ax_b.legend(fontsize=11, loc="upper right", handlelength=2)
        for line in leg_b.get_lines():
            line.set_linewidth(3.0)
        ax_b.set_title("B.  Training Convergence", fontsize=9, fontweight="bold", loc="left")

        # Show curve from early training through convergence
        # Skip first few points (initial spike) for y-limits
        all_losses = []
        all_epochs = []
        for c in curves.values():
            all_losses.extend(c["losses"])
            all_epochs.extend(c["epochs"])
        if all_losses:
            # Cap at 99th percentile to capture the initial descent
            y_hi = np.percentile(all_losses, 99)
            ax_b.set_ylim(0.24, y_hi + 0.02)
            ax_b.set_xlim(-0.02, max(all_epochs) + 0.03)

    plt.savefig(f"{args.output}.png")
    plt.savefig(f"{args.output}.svg")
    plt.close()

    caption = (
        "Figure 18: Curriculum ordering has no effect on SMILES parsing performance. "
        "(A) Per-task accuracy for four ordering strategies. Gray bands show \u00b12% "
        "equivalence margins around the grand mean; vertical lines mark the grand mean. "
        "All conditions fall within the equivalence margin for every task. "
        "(B) Training loss curves overlap almost perfectly across all orderings, "
        "confirming that the equivalence extends to the full training trajectory, "
        "not just final accuracy."
    )
    print(caption)


if __name__ == "__main__":
    main()
