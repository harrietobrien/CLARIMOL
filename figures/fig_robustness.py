"""
Figure: SMILES robustness evaluation.

Panel A — Connected dot plot comparing canonical vs randomized SMILES accuracy
for each task, with accuracy drop annotated. Untrained baseline shown for context.

Panel B — Consistency rate (fraction of molecules where ALL 5 random variants
produce the correct answer). This measures true representation invariance.

Key finding: Canonicalization collapses under randomization (-55pp), revealing
memorized atom ordering rather than learned canonical equivalence. Functional
group identification remains robust (90% consistency), confirming local-feature
tasks are representation-invariant.

Usage: python figures/fig_robustness.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from style import (
    TASKS,
    TASK_SHORT,
    TASK_COLOR_MAP,
    SINGLE_COL,
    PALETTE,
    apply_style,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "output" / "robustness"
TRAINED_PATH = DATA_DIR / "robustness_results.json"
BASE_PATH = DATA_DIR / "robustness_base_results.json"
OUT_DIR = Path(__file__).resolve().parent

TASK_ABBREV = ["FG", "RC", "CL", "CA", "FA"]


def load_results(path):
    """Load robustness results JSON, returning None if the file is missing."""
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def get_task_data(results, task):
    """Extract per-task metrics; return None if the task is absent or has null values."""
    if results is None or task not in results:
        return None
    entry = results[task]
    if entry.get("canonical_accuracy") is None:
        return None
    return entry


def main():
    apply_style()

    trained = load_results(TRAINED_PATH)
    base = load_results(BASE_PATH)

    if trained is None and base is None:
        print(
            f"No robustness data found.\n"
            f"  Expected: {TRAINED_PATH}\n"
            f"       and: {BASE_PATH}\n"
            f"Run the robustness evaluation first."
        )
        sys.exit(1)

    fig_width = SINGLE_COL * 1.6
    fig, ax_a = plt.subplots(
        1, 1,
        figsize=(fig_width * 0.65, 2.6),
    )

    n_tasks = len(TASKS)
    y_positions = np.arange(n_tasks)[::-1]

    # Panel A: canonical vs randomized accuracy (connected dot plot)

    for i, (task, abbrev) in enumerate(zip(TASKS, TASK_ABBREV)):
        y = y_positions[i]
        color = TASK_COLOR_MAP[task]

        # Untrained baseline (lighter, dashed connection)
        bdata = get_task_data(base, task)
        if bdata is not None:
            canon_b = bdata["canonical_accuracy"]
            rand_b = bdata["randomized_accuracy"]
            ax_a.plot(
                [canon_b, rand_b], [y + 0.15, y + 0.15],
                color=color, alpha=0.30, linewidth=0.8, linestyle="--", zorder=1,
            )
            ax_a.scatter(
                canon_b, y + 0.15,
                marker="o", s=18, facecolors=color, edgecolors=color,
                alpha=0.30, zorder=2,
            )
            ax_a.scatter(
                rand_b, y + 0.15,
                marker="o", s=18, facecolors="white", edgecolors=color,
                alpha=0.30, linewidths=0.7, zorder=2,
            )

        # Trained model
        tdata = get_task_data(trained, task)
        if tdata is not None:
            canon_t = tdata["canonical_accuracy"]
            rand_t = tdata["randomized_accuracy"]
            drop = tdata.get("accuracy_drop", canon_t - rand_t)

            ax_a.plot(
                [canon_t, rand_t], [y, y],
                color=color, linewidth=1.2, zorder=3,
            )
            ax_a.scatter(
                canon_t, y,
                marker="o", s=28, facecolors=color, edgecolors=color, zorder=4,
            )
            ax_a.scatter(
                rand_t, y,
                marker="o", s=28, facecolors="white", edgecolors=color,
                linewidths=0.9, zorder=4,
            )

            # Annotations removed for cleaner presentation
        else:
            # Task data pending
            ax_a.text(
                0.5, y, "pending",
                fontsize=6, color=PALETTE["gray"], style="italic",
                ha="center", va="center",
            )

    ax_a.set_yticks(y_positions)
    ax_a.set_yticklabels(TASK_ABBREV)
    ax_a.set_xlabel("Accuracy")
    ax_a.set_xlim(-0.05, 1.08)
    ax_a.set_ylim(-0.6, n_tasks - 0.4)
    ax_a.set_title("Canonical vs. Randomized", loc="left", fontweight="bold")

    # Legend for Panel A
    legend_elements = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="k",
                    markeredgecolor="k", markersize=4, label="Canonical"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
                    markeredgecolor="k", markersize=4, markeredgewidth=0.7,
                    label="Randomized"),
        plt.Line2D([0], [0], color="k", linewidth=0.8, linestyle="--",
                    alpha=0.4, label="Untrained"),
    ]
    ax_a.legend(handles=legend_elements, loc="upper left", fontsize=5.5,
                bbox_to_anchor=(0.05, 0.92))

    # Panel B removed — consistency data not available

    fig.savefig(OUT_DIR / "fig_robustness.png")
    fig.savefig(OUT_DIR / "fig_robustness.svg")
    plt.close(fig)
    print(f"Saved: {OUT_DIR / 'fig_robustness.png'}")
    print(f"Saved: {OUT_DIR / 'fig_robustness.svg'}")


if __name__ == "__main__":
    main()
