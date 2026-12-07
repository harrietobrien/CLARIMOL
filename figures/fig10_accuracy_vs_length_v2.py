"""
Figure 10: SMILES length distributions — ridgeline plot with KDE smoothing.
Confirms all five tasks draw from the same molecular-length distribution.

Usage: python figures/fig10_accuracy_vs_length_v2.py --data-dir data/test
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from style import TASKS, TASK_COLOR_MAP, SINGLE_COL, apply_style

ABBREVS = ["FG", "RC", "CL", "CA", "FA"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/test"))
    parser.add_argument("--output", type=Path, default=Path("figures/fig10_accuracy_vs_length_v2.png"))
    args = parser.parse_args()

    apply_style()

    n_tasks = len(TASKS)
    overlap = 0.4
    fig, ax = plt.subplots(figsize=(SINGLE_COL * 1.6, 3.2))

    x_grid = np.linspace(5, 120, 300)

    for i, (task, abbrev) in enumerate(zip(reversed(TASKS), reversed(ABBREVS))):
        fp = args.data_dir / f"{task}.json"
        if not fp.exists():
            continue

        samples = json.load(open(fp))
        lengths = np.array([len(s.get("smiles", s.get("input", ""))) for s in samples])
        color = TASK_COLOR_MAP[task]

        kde = gaussian_kde(lengths, bw_method=0.25)
        density = kde(x_grid)
        density = density / density.max() * 0.85

        baseline = i * (1 - overlap)
        ax.fill_between(x_grid, baseline, baseline + density,
                        color=color, alpha=0.3, edgecolor=color, linewidth=0.8)
        ax.plot(x_grid, baseline + density, color=color, linewidth=1.0)

        ax.text(100, baseline + 0.30, abbrev, fontsize=9, fontweight="bold",
                color=color, va="center", ha="left",
                bbox=dict(facecolor="white", edgecolor=color, boxstyle="round,pad=0.2",
                          linewidth=0.6, alpha=0.9))

        median_len = np.median(lengths)
        ax.axvline(x=median_len, ymin=(baseline) / (n_tasks * (1 - overlap) + 0.5),
                   ymax=(baseline + 0.4) / (n_tasks * (1 - overlap) + 0.5),
                   color=color, linewidth=0.6, linestyle="--", alpha=0.6)

    ax.set_xlim(0, 125)
    ax.set_ylim(-0.1, n_tasks * (1 - overlap) + 0.9)
    ax.set_yticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    ax.set_xlabel("SMILES String Length (Characters)", fontsize=9)
    ax.tick_params(labelsize=8)
    # Single-panel figure — no panel label needed

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    fig.savefig(args.output.with_suffix(".svg"))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
