"""
Figure 10: Accuracy vs SMILES length analysis.
Heatmap showing how accuracy degrades with molecule complexity.
Bins molecules by SMILES string length and shows per-task accuracy.

Usage: python figures/fig10_accuracy_vs_length.py --results-dir output/multi_seed
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from style import TASKS, TASK_SHORT, TASK_COLOR_MAP, TASK_MARKERS, DOUBLE_COL, apply_style


def labels():
    t = [i.split("_") for i in TASKS]
    x = [" ".join(i) for i in t]
    return [a.title() for a in x]

LABELS = labels()

def load_test_data(data_dir):
    """Load test data to get SMILES lengths per task."""
    samples = {}
    for task in TASKS:
        fp = data_dir / f"{task}.json"
        if fp.exists():
            with open(fp) as f:
                samples[task] = json.load(f)
    return samples


def bin_by_length(samples, bins):
    """Bin samples by SMILES length."""
    binned = {b: [] for b in range(len(bins) - 1)}
    for sample in samples:
        smiles = sample.get("smiles", sample.get("input", ""))
        slen = len(smiles)
        for bi in range(len(bins) - 1):
            if bins[bi] <= slen < bins[bi + 1]:
                binned[bi].append(sample)
                break
    return binned


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/test"))
    parser.add_argument("--output", type=Path, default=Path("figures/fig10_accuracy_vs_length.png"))
    args = parser.parse_args()

    apply_style()

    test_data = load_test_data(args.data_dir)
    if not test_data:
        print(f"No test data in {args.data_dir}")
        return

    fig, ax = plt.subplots(figsize=(DOUBLE_COL * 0.7, 2.5))

    x_grid = np.linspace(10, 120, 300)

    # Plot tasks with most-overlapping last so they remain visible.
    # Fragment Assembly and Canonicalization have distinct distributions;
    # FG, Ring, Chain nearly overlap, so draw FG last.
    plot_order = ["fragment_assembly", "canonicalization", "chain_length",
                  "ring_counting", "functional_group"]
    linestyles = {
        "functional_group": "-",
        "ring_counting": "--",
        "chain_length": "-",
        "canonicalization": "-",
        "fragment_assembly": "-",
    }

    for task in plot_order:
        if task not in test_data:
            continue
        label = TASK_SHORT[TASKS.index(task)]
        samples = test_data[task]
        lengths = np.array([len(s.get("smiles", s.get("input", ""))) for s in samples])
        lengths = lengths[lengths > 0]

        if len(lengths) < 5:
            continue

        kde = gaussian_kde(lengths, bw_method=0.3)
        density = kde(x_grid)
        ax.plot(x_grid, density, color=TASK_COLOR_MAP[task], linewidth=1,
                linestyle=linestyles[task], label=label)
        ax.fill_between(x_grid, density, alpha=0.06, color=TASK_COLOR_MAP[task])

    ax.set_xlabel("SMILES String Length (characters)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=6, ncol=1, loc="upper right")
    ax.set_xlim(0, 110)
    ax.set_ylim(bottom=0)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    fig.savefig(args.output.with_suffix(".svg"))
    # fig.savefig(args.output.with_suffix(".pdf"))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
