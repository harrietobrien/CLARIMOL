"""
Figure 3 v2: Dataset size scaling curves (LLaMA-8B) with zero-shot baselines
for both LLaMA-8B and Qwen-7B. Broken y-axis to show near-zero baselines.

Usage: python figures/fig3_dataset_scaling_v2.py --results-dir output/ablation_dataset_size
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import TASKS, TASK_MARKERS, TASK_COLOR_MAP, SINGLE_COL, apply_style

SIZES = [10000, 25000, 50000, 100000, 250000]


LABELS = ["FG", "RC", "CL", "CA", "FA"]

ZERO_SHOT = {
    "LLaMA-8B": {
        "functional_group": 0.789,
        "ring_counting": 0.381,
        "chain_length": 0.001,
        "canonicalization": 0.055,
        "fragment_assembly": 0.002,
    },
    "Qwen2.5-7B": {
        "functional_group": 0.756,
        "ring_counting": 0.293,
        "chain_length": 0.035,
        "canonicalization": 0.134,
        "fragment_assembly": 0.013,
    },
}


def load_results(results_dir):
    data = {}
    for size in SIZES:
        for pattern in [f"size_{size}", f"size_{size//1000}k", f"{size//1000}k", f"keep_{size}"]:
            rp = results_dir / pattern / "results.json"
            if rp.exists():
                data[size] = json.load(open(rp))
                break
    return data


def plot_on_ax(ax, data, sizes_with_data):
    """Plot scaling curves and zero-shot lines on a given axis."""
    for i, (task, label) in enumerate(zip(TASKS, LABELS)):
        color = TASK_COLOR_MAP[task]

        # Scaling curves
        sizes_present = sorted([s for s in data if task in data[s]])
        accs = [data[s][task]["accuracy"] for s in sizes_present]
        ax.plot(sizes_present, accs, color=color, marker="o",
                markersize=2.5, linewidth=1.0, label=label)

        # Zero-shot lines (LLaMA-8B only)
        llama_zs = ZERO_SHOT["LLaMA-8B"][task]
        ax.axhline(y=llama_zs, color=color, linewidth=0.7, linestyle="--", alpha=0.45, zorder=0)

    ax.set_xscale("log")
    ax.set_xlim(sizes_with_data[0] * 0.8, sizes_with_data[-1] * 1.3)
    ax.set_xticks(sizes_with_data)
    ax.set_xticklabels([f"{s//1000}K" for s in sizes_with_data])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("output/ablation_dataset_size"))
    parser.add_argument("--output", type=Path, default=Path("figures/fig3_dataset_scaling_v2.png"))
    args = parser.parse_args()

    apply_style()
    data = load_results(args.results_dir)
    if not data:
        print(f"No results in {args.results_dir}")
        return

    sizes_with_data = sorted(data.keys())

    # Broken y-axis: upper panel (main data), lower panel (near-zero region)
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(SINGLE_COL * 1.5, 2.8), sharex=True,
        gridspec_kw={"height_ratios": [5, 1], "hspace": 0.08},
    )

    plot_on_ax(ax_top, data, sizes_with_data)
    plot_on_ax(ax_bot, data, sizes_with_data)

    # Set y-limits for each panel
    ax_top.set_ylim(0.25, 1.02)
    ax_bot.set_ylim(-0.02, 0.13)

    # Hide spines at the break
    ax_top.spines["bottom"].set_visible(False)
    ax_bot.spines["top"].set_visible(False)
    ax_top.tick_params(bottom=False, labelbottom=False)

    # Break marks
    d = 0.01
    kwargs = dict(transform=ax_top.transAxes, color="k", clip_on=False, linewidth=0.8)
    ax_top.plot((-d, +d), (-d, +d), **kwargs)
    kwargs["transform"] = ax_bot.transAxes
    ax_bot.plot((-d, +d), (1 - d, 1 + d), **kwargs)

    # Labels
    ax_bot.set_xlabel("No. SMILES Samples")
    fig.text(0.01, 0.5, "Accuracy", va="center", rotation="vertical", fontsize=9)
    ax_top.set_title(r"$\bf{Dataset\ Size\ Scaling}$ (LLaMA-8B)", fontsize=9)

    # Combined legend: task abbreviations + Z/S for zero-shot
    ABBREVS = ["FG", "RC", "CL", "CA", "FA"]
    handles, _ = ax_top.get_legend_handles_labels()
    leg_labels = ABBREVS[:len(handles)]
    handles.append(Line2D([0], [0], color="gray", linewidth=0.7, linestyle="--", alpha=0.6))
    leg_labels.append("ZS")
    leg = ax_top.legend(handles, leg_labels, fontsize=7, loc="center right",
                  ncol=1, bbox_to_anchor=(0.98, 0.3),
                  handlelength=2.5, columnspacing=1.0,
                  frameon=True, facecolor="white", edgecolor="0.6",
                  framealpha=1.0, borderpad=0.5)
    for line in leg.get_lines():
        line.set_linewidth(3.0)
        line.set_marker("")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    fig.savefig(args.output.with_suffix(".svg"))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
