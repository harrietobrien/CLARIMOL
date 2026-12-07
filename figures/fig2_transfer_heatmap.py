"""
Figure 2: Cross-task transfer heatmap with multi-task improvement marginals.
Shows single-task models evaluated on all 5 tasks plus multi-task delta.

Usage: python figures/fig2_transfer_heatmap.py --results-dir output/ablation_tasks \
       --multi-task output/ablation_lr/lr_1e-4/results.json
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import LinearSegmentedColormap
from style import TASKS, TASK_LABELS, TASK_SHORT, PALETTE, DOUBLE_COL, apply_style

ABBREVS = ["FG", "RC", "CL", "CA", "FA"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("output/ablation_tasks"))
    parser.add_argument("--multi-task", type=Path, default=Path("output/ablation_lr/lr_1e-4/results.json"))
    parser.add_argument("--output", type=Path, default=Path("figures/fig2_transfer_heatmap.png"))
    args = parser.parse_args()

    apply_style()

    single_matrix = []
    row_labels = []
    for task in TASKS:
        rp = args.results_dir / f"single_{task}" / "results.json"
        if rp.exists():
            d = json.load(open(rp))
            row = [d[t]["accuracy"] if t in d else 0 for t in TASKS]
            single_matrix.append(row)
            row_labels.append(ABBREVS[TASKS.index(task)])

    if not single_matrix:
        print(f"No results in {args.results_dir}")
        return

    matrix = np.array(single_matrix)

    # Multi-task row
    multi_row = None
    if args.multi_task.exists():
        md = json.load(open(args.multi_task))
        multi_row = np.array([md[t]["accuracy"] for t in TASKS])

    # Build augmented matrix: single-task rows + multi-task row + delta row
    n_single = len(matrix)
    if multi_row is not None:
        aug = np.vstack([matrix, multi_row.reshape(1, -1)])
        row_labels_aug = row_labels + ["MT"]
        delta = multi_row - np.diag(matrix)
    else:
        aug = matrix
        row_labels_aug = row_labels
    '''
    
    '''
    # Build a white-to-model-color colormap using the LLaMA-8B hue.
    from matplotlib.colors import to_rgb, to_hex
    import colorsys
    base_rgb = to_rgb("#05F140")  # LLaMA-8B (from fig1 MODEL_COLORS)
    base_hls = colorsys.rgb_to_hls(*base_rgb)
    # 5 stops from white through tints to full saturation to dark shade
    stops = []
    for lightness in [1.0, 0.85, 0.65, base_hls[1], base_hls[1] * 0.4]:
        rgb = colorsys.hls_to_rgb(base_hls[0], lightness, base_hls[2])
        stops.append(rgb)
    cmap = LinearSegmentedColormap.from_list("model_hue", stops, N=256)

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL, 2.2),
                              gridspec_kw={"width_ratios": [5, 2.5], "wspace": 0.10})

    # Main heatmap
    ax = axes[0]
    ax.set_title("A.  Single-Task vs. Multi-Task Transfer (LLaMA-8B)",
                 fontsize=8, fontweight="bold", loc="left", pad=8)
    import matplotlib.cm as _cm
    from matplotlib.colors import LinearSegmentedColormap as _LSC
    _ch = _cm.get_cmap("cubehelix", 256)
    _cmap = _LSC.from_list("ch_teal", _ch(np.linspace(1.0, 0.37, 256)))
    im = ax.imshow(aug, cmap=_cmap, aspect="auto", vmin=0, vmax=1)

    # Draw white gridlines between cells
    for i in range(aug.shape[0] + 1):
        ax.axhline(y=i - 0.5, color="white", linewidth=1.5)
    for j in range(aug.shape[1] + 1):
        ax.axvline(x=j - 0.5, color="white", linewidth=1.5)

    for i in range(aug.shape[0]):
        for j in range(aug.shape[1]):
            val = aug[i, j]
            color = "white" if val > 0.6 else "black"
            weight = "bold"
            ax.text(j, i, f".{int(val*1000):03d}"[1:], ha="center", va="center",
                    fontsize=7, color=color, fontweight=weight)

    # Colorbar (accuracy scale)
    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Accuracy", fontsize=7)
    cbar.ax.tick_params(labelsize=6)

    # Divider line before multi-task row
    if multi_row is not None:
        ax.axhline(y=n_single - 0.5, color="black", linewidth=1.0, linestyle="-")

    ax.set_xticks(range(len(TASKS)))
    ax.set_xticklabels(ABBREVS, fontsize=7)
    ax.set_yticks(range(len(row_labels_aug)))
    ax.set_yticklabels(row_labels_aug, fontsize=7)
    ax.set_xlabel("Evaluated On", fontsize=8)
    ax.set_ylabel("Trained On", fontsize=8, labelpad=2)

    # Delta marginal bar chart
    ax2 = axes[1]
    ax2.set_title("B.  Multi-Task Improvement",
                  fontsize=8, fontweight="bold", loc="left", pad=8)
    if multi_row is not None:
        colors_bar = [PALETTE["green"] if d > 0 else PALETTE["red"] for d in delta]
        bars = ax2.barh(range(n_single), delta * 100, color=colors_bar, height=0.6, edgecolor="none")
        for i, d in enumerate(delta):
            ax2.text(d * 100 + 0.5, i, f"+{d*100:.1f}", va="center", fontsize=8)
        ax2.set_yticks(range(n_single))
        ax2.set_yticklabels([""] * n_single)
        ax2.set_xlabel(r"$\Delta$ = multi − single [pp]", fontsize=8)
        ax2.set_xlim(0, 30)
        ax2.invert_yaxis()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    fig.savefig(args.output.with_suffix(".svg"))
    # fig.savefig(args.output.with_suffix(".pdf"))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
