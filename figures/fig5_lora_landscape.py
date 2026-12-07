"""
Figure 5: LoRA configuration landscape as an annotated heatmap.
Rows = LoRA rank (r), columns = scaling factor (alpha).
Cell color = mean accuracy; annotations show accuracy and effective LR (alpha/r).

Usage: python figures/fig5_lora_landscape.py [--output figures/fig5_lora_landscape.png]
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
import colorsys
from style import SINGLE_COL, apply_style

COMPLETED_RESULTS = {
    (16, 16): 0.915,
    (16, 32): 0.933,
    (16, 64): 0.944,
    (16, 128): 0.946,
    (16, 256): 0.944,
    (32, 16): 0.914,
    (32, 32): 0.935,
    (32, 64): 0.943,
    (32, 128): 0.948,
    (32, 256): 0.947,
    (64, 16): 0.914,
    (64, 32): 0.933,
    (64, 64): 0.943,
    (64, 128): 0.949,
    (64, 256): 0.948,
    (128, 16): 0.913,
    (128, 32): 0.934,
    (128, 64): 0.943,
    (128, 128): 0.948,
    (128, 256): 0.950,
}

RANKS = [16, 32, 64, 128]
ALPHAS = [16, 32, 64, 128, 256]


def make_cmap():
    base_rgb = to_rgb("#05F140")
    base_hls = colorsys.rgb_to_hls(*base_rgb)
    stops = []
    for lightness in [0.95, 0.78, 0.55, base_hls[1], base_hls[1] * 0.45]:
        rgb = colorsys.hls_to_rgb(base_hls[0], lightness, base_hls[2])
        stops.append(rgb)
    return LinearSegmentedColormap.from_list("lora", stops, N=256)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("figures/fig5_lora_landscape.png"))
    args = parser.parse_args()

    apply_style()

    results = COMPLETED_RESULTS

    # Build grid matrix
    grid = np.full((len(RANKS), len(ALPHAS)), np.nan)
    for ri, r in enumerate(RANKS):
        for ai, a in enumerate(ALPHAS):
            if (r, a) in results:
                grid[ri, ai] = results[(r, a)]

    valid_vals = [v for v in grid.flatten() if not np.isnan(v)]
    vmin = min(valid_vals) - 0.005
    vmax = max(valid_vals) + 0.005
    best_val = max(valid_vals)

    cmap = make_cmap()

    fig, ax = plt.subplots(figsize=(SINGLE_COL * 1.4, 3.2))

    # Highlight cells in the high η_eff plateau: α/r ≥ 2 (i.e., η_eff ≥ 2e-4)
    LORA_LR = 1e-4
    ETA_THRESHOLD = 2e-4

    for ri, r in enumerate(RANKS):
        for ai, a in enumerate(ALPHAS):
            val = grid[ri, ai]
            if np.isnan(val):
                continue
            norm_val = (val - vmin) / (vmax - vmin)
            color = cmap(norm_val)
            eff_lr = (a / r) * LORA_LR
            in_plateau = eff_lr >= ETA_THRESHOLD
            edge_color = "#FF4500" if in_plateau else "white"
            edge_width = 2.5 if in_plateau else 1.5
            ax.add_patch(plt.Rectangle((ai - 0.5, ri - 0.5), 1, 1,
                         facecolor=color, edgecolor=edge_color,
                         linewidth=edge_width))

            text_color = "black"
            is_best = abs(val - best_val) < 1e-6
            weight = "bold" if is_best or in_plateau else "normal"

            ax.text(ai, ri - 0.17, f".{int(val * 1000):03d}"[1:],
                    ha="center", va="center", fontsize=8,
                    color=text_color, fontweight=weight)

            ratio = a / r
            ax.text(ai, ri + 0.25, f"\u03b1/r={ratio:g}",
                    ha="center", va="center", fontsize=7,
                    color=text_color, alpha=0.75)

    # Draw plateau borders on top of everything
    for ri, r in enumerate(RANKS):
        for ai, a in enumerate(ALPHAS):
            eff_lr = (a / r) * LORA_LR
            if eff_lr >= ETA_THRESHOLD:
                ax.add_patch(plt.Rectangle((ai - 0.5, ri - 0.5), 1, 1,
                             facecolor="none", edgecolor="#FF4500",
                             linewidth=2.5, zorder=10))

    ax.set_xlim(-0.5, len(ALPHAS) - 0.5)
    ax.set_ylim(len(RANKS) - 0.5, -0.5)

    ax.set_xticks(range(len(ALPHAS)))
    ax.set_xticklabels([str(a) for a in ALPHAS], fontsize=7)
    ax.set_yticks(range(len(RANKS)))
    ax.set_yticklabels([str(r) for r in RANKS], fontsize=7)

    ax.set_xlabel("LoRA Scaling Factor (\u03b1)", fontsize=9)
    ax.set_ylabel("LoRA Rank (r)", fontsize=9)
    ax.set_title(r"$\bf{LoRA\ Configuration\ Landscape}$ (LLaMA-8B)", fontsize=9, pad=30)

    ax.tick_params(length=0)
    ax.set_xticks([x - 0.5 for x in range(len(ALPHAS) + 1)], minor=True)
    ax.set_yticks([y - 0.5 for y in range(len(RANKS) + 1)], minor=True)
    ax.grid(which="minor", color="#CCCCCC", linewidth=0.5)
    ax.tick_params(which="minor", length=0)

    # Sweet-spot legend annotation
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="white", edgecolor="#FF4500", linewidth=2,
              label=r"$\eta_{\rm eff} \geq 2 \times 10^{-4}$ (plateau)"),
    ]
    ax.legend(handles=legend_elements, loc="lower center", fontsize=7,
              frameon=True, fancybox=False, edgecolor="#CCCCCC",
              bbox_to_anchor=(0.5, 1.04), ncol=1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    fig.savefig(args.output.with_suffix(".svg"))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
