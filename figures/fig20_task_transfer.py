"""Single-task training transfer matrix heatmap."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from style import apply_style, SINGLE_COL, TASKS, TASK_SHORT

BASE = Path(__file__).resolve().parent.parent / "output" / "ablation_tasks"

# Single-task training directories
SINGLE_TASK_DIRS = {
    "functional_group": "single_functional_group",
    "ring_counting": "single_ring_counting",
    "chain_length": "single_chain_length",
    "canonicalization": "single_canonicalization",
    "fragment_assembly": "single_fragment_assembly",
}


def load_transfer_matrix():
    """Load accuracy matrix: rows = trained task, cols = eval task."""
    matrix = np.full((len(TASKS), len(TASKS)), np.nan)
    for i, train_task in enumerate(TASKS):
        dirname = SINGLE_TASK_DIRS.get(train_task)
        if dirname is None:
            continue
        fp = BASE / dirname / "results.json"
        if not fp.exists():
            continue
        with open(fp) as f:
            data = json.load(f)
        for j, eval_task in enumerate(TASKS):
            if eval_task in data:
                matrix[i, j] = data[eval_task]["accuracy"]
    return matrix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="fig20_task_transfer")
    args = parser.parse_args()

    apply_style()
    matrix = load_transfer_matrix()

    fig, ax = plt.subplots(figsize=(SINGLE_COL * 1.0, SINGLE_COL * 0.9))

    # im = ax.imshow(matrix, cmap="PiYG", vmin=0, vmax=1.0, aspect="equal")
    # im = ax.imshow(matrix, cmap="magma_r", vmin=0, vmax=1.0, aspect="equal")
    # im = ax.imshow(matrix, cmap="magma_r", vmin=0, vmax=1.0, aspect="equal")
    import matplotlib.cm as _cm
    from matplotlib.colors import LinearSegmentedColormap as _LSC
    _ch = _cm.get_cmap("cubehelix", 256)
    _cmap = _LSC.from_list("ch_teal", _ch(np.linspace(1.0, 0.37, 256)))
    im = ax.imshow(matrix, cmap=_cmap, vmin=0, vmax=1.0, aspect="equal")

    # Draw white gridlines between cells
    for i in range(matrix.shape[0] + 1):
        ax.axhline(y=i - 0.5, color="white", linewidth=2.0)
    for j in range(matrix.shape[1] + 1):
        ax.axvline(x=j - 0.5, color="white", linewidth=2.0)

    ABBREVS = ["FG", "RC", "CL", "CA", "FA"]
    ax.set_xticks(range(len(ABBREVS)))
    ax.set_xticklabels(ABBREVS, rotation=0, ha="center")
    ax.set_yticks(range(len(ABBREVS)))
    ax.set_yticklabels(ABBREVS)
    ax.set_xlabel("Evaluated On", fontsize=7)
    ax.set_ylabel("Trained On", fontsize=7, labelpad=2)

    # Annotate cells
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            if np.isnan(val):
                continue
            weight = "bold"
            color = "white" if val > 0.6 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=7, fontweight=weight, color=color)

    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.03)
    cbar.set_label("Accuracy", fontsize=7)
    cbar.ax.tick_params(labelsize=6)

    ax.set_title("Single-Task Training Transfer", fontsize=8, pad=6)

    plt.tight_layout()
    out = Path(__file__).parent / args.output
    plt.savefig(f"{out}.png")
    plt.savefig(f"{out}.svg")
    plt.close()
    print(f"Saved {out}.png")

    caption = (
        "Figure 20: Single-task training transfer matrix. Rows: model trained on one task only. "
        "Columns: evaluation accuracy on all five tasks. Diagonal (bold): target task performance. "
        "Off-diagonal: emergent cross-task transfer. Functional group training generalizes broadly "
        "to other tasks; canonicalization and fragment assembly show mutual benefit; "
        "chain length training remains relatively isolated."
    )
    print(caption)


if __name__ == "__main__":
    main()
