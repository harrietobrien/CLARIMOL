"""
Cross-domain transfer: heatmap of ZINC→Target accuracy.

Rows = target domains, columns = parsing tasks (FG/RC/CL/CA/FA).
Cell color and annotation = accuracy when ZINC-trained model evaluates
on the target domain.

Usage: python figures/fig4_domain_shift.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).parent))
from style import apply_style, DOUBLE_COL

BASE = Path(__file__).parent.parent / "output"
TASKS = ["functional_group", "ring_counting", "chain_length", "canonicalization", "fragment_assembly"]
TASK_ABBREV = ["FG", "RC", "CL", "CA", "FA"]

# (display name, subdir, filename) for ZINC→Target condition
DOMAINS = [
    ("COD 1K",  "cod_domain_shift",       "zinc_on_cod.json"),
    ("COD 82K", "cod_domain_shift_82k",   "zinc_on_cod.json"),
    ("QM9",     "qm9_domain_shift",       "zinc_on_qm9.json"),
    ("ChEMBL",  "chembl_domain_shift",    "zinc_on_chembl.json"),
    ("CCNT",    "domain_transfer/coconut", "zinc_on_coconut.json"),
    ("NCI",     "domain_transfer/nci",     "zinc_on_nci.json"),
    ("PBCM",    "domain_transfer/pubchem", "zinc_on_pubchem.json"),
]


def load_results(subdir, filename):
    path = BASE / subdir / filename
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def main():
    apply_style()

    n_domains = len(DOMAINS)
    n_tasks = len(TASKS)
    matrix = np.full((n_domains, n_tasks), np.nan)

    for i, (name, subdir, fname) in enumerate(DOMAINS):
        data = load_results(subdir, fname)
        if data is None:
            continue
        for j, task in enumerate(TASKS):
            if task in data:
                matrix[i, j] = data[task]["accuracy"]

    fig, ax = plt.subplots(figsize=(DOUBLE_COL * 0.7, DOUBLE_COL * 0.55))

    import matplotlib.cm as _cm
    from matplotlib.colors import LinearSegmentedColormap as _LSC
    _ch = _cm.get_cmap("cubehelix", 256)
    _cmap = _LSC.from_list("ch_teal", _ch(np.linspace(1.0, 0.37, 256)))
    im = ax.imshow(matrix, cmap=_cmap, vmin=0, vmax=1.0, aspect="auto")

    # White gridlines
    for i in range(n_domains + 1):
        ax.axhline(y=i - 0.5, color="white", linewidth=2.0)
    for j in range(n_tasks + 1):
        ax.axvline(x=j - 0.5, color="white", linewidth=2.0)

    # Annotate cells
    for i in range(n_domains):
        for j in range(n_tasks):
            val = matrix[i, j]
            if np.isnan(val):
                continue
            color = "white" if val > 0.6 else "black"
            weight = "bold"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=8, color=color, fontweight=weight)

    domain_names = [d[0] for d in DOMAINS]
    ax.set_xticks(range(n_tasks))
    ax.set_xticklabels(TASK_ABBREV, fontsize=9)
    ax.set_yticks(range(n_domains))
    ax.set_yticklabels(domain_names, fontsize=9)

    ax.set_xlabel("Parsing Task", fontsize=10)
    ax.set_ylabel("Target Domain", fontsize=10)

    # Restore all spines for heatmap
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.3)

    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.03)
    cbar.set_label("Accuracy", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    ax.set_title("ZINC \u2192 Target Domain", fontsize=11, fontweight="bold",
                 loc="left", pad=8)

    plt.tight_layout()
    out = Path(__file__).parent / "fig4_domain_shift"
    fig.savefig(f"{out}.png", bbox_inches="tight")
    fig.savefig(f"{out}.svg", bbox_inches="tight")
    print(f"Saved {out}.png")


if __name__ == "__main__":
    main()
