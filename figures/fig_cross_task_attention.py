"""
Cross-task attention transfer analysis figure.

Demonstrates that fine-tuning creates two distinct functional circuits:
(1) ring circuit (layers 13-16) specialized for ring_counting with moderate
    cross-task transfer to chain_length, and
(2) branch circuit (layers 13-18) specialized for canonicalization and
    fragment_assembly.

Validates that ring-head attention correlates with actual molecular ring
count (fine-tuned: rho=+0.15, untrained: rho=-0.13), proving the heads
detect ring structure rather than task instruction.
"""
from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch

from style import (
    apply_style, TASK_COLOR_MAP, DOUBLE_COL, SINGLE_COL,
)

TASK_ABBR = {
    "functional_group": "FG",
    "ring_counting": "RC",
    "chain_length": "CL",
    "canonicalization": "CA",
    "fragment_assembly": "FA",
}
TASK_ORDER = ["functional_group", "ring_counting", "chain_length",
              "canonicalization", "fragment_assembly"]


def load_data():
    npz_path = os.path.join(
        os.path.dirname(__file__), "..", "output", "probing", "attention_patterns.npz"
    )
    d = np.load(npz_path, allow_pickle=True)
    return d


def identify_top_heads(ft, bl, tasks, cat_idx, task_filter, n=10):
    """Identify top-N heads by fine-tuned minus baseline delta for a given
    token category, filtered to a specific task."""
    mask = tasks == task_filter
    ft_task = ft[mask]
    bl_task = bl[mask]
    ft_mean = ft_task[:, :, :, cat_idx].mean(axis=0)
    bl_mean = bl_task[:, :, :, cat_idx].mean(axis=0)
    delta = ft_mean - bl_mean
    flat_idx = np.argsort(delta.ravel())[::-1][:n]
    return [(idx // 32, idx % 32) for idx in flat_idx], delta


def main():
    apply_style()
    d = load_data()
    tasks = d["tasks"]
    cats = list(d["categories"])
    ft = d["ft_attention"]
    bl = d["bl_attention"]

    RING_IDX = cats.index("ring_digits")
    BRANCH_IDX = cats.index("branches")

    top_ring_heads, ring_delta = identify_top_heads(
        ft, bl, tasks, RING_IDX, "ring_counting", n=10
    )
    top_branch_heads, branch_delta = identify_top_heads(
        ft, bl, tasks, BRANCH_IDX, "canonicalization", n=10
    )

    fig = plt.figure(figsize=(DOUBLE_COL, 4.5))
    gs = gridspec.GridSpec(2, 2, hspace=0.45, wspace=0.35,
                           left=0.08, right=0.95, top=0.93, bottom=0.08)

    # Panel A: Ring-head cross-task activation heatmap
    ax_a = fig.add_subplot(gs[0, 0])
    ring_matrix = np.zeros((10, 5))
    for i, (layer, head) in enumerate(top_ring_heads):
        for j, t in enumerate(TASK_ORDER):
            mask = tasks == t
            ring_matrix[i, j] = ft[mask, layer, head, RING_IDX].mean()

    im = ax_a.imshow(ring_matrix, aspect="auto", cmap="YlOrRd",
                     interpolation="nearest")
    ax_a.set_xticks(range(5))
    ax_a.set_xticklabels([TASK_ABBR[t] for t in TASK_ORDER], fontsize=9)
    ax_a.set_yticks(range(10))
    ax_a.set_yticklabels([f"L{l},H{h}" for l, h in top_ring_heads], fontsize=8)
    ax_a.set_xlabel("Evaluation Task")
    ax_a.set_ylabel("Attention Head")
    ax_a.set_title("A. Ring-Circuit Heads", fontsize=8, fontweight="bold", loc="left", pad=35)
    ax_a.spines["top"].set_visible(True)
    ax_a.spines["right"].set_visible(True)
    cb = plt.colorbar(im, ax=ax_a, fraction=0.046, pad=0.04, location="top")
    cb.ax.tick_params(labelsize=6)

    # Panel B: Branch-head cross-task activation heatmap
    ax_b = fig.add_subplot(gs[0, 1])
    branch_matrix = np.zeros((10, 5))
    for i, (layer, head) in enumerate(top_branch_heads):
        for j, t in enumerate(TASK_ORDER):
            mask = tasks == t
            branch_matrix[i, j] = ft[mask, layer, head, BRANCH_IDX].mean()

    im2 = ax_b.imshow(branch_matrix, aspect="auto", cmap="YlGnBu",
                      interpolation="nearest")
    ax_b.set_xticks(range(5))
    ax_b.set_xticklabels([TASK_ABBR[t] for t in TASK_ORDER], fontsize=9)
    ax_b.set_yticks(range(10))
    ax_b.set_yticklabels([f"L{l},H{h}" for l, h in top_branch_heads], fontsize=8)
    ax_b.set_xlabel("Evaluation Task")
    ax_b.set_title("B. Branch-Circuit Heads", fontsize=8, fontweight="bold", loc="left", pad=35)
    ax_b.spines["top"].set_visible(True)
    ax_b.spines["right"].set_visible(True)
    cb2 = plt.colorbar(im2, ax=ax_b, fraction=0.046, pad=0.04, location="top")
    cb2.ax.tick_params(labelsize=6)

    # Panel C: Per-task mean activation of each circuit (grouped bars)
    ax_c = fig.add_subplot(gs[1, 0])

    ring_per_task = []
    branch_per_task = []
    for t in TASK_ORDER:
        mask = tasks == t
        ring_vals = np.mean([ft[mask, l, h, RING_IDX].mean()
                            for l, h in top_ring_heads])
        branch_vals = np.mean([ft[mask, l, h, BRANCH_IDX].mean()
                              for l, h in top_branch_heads])
        ring_per_task.append(ring_vals)
        branch_per_task.append(branch_vals)

    x = np.arange(5)
    w = 0.35
    bars1 = ax_c.bar(x - w / 2, ring_per_task, w, label="Ring circuit",
                     color="#00D4A0", alpha=0.85, edgecolor="white", linewidth=0.5)
    bars2 = ax_c.bar(x + w / 2, branch_per_task, w, label="Branch circuit",
                     color="#FF8BBF", alpha=0.85, edgecolor="white", linewidth=0.5)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([TASK_ABBR[t] for t in TASK_ORDER], fontsize=9)
    ax_c.set_xlabel("Parsing Task")
    ax_c.set_ylabel("Mean Attention")
    ax_c.set_ylim(bottom=0.001)
    ax_c.set_title("C. Circuit Activation by Task", fontsize=8, fontweight="bold", loc="left")
    ax_c.legend(fontsize=9, loc="upper left", bbox_to_anchor=(0.05, 1.0))

    # Panel D: Molecular ring count correlation (fine-tuned vs baseline)
    ax_d = fig.add_subplot(gs[1, 1])

    smiles_arr = d["smiles"]
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    ring_counts = []
    valid_mask = []
    for smi in smiles_arr:
        smi_clean = smi.split(" . ")[0].replace("*", "")
        try:
            mol = Chem.MolFromSmiles(smi_clean)
            if mol is not None:
                ring_counts.append(Descriptors.RingCount(mol))
                valid_mask.append(True)
            else:
                ring_counts.append(0)
                valid_mask.append(False)
        except Exception:
            ring_counts.append(0)
            valid_mask.append(False)

    ring_counts = np.array(ring_counts)
    valid_mask = np.array(valid_mask) & (ring_counts > 0)

    ft_per_sample = np.mean(
        [ft[:, l, h, RING_IDX] for l, h in top_ring_heads], axis=0
    )
    bl_per_sample = np.mean(
        [bl[:, l, h, RING_IDX] for l, h in top_ring_heads], axis=0
    )

    # Bin by ring count for cleaner visualization
    unique_rc = sorted(set(ring_counts[valid_mask]))
    ft_means, bl_means, rc_labels = [], [], []
    ft_sems, bl_sems = [], []
    for rc in unique_rc:
        if rc > 5:
            continue
        rc_mask = valid_mask & (ring_counts == rc)
        n = rc_mask.sum()
        if n < 5:
            continue
        ft_vals = ft_per_sample[rc_mask]
        bl_vals = bl_per_sample[rc_mask]
        ft_means.append(ft_vals.mean())
        bl_means.append(bl_vals.mean())
        ft_sems.append(ft_vals.std() / np.sqrt(n))
        bl_sems.append(bl_vals.std() / np.sqrt(n))
        rc_labels.append(str(int(rc)))

    x = np.arange(len(rc_labels))
    ax_d.errorbar(x, ft_means, yerr=ft_sems, fmt="o-", color="#00D4A0",
                  markersize=5, linewidth=1.5, capsize=3, label="Fine-tuned")
    ax_d.errorbar(x, bl_means, yerr=bl_sems, fmt="s--", color="#FF8BBF",
                  markersize=4, linewidth=1, capsize=3, label="Untrained")
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(rc_labels)
    ax_d.set_xlabel("Molecular Ring Count")
    ax_d.set_ylabel("Ring-Head Attention")
    ax_d.set_title("D. Attention Scales with Ring Count", fontsize=8, fontweight="bold", loc="left")
    ax_d.legend(fontsize=9, loc="center left", bbox_to_anchor=(0.09, 0.4))

    # Add correlation annotations — right of legend, vertically aligned
    r_ft, p_ft = stats.spearmanr(ring_counts[valid_mask], ft_per_sample[valid_mask])
    r_bl, p_bl = stats.spearmanr(ring_counts[valid_mask], bl_per_sample[valid_mask])
    ax_d.text(0.78, 0.43, f"FT: \u03c1={r_ft:.3f}",
              transform=ax_d.transAxes, fontsize=9, ha="center", color="#00D4A0",
              fontweight="bold")
    ax_d.text(0.78, 0.35, f"BL: \u03c1={r_bl:.3f}",
              transform=ax_d.transAxes, fontsize=9, ha="center", color="#FF8BBF",
              fontweight="bold")

    out_dir = os.path.dirname(__file__)
    fig.savefig(os.path.join(out_dir, "fig_cross_task_attention.png"))
    fig.savefig(os.path.join(out_dir, "fig_cross_task_attention.svg"))
    print(f"Saved to {out_dir}/fig_cross_task_attention.png")


if __name__ == "__main__":
    main()
