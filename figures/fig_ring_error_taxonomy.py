"""
Ring counting error taxonomy by ring system type.

Demonstrates that ring counting errors are concentrated in complex ring
systems: bridged (33%), fused+spiro (52%), and fused (74%), while
isolated rings achieve near-perfect accuracy (99%). Within fused systems,
accuracy degrades steeply with ring count (96% at 2 rings, 0% at 7+).

The dominant error pattern is systematic undercounting by 1 (e.g.,
true=4 predicted as 3), consistent with the model failing to resolve
shared-edge ring boundaries in SMILES notation.
"""
from __future__ import annotations

import json
import sys
import os
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.dirname(__file__))
from style import apply_style, DOUBLE_COL

# Figure 2 model colors
MODEL_COLORS = {
    "Mistral-7B": "#AFB3F7",
    "LLaMA-8B": "#05F140",
    "OLMo-7B": "#5E2BFF",
    "Qwen2.5-7B": "#F52F57",
    "Qwen3-8B": "#F65BE3",
}

from rdkit import Chem
from rdkit.Chem import Descriptors


def classify_ring_system(mol):
    """Classify the ring system type of a molecule."""
    if mol is None:
        return None
    ri = mol.GetRingInfo()
    rings = [set(r) for r in ri.AtomRings()]
    n_rings = len(rings)
    if n_rings == 0:
        return {"n_rings": 0, "ring_type": "none"}
    if n_rings == 1:
        return {"n_rings": 1, "ring_type": "isolated"}

    has_fused = False
    has_spiro = False
    has_bridged = False

    for i in range(len(rings)):
        for j in range(i + 1, len(rings)):
            shared = rings[i] & rings[j]
            n_shared = len(shared)
            if n_shared == 0:
                continue
            elif n_shared == 1:
                has_spiro = True
            elif n_shared == 2:
                shared_list = list(shared)
                bond = mol.GetBondBetweenAtoms(shared_list[0], shared_list[1])
                has_fused = has_fused or (bond is not None)
                has_bridged = has_bridged or (bond is None)
            else:
                has_bridged = True

    if has_bridged:
        return {"n_rings": n_rings, "ring_type": "bridged"}
    if has_fused and has_spiro:
        return {"n_rings": n_rings, "ring_type": "fused+spiro"}
    if has_fused:
        return {"n_rings": n_rings, "ring_type": "fused"}
    if has_spiro:
        return {"n_rings": n_rings, "ring_type": "spiro"}
    return {"n_rings": n_rings, "ring_type": "isolated_multi"}


MODEL_NAMES = {
    "mistral-7b": "Mistral-7B",
    "llama-8b": "LLaMA-8B",
    "olmo-7b": "OLMo-7B",
    "qwen-7b": "Qwen2.5-7B",
    "qwen3-8b": "Qwen3-8B",
}

RING_TYPE_ORDER = ["isolated", "isolated_multi", "spiro", "fused", "fused+spiro", "bridged"]
RING_TYPE_LABELS = ["Isolated\n(1 ring)", "Isolated\n(multi)", "Spiro", "Fused", "Fused\n+Spiro", "Bridged"]


def main():
    apply_style()

    models = ["mistral-7b", "llama-8b", "olmo-7b", "qwen-7b", "qwen3-8b"]

    # Collect per-model, per-type accuracy
    model_type_acc = {}
    model_type_n = {}

    # Collect fused-system ring-count breakdown (Mistral only for clarity)
    fused_by_count = defaultdict(lambda: {"correct": 0, "total": 0})

    # Collect error patterns (Mistral)
    error_deltas = []

    for model in models:
        path = f"output/multi_seed/{model}/seed_42/predictions.jsonl"
        type_correct = defaultdict(int)
        type_total = defaultdict(int)

        with open(path) as f:
            for line in f:
                rec = json.loads(line)
                if rec["task"] != "ring_counting":
                    continue
                mol = Chem.MolFromSmiles(rec["smiles"])
                info = classify_ring_system(mol)
                if info is None:
                    continue
                rtype = info["ring_type"]
                type_total[rtype] += 1
                if rec["correct"]:
                    type_correct[rtype] += 1

                # Fused breakdown (Mistral only)
                if model == "mistral-7b" and rtype in ("fused", "fused+spiro", "bridged"):
                    n = info["n_rings"]
                    fused_by_count[n]["total"] += 1
                    if rec["correct"]:
                        fused_by_count[n]["correct"] += 1
                    elif model == "mistral-7b":
                        try:
                            pred_val = int(rec["prediction"].strip())
                            ref_val = int(rec["reference"].strip())
                            error_deltas.append(pred_val - ref_val)
                        except (ValueError, AttributeError):
                            pass

        model_type_acc[model] = {}
        model_type_n[model] = {}
        for rtype in RING_TYPE_ORDER:
            t = type_total.get(rtype, 0)
            c = type_correct.get(rtype, 0)
            model_type_acc[model][rtype] = c / t if t > 0 else None
            model_type_n[model][rtype] = t

    # Figure: 3 panels
    fig = plt.figure(figsize=(DOUBLE_COL * 1.6, 8.0))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.0], width_ratios=[1, 1],
                           wspace=0.2, hspace=0.28, left=0.07, right=0.97, top=0.93, bottom=0.07)

    # Panel A: Accuracy by ring system type (all models)
    ax_a = fig.add_subplot(gs[0, :])
    x = np.arange(len(RING_TYPE_ORDER))
    width = 0.15
    offsets = np.linspace(-width * 2, width * 2, len(models))

    for i, model in enumerate(models):
        accs = [model_type_acc[model].get(rt, 0) or 0 for rt in RING_TYPE_ORDER]
        color = MODEL_COLORS.get(MODEL_NAMES[model], "#666666")
        ax_a.bar(x + offsets[i], accs, width, color=color,
                 label=MODEL_NAMES[model], alpha=0.85, edgecolor="white", linewidth=0.3)

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(RING_TYPE_LABELS, fontsize=8)
    ax_a.set_ylabel("Accuracy", fontsize=11)
    ax_a.set_title("A.  Accuracy by Ring System Type", fontsize=11, fontweight="bold", loc="left")
    ax_a.set_ylim(0.2, 1.05)
    ax_a.set_xlabel("Ring System Type", fontsize=11)
    # n-count box and legend side by side in top right
    short_names = ["Iso(1)", "Iso(m)", "Spiro", "Fused", "F+S", "Bridged"]
    counts = [model_type_n["mistral-7b"].get(rt, 0) for rt in RING_TYPE_ORDER]
    table_lines = "\n".join(f"{s:<8s} {c:>6,}" for s, c in zip(short_names, counts))
    leg_a = ax_a.legend(fontsize=9, ncol=1, loc="upper right",
                         bbox_to_anchor=(1.0, 0.97), frameon=True,
                         facecolor="white", edgecolor="#dddddd")

    # Place n-count box so its top aligns with the legend top
    # Get legend position after drawing
    fig.canvas.draw()
    leg_bb = leg_a.get_window_extent().transformed(ax_a.transAxes.inverted())
    ax_a.text(leg_bb.x0 - 0.02, leg_bb.y1, f"$\\bf{{n}}$ $\\bf{{=}}$\n{table_lines}",
              transform=ax_a.transAxes, fontsize=8, color="black",
              family="monospace", ha="right", va="top",
              bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#dddddd", alpha=0.9))
    for text in leg_a.get_texts():
        text.set_color("#444444")
    for line in leg_a.get_lines():
        line.set_linewidth(3.0)

    # Panel B: Accuracy within fused systems by ring count
    ax_b = fig.add_subplot(gs[1, 0])
    counts_sorted = sorted(fused_by_count.keys())
    counts_sorted = [c for c in counts_sorted if c <= 7]
    accs_fused = []
    ns_fused = []
    for c in counts_sorted:
        d = fused_by_count[c]
        accs_fused.append(d["correct"] / d["total"] if d["total"] > 0 else 0)
        ns_fused.append(d["total"])

    bars = ax_b.bar(range(len(counts_sorted)), accs_fused,
                    color="#00D4A0", alpha=0.85, edgecolor="white", linewidth=0.5)
    ax_b.set_xticks(range(len(counts_sorted)))
    ax_b.set_xticklabels([str(c) for c in counts_sorted])
    ax_b.set_xlabel("Ring Count", fontsize=11)
    ax_b.set_ylabel("Accuracy", fontsize=11)
    ax_b.set_title("B.  Fused Systems (Mistral)", fontsize=11, fontweight="bold", loc="left")
    ax_b.set_ylim(0, 1.05)

    for j, (acc, n) in enumerate(zip(accs_fused, ns_fused)):
        ax_b.text(j, acc + 0.03, f"{acc:.0%}", ha="center", fontsize=8)

    # Panel C: Error direction histogram
    ax_c = fig.add_subplot(gs[1, 1])
    if error_deltas:
        bins = np.arange(min(error_deltas) - 0.5, max(error_deltas) + 1.5, 1)
        ax_c.hist(error_deltas, bins=bins, color="#FF8BBF", alpha=0.85,
                  edgecolor="white", linewidth=0.5)
        ax_c.axvline(0, color="#999999", linestyle="--", linewidth=0.8)
        ax_c.set_xlabel("Prediction \u2212 Reference", fontsize=11)
        ax_c.set_ylabel("Error Count", fontsize=11)
        ax_c.set_title("C.  Error Direction (Mistral)", fontsize=11, fontweight="bold", loc="left")

        # Annotate undercounting fraction
        undercount = sum(1 for d in error_deltas if d < 0)
        total_err = len(error_deltas)
        ax_c.text(0.03, 0.5, f"Undercount:\n{undercount}/{total_err}\n({undercount/total_err:.0%})",
                  transform=ax_c.transAxes, fontsize=10, ha="left", va="center",
                  bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc"))

    out_dir = os.path.dirname(__file__)
    fig.savefig(os.path.join(out_dir, "fig_ring_error_taxonomy.png"))
    fig.savefig(os.path.join(out_dir, "fig_ring_error_taxonomy.svg"))
    print(f"Saved to {out_dir}/fig_ring_error_taxonomy.png")


if __name__ == "__main__":
    main()
