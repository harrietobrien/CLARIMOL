"""
Figure 12: Domain shift waterfall chart.
Shows cumulative accuracy loss per task when shifting from ZINC to each target domain.
Visually compelling way to show which tasks are most domain-sensitive.

Usage: python figures/fig12_waterfall_domain.py \
       --zinc output/ablation_lr/lr_1e-4/results.json \
       --cod-dir output/cod_domain_shift \
       --qm9-dir output/qm9_domain_shift \
       --coconut-dir output/domain_transfer/coconut
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from style import TASKS, TASK_SHORT, PALETTE, DOUBLE_COL, apply_style


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zinc", type=Path, default=Path("output/ablation_lr/lr_1e-4/results.json"))
    parser.add_argument("--cod-dir", type=Path, default=Path("output/cod_domain_shift"))
    parser.add_argument("--qm9-dir", type=Path, default=Path("output/qm9_domain_shift"))
    parser.add_argument("--coconut-dir", type=Path, default=Path("output/domain_transfer/coconut"))
    parser.add_argument("--nci-dir", type=Path, default=Path("output/domain_transfer/nci"))
    parser.add_argument("--pubchem-dir", type=Path, default=Path("output/domain_transfer/pubchem"))
    parser.add_argument("--output", type=Path, default=Path("figures/fig12_waterfall_domain.png"))
    args = parser.parse_args()

    apply_style()

    zinc = json.load(open(args.zinc)) if args.zinc.exists() else {}
    cod = json.load(open(args.cod_dir / "zinc_on_cod.json")) if (args.cod_dir / "zinc_on_cod.json").exists() else {}
    qm9 = json.load(open(args.qm9_dir / "zinc_on_qm9.json")) if (args.qm9_dir / "zinc_on_qm9.json").exists() else {}
    coconut = json.load(open(args.coconut_dir / "zinc_on_coconut.json")) if (args.coconut_dir / "zinc_on_coconut.json").exists() else {}
    nci = json.load(open(args.nci_dir / "zinc_on_nci.json")) if (args.nci_dir / "zinc_on_nci.json").exists() else {}
    pubchem = json.load(open(args.pubchem_dir / "zinc_on_pubchem.json")) if (args.pubchem_dir / "zinc_on_pubchem.json").exists() else {}

    if not zinc:
        print("No ZINC baseline")
        return

    fig, axes = plt.subplots(1, 5, figsize=(DOUBLE_COL * 1.5, 2.5), sharey=True)

    for ax, target, target_name, color in [
        (axes[0], cod, "COD", PALETTE["blue"]),
        (axes[1], qm9, "QM9", PALETTE["orange"]),
        (axes[2], coconut, "COCONUT", PALETTE["green"]),
        (axes[3], nci, "NCI", PALETTE["red"]),
        (axes[4], pubchem, "PubChem", PALETTE["purple"]),
    ]:
        if not target:
            ax.set_title(f"{target_name}: No Data")
            continue

        # Sort tasks by delta (most degraded first)
        deltas = []
        for task in TASKS:
            zinc_acc = zinc[task]["accuracy"] if task in zinc else 0
            tgt_acc = target[task]["accuracy"] if task in target else 0
            deltas.append((task, zinc_acc, tgt_acc, tgt_acc - zinc_acc))

        deltas.sort(key=lambda x: x[3])

        tasks_sorted = [d[0] for d in deltas]
        zinc_vals = [d[1] for d in deltas]
        tgt_vals = [d[2] for d in deltas]
        delta_vals = [d[3] for d in deltas]
        labels = [TASK_SHORT[TASKS.index(t)] for t in tasks_sorted]

        y = np.arange(len(tasks_sorted))

        # Draw waterfall bars
        for i, (zv, tv, dv) in enumerate(zip(zinc_vals, tgt_vals, delta_vals)):
            # ZINC accuracy bar (light)
            ax.barh(i, zv, height=0.6, color="#e0e0e0", edgecolor="none", zorder=1)
            # Target accuracy bar (colored)
            ax.barh(i, tv, height=0.6, color=color, alpha=0.7, edgecolor="none", zorder=2)
            # Delta annotation
            ax.text(tv + 0.01, i, f"{dv*100:+.0f}", va="center", fontsize=6,
                   color=PALETTE["red"] if dv < -0.1 else "#666666")

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel("Accuracy")
        ax.set_xlim(0, 1.1)
        ax.set_title(f"ZINC → {target_name}", fontsize=8, fontweight="bold")

        # Legend
        if ax == axes[0]:
            from matplotlib.patches import Patch
            legend_elements = [
                Patch(facecolor="#e0e0e0", label="ZINC→ZINC"),
                Patch(facecolor=color, alpha=0.7, label=f"ZINC→{target_name}"),
            ]
            ax.legend(handles=legend_elements, fontsize=6, loc="lower right")

    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    fig.savefig(args.output.with_suffix(".svg"))
    # fig.savefig(args.output.with_suffix(".pdf"))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
