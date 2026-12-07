"""
Figure 9: Domain shift slope/dumbbell chart.
For each task, dots connected by lines showing the drop from ZINC accuracy
to cross-domain accuracy. Clean, emphasizes magnitude of shift per task.

Usage: python figures/fig9_domain_slope.py \
       --zinc-results output/ablation_lr/lr_1e-4/results.json \
       --cod-dir output/cod_domain_shift \
       --qm9-dir output/qm9_domain_shift \
       --coconut-dir output/domain_transfer/coconut \
       --chembl-dir output/chembl_domain_shift
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from style import TASKS, PALETTE, DOUBLE_COL, apply_style

ABBREVS = ["FG", "RC", "CL", "CA", "FA"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zinc-results", type=Path, default=Path("output/ablation_lr/lr_1e-4/results.json"))
    parser.add_argument("--cod-dir", type=Path, default=Path("output/cod_domain_shift"))
    parser.add_argument("--qm9-dir", type=Path, default=Path("output/qm9_domain_shift"))
    parser.add_argument("--coconut-dir", type=Path, default=Path("output/domain_transfer/coconut"))
    parser.add_argument("--chembl-dir", type=Path, default=Path("output/chembl_domain_shift"))
    parser.add_argument("--nci-dir", type=Path, default=Path("output/domain_transfer/nci"))
    parser.add_argument("--pubchem-dir", type=Path, default=Path("output/domain_transfer/pubchem"))
    parser.add_argument("--output", type=Path, default=Path("figures/fig9_domain_slope.png"))
    args = parser.parse_args()

    apply_style()

    # Load ZINC baseline (model tested on ZINC)
    zinc = json.load(open(args.zinc_results)) if args.zinc_results.exists() else {}

    # Load cross-domain results
    domains = {}
    for name, ddir, fname in [("COD (1K)", args.cod_dir, "zinc_on_cod.json"),
                               ("QM9", args.qm9_dir, "zinc_on_qm9.json"),
                               ("COCONUT", args.coconut_dir, "zinc_on_coconut.json"),
                               ("ChEMBL", args.chembl_dir, "zinc_on_chembl.json"),
                               ("NCI", args.nci_dir, "zinc_on_nci.json"),
                               ("PubChem", args.pubchem_dir, "zinc_on_pubchem.json")]:
        fp = ddir / fname
        if fp.exists():
            domains[name] = json.load(open(fp))

    if not zinc or not domains:
        print("Missing data")
        return

    fig, ax = plt.subplots(figsize=(DOUBLE_COL * 0.85, 3.5))

    y_positions = np.arange(len(TASKS))
    domain_colors = {"COD (1K)": PALETTE["blue"], "QM9": PALETTE["orange"], "COCONUT": PALETTE["green"], "ChEMBL": PALETTE["cyan"], "NCI": PALETTE["red"], "PubChem": PALETTE["purple"]}
    domain_markers = {"COD (1K)": "o", "QM9": "o", "COCONUT": "o", "ChEMBL": "o", "NCI": "o", "PubChem": "o"}

    for di, (dname, ddata) in enumerate(domains.items()):
        offset = (di - 1.5) * 0.15
        color = domain_colors[dname]
        marker = domain_markers[dname]

        for ti, task in enumerate(TASKS):
            zinc_acc = zinc[task]["accuracy"] if task in zinc else 0
            cross_acc = ddata[task]["accuracy"] if task in ddata else 0
            y = ti + offset

            # Line connecting ZINC to cross-domain
            ax.plot([zinc_acc, cross_acc], [y, y], color=color, linewidth=3.0, alpha=0.6)

            # ZINC dot (open circle)
            ax.scatter(zinc_acc, y, color=color, marker="o", s=40, facecolors="none",
                      linewidths=1.0, zorder=5)
            # Cross-domain dot (filled)
            ax.scatter(cross_acc, y, color=color, marker=marker, s=40, zorder=5)

            # Annotations removed for cleaner presentation

    # Legend entries
    for dname in domains:
        color = domain_colors[dname]
        marker = domain_markers[dname]
        ax.scatter([], [], color=color, marker=marker, s=40, label=f"ZINC \u2192 {dname}")
    ax.scatter([], [], color="gray", marker="o", s=40, facecolors="none", linewidths=1.0, label="ZINC \u2192 ZINC")

    ax.set_yticks(y_positions)
    ax.set_yticklabels(ABBREVS, fontsize=9)
    ax.set_ylabel("Parsing Task", fontsize=9)
    ax.set_xlabel("Accuracy", fontsize=9)
    ax.set_xlim(0.1, 1.05)
    ax.tick_params(labelsize=8)
    # Single-panel — no panel label
    ax.invert_yaxis()
    leg = ax.legend(fontsize=8, loc="upper left")
    for line in leg.get_lines():
        line.set_linewidth(3.0)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".svg"), bbox_inches="tight")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
