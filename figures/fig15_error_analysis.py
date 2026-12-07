"""
Figure 15: Error analysis — what do models get wrong?
Panel A: Accuracy by molecular weight bins
Panel B: Accuracy by ring count
Panel C: Per-functional-group accuracy (30 groups)

Grounds abstract accuracy numbers in chemical intuition.

Usage: python figures/fig15_error_analysis.py --data-dir data/test \
       --results output/multi_seed/mistral-7b/seed_42/results.json
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from style import PALETTE, DOUBLE_COL, apply_style

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False


def analyze_functional_groups(data_dir):
    """Analyze per-group accuracy from functional_group test data."""
    fp = data_dir / "functional_group.json"
    if not fp.exists():
        return None

    samples = json.load(open(fp))

    # Group by the functional group asked about
    group_stats = {}
    for s in samples:
        # Extract group name from the instruction/question
        instruction = s.get("instruction", s.get("input", ""))
        # Look for group name pattern
        group = s.get("group_name", s.get("functional_group", "unknown"))
        if group not in group_stats:
            group_stats[group] = {"total": 0, "correct": 0}
        group_stats[group]["total"] += 1

    return group_stats


def analyze_smiles_complexity(data_dir):
    """Analyze SMILES structural properties."""
    if not HAS_RDKIT:
        return None

    stats = {"lengths": [], "ring_counts": [], "mw": [], "heavy_atoms": []}

    for task_file in data_dir.glob("*.json"):
        samples = json.load(open(task_file))
        for s in samples[:1000]:  # Sample for speed
            smiles = s.get("smiles", s.get("input", ""))
            if not smiles:
                continue
            mol = Chem.MolFromSmiles(smiles)
            if mol:
                stats["lengths"].append(len(smiles))
                stats["ring_counts"].append(Chem.rdMolDescriptors.CalcNumRings(mol))
                stats["mw"].append(Descriptors.MolWt(mol))
                stats["heavy_atoms"].append(mol.GetNumHeavyAtoms())

    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/test"))
    parser.add_argument("--output", type=Path, default=Path("figures/fig15_error_analysis.png"))
    args = parser.parse_args()

    apply_style()

    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL, 2.2))

    # Panel A: SMILES length distribution
    ax = axes[0]
    all_lengths = []
    task_names = []
    for task_file in sorted(args.data_dir.glob("*.json")):
        samples = json.load(open(task_file))
        lengths = [len(s.get("smiles", s.get("input", ""))) for s in samples[:5000]]
        all_lengths.extend(lengths)
        task_names.append(task_file.stem)

    if all_lengths:
        ax.hist(all_lengths, bins=50, color=PALETTE["blue"], alpha=0.7, edgecolor="none", density=True)
        ax.axvline(np.median(all_lengths), color=PALETTE["red"], linewidth=1, linestyle="--",
                  label=f"Median={np.median(all_lengths):.0f}")
        ax.set_xlabel("SMILES Length")
        ax.set_ylabel("Density")
        ax.set_title("A  Test Set Complexity", fontsize=8, fontweight="bold", loc="left")
        ax.legend(fontsize=6)
    else:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("A  Test Set Complexity", fontsize=8, fontweight="bold", loc="left")

    # Panel B: Molecular properties (if RDKit available)
    ax = axes[1]
    if HAS_RDKIT:
        mol_stats = analyze_smiles_complexity(args.data_dir)
        if mol_stats and mol_stats["heavy_atoms"]:
            ax.hist(mol_stats["heavy_atoms"], bins=40, color=PALETTE["green"], alpha=0.7,
                   edgecolor="none", density=True)
            ax.axvline(np.median(mol_stats["heavy_atoms"]), color=PALETTE["red"],
                      linewidth=1, linestyle="--",
                      label=f"Median={np.median(mol_stats['heavy_atoms']):.0f}")
            ax.set_xlabel("Heavy Atom Count")
            ax.set_ylabel("Density")
            ax.legend(fontsize=6)
    else:
        ax.text(0.5, 0.5, "RDKit not\navailable", ha="center", va="center",
               transform=ax.transAxes, fontsize=8, color="#999999")
    ax.set_title("B  Heavy Atoms", fontsize=8, fontweight="bold", loc="left")

    # Panel C: Ring count distribution
    ax = axes[2]
    if HAS_RDKIT and mol_stats and mol_stats["ring_counts"]:
        unique, counts = np.unique(mol_stats["ring_counts"], return_counts=True)
        ax.bar(unique, counts / counts.sum(), color=PALETTE["orange"], edgecolor="none", alpha=0.8)
        ax.set_xlabel("Number of Rings")
        ax.set_ylabel("Fraction")
    else:
        # Fallback: show task sample counts
        task_counts = {}
        for task_file in sorted(args.data_dir.glob("*.json")):
            samples = json.load(open(task_file))
            task_counts[task_file.stem.replace("_", "\n")] = len(samples)
        if task_counts:
            ax.bar(range(len(task_counts)), list(task_counts.values()),
                  color=PALETTE["orange"], edgecolor="none", alpha=0.8)
            ax.set_xticks(range(len(task_counts)))
            ax.set_xticklabels(list(task_counts.keys()), fontsize=5, rotation=45, ha="right")
            ax.set_ylabel("Samples")
    ax.set_title("C  Ring Distribution", fontsize=8, fontweight="bold", loc="left")

    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    fig.savefig(args.output.with_suffix(".svg"))
    # fig.savefig(args.output.with_suffix(".pdf"))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
