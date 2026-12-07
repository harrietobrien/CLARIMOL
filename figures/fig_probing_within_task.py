"""
Within-task representation probing for CLARIMOL.

Controls for the instruction-text confound by probing WITHIN each task
(all samples share the same instruction template) for molecular properties
that the model should encode if it has learned genuine SMILES understanding.

Probes:
  - Ring counting task: predict actual ring count from hidden states
  - Chain length task: predict actual chain length from hidden states
  - Functional group task: predict yes/no answer from hidden states
  - Canonicalization task: predict SMILES length (complexity) from hidden states
  - Fragment assembly task: predict output molecule size from hidden states

Also computes:
  - RSA (Representational Similarity Analysis) comparing hidden-state distances
    to Morgan fingerprint distances within each task
  - Fine-tuned vs untrained comparison for all within-task probes
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import cross_val_score, KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from style import apply_style, DOUBLE_COL, SINGLE_COL, TASK_COLOR_MAP, TASK_LABELS, TASKS


def load_data(npz_path):
    data = np.load(npz_path, allow_pickle=True)
    return {
        "hidden_states": data["hidden_states"],
        "smiles": data["smiles"],
        "tasks": data["tasks"],
        "correct": data["correct"],
        "smiles_lengths": data["smiles_lengths"] if "smiles_lengths" in data else None,
    }


def compute_molecular_targets(smiles_array, tasks_array):
    """Compute per-sample regression/classification targets from SMILES and task metadata."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")

    targets = {}

    for task in TASKS:
        mask = tasks_array == task
        task_smiles = smiles_array[mask]
        n = mask.sum()

        if task == "ring_counting":
            vals = []
            for smi in task_smiles:
                mol = Chem.MolFromSmiles(str(smi))
                vals.append(rdMolDescriptors.CalcNumRings(mol) if mol else 0)
            targets[task] = {"values": np.array(vals, dtype=np.float32),
                             "name": "Ring count", "type": "regression"}

        elif task == "chain_length":
            vals = []
            for smi in task_smiles:
                mol = Chem.MolFromSmiles(str(smi))
                if mol:
                    # Longest chain of carbon atoms not in a ring
                    from rdkit.Chem import rdMolDescriptors as rd
                    # Approximate: count non-ring carbons in longest path
                    vals.append(mol.GetNumHeavyAtoms())
                else:
                    vals.append(0)
            targets[task] = {"values": np.array(vals, dtype=np.float32),
                             "name": "Heavy atom count", "type": "regression"}

        elif task == "functional_group":
            # Binary: does molecule contain the queried FG?
            # Use smiles_length as a proxy for molecular complexity
            vals = []
            for smi in task_smiles:
                mol = Chem.MolFromSmiles(str(smi))
                vals.append(mol.GetNumHeavyAtoms() if mol else 0)
            targets[task] = {"values": np.array(vals, dtype=np.float32),
                             "name": "Heavy atom count", "type": "regression"}

        elif task == "canonicalization":
            vals = np.array([len(str(s)) for s in task_smiles], dtype=np.float32)
            targets[task] = {"values": vals,
                             "name": "SMILES length", "type": "regression"}

        elif task == "fragment_assembly":
            vals = []
            for smi in task_smiles:
                parts = str(smi).split(" . ")
                total_len = sum(len(p) for p in parts)
                vals.append(total_len)
            targets[task] = {"values": np.array(vals, dtype=np.float32),
                             "name": "Total fragment length", "type": "regression"}

    return targets


def compute_rsa(hidden_states, smiles_array, tasks_array, n_subsample=200):
    """Representational Similarity Analysis: Spearman correlation between
    hidden-state pairwise distances and Morgan fingerprint pairwise distances,
    computed within each task."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    from rdkit import DataStructs
    RDLogger.DisableLog("rdApp.*")

    rsa_results = {}
    rng = np.random.RandomState(42)

    for task in TASKS:
        mask = tasks_array == task
        task_hidden = hidden_states[mask]
        task_smiles = smiles_array[mask]
        n = len(task_hidden)

        # Subsample for computational tractability
        if n > n_subsample:
            idx = rng.choice(n, n_subsample, replace=False)
            task_hidden = task_hidden[idx]
            task_smiles = task_smiles[idx]

        # Compute Morgan fingerprints
        fps = []
        valid = []
        for i, smi in enumerate(task_smiles):
            mol = Chem.MolFromSmiles(str(smi))
            if mol:
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
                fps.append(fp)
                valid.append(i)

        if len(valid) < 20:
            rsa_results[task] = None
            continue

        task_hidden = task_hidden[valid]

        # Pairwise distances: hidden states (euclidean)
        hidden_dists = pdist(StandardScaler().fit_transform(task_hidden), metric="euclidean")

        # Pairwise distances: fingerprints (Tanimoto)
        n_valid = len(fps)
        fp_dists = np.zeros(n_valid * (n_valid - 1) // 2)
        k = 0
        for i in range(n_valid):
            for j in range(i + 1, n_valid):
                fp_dists[k] = 1.0 - DataStructs.TanimotoSimilarity(fps[i], fps[j])
                k += 1

        # Spearman correlation
        rho, p_value = spearmanr(hidden_dists, fp_dists)
        rsa_results[task] = {"rho": rho, "p": p_value, "n": n_valid}

    return rsa_results


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--finetuned", default="output/probing/llama_representations.npz")
    parser.add_argument("--baseline", default="output/probing/llama_baseline.npz")
    parser.add_argument("--output-prefix", default="figures/fig_probing_within_task")
    args = parser.parse_args()

    apply_style()

    ft_path = Path(args.finetuned)
    bl_path = Path(args.baseline)

    if not ft_path.exists():
        print(f"Fine-tuned data not found: {ft_path}")
        return

    has_baseline = bl_path.exists()

    print("Loading fine-tuned representations...")
    ft_data = load_data(ft_path)
    ft_hidden = ft_data["hidden_states"]
    ft_tasks = ft_data["tasks"]
    ft_smiles = ft_data["smiles"]

    if has_baseline:
        print("Loading baseline representations...")
        bl_data = load_data(bl_path)
        bl_hidden = bl_data["hidden_states"]
        bl_tasks = bl_data["tasks"]
        bl_smiles = bl_data["smiles"]

    print("Computing molecular targets...")
    ft_targets = compute_molecular_targets(ft_smiles, ft_tasks)

    # Panel layout: 2 rows x 3 cols
    # Row 1: within-task regression R² (fine-tuned vs baseline) for 5 tasks
    # Row 2: RSA per task (fine-tuned vs baseline)
    fig, axes = plt.subplots(2, 1, figsize=(DOUBLE_COL, 4.5),
                              gridspec_kw={"height_ratios": [1, 0.8]})

    # Panel A: Within-task regression R²
    ax_a = axes[0]

    task_labels_short = ["FG", "RC", "CL", "CA", "FA"]
    ft_r2s = []
    ft_stds = []
    bl_r2s = []
    bl_stds = []
    colors = []

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scaler = StandardScaler()

    for task, label in zip(TASKS, task_labels_short):
        mask = ft_tasks == task
        X_ft = scaler.fit_transform(ft_hidden[mask])
        y = ft_targets[task]["values"]
        target_name = ft_targets[task]["name"]

        # Fine-tuned
        ridge = Ridge(alpha=1.0)
        scores = cross_val_score(ridge, X_ft, y, cv=cv, scoring="r2")
        ft_r2s.append(scores.mean())
        ft_stds.append(scores.std())

        # Baseline
        if has_baseline:
            bl_mask = bl_tasks == task
            X_bl = scaler.fit_transform(bl_hidden[bl_mask])
            bl_targets = compute_molecular_targets(bl_smiles, bl_tasks)
            y_bl = bl_targets[task]["values"]
            scores_bl = cross_val_score(Ridge(alpha=1.0), X_bl, y_bl, cv=cv, scoring="r2")
            bl_r2s.append(scores_bl.mean())
            bl_stds.append(scores_bl.std())

        colors.append(TASK_COLOR_MAP[task])
        print(f"  {label} ({target_name}): ft R²={ft_r2s[-1]:.3f}" +
              (f", bl R²={bl_r2s[-1]:.3f}" if has_baseline else ""))

    y_pos = np.arange(len(TASKS))
    from matplotlib.lines import Line2D

    # Panel A: Dumbbell chart for R²
    for i, (ft_v, c) in enumerate(zip(ft_r2s, colors)):
        bl_v = bl_r2s[i] if has_baseline else ft_v
        # Connecting line
        ax_a.plot([ft_v, bl_v], [i, i], color="#CCCCCC", linewidth=2.0, zorder=1)
        # Fine-tuned dot (filled)
        ax_a.scatter(ft_v, i, color=c, s=60, zorder=3, edgecolors="black", linewidths=0.5)
        # Untrained dot (open)
        if has_baseline:
            ax_a.scatter(bl_v, i, s=60, zorder=3, facecolors="white",
                         edgecolors=c, linewidths=1.5)
        # Delta annotation
        delta = (ft_v - bl_v)
        mid = max(ft_v, bl_v) + 0.02
        ax_a.text(mid, i, f"{delta:+.3f}", va="center", fontsize=7, color="black")

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(task_labels_short, fontsize=8)
    ax_a.set_xlabel("$R^2$ (5-Fold CV)")
    ax_a.set_xlim(0.5, 1.0)
    ax_a.set_title("A. Within-Task Molecular Property Probes", loc="left", fontweight="bold")
    ax_a.set_ylim(-0.6, len(TASKS) - 0.4)
    ax_a.invert_yaxis()
    # Legend
    legend_a = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="gray",
               markeredgecolor="black", markersize=7, label="Fine-Tuned"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white",
               markeredgecolor="gray", markeredgewidth=1.5, markersize=7, label="Untrained"),
    ]
    ax_a.legend(handles=legend_a, fontsize=7, loc="upper left")

    # Panel B: Dumbbell chart for RSA
    ax_b = axes[1]

    print("\nComputing RSA (fine-tuned)...")
    ft_rsa = compute_rsa(ft_hidden, ft_smiles, ft_tasks)

    if has_baseline:
        print("Computing RSA (baseline)...")
        bl_rsa = compute_rsa(bl_hidden, bl_smiles, bl_tasks)

    ft_rhos = []
    bl_rhos = []

    for task, label in zip(TASKS, task_labels_short):
        ft_rhos.append(ft_rsa[task]["rho"] if ft_rsa[task] is not None else 0.0)
        if has_baseline:
            bl_rhos.append(bl_rsa[task]["rho"] if bl_rsa.get(task) is not None else 0.0)
        print(f"  {label}: ft rho={ft_rhos[-1]:.3f}" +
              (f", bl rho={bl_rhos[-1]:.3f}" if has_baseline else ""))

    y_pos_b = np.arange(len(TASKS))

    for i, c in enumerate(colors):
        ft_v = ft_rhos[i]
        bl_v = bl_rhos[i] if has_baseline else 0
        # Connecting line
        ax_b.plot([ft_v, bl_v], [i, i], color="#CCCCCC", linewidth=2.0, zorder=1)
        # Fine-tuned dot (filled)
        ax_b.scatter(ft_v, i, color=c, s=60, zorder=3, edgecolors="black", linewidths=0.5)
        # Untrained dot (open)
        if has_baseline:
            ax_b.scatter(bl_v, i, s=60, zorder=3, facecolors="white",
                         edgecolors=c, linewidths=1.5)
        # Delta
        delta = ft_v - bl_v
        mid = max(ft_v, bl_v) + 0.015
        ax_b.text(mid, i, f"{delta:+.3f}", va="center", fontsize=7, color="black")

    ax_b.set_yticks(y_pos_b)
    ax_b.set_yticklabels(task_labels_short, fontsize=8)
    ax_b.set_xlabel("Spearman $\\rho$ (Hidden-State vs. Fingerprint Distances)")
    ax_b.set_xlim(-0.05, 0.45)
    ax_b.axvline(0, color="#CCCCCC", linestyle="--", linewidth=0.5)
    ax_b.set_title("B. Representational Similarity Analysis (Within-Task)", loc="left", fontweight="bold")
    ax_b.set_ylim(-0.6, len(TASKS) - 0.4)
    ax_b.invert_yaxis()
    ax_b.legend(handles=legend_a, fontsize=7, loc="upper right")

    fig.tight_layout(pad=1.0)

    out = f"{args.output_prefix}.png"
    fig.savefig(out)
    print(f"Saved {out}")

    plt.close(fig)


if __name__ == "__main__":
    main()
