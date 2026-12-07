"""
Molecular descriptor analysis of prediction failures.

Computes RDKit descriptors for each molecule in the predictions, fits
logistic regression per task to predict failure probability from descriptors,
and generates a two-panel figure: (A) feature importance bar chart,
(B) partial dependence plots for the top-2 descriptors per task.

Usage:
    python figures/fig_descriptor_regression.py
    python figures/fig_descriptor_regression.py --pred-dir output/multi_seed --model mistral-7b
"""
import argparse
import json
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from style import apply_style, DOUBLE_COL, TASKS, TASK_LABELS, TASK_COLOR_MAP

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


DESCRIPTOR_NAMES = [
    "MolWt", "LogP", "TPSA", "NumRotBonds",
    "NumAromRings", "NumHeavyAtoms", "FractionCSP3",
]

DESCRIPTOR_LABELS = [
    "MolWt", "LogP", "TPSA", "RotBonds",
    "AromRings", "HeavyAtoms", "FracCSP3",
]


def compute_descriptors(smiles):
    """Compute molecular descriptors from a SMILES string. Returns None on failure."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            rdMolDescriptors.CalcNumRotatableBonds(mol),
            Descriptors.NumAromaticRings(mol),
            mol.GetNumHeavyAtoms(),
            Descriptors.FractionCSP3(mol),
        ]
    except Exception:
        return None


def load_predictions(pred_dir, model, seed):
    """Load prediction JSONL for a given model and seed."""
    path = pred_dir / model / seed / "predictions.jsonl"
    if not path.exists():
        print(f"  [skip] {path} not found")
        return None
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def fit_per_task(records):
    """
    Fit logistic regression per task predicting failure from descriptors.
    Returns dict of task -> (model, scaler, coef_abs, feature_names).
    """
    task_data = defaultdict(lambda: {"X": [], "y": []})

    for r in records:
        desc = compute_descriptors(r["smiles"])
        if desc is None:
            continue
        task_data[r["task"]]["X"].append(desc)
        # Target: 1 = failure, 0 = success
        task_data[r["task"]]["y"].append(0 if r["correct"] else 1)

    results = {}
    for task in TASKS:
        if task not in task_data or len(task_data[task]["X"]) < 50:
            print(f"  [skip] {task}: insufficient data ({len(task_data.get(task, {}).get('X', []))} samples)")
            continue

        X = np.array(task_data[task]["X"])
        y = np.array(task_data[task]["y"])

        # Skip if no variance in target
        if y.sum() == 0 or y.sum() == len(y):
            print(f"  [skip] {task}: no variance in target (all {'correct' if y.sum() == 0 else 'wrong'})")
            continue

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
            clf.fit(X_scaled, y)

        coef_abs = np.abs(clf.coef_[0])
        accuracy = clf.score(X_scaled, y)
        failure_rate = y.mean()
        print(f"  {task}: n={len(y)}, failure_rate={failure_rate:.3f}, "
              f"logreg_acc={accuracy:.3f}")

        results[task] = {
            "model": clf,
            "scaler": scaler,
            "coef_abs": coef_abs,
            "coef_raw": clf.coef_[0],
            "X": X,
            "y": y,
        }

    return results


def partial_dependence(clf, scaler, X, feature_idx, grid_resolution=50):
    """
    Compute partial dependence of the failure probability on a single feature.
    Returns (grid_values, mean_predictions).
    """
    X_scaled = scaler.transform(X)
    feat_vals = X[:, feature_idx]
    grid = np.linspace(np.percentile(feat_vals, 5), np.percentile(feat_vals, 95), grid_resolution)

    preds = []
    for val in grid:
        X_copy = X_scaled.copy()
        # Scale the raw value into the standardized space
        X_copy[:, feature_idx] = (val - scaler.mean_[feature_idx]) / scaler.scale_[feature_idx]
        pred = clf.predict_proba(X_copy)[:, 1].mean()
        preds.append(pred)

    return grid, np.array(preds)


def main():
    parser = argparse.ArgumentParser(
        description="Molecular descriptor analysis of prediction failures."
    )
    parser.add_argument(
        "--pred-dir", type=Path,
        default=Path("output/multi_seed"),
        help="Directory containing per-model prediction subdirectories."
    )
    parser.add_argument(
        "--model", type=str, default="mistral-7b",
        help="Model to analyze."
    )
    parser.add_argument(
        "--seed", type=str, default="seed_42",
        help="Seed subdirectory to use."
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("figures/fig_descriptor_regression.png"),
        help="Output figure path."
    )
    args = parser.parse_args()

    if not HAS_RDKIT:
        print("ERROR: RDKit is required. Install with: pip install rdkit")
        return
    if not HAS_SKLEARN:
        print("ERROR: scikit-learn is required. Install with: pip install scikit-learn")
        return

    apply_style()

    records = load_predictions(args.pred_dir, args.model, args.seed)
    if records is None:
        print("ERROR: No predictions found. Exiting.")
        return

    print(f"Loaded {len(records)} predictions for {args.model}/{args.seed}")
    print(f"Computing descriptors and fitting logistic regression per task...")

    results = fit_per_task(records)
    if not results:
        print("ERROR: No tasks had sufficient data for fitting. Exiting.")
        return

    fitted_tasks = [t for t in TASKS if t in results]
    n_tasks = len(fitted_tasks)

    # Panel A: Feature importance (absolute standardized coefficients)
    # Panel B: Partial dependence for top-2 descriptors per task
    fig = plt.figure(figsize=(DOUBLE_COL * 1.5, 2.8 + 0.9 * n_tasks), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.5], wspace=0.25)

    # Panel A: grouped horizontal bar chart of feature importances
    ax_a = fig.add_subplot(gs[0])
    bar_height = 0.8 / n_tasks
    y_pos = np.arange(len(DESCRIPTOR_LABELS))

    for i, task in enumerate(fitted_tasks):
        coef = results[task]["coef_abs"]
        # Normalize to max=1 for comparability across tasks
        coef_norm = coef / (coef.max() + 1e-8)
        task_idx = TASKS.index(task)
        color = TASK_COLOR_MAP.get(task, "#888888")
        offset = (i - n_tasks / 2 + 0.5) * bar_height
        ax_a.barh(
            y_pos + offset, coef_norm, bar_height * 0.9,
            label=TASK_LABELS[task_idx], color=color, alpha=0.8,
            edgecolor="white", linewidth=0.3,
        )

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(DESCRIPTOR_LABELS, fontsize=10)
    ax_a.tick_params(axis="x", labelsize=9)
    ax_a.set_xlabel("Normalized |Coefficient|", fontsize=15)
    ax_a.set_title("A  Feature Importance", fontsize=12, fontweight="bold", loc="left")
    ax_a.legend(fontsize=9, loc="lower right")
    ax_a.invert_yaxis()

    # Panel B: partial dependence plots (top-2 descriptors per task)
    gs_b = gs[1].subgridspec(n_tasks, 2, hspace=0.25, wspace=0.05)

    for row, task in enumerate(fitted_tasks):
        coef = results[task]["coef_abs"]
        top2_idx = np.argsort(coef)[-2:][::-1]
        task_idx = TASKS.index(task)
        color = TASK_COLOR_MAP.get(task, "#888888")

        for col, feat_idx in enumerate(top2_idx):
            ax = fig.add_subplot(gs_b[row, col])
            grid, preds = partial_dependence(
                results[task]["model"], results[task]["scaler"],
                results[task]["X"], feat_idx,
            )
            ax.plot(grid, preds, color=color, linewidth=1.2)
            ax.fill_between(grid, 0, preds, color=color, alpha=0.15)
            ax.set_xlabel(DESCRIPTOR_LABELS[feat_idx], fontsize=12)
            if col == 0:
                ax.set_ylabel("P(fail)", fontsize=12)
            ax.tick_params(labelsize=9)

            if row == 0 and col == 0:
                ax.set_title("B  Partial Dependence", fontsize=12,
                             fontweight="bold", loc="left")
            if col == 0:
                ax.annotate(
                    TASK_LABELS[task_idx], xy=(0, 0.5),
                    xycoords="axes fraction", xytext=(-62, 0),
                    textcoords="offset points", fontsize=11,
                    fontweight="bold",
                    ha="right", va="center", rotation=0,
                )

    fig.subplots_adjust(right=0.95)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight", pad_inches=0.1)
    fig.savefig(args.output.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.1)
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
