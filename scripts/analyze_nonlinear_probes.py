"""
Non-linear probing analysis for CLARIMOL representation study.

Compares linear (Ridge) and non-linear (2-layer MLP) probes on LLM hidden
states to distinguish between information that is *lost* versus information
that is *non-linearly encoded*. If MLP R² >> Linear R², the molecular
property information is present but encoded non-linearly. If MLP R² ~= Linear
R², the information is genuinely absent from the representation.

Probes four molecular properties per task:
  - Heavy atom count (Descriptors.HeavyAtomCount)
  - Ring count (Descriptors.RingCount)
  - SMILES length (len(smiles))
  - LogP (Descriptors.MolLogP)

Fits Ridge regression (linear) and MLPRegressor (4096->256->1, non-linear)
with 5-fold CV for each (model, task, property) combination.

Outputs:
  - output/probing/nonlinear_probe_results.json
  - figures/fig_nonlinear_probes.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import cross_val_score, KFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "figures"))
from style import apply_style, DOUBLE_COL, TASK_COLOR_MAP, TASK_LABELS, TASKS


PROPERTIES = ["HeavyAtomCount", "RingCount", "SMILESLength", "LogP"]
PROPERTY_LABELS = ["Heavy atoms", "Ring count", "SMILES len.", "LogP"]


def _log(msg: str) -> None:
    """Print a message and flush stdout (needed for non-TTY execution)."""
    print(msg, flush=True)


def load_data(npz_path: str | Path) -> dict[str, np.ndarray]:
    """Load representation data from a .npz file."""
    data = np.load(npz_path, allow_pickle=True)
    return {
        "hidden_states": data["hidden_states"],
        "smiles": data["smiles"],
        "tasks": data["tasks"],
        "correct": data["correct"],
    }


def compute_properties(smiles_array: np.ndarray) -> dict[str, np.ndarray]:
    """Compute molecular descriptors from SMILES strings via RDKit.

    Parameters
    ----------
    smiles_array : np.ndarray
        Array of SMILES strings.

    Returns
    -------
    dict[str, np.ndarray]
        Mapping from property name to float32 array of values.
        Invalid molecules receive NaN.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog("rdApp.*")

    heavy = np.full(len(smiles_array), np.nan, dtype=np.float32)
    rings = np.full(len(smiles_array), np.nan, dtype=np.float32)
    slen = np.array([len(str(s)) for s in smiles_array], dtype=np.float32)
    logp = np.full(len(smiles_array), np.nan, dtype=np.float32)

    for i, smi in enumerate(smiles_array):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is not None:
            heavy[i] = Descriptors.HeavyAtomCount(mol)
            rings[i] = Descriptors.RingCount(mol)
            logp[i] = Descriptors.MolLogP(mol)

    return {
        "HeavyAtomCount": heavy,
        "RingCount": rings,
        "SMILESLength": slen,
        "LogP": logp,
    }


def fit_probes(
    X: np.ndarray,
    y: np.ndarray,
    random_state: int = 42,
) -> dict[str, dict[str, float]]:
    """Fit linear and non-linear probes via 5-fold CV.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix, shape (n_samples, n_features).
    y : np.ndarray
        Target values, shape (n_samples,).
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    dict with keys "linear" and "mlp", each containing "mean", "std", and
    per-fold "scores".
    """
    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)

    # Linear probe: Ridge regression
    ridge = Ridge(alpha=1.0)
    linear_scores = cross_val_score(ridge, X, y, cv=cv, scoring="r2")

    # Non-linear probe: 2-layer MLP (input -> 256 -> 1)
    mlp = MLPRegressor(
        hidden_layer_sizes=(256,),
        activation="relu",
        solver="adam",
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=random_state,
        batch_size=256,
    )
    mlp_scores = cross_val_score(mlp, X, y, cv=cv, scoring="r2")

    return {
        "linear": {
            "mean": float(linear_scores.mean()),
            "std": float(linear_scores.std()),
            "scores": linear_scores.tolist(),
        },
        "mlp": {
            "mean": float(mlp_scores.mean()),
            "std": float(mlp_scores.std()),
            "scores": mlp_scores.tolist(),
        },
    }


def run_probing(data: dict[str, np.ndarray], model_label: str) -> dict:
    """Run all probes for a single model's representations.

    Parameters
    ----------
    data : dict
        Loaded representation data with keys hidden_states, smiles, tasks.
    model_label : str
        Label for this model variant (e.g. "finetuned", "baseline").

    Returns
    -------
    dict
        Nested results: {task: {property: {linear: ..., mlp: ...}}}.
    """
    hidden_states = data["hidden_states"]
    smiles = data["smiles"]
    tasks = data["tasks"]

    _log(f"Computing molecular properties for {model_label}...")
    props = compute_properties(smiles)

    results = {}
    scaler = StandardScaler()

    for task in TASKS:
        mask = tasks == task
        X_task = hidden_states[mask]
        smiles_task = smiles[mask]
        n_task = mask.sum()

        _log(f"  {task} ({n_task} samples):")
        results[task] = {}

        # Scale features within this task subset
        X_scaled = scaler.fit_transform(X_task)

        for prop_name, prop_label in zip(PROPERTIES, PROPERTY_LABELS):
            y = props[prop_name][mask]

            # Skip samples with NaN (invalid RDKit parse)
            valid = ~np.isnan(y)
            if valid.sum() < 50:
                _log(f"    {prop_label}: skipped (only {valid.sum()} valid samples)")
                results[task][prop_name] = {
                    "linear": {"mean": float("nan"), "std": 0.0, "scores": []},
                    "mlp": {"mean": float("nan"), "std": 0.0, "scores": []},
                    "n_valid": int(valid.sum()),
                }
                continue

            X_valid = X_scaled[valid]
            y_valid = y[valid]

            # Skip constant targets (zero variance)
            if np.std(y_valid) < 1e-8:
                _log(f"    {prop_label}: skipped (constant target)")
                results[task][prop_name] = {
                    "linear": {"mean": 0.0, "std": 0.0, "scores": [0.0] * 5},
                    "mlp": {"mean": 0.0, "std": 0.0, "scores": [0.0] * 5},
                    "n_valid": int(valid.sum()),
                }
                continue

            probe_result = fit_probes(X_valid, y_valid)
            probe_result["n_valid"] = int(valid.sum())

            delta = probe_result["mlp"]["mean"] - probe_result["linear"]["mean"]
            _log(
                f"    {prop_label}: Linear R²={probe_result['linear']['mean']:.3f}, "
                f"MLP R²={probe_result['mlp']['mean']:.3f}, "
                f"delta={delta:+.3f}"
            )

            results[task][prop_name] = probe_result

    return results


def generate_figure(
    ft_results: dict,
    bl_results: dict | None,
    output_path: str | Path,
) -> None:
    """Generate the Linear vs MLP R² comparison figure.

    Layout: 5 rows (tasks) x 4 columns (properties). Each cell shows paired
    bars for Linear and MLP R², with fine-tuned (solid) and baseline (hatched)
    variants.

    Parameters
    ----------
    ft_results : dict
        Fine-tuned model probing results.
    bl_results : dict or None
        Baseline model probing results, or None if unavailable.
    output_path : str or Path
        Output path for the figure (without extension; .png and .svg saved).
    """
    apply_style()

    n_tasks = len(TASKS)
    n_props = len(PROPERTIES)

    fig, axes = plt.subplots(
        n_tasks, n_props,
        figsize=(DOUBLE_COL, DOUBLE_COL * 0.95),
        sharey=True,
    )

    bar_width = 0.35
    x_positions = np.array([0, 1])  # linear, mlp
    x_labels = ["Linear", "MLP"]

    for row, (task, task_label) in enumerate(zip(TASKS, TASK_LABELS)):
        task_color = TASK_COLOR_MAP[task]

        for col, (prop_name, prop_label) in enumerate(zip(PROPERTIES, PROPERTY_LABELS)):
            ax = axes[row, col]

            ft_entry = ft_results.get(task, {}).get(prop_name, {})
            ft_lin = ft_entry.get("linear", {}).get("mean", 0.0)
            ft_lin_std = ft_entry.get("linear", {}).get("std", 0.0)
            ft_mlp = ft_entry.get("mlp", {}).get("mean", 0.0)
            ft_mlp_std = ft_entry.get("mlp", {}).get("std", 0.0)

            # Fine-tuned bars
            ft_vals = [ft_lin, ft_mlp]
            ft_errs = [ft_lin_std, ft_mlp_std]
            bars_ft = ax.bar(
                x_positions - bar_width / 2 if bl_results else x_positions,
                ft_vals,
                bar_width if bl_results else bar_width * 1.5,
                yerr=ft_errs,
                color=task_color,
                alpha=0.85,
                edgecolor="white",
                linewidth=0.5,
                capsize=2,
                error_kw={"linewidth": 0.6},
            )

            # Baseline bars (hatched, lighter)
            if bl_results:
                bl_entry = bl_results.get(task, {}).get(prop_name, {})
                bl_lin = bl_entry.get("linear", {}).get("mean", 0.0)
                bl_lin_std = bl_entry.get("linear", {}).get("std", 0.0)
                bl_mlp = bl_entry.get("mlp", {}).get("mean", 0.0)
                bl_mlp_std = bl_entry.get("mlp", {}).get("std", 0.0)

                bl_vals = [bl_lin, bl_mlp]
                bl_errs = [bl_lin_std, bl_mlp_std]
                bars_bl = ax.bar(
                    x_positions + bar_width / 2,
                    bl_vals,
                    bar_width,
                    yerr=bl_errs,
                    color=task_color,
                    alpha=0.3,
                    edgecolor="white",
                    linewidth=0.5,
                    hatch="///",
                    capsize=2,
                    error_kw={"linewidth": 0.6},
                )

            # Delta annotation at top of MLP bar (fine-tuned only)
            delta = ft_mlp - ft_lin
            if not np.isnan(delta) and abs(delta) > 0.005:
                sign = "+" if delta > 0 else ""
                mlp_top = max(ft_mlp + ft_mlp_std, 0)
                ax.text(
                    x_positions[1],
                    min(mlp_top + 0.04, 1.0),
                    f"{sign}{delta:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=5.5,
                    color="#333333",
                    fontweight="bold",
                )

            # Formatting
            ax.set_xticks(x_positions)
            ax.set_xticklabels(x_labels, fontsize=6)
            ax.set_ylim(-0.15, 1.15)
            ax.axhline(0, color="#CCCCCC", linestyle="--", linewidth=0.4)

            # Column titles (top row only)
            if row == 0:
                ax.set_title(prop_label, fontsize=8)

            # Row labels (left column only)
            if col == 0:
                ax.set_ylabel(task_label, fontsize=7.5, fontweight="bold")

            # Y-axis label (leftmost column, middle row)
            if col == 0 and row == n_tasks // 2:
                ax.text(
                    -0.55, 0.5, "$R^2$ (5-fold CV)",
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=8,
                )

    # Shared legend
    legend_elements = [
        Line2D([0], [0], color="#666666", marker="s", markersize=6,
               markerfacecolor="#666666", alpha=0.85, linewidth=0, label="Fine-tuned"),
    ]
    if bl_results:
        legend_elements.append(
            Line2D([0], [0], color="#666666", marker="s", markersize=6,
                   markerfacecolor="#666666", alpha=0.3, linewidth=0, label="Untrained"),
        )

    fig.legend(
        handles=legend_elements,
        loc="upper center",
        ncol=2,
        fontsize=7,
        bbox_to_anchor=(0.5, 1.02),
        frameon=False,
    )

    fig.tight_layout(rect=[0.03, 0, 1, 0.97], h_pad=1.0, w_pad=0.6)

    output_path = Path(output_path)
    for ext in ("png", "svg"):
        out = output_path.with_suffix(f".{ext}")
        fig.savefig(out)
        _log(f"Saved {out}")

    plt.close(fig)


def print_summary(ft_results: dict, bl_results: dict | None) -> None:
    """Print a summary table of linear vs MLP probe results."""
    _log("\nNon-linear Probing Summary")
    _log(f"{'Task':<20} {'Property':<15} {'Model':<12} {'Linear R²':>10} {'MLP R²':>10} {'Delta':>8}")
    _log("-" * 80)

    for task, task_label in zip(TASKS, TASK_LABELS):
        for prop_name, prop_label in zip(PROPERTIES, PROPERTY_LABELS):
            for label, results in [("Fine-tuned", ft_results), ("Untrained", bl_results)]:
                if results is None:
                    continue
                entry = results.get(task, {}).get(prop_name, {})
                lin = entry.get("linear", {}).get("mean", float("nan"))
                mlp = entry.get("mlp", {}).get("mean", float("nan"))
                delta = mlp - lin if not (np.isnan(lin) or np.isnan(mlp)) else float("nan")
                _log(
                    f"{task_label:<20} {prop_label:<15} {label:<12} "
                    f"{lin:>10.3f} {mlp:>10.3f} {delta:>+8.3f}"
                )

    # Interpretation summary
    _log("\nInterpretation guide:")
    _log("  MLP R² >> Linear R²  =>  information present but non-linearly encoded")
    _log("  MLP R² ~= Linear R²  =>  information genuinely absent from representation")
    _log("  Large delta for fine-tuned but not baseline  =>  training created non-linear encoding")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Non-linear probing: Linear vs MLP probe comparison."
    )
    parser.add_argument(
        "--finetuned",
        default="output/probing/llama_representations.npz",
        help="Path to fine-tuned representations .npz file.",
    )
    parser.add_argument(
        "--baseline",
        default="output/probing/llama_baseline.npz",
        help="Path to baseline (untrained) representations .npz file.",
    )
    parser.add_argument(
        "--output-json",
        default="output/probing/nonlinear_probe_results.json",
        help="Path for JSON results output.",
    )
    parser.add_argument(
        "--output-figure",
        default="figures/fig_nonlinear_probes",
        help="Path prefix for figure output (extensions added automatically).",
    )
    args = parser.parse_args()

    # Resolve paths relative to project root
    project_root = Path(__file__).resolve().parent.parent
    ft_path = project_root / args.finetuned
    bl_path = project_root / args.baseline
    json_path = project_root / args.output_json
    fig_path = project_root / args.output_figure

    if not ft_path.exists():
        _log(f"Fine-tuned data not found: {ft_path}")
        sys.exit(1)

    has_baseline = bl_path.exists()
    if not has_baseline:
        _log(f"Baseline data not found: {bl_path} (proceeding without baseline)")

    # Load data
    _log(f"Loading fine-tuned representations from {ft_path}...")
    ft_data = load_data(ft_path)
    _log(f"  Shape: {ft_data['hidden_states'].shape}")

    bl_data = None
    if has_baseline:
        _log(f"Loading baseline representations from {bl_path}...")
        bl_data = load_data(bl_path)
        _log(f"  Shape: {bl_data['hidden_states'].shape}")

    # Run probes
    _log("\nProbing fine-tuned model...")
    ft_results = run_probing(ft_data, "fine-tuned")

    bl_results = None
    if bl_data is not None:
        _log("\nProbing baseline model...")
        bl_results = run_probing(bl_data, "baseline")

    # Save JSON results
    json_path.parent.mkdir(parents=True, exist_ok=True)
    output = {"finetuned": ft_results}
    if bl_results is not None:
        output["baseline"] = bl_results

    with open(json_path, "w") as f:
        json.dump(output, f, indent=2)
    _log(f"\nResults saved to {json_path}")

    # Print summary
    print_summary(ft_results, bl_results)

    # Generate figure
    _log("\nGenerating figure...")
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    generate_figure(ft_results, bl_results, fig_path)


if __name__ == "__main__":
    main()
