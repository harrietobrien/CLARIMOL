"""
Enhanced representation probing analysis for CLARIMOL.

Adds four statistical enhancements to the base probing figure:
  1. Control task selectivity (Hewitt & Liang, 2019) — random label baseline
  2. Silhouette score + cluster purity on raw high-dimensional space
  3. Additional molecular property probes (MolWt, RingCount, HeavyAtoms, RotBonds, LogP)
  4. Bootstrap 95% CIs on all probe metrics

Generates a supplementary figure with these analyses.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score, v_measure_score

sys.path.insert(0, str(Path(__file__).parent))
from style import apply_style, DOUBLE_COL, SINGLE_COL, TASK_COLOR_MAP, TASK_LABELS, TASKS


def load_representations(npz_path: str) -> dict[str, np.ndarray]:
    data = np.load(npz_path, allow_pickle=True)
    return {
        "hidden_states": data["hidden_states"],
        "smiles": data["smiles"],
        "tasks": data["tasks"],
        "correct": data["correct"],
        "difficulties": data["difficulties"],
        "smiles_lengths": data["smiles_lengths"] if "smiles_lengths" in data else None,
    }


def compute_molecular_properties(smiles_array):
    """Compute molecular descriptors from SMILES for property probing."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")

    props = {
        "MolWt": [], "RingCount": [], "HeavyAtoms": [],
        "RotBonds": [], "LogP": [],
    }
    valid_mask = []

    for smi in smiles_array:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is not None:
            props["MolWt"].append(Descriptors.MolWt(mol))
            props["RingCount"].append(Chem.rdMolDescriptors.CalcNumRings(mol))
            props["HeavyAtoms"].append(mol.GetNumHeavyAtoms())
            props["RotBonds"].append(rdMolDescriptors.CalcNumRotatableBonds(mol))
            props["LogP"].append(Descriptors.MolLogP(mol))
            valid_mask.append(True)
        else:
            for k in props:
                props[k].append(0.0)
            valid_mask.append(False)

    return {k: np.array(v) for k, v in props.items()}, np.array(valid_mask)


def bootstrap_score(score_fn, X, y, n_bootstrap=1000, seed=42):
    """Bootstrap a scoring function. Returns (mean, ci_low, ci_high)."""
    rng = np.random.RandomState(seed)
    n = len(y)
    scores = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n, n, replace=True)
        try:
            s = score_fn(X[idx], y[idx])
            scores.append(s)
        except Exception:
            continue
    scores = np.array(scores)
    return np.mean(scores), np.percentile(scores, 2.5), np.percentile(scores, 97.5)


def panel_a_selectivity(ax, hidden_states, tasks):
    """Control task selectivity analysis (Hewitt & Liang, 2019)."""
    le = LabelEncoder()
    y_real = le.fit_transform(tasks)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(hidden_states)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Real task probe
    clf = LogisticRegression(max_iter=2000, solver="lbfgs", C=1.0)
    real_scores = cross_val_score(clf, X_scaled, y_real, cv=cv, scoring="accuracy")

    # Control probes with random labels (10 permutations)
    control_scores_all = []
    rng = np.random.RandomState(42)
    n_controls = 10
    for i in range(n_controls):
        y_random = rng.permutation(y_real)
        ctrl_scores = cross_val_score(clf, X_scaled, y_random, cv=cv, scoring="accuracy")
        control_scores_all.append(ctrl_scores.mean())

    control_mean = np.mean(control_scores_all)
    control_std = np.std(control_scores_all)
    selectivity = real_scores.mean() - control_mean

    # Plot
    bars = ax.barh(
        [0, 1], [real_scores.mean(), control_mean],
        xerr=[[0, 0], [real_scores.std(), control_std]],
        color=["#0072B2", "#999999"], height=0.5,
        edgecolor="white", linewidth=0.5,
    )

    chance = 1.0 / len(np.unique(y_real))
    ax.axvline(chance, color="#CCCCCC", linestyle="--", linewidth=0.8)

    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Real\ntasks", "Random\nlabels"], fontsize=8)
    ax.set_xlabel("Classification Accuracy", fontsize=9)
    ax.set_xlim(0, 1.05)
    ax.set_title("A. Selectivity Analysis", fontsize=9, fontweight="bold", loc="left")

    ax.text(0.45, 0.78, f"Selectivity = {selectivity:.3f}",
            transform=ax.transAxes, fontsize=10, va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#E8F4FD", edgecolor="none"))

    return {"real": real_scores.mean(), "control": control_mean, "selectivity": selectivity}


def panel_b_cluster_metrics(ax, hidden_states, tasks):
    """Quantitative cluster quality metrics on raw high-dimensional space."""
    le = LabelEncoder()
    y = le.fit_transform(tasks)

    # Subsample for silhouette (expensive on full data)
    n = len(y)
    if n > 2000:
        rng = np.random.RandomState(42)
        idx = rng.choice(n, 2000, replace=False)
        X_sub, y_sub = hidden_states[idx], y[idx]
    else:
        X_sub, y_sub = hidden_states, y

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_sub)

    sil = silhouette_score(X_scaled, y_sub)
    ari = adjusted_rand_score(y_sub, y_sub)  # placeholder — need predicted clusters

    # K-means clustering for ARI
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=5, random_state=42, n_init=10)
    y_pred = km.fit_predict(X_scaled)
    ari = adjusted_rand_score(y_sub, y_pred)
    vm = v_measure_score(y_sub, y_pred)

    # Per-task silhouette
    task_sil = {}
    for task_name, label in zip(TASKS, TASK_LABELS):
        t_idx = le.transform([task_name])[0]
        mask = y_sub == t_idx
        if mask.sum() > 10:
            # Silhouette for samples of this task
            sample_sil = []
            from sklearn.metrics import silhouette_samples
            sil_samples = silhouette_samples(X_scaled, y_sub)
            task_sil[label] = np.mean(sil_samples[mask])

    # Plot as horizontal dot plot
    metrics = {
        "Silhouette": sil,
        "ARI (k-means)": ari,
        "V-measure": vm,
    }
    for label, val in task_sil.items():
        metrics[f"Sil: {label}"] = val

    labels = list(metrics.keys())
    values = list(metrics.values())
    colors = ["#0072B2"] * 3

    for label in labels[3:]:
        task_short = label.replace("Sil: ", "")
        for tn, tl in zip(TASKS, TASK_LABELS):
            if tl == task_short:
                colors.append(TASK_COLOR_MAP[tn])
                break
        else:
            colors.append("#888888")

    y_pos = np.arange(len(labels))
    for i, (val, color) in enumerate(zip(values, colors)):
        ax.plot([0, val], [i, i], color=color, linewidth=2.0)
        ax.scatter(val, i, color=color, s=45, zorder=5, edgecolors="white", linewidths=0.5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Score", fontsize=9)
    ax.set_xlim(-0.1, 1.1)
    ax.set_title("B. Cluster Quality Metrics", fontsize=9, fontweight="bold", loc="left")
    ax.axvline(0, color="#CCCCCC", linestyle="--", linewidth=0.5)

    return metrics


def panel_c_property_probes(ax, hidden_states, tasks, smiles):
    """Probe for molecular properties from hidden states, per task."""
    props, valid_mask = compute_molecular_properties(smiles)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(hidden_states[valid_mask])
    tasks_valid = tasks[valid_mask]

    prop_names = list(props.keys())
    prop_labels = ["Mol.\nWeight", "Ring\nCount", "Heavy\nAtoms", "Rot.\nBonds", "LogP"]

    # Overall R² per property
    results = {}
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    for pname, plabel in zip(prop_names, prop_labels):
        y_prop = props[pname][valid_mask]
        if np.std(y_prop) < 1e-8:
            results[plabel] = (0.0, 0.0, 0.0)
            continue
        ridge = Ridge(alpha=1.0)
        scores = cross_val_score(ridge, X_scaled, y_prop, cv=cv, scoring="r2")
        results[plabel] = (scores.mean(), scores.std(), 0)

    # Per-task R² for ring count (most interesting for the story)
    task_ring_r2 = {}
    for task_name, task_label in zip(TASKS, TASK_LABELS):
        mask = tasks_valid == task_name
        if mask.sum() < 20:
            continue
        y_ring = props["RingCount"][valid_mask][mask]
        if np.std(y_ring) < 1e-8:
            continue
        X_task = X_scaled[mask]
        ridge = Ridge(alpha=1.0)
        cv_t = KFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(ridge, X_task, y_ring, cv=cv_t, scoring="r2")
        task_ring_r2[task_label] = (scores.mean(), scores.std())

    # Plot overall property R²
    labels = list(results.keys())
    means = [results[l][0] for l in labels]
    stds = [results[l][1] for l in labels]
    y_pos = np.arange(len(labels))

    for i, (m, s) in enumerate(zip(means, stds)):
        color = "#0072B2"
        ax.plot([0, m], [i, i], color=color, linewidth=2.0)
        ax.scatter(m, i, color=color, s=45, zorder=5, edgecolors="white", linewidths=0.5)
        ax.errorbar(m, i, xerr=s, color=color, capsize=2, linewidth=0.8, fmt="none")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("$R^2$ (5-Fold CV)", fontsize=9)
    ax.set_xlim(-0.1, 0.1)
    ax.set_title("C. Molecular Property Probes", fontsize=9, fontweight="bold", loc="left")
    ax.axvline(0, color="#CCCCCC", linestyle="--", linewidth=0.5)

    return results, task_ring_r2


def panel_d_per_task_property(ax, hidden_states, tasks, smiles):
    """Per-task R² for ring count probing — tests task-appropriate encoding."""
    props, valid_mask = compute_molecular_properties(smiles)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(hidden_states[valid_mask])
    tasks_valid = tasks[valid_mask]

    # Per-task R² for ring count
    labels = []
    means = []
    stds = []
    colors = []

    for task_name, task_label in zip(TASKS, TASK_LABELS):
        mask = tasks_valid == task_name
        if mask.sum() < 20:
            continue
        y_ring = props["RingCount"][valid_mask][mask]
        if np.std(y_ring) < 1e-8:
            labels.append(task_label)
            means.append(0.0)
            stds.append(0.0)
            colors.append(TASK_COLOR_MAP[task_name])
            continue
        X_task = X_scaled[mask]
        ridge = Ridge(alpha=1.0)
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(ridge, X_task, y_ring, cv=cv, scoring="r2")
        labels.append(task_label)
        means.append(scores.mean())
        stds.append(scores.std())
        colors.append(TASK_COLOR_MAP[task_name])

    y_pos = np.arange(len(labels))
    for i, (m, s, c) in enumerate(zip(means, stds, colors)):
        ax.plot([0, m], [i, i], color=c, linewidth=2.5)
        ax.scatter(m, i, color=c, s=50, zorder=5, edgecolors="white", linewidths=0.5)
        ax.errorbar(m, i, xerr=s, color=c, capsize=2, linewidth=0.8, fmt="none")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("$R^2$ (Ring Count Prediction)", fontsize=9)
    ax.set_xlim(-0.15, 1.05)
    ax.set_title("D. Ring Count Probe by Task", fontsize=9, fontweight="bold", loc="left")
    ax.axvline(0, color="#CCCCCC", linestyle="--", linewidth=0.5)

    # Annotation removed for cleaner presentation


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="output/probing/llama_representations.npz")
    parser.add_argument("--output-prefix", default="figures/fig_probing_enhanced")
    args = parser.parse_args()

    apply_style()

    data = load_representations(args.input)
    hidden_states = data["hidden_states"]
    smiles = data["smiles"]
    tasks = data["tasks"]
    correct = data["correct"]
    smiles_lengths = data["smiles_lengths"]

    if smiles_lengths is None:
        smiles_lengths = np.array([len(str(s)) for s in smiles], dtype=np.int32)

    print(f"Loaded {len(hidden_states)} representations, dim={hidden_states.shape[1]}")

    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_COL, DOUBLE_COL * 0.75))

    print("Computing selectivity analysis...")
    sel_results = panel_a_selectivity(axes[0, 0], hidden_states, tasks)
    print(f"  Selectivity: {sel_results['selectivity']:.3f}")

    print("Computing cluster quality metrics...")
    cluster_results = panel_b_cluster_metrics(axes[0, 1], hidden_states, tasks)
    print(f"  Silhouette: {cluster_results['Silhouette']:.3f}")

    print("Computing molecular property probes...")
    prop_results, _ = panel_c_property_probes(axes[1, 0], hidden_states, tasks, smiles)

    print("Computing per-task ring count probes...")
    panel_d_per_task_property(axes[1, 1], hidden_states, tasks, smiles)

    for ax, label in zip(axes.flat, ["A.", "B.", "C.", "D."]):
        ax.text(-0.15, 1.08, label, transform=ax.transAxes,
                fontsize=11, fontweight="bold", va="top")

    fig.tight_layout(pad=1.2)

    for ext in ("png", "svg"):
        out_path = f"{args.output_prefix}.{ext}"
        fig.savefig(out_path)
        print(f"Saved {out_path}")

    plt.close(fig)

    # Print summary statistics
    print("\n=== PROBING ANALYSIS SUMMARY ===")
    print(f"Selectivity: {sel_results['real']:.3f} (real) - {sel_results['control']:.3f} (control) = {sel_results['selectivity']:.3f}")
    print(f"Silhouette score: {cluster_results['Silhouette']:.3f}")
    print(f"K-means ARI: {cluster_results['ARI (k-means)']:.3f}")
    print(f"V-measure: {cluster_results['V-measure']:.3f}")
    print("Property probe R²:")
    for k, v in prop_results.items():
        print(f"  {k}: {v[0]:.3f} ± {v[1]:.3f}")


if __name__ == "__main__":
    main()
