"""
Layer-wise probe accuracy for CLARIMOL probing analysis.

Fits a logistic regression probe at each sampled transformer layer to measure
where task-specific representations emerge across network depth. Produces a
single-panel line plot with one curve per task and a shaded overall accuracy band.

Expected input: output/probing/llama_layerwise.npz containing:
  - hidden_states_layer_{i} for i in {0, 4, 8, 12, 16, 20, 24, 28, 31}
  - tasks (5000,) string array of task names
  - smiles_lengths (5000,) integer array
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from style import apply_style, DOUBLE_COL, TASK_COLOR_MAP, TASK_LABELS, TASKS

LAYER_INDICES = [0, 4, 8, 12, 16, 20, 24, 28, 31]


def load_layerwise_data(npz_path: str) -> tuple[dict[int, np.ndarray], np.ndarray, np.ndarray]:
    """Load per-layer hidden states and metadata.

    Returns
    -------
    layer_states : dict mapping layer index to (N, D) hidden state array
    tasks : (N,) string array of task names
    smiles_lengths : (N,) integer array
    """
    data = np.load(npz_path, allow_pickle=True)
    layer_states = {}
    for idx in LAYER_INDICES:
        key = f"hidden_states_layer_{idx}"
        if key in data:
            layer_states[idx] = data[key]
    tasks = data["tasks"]
    smiles_lengths = data["smiles_lengths"] if "smiles_lengths" in data else None
    return layer_states, tasks, smiles_lengths


def probe_layer(
    X: np.ndarray,
    y: np.ndarray,
    task_encoder: LabelEncoder,
    cv: StratifiedKFold,
) -> tuple[float, float, dict[str, float]]:
    """Fit logistic regression probe on a single layer.

    Returns
    -------
    overall_mean : mean 5-fold CV accuracy across all tasks
    overall_std : standard deviation of fold accuracies
    per_task : dict mapping task name to per-task accuracy
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    clf = LogisticRegression(
        max_iter=2000, solver="lbfgs", multi_class="multinomial", C=1.0,
    )

    # Overall accuracy
    scores = cross_val_score(clf, X_scaled, y, cv=cv, scoring="accuracy")
    overall_mean = scores.mean()
    overall_std = scores.std()

    # Per-task accuracy via per-fold breakdown
    per_task_correct = {t: [] for t in TASKS}
    per_task_total = {t: [] for t in TASKS}

    for train_idx, test_idx in cv.split(X_scaled, y):
        clf_fold = LogisticRegression(
            max_iter=2000, solver="lbfgs", multi_class="multinomial", C=1.0,
        )
        clf_fold.fit(X_scaled[train_idx], y[train_idx])
        y_pred = clf_fold.predict(X_scaled[test_idx])
        y_true = y[test_idx]

        for task_name in TASKS:
            task_label = task_encoder.transform([task_name])[0]
            mask = y_true == task_label
            if mask.sum() > 0:
                per_task_correct[task_name].append((y_pred[mask] == y_true[mask]).sum())
                per_task_total[task_name].append(mask.sum())

    per_task = {}
    for task_name in TASKS:
        total = sum(per_task_total[task_name])
        if total > 0:
            per_task[task_name] = sum(per_task_correct[task_name]) / total
        else:
            per_task[task_name] = 0.0

    return overall_mean, overall_std, per_task


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Layer-wise probe accuracy figure.")
    parser.add_argument("--input", default="output/probing/llama_layerwise.npz")
    parser.add_argument("--output-prefix", default="figures/fig_probing_layerwise")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(
            f"Input file not found: {input_path}\n"
            f"Expected format: npz with keys hidden_states_layer_{{0,4,8,...,31}}, "
            f"tasks, smiles_lengths.\n"
            f"Run the layer-wise extraction script first."
        )
        sys.exit(1)

    apply_style()

    layer_states, tasks, smiles_lengths = load_layerwise_data(str(input_path))
    available_layers = sorted(layer_states.keys())
    print(f"Loaded {len(available_layers)} layers: {available_layers}")
    print(f"Samples: {len(tasks)}, hidden dim: {layer_states[available_layers[0]].shape[1]}")

    le = LabelEncoder()
    y = le.fit_transform(tasks)
    n_classes = len(le.classes_)
    chance = 1.0 / n_classes

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    overall_means = []
    overall_stds = []
    per_task_curves = {t: [] for t in TASKS}

    for layer_idx in available_layers:
        print(f"  Probing layer {layer_idx}...")
        X = layer_states[layer_idx]
        mean_acc, std_acc, per_task = probe_layer(X, y, le, cv)
        overall_means.append(mean_acc)
        overall_stds.append(std_acc)
        for t in TASKS:
            per_task_curves[t].append(per_task.get(t, 0.0))

    overall_means = np.array(overall_means)
    overall_stds = np.array(overall_stds)

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(DOUBLE_COL, DOUBLE_COL * 0.42))

    # Shaded overall accuracy band
    ax.fill_between(
        available_layers,
        overall_means - overall_stds,
        overall_means + overall_stds,
        color="#CCCCCC", alpha=0.35, label="Overall (mean +/- std)",
    )
    ax.plot(
        available_layers, overall_means,
        color="#555555", linewidth=1.5, linestyle="--", zorder=3,
    )

    # Per-task lines
    for task_name, task_label in zip(TASKS, TASK_LABELS):
        ax.plot(
            available_layers,
            per_task_curves[task_name],
            color=TASK_COLOR_MAP[task_name],
            linewidth=1.5,
            marker="o",
            markersize=3.5,
            label=task_label,
            zorder=4,
        )

    # Chance level
    ax.axhline(chance, color="#AAAAAA", linestyle=":", linewidth=0.8, zorder=1)
    ax.text(
        available_layers[-1] + 0.5, chance, f"chance ({chance:.2f})",
        fontsize=6, va="center", color="#888888",
    )

    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Linear Probe Accuracy")
    ax.set_xticks(available_layers)
    ax.set_xlim(available_layers[0] - 0.5, available_layers[-1] + 2.5)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", ncol=3, fontsize=6.5)

    fig.tight_layout(pad=0.8)

    for ext in ("png", "svg"):
        out_path = f"{args.output_prefix}.{ext}"
        fig.savefig(out_path)
        print(f"Saved {out_path}")
    plt.close(fig)

    # Summary
    print("\nLayer-wise probe summary:")
    print(f"  Layers: {available_layers}")
    print(f"  Overall accuracy range: {overall_means.min():.3f} - {overall_means.max():.3f}")
    for t, tl in zip(TASKS, TASK_LABELS):
        vals = per_task_curves[t]
        print(f"  {tl}: {min(vals):.3f} - {max(vals):.3f}")


if __name__ == "__main__":
    main()
