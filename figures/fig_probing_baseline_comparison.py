"""
Baseline comparison of fine-tuned vs untrained model representations.

Produces a 2x2 figure:
  A: t-SNE of fine-tuned hidden states colored by task
  B: t-SNE of untrained hidden states colored by task
  C: Overall linear probe accuracy comparison (horizontal bars)
  D: Per-task linear probe accuracy (grouped dot plot, fine-tuned vs untrained)

The visual contrast between clustered (A) and unclustered (B) t-SNE embeddings
demonstrates that fine-tuning induces task-specific structure in the representation.

Expected inputs:
  - output/probing/llama_representations.npz (fine-tuned, 5000 x 4096)
  - output/probing/llama_baseline.npz (untrained, same format)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from style import apply_style, DOUBLE_COL, TASK_COLOR_MAP, TASK_LABELS, TASKS


def load_representations(npz_path: str) -> dict[str, np.ndarray]:
    """Load hidden states and metadata from an npz file."""
    data = np.load(npz_path, allow_pickle=True)
    result = {
        "hidden_states": data["hidden_states"],
        "tasks": data["tasks"],
    }
    if "smiles" in data:
        result["smiles"] = data["smiles"]
    if "correct" in data:
        result["correct"] = data["correct"]
    if "difficulties" in data:
        result["difficulties"] = data["difficulties"]
    if "smiles_lengths" in data:
        result["smiles_lengths"] = data["smiles_lengths"]
    return result


def compute_probe_accuracy(
    hidden_states: np.ndarray,
    tasks: np.ndarray,
    le: LabelEncoder,
) -> tuple[float, float, dict[str, float]]:
    """Compute overall and per-task linear probe accuracy.

    Returns (overall_mean, overall_std, per_task_accuracy).
    """
    y = le.transform(tasks)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(hidden_states)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    clf = LogisticRegression(
        max_iter=2000, solver="lbfgs", multi_class="multinomial", C=1.0,
    )

    # Overall
    scores = cross_val_score(clf, X_scaled, y, cv=cv, scoring="accuracy")
    overall_mean = scores.mean()
    overall_std = scores.std()

    # Per-task via fold-level breakdown
    per_task_correct = {t: 0 for t in TASKS}
    per_task_total = {t: 0 for t in TASKS}

    for train_idx, test_idx in cv.split(X_scaled, y):
        clf_fold = LogisticRegression(
            max_iter=2000, solver="lbfgs", multi_class="multinomial", C=1.0,
        )
        clf_fold.fit(X_scaled[train_idx], y[train_idx])
        y_pred = clf_fold.predict(X_scaled[test_idx])
        y_true = y[test_idx]

        for task_name in TASKS:
            label = le.transform([task_name])[0]
            mask = y_true == label
            if mask.sum() > 0:
                per_task_correct[task_name] += (y_pred[mask] == y_true[mask]).sum()
                per_task_total[task_name] += mask.sum()

    per_task = {}
    for t in TASKS:
        per_task[t] = per_task_correct[t] / per_task_total[t] if per_task_total[t] > 0 else 0.0

    return overall_mean, overall_std, per_task


def panel_tsne(ax, hidden_states, tasks, title, le, max_points=3000):
    """t-SNE scatter of hidden states colored by task."""
    n = len(tasks)
    if n > max_points:
        rng = np.random.RandomState(42)
        idx = rng.choice(n, max_points, replace=False)
        X_sub = hidden_states[idx]
        tasks_sub = tasks[idx]
    else:
        X_sub = hidden_states
        tasks_sub = tasks

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_sub)

    tsne = TSNE(
        n_components=2, perplexity=30, random_state=42,
        learning_rate="auto", init="pca",
    )
    emb = tsne.fit_transform(X_scaled)

    # Plot each task separately for legend ordering
    for task_name, task_label in zip(TASKS, TASK_LABELS):
        mask = tasks_sub == task_name
        if mask.sum() == 0:
            continue
        ax.scatter(
            emb[mask, 0], emb[mask, 1],
            c=TASK_COLOR_MAP[task_name],
            s=4, alpha=0.5, linewidths=0,
            label=task_label, rasterized=True,
        )

    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("t-SNE 1", fontsize=7)
    ax.set_ylabel("t-SNE 2", fontsize=7)


def panel_overall_bars(ax, ft_mean, ft_std, bl_mean, bl_std, chance):
    """Horizontal bar chart comparing overall probe accuracy."""
    y_pos = [0, 1]
    means = [ft_mean, bl_mean]
    stds = [ft_std, bl_std]
    colors = ["#0072B2", "#999999"]
    labels = ["Fine-tuned", "Untrained"]

    bars = ax.barh(
        y_pos, means, xerr=stds,
        color=colors, height=0.45,
        edgecolor="white", linewidth=0.5,
        capsize=3,
    )

    ax.axvline(chance, color="#CCCCCC", linestyle="--", linewidth=0.8, zorder=1)
    ax.text(chance + 0.01, 1.35, f"chance\n({chance:.2f})", fontsize=5.5, color="#888888")

    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(m + s + 0.02, i, f"{m:.3f}", va="center", fontsize=7)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Overall Probe Accuracy")
    ax.set_xlim(0, 1.1)
    ax.set_title("Overall Accuracy", fontsize=9)

    delta = ft_mean - bl_mean
    ax.text(
        0.95, 0.95,
        f"$\\Delta$ = {delta:+.3f}",
        transform=ax.transAxes, fontsize=7, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#E8F4FD", edgecolor="none"),
    )


def panel_per_task_dots(ax, ft_per_task, bl_per_task):
    """Per-task accuracy comparison as grouped horizontal dots."""
    y_positions = np.arange(len(TASKS))
    offset = 0.12

    for i, (task_name, task_label) in enumerate(zip(TASKS, TASK_LABELS)):
        ft_val = ft_per_task.get(task_name, 0.0)
        bl_val = bl_per_task.get(task_name, 0.0)
        color = TASK_COLOR_MAP[task_name]

        # Connecting line
        ax.plot(
            [bl_val, ft_val], [i, i],
            color=color, linewidth=1.0, alpha=0.5, zorder=2,
        )

        # Untrained (open circle)
        ax.scatter(
            bl_val, i, s=35, facecolors="none", edgecolors=color,
            linewidths=1.2, zorder=4, label="Untrained" if i == 0 else None,
        )

        # Fine-tuned (filled circle)
        ax.scatter(
            ft_val, i, s=35, color=color,
            edgecolors="white", linewidths=0.5, zorder=5,
            label="Fine-tuned" if i == 0 else None,
        )

        # Value annotations
        ax.text(ft_val + 0.02, i + 0.05, f"{ft_val:.2f}", fontsize=5.5, va="center", color="#333333")

    n_classes = len(TASKS)
    chance = 1.0 / n_classes
    ax.axvline(chance, color="#CCCCCC", linestyle=":", linewidth=0.8, zorder=1)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(TASK_LABELS, fontsize=7)
    ax.set_xlabel("Per-Task Probe Accuracy")
    ax.set_xlim(0, 1.1)
    ax.set_title("Per-Task Comparison", fontsize=9)
    ax.legend(loc="lower right", fontsize=6, markerscale=0.8)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Fine-tuned vs untrained representation comparison.")
    parser.add_argument("--finetuned", default="output/probing/llama_representations.npz")
    parser.add_argument("--baseline", default="output/probing/llama_baseline.npz")
    parser.add_argument("--output-prefix", default="figures/fig_probing_baseline_comparison")
    args = parser.parse_args()

    ft_path = Path(args.finetuned)
    bl_path = Path(args.baseline)

    missing = []
    if not ft_path.exists():
        missing.append(f"  Fine-tuned: {ft_path}")
    if not bl_path.exists():
        missing.append(f"  Untrained:  {bl_path}")

    if missing:
        print("Input file(s) not found:")
        for m in missing:
            print(m)
        print(
            "\nExpected format: npz with keys 'hidden_states' (N x D), "
            "'tasks' (N,) string array.\n"
            "Run the representation extraction scripts first."
        )
        sys.exit(1)

    apply_style()

    print("Loading fine-tuned representations...")
    ft_data = load_representations(str(ft_path))
    print(f"  {ft_data['hidden_states'].shape[0]} samples, dim={ft_data['hidden_states'].shape[1]}")

    print("Loading untrained representations...")
    bl_data = load_representations(str(bl_path))
    print(f"  {bl_data['hidden_states'].shape[0]} samples, dim={bl_data['hidden_states'].shape[1]}")

    # Fit label encoder on the union of task labels
    le = LabelEncoder()
    all_tasks = np.concatenate([ft_data["tasks"], bl_data["tasks"]])
    le.fit(all_tasks)
    n_classes = len(le.classes_)
    chance = 1.0 / n_classes

    # Probe accuracy
    print("Computing fine-tuned probe accuracy...")
    ft_mean, ft_std, ft_per_task = compute_probe_accuracy(
        ft_data["hidden_states"], ft_data["tasks"], le,
    )
    print(f"  Overall: {ft_mean:.3f} +/- {ft_std:.3f}")

    print("Computing untrained probe accuracy...")
    bl_mean, bl_std, bl_per_task = compute_probe_accuracy(
        bl_data["hidden_states"], bl_data["tasks"], le,
    )
    print(f"  Overall: {bl_mean:.3f} +/- {bl_std:.3f}")

    # --- Figure ---
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_COL, DOUBLE_COL * 0.85))

    print("Computing t-SNE for fine-tuned...")
    panel_tsne(axes[0, 0], ft_data["hidden_states"], ft_data["tasks"],
               "Fine-tuned representations", le)

    print("Computing t-SNE for untrained...")
    panel_tsne(axes[0, 1], bl_data["hidden_states"], bl_data["tasks"],
               "Untrained representations", le)

    # Shared legend for t-SNE panels
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", ncol=5, fontsize=6.5,
        bbox_to_anchor=(0.5, 1.02), frameon=False,
    )

    panel_overall_bars(axes[1, 0], ft_mean, ft_std, bl_mean, bl_std, chance)
    panel_per_task_dots(axes[1, 1], ft_per_task, bl_per_task)

    # Panel labels
    for ax, label in zip(axes.flat, ["A", "B", "C", "D"]):
        ax.text(-0.12, 1.08, label, transform=ax.transAxes,
                fontsize=11, fontweight="bold", va="top")

    fig.tight_layout(pad=1.2, rect=[0, 0, 1, 0.97])

    for ext in ("png", "svg"):
        out_path = f"{args.output_prefix}.{ext}"
        fig.savefig(out_path)
        print(f"Saved {out_path}")
    plt.close(fig)

    # Summary
    print("\nBaseline comparison summary:")
    print(f"  Fine-tuned overall: {ft_mean:.3f} +/- {ft_std:.3f}")
    print(f"  Untrained overall:  {bl_mean:.3f} +/- {bl_std:.3f}")
    print(f"  Delta:              {ft_mean - bl_mean:+.3f}")
    print("  Per-task (fine-tuned / untrained):")
    for t, tl in zip(TASKS, TASK_LABELS):
        print(f"    {tl}: {ft_per_task[t]:.3f} / {bl_per_task[t]:.3f}")


if __name__ == "__main__":
    main()
