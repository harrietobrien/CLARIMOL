"""
Cross-seed error correlation analysis.

Computes Jaccard similarity of error sets across seeds for a single model,
and compares against cross-model Jaccard similarity to test whether
seed-induced errors are more correlated than model-induced errors.

Usage:
    python figures/fig_cross_seed_correlation.py
    python figures/fig_cross_seed_correlation.py --pred-dir output/multi_seed --model llama-8b
"""
import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from style import apply_style, DOUBLE_COL, SINGLE_COL, TASKS, TASK_LABELS, PALETTE


SEEDS = ["seed_42", "seed_137", "seed_2024", "seed_7", "seed_99"]
MODELS = ["llama-8b", "mistral-7b", "olmo-7b", "qwen-7b", "qwen3-8b"]

MODEL_DISPLAY = {
    "llama-8b": "LLaMA-8B",
    "mistral-7b": "Mistral-7B",
    "olmo-7b": "OLMo-7B",
    "qwen-7b": "Qwen2.5-7B",
    "qwen3-8b": "Qwen3-8B",
}

MODEL_COLORS = {
    "LLaMA-8B": "#05F140",
    "Mistral-7B": "#AFB3F7",
    "OLMo-7B": "#5E2BFF",
    "Qwen2.5-7B": "#F52F57",
    "Qwen3-8B": "#F65BE3",
}


def load_predictions(path):
    """Load prediction JSONL from a path."""
    if not path.exists():
        return None
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def extract_error_set(records, task_filter=None):
    """Extract the set of (task, smiles) keys where the model was wrong."""
    errors = set()
    for r in records:
        if task_filter and r["task"] != task_filter:
            continue
        if not r["correct"]:
            errors.add((r["task"], r["smiles"]))
    return errors


def jaccard(set_a, set_b):
    """Jaccard similarity between two sets."""
    if not set_a and not set_b:
        return 1.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0


def main():
    parser = argparse.ArgumentParser(
        description="Cross-seed error correlation analysis."
    )
    parser.add_argument(
        "--pred-dir", type=Path,
        default=Path("output/multi_seed"),
        help="Directory containing per-model prediction subdirectories."
    )
    parser.add_argument(
        "--model", type=str, default="llama-8b",
        help="Model to analyze for cross-seed correlation."
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("figures/fig_cross_seed.png"),
        help="Output figure path."
    )
    args = parser.parse_args()

    apply_style()

    # Load cross-seed predictions for the target model
    seed_preds = {}
    for seed in SEEDS:
        path = args.pred_dir / args.model / seed / "predictions.jsonl"
        records = load_predictions(path)
        if records is not None:
            seed_preds[seed] = records
            print(f"  Loaded {len(records)} predictions for {args.model}/{seed}")
        else:
            print(f"  [skip] {path} not found")

    if len(seed_preds) < 2:
        print(f"Need at least 2 seeds with predictions for {args.model}. "
              f"Found {len(seed_preds)}. Exiting.")
        return

    available_seeds = list(seed_preds.keys())

    # Cross-seed Jaccard matrix (overall)
    n_seeds = len(available_seeds)
    seed_jaccard = np.ones((n_seeds, n_seeds))
    for i, s1 in enumerate(available_seeds):
        for j, s2 in enumerate(available_seeds):
            if i < j:
                err1 = extract_error_set(seed_preds[s1])
                err2 = extract_error_set(seed_preds[s2])
                j_val = jaccard(err1, err2)
                seed_jaccard[i, j] = j_val
                seed_jaccard[j, i] = j_val

    print(f"\nCross-seed Jaccard similarity ({MODEL_DISPLAY.get(args.model, args.model)}):")
    for i, s1 in enumerate(available_seeds):
        for j, s2 in enumerate(available_seeds):
            if i < j:
                print(f"  {s1} vs {s2}: {seed_jaccard[i, j]:.4f}")

    # Per-task cross-seed Jaccard
    print(f"\nPer-task cross-seed Jaccard:")
    task_seed_jaccard = {}
    for task in TASKS:
        pairs = []
        for i, s1 in enumerate(available_seeds):
            for j, s2 in enumerate(available_seeds):
                if i < j:
                    err1 = extract_error_set(seed_preds[s1], task_filter=task)
                    err2 = extract_error_set(seed_preds[s2], task_filter=task)
                    pairs.append(jaccard(err1, err2))
        task_seed_jaccard[task] = np.mean(pairs) if pairs else 0.0
        task_idx = TASKS.index(task)
        print(f"  {TASK_LABELS[task_idx]}: {task_seed_jaccard[task]:.4f}")

    # Cross-model Jaccard (using seed_42 for each model)
    model_preds = {}
    reference_seed = "seed_42"
    for model in MODELS:
        path = args.pred_dir / model / reference_seed / "predictions.jsonl"
        records = load_predictions(path)
        if records is not None:
            model_preds[model] = records

    cross_model_jaccards = []
    if len(model_preds) >= 2:
        available_models = list(model_preds.keys())
        n_models = len(available_models)
        model_jaccard = np.ones((n_models, n_models))

        # Restrict to common sample keys across all models
        all_keys = [
            {(r["task"], r["smiles"]) for r in model_preds[m]}
            for m in available_models
        ]
        common_keys = set.intersection(*all_keys) if all_keys else set()

        for i, m1 in enumerate(available_models):
            for j, m2 in enumerate(available_models):
                if i < j:
                    err1 = extract_error_set(model_preds[m1]) & common_keys
                    err2 = extract_error_set(model_preds[m2]) & common_keys
                    j_val = jaccard(err1, err2)
                    model_jaccard[i, j] = j_val
                    model_jaccard[j, i] = j_val
                    cross_model_jaccards.append(j_val)

        print(f"\nCross-model Jaccard similarity (seed_42):")
        for i, m1 in enumerate(available_models):
            for j, m2 in enumerate(available_models):
                if i < j:
                    d1 = MODEL_DISPLAY.get(m1, m1)
                    d2 = MODEL_DISPLAY.get(m2, m2)
                    print(f"  {d1} vs {d2}: {model_jaccard[i, j]:.4f}")

    # Compute mean Jaccard for comparison
    seed_pairs = []
    for i in range(n_seeds):
        for j in range(i + 1, n_seeds):
            seed_pairs.append(seed_jaccard[i, j])
    mean_seed_j = np.mean(seed_pairs)
    mean_model_j = np.mean(cross_model_jaccards) if cross_model_jaccards else 0.0

    print(f"\nMean cross-seed Jaccard: {mean_seed_j:.4f}")
    print(f"Mean cross-model Jaccard: {mean_model_j:.4f}")
    if mean_seed_j > mean_model_j:
        print("  -> Seed errors are MORE correlated than model errors (as expected).")
    else:
        print("  -> Seed errors are LESS correlated than model errors (unexpected).")

    # Generate figure with manual axes positioning so cell sizes match.
    # Both panels use aspect="equal", so cell_size = axes_height / n_rows.
    # For equal cells: A height / 3 == B height / 5, so A = 3/5 * B.
    # B is the reference panel.

    fig = plt.figure(figsize=(DOUBLE_COL, 3.2))

    # Layout: B occupies right side with colorbar. A occupies left, bottom-aligned, 3/5 height.
    # B heatmap area
    b_left, b_bottom, b_width, b_height = 0.42, 0.18, 0.42, 0.72
    # A heatmap area: same cell size means a_height = b_height * (3/5)
    a_height = b_height * (n_seeds / n_models)  # 3/5
    a_width = b_width * (n_seeds / n_models)     # 3/5
    a_bottom = b_bottom + (b_height - a_height)  # top-align
    a_left = 0.08

    ax_a = fig.add_axes([a_left, a_bottom, a_width, a_height])
    ax_b = fig.add_axes([b_left, b_bottom, b_width, b_height])

    # Panel A: cross-seed heatmap
    seed_labels = [s.replace("seed_", "s") for s in available_seeds]
    im = ax_a.imshow(seed_jaccard, cmap="YlGnBu", vmin=0, vmax=1, aspect="equal")
    ax_a.set_xticks(range(n_seeds))
    ax_a.set_xticklabels(seed_labels, fontsize=7)
    ax_a.set_yticks(range(n_seeds))
    ax_a.set_yticklabels(seed_labels, fontsize=7)
    for i in range(n_seeds):
        for j in range(n_seeds):
            ax_a.text(j, i, f"{seed_jaccard[i, j]:.3f}",
                    ha="center", va="center", fontsize=7,
                    color="white" if seed_jaccard[i, j] > 0.6 else "black")
    ax_a.set_title(f"A. Cross-Seed ({MODEL_DISPLAY.get(args.model, args.model)})",
                 fontsize=9, fontweight="bold", loc="left")

    # Panel B: cross-model heatmap
    if len(model_preds) >= 2:
        model_labels = [MODEL_DISPLAY.get(m, m) for m in available_models]
        short_labels = [l.split("-")[0] for l in model_labels]
        im2 = ax_b.imshow(model_jaccard, cmap="YlGnBu", vmin=0, vmax=1, aspect="equal")
        ax_b.set_xticks(range(n_models))
        ax_b.set_xticklabels(short_labels, fontsize=6, rotation=45, ha="right")
        ax_b.set_yticks(range(n_models))
        ax_b.set_yticklabels(short_labels, fontsize=6)
        for i in range(n_models):
            for j in range(n_models):
                ax_b.text(j, i, f"{model_jaccard[i, j]:.3f}",
                        ha="center", va="center", fontsize=6,
                        color="white" if model_jaccard[i, j] > 0.6 else "black")
    if len(model_preds) >= 2:
        cbar2 = fig.colorbar(im2, ax=ax_b, shrink=0.8, pad=0.03)
        cbar2.set_label("Jaccard", fontsize=7)
        cbar2.ax.tick_params(labelsize=6)
    ax_b.set_title("B. Cross-Model (seed_42)", fontsize=9, fontweight="bold", loc="left")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    fig.savefig(args.output.with_suffix(".svg"))
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
