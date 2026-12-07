"""Per-functional-group accuracy heatmap across models."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from style import apply_style, DOUBLE_COL, MODEL_COLORS

BASE = Path(__file__).resolve().parent.parent / "output" / "multi_seed"
MODELS = ["mistral-7b", "llama-8b", "olmo-7b", "qwen-7b", "qwen3-8b"]
MODEL_LABELS = ["Mistral-7B", "LLaMA-8B", "OLMo-7B", "Qwen2.5-7B", "Qwen3-8B"]
SEEDS = ["seed_42", "seed_137", "seed_2024", "seed_7", "seed_99"]


def load_fg_breakdown() -> dict[str, dict[str, list[float]]]:
    """Load functional group breakdown accuracies per model per seed."""
    data = {}  # model -> {group: [acc_per_seed]}
    for model in MODELS:
        data[model] = {}
        for seed in SEEDS:
            fp = BASE / model / seed / "results.json"
            if not fp.exists():
                continue
            with open(fp) as f:
                results = json.load(f)
            bd = results.get("functional_group", {}).get("breakdown", {})
            for group, metrics in bd.items():
                data[model].setdefault(group, []).append(metrics["accuracy"])
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="fig16_fg_breakdown")
    args = parser.parse_args()

    apply_style()
    data = load_fg_breakdown()

    # Collect all groups and compute mean across all models/seeds for ranking
    all_groups = set()
    for model_data in data.values():
        all_groups.update(model_data.keys())
    all_groups = sorted(all_groups)

    # Compute mean per group per model
    matrix = np.full((len(all_groups), len(MODELS)), np.nan)
    for j, model in enumerate(MODELS):
        for i, group in enumerate(all_groups):
            vals = data[model].get(group, [])
            if vals:
                matrix[i, j] = np.mean(vals)

    # Sort rows by mean accuracy (hardest at top)
    row_means = np.nanmean(matrix, axis=1)
    sort_idx = np.argsort(row_means)
    matrix = matrix[sort_idx]
    sorted_groups = [all_groups[i] for i in sort_idx]

    # Clean group names for display
    display_names = [g.replace("_", " ").title() for g in sorted_groups]

    fig, ax = plt.subplots(figsize=(DOUBLE_COL * 0.75, DOUBLE_COL * 1.1))
    import cmocean
    im = ax.imshow(matrix, aspect="auto", cmap="YlGnBu_r", vmin=0.85, vmax=1.0)

    ax.set_xticks(range(len(MODEL_LABELS)))
    ax.set_xticklabels(MODEL_LABELS, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(display_names)))
    ax.set_yticklabels(display_names, fontsize=6)

    # Annotate cells
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            if not np.isnan(val):
                # Simple value-based contrast: dark text on bright cells
                tcolor = "white" if val < 0.93 else "black"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                        fontsize=5, color=tcolor, fontweight="bold")

    cbar = plt.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label("Accuracy", fontsize=7)
    cbar.ax.tick_params(labelsize=6)

    ax.set_title("Functional Group Accuracy by Category", fontsize=9, pad=8)

    plt.tight_layout()
    plt.savefig(f"{args.output}.png")
    plt.savefig(f"{args.output}.svg")
    plt.close()

    caption = (
        "Figure 16: Per-functional-group accuracy across five models (mean of 3--5 seeds). "
        "Rows ordered by mean accuracy (hardest at top). Cell annotations show mean accuracy; "
        "color intensity encodes accuracy (red = low, green = high). Groups below 0.92 mean "
        "accuracy represent the hardest classification targets."
    )
    print(caption)


if __name__ == "__main__":
    main()
