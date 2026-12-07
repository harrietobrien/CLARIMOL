"""
Majority-vote ensemble analysis across models.

Cleveland dot plot with per-task reference lines showing that ensembles
never reach the best individual model (Mistral-7B). Rows sorted by gap
magnitude (largest gap at top).

Usage:
    python figures/fig_ensemble.py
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

from style import apply_style, SINGLE_COL, DOUBLE_COL, TASKS

# Match Figure 2 model colors exactly
MODEL_COLORS = {
    "LLaMA-8B": "#05F140",
    "Mistral-7B": "#AFB3F7",
    "OLMo-7B": "#5E2BFF",
    "Qwen2.5-7B": "#F52F57",
    "Qwen3-8B": "#F65BE3",
}

MODELS = ["llama-8b", "mistral-7b", "olmo-7b", "qwen-7b", "qwen3-8b"]

MODEL_DISPLAY = {
    "llama-8b": "LLaMA-8B",
    "mistral-7b": "Mistral-7B",
    "olmo-7b": "OLMo-7B",
    "qwen-7b": "Qwen2.5-7B",
    "qwen3-8b": "Qwen3-8B",
}

TASK_ABBREV = {
    "functional_group": "FG",
    "ring_counting": "RC",
    "chain_length": "CL",
    "canonicalization": "CA",
    "fragment_assembly": "FA",
}


def load_predictions(pred_dir, model, seed):
    path = pred_dir / model / seed / "predictions.jsonl"
    if not path.exists():
        return None
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_sample_index(all_preds):
    per_model = {}
    for model, records in all_preds.items():
        idx = {}
        for r in records:
            key = (r["task"], r["smiles"])
            idx[key] = r["correct"]
        per_model[model] = idx
    common_keys = set.intersection(*(set(idx.keys()) for idx in per_model.values()))
    sample_index = {}
    for key in common_keys:
        sample_index[key] = {m: per_model[m][key] for m in per_model}
    return sample_index


def majority_vote(sample_index, model_subset):
    task_correct = defaultdict(int)
    task_total = defaultdict(int)
    for (task, _), model_results in sample_index.items():
        votes = sum(1 for m in model_subset if model_results[m])
        majority = votes > len(model_subset) / 2
        task_total[task] += 1
        if majority:
            task_correct[task] += 1
    per_task = {}
    for task in TASKS:
        if task_total[task] > 0:
            per_task[task] = task_correct[task] / task_total[task]
        else:
            per_task[task] = 0.0
    total = sum(task_total.values())
    correct = sum(task_correct.values())
    overall = correct / total if total > 0 else 0.0
    return per_task, overall


def find_best_subset(sample_index, models, k):
    best_acc = -1
    best_subset = None
    for subset in combinations(models, k):
        _, overall = majority_vote(sample_index, list(subset))
        if overall > best_acc:
            best_acc = overall
            best_subset = subset
    return list(best_subset), best_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", type=Path, default=Path("output/multi_seed"))
    parser.add_argument("--seed", type=str, default="seed_42")
    parser.add_argument("--output", type=Path, default=Path("figures/fig_ensemble.png"))
    args = parser.parse_args()

    apply_style()

    all_preds = {}
    for model in MODELS:
        records = load_predictions(args.pred_dir, model, args.seed)
        if records is not None:
            all_preds[model] = records

    if len(all_preds) < 3:
        print("ERROR: Need at least 3 models. Exiting.")
        return

    available_models = list(all_preds.keys())
    sample_index = build_sample_index(all_preds)

    individual_acc = {}
    for model in available_models:
        per_task, overall = majority_vote(sample_index, [model])
        individual_acc[model] = {"per_task": per_task, "overall": overall}

    ens5_tasks, _ = majority_vote(sample_index, available_models[:5])
    best3, _ = find_best_subset(sample_index, available_models, 3)
    ens3_tasks, _ = majority_vote(sample_index, best3)

    # Compute best individual per task and gap for sorting
    best_per_task = {}
    for task in TASKS:
        best_per_task[task] = max(
            individual_acc[m]["per_task"].get(task, 0) for m in available_models
        )

    # Sort tasks by gap (best ensemble vs best individual), largest gap first
    best_ens_per_task = {}
    for task in TASKS:
        best_ens_per_task[task] = max(
            ens3_tasks.get(task, 0), ens5_tasks.get(task, 0)
        )
    task_order = sorted(TASKS, key=lambda t: best_ens_per_task[t] - best_per_task[t])

    fig, ax = plt.subplots(figsize=(DOUBLE_COL * 0.85, 2.2))

    y_positions = np.arange(len(task_order))

    # Reference lines: best individual per task (dashed blue)
    for yi, task in enumerate(task_order):
        ax.plot(
            [best_per_task[task], best_per_task[task]],
            [yi - 0.35, yi + 0.35],
            color="#0072B2", linewidth=0.8, alpha=0.5, linestyle="--", zorder=1,
        )

    # Horizontal grid
    for y in y_positions:
        ax.axhline(y, color="#f0f0f0", linewidth=0.4, zorder=0)

    # Individual models as filled circles
    for model in available_models:
        display = MODEL_DISPLAY.get(model, model)
        color = MODEL_COLORS.get(display, "#888888")
        vals = [individual_acc[model]["per_task"].get(t, 0) for t in task_order]
        ax.scatter(vals, y_positions, s=40, color=color, zorder=3,
                   label=display, edgecolors="white", linewidths=0.4)

    # Ensemble (3) as open diamond
    vals3 = [ens3_tasks.get(t, 0) for t in task_order]
    ax.scatter(vals3, y_positions, s=55, marker="D", facecolors="none",
               edgecolors="#555555", linewidths=0.6, zorder=4, label="Ens. (3)")

    # Ensemble (5) as open square
    vals5 = [ens5_tasks.get(t, 0) for t in task_order]
    ax.scatter(vals5, y_positions, s=55, marker="s", facecolors="none",
               edgecolors="#555555", linewidths=0.6, zorder=4, label="Ens. (5)")

    # Annotate gap on the two tasks with largest gap
    # Annotations removed for cleaner presentation

    ax.set_yticks(y_positions)
    ax.set_yticklabels([TASK_ABBREV[t] for t in task_order], fontsize=12)
    ax.set_ylabel("Parsing Task", fontsize=12)
    ax.set_xlabel("Accuracy", fontsize=12)
    ax.set_xlim(0.76, 1.02)
    ax.tick_params(labelsize=11)
    ax.invert_yaxis()

    leg = ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5),
                    ncol=1, handletextpad=0.2, borderpad=0.3, markerscale=0.9,
                    frameon=False, labelspacing=0.4)
    for lh in leg.legend_handles:
        if hasattr(lh, "set_edgecolor"):
            ec = lh.get_edgecolor()
            # Only thin out the ensemble markers (gray edges)
            if len(ec) > 0 and tuple(ec[0][:3]) != (1.0, 1.0, 1.0):
                lh.set_linewidth(0.6)

    fig.tight_layout(rect=[0, 0, 0.84, 1])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    plt.close(fig)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
