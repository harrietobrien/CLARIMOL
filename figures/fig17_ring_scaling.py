"""Ring counting accuracy by ring count, showing difficulty scaling."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from style import apply_style, DOUBLE_COL

MODEL_COLORS = {
    "LLaMA-8B": "#05F140",
    "Mistral-7B": "#AFB3F7",
    "OLMo-7B": "#5E2BFF",
    "Qwen2.5-7B": "#F52F57",
    "Qwen3-8B": "#F65BE3",
}

BASE = Path(__file__).resolve().parent.parent / "output" / "multi_seed"
MODELS = ["mistral-7b", "llama-8b", "olmo-7b", "qwen-7b", "qwen3-8b"]
MODEL_LABELS = ["Mistral-7B", "LLaMA-8B", "OLMo-7B", "Qwen2.5-7B", "Qwen3-8B"]
SEEDS = ["seed_42", "seed_137", "seed_2024", "seed_7", "seed_99"]


def load_ring_data():
    """Load ring counting breakdown per model per seed."""
    # model -> {count_int: [acc_per_seed]}
    data = {}
    for model in MODELS:
        data[model] = {}
        for seed in SEEDS:
            fp = BASE / model / seed / "results.json"
            if not fp.exists():
                continue
            with open(fp) as f:
                results = json.load(f)
            bd = results.get("ring_counting", {}).get("breakdown", {})
            for cat, metrics in bd.items():
                count = int(cat.split("=")[1])
                data[model].setdefault(count, []).append(metrics["accuracy"])
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="fig17_ring_scaling")
    args = parser.parse_args()

    apply_style()
    data = load_ring_data()

    counts = sorted({c for m in data.values() for c in m.keys()})

    fig, ax = plt.subplots(figsize=(DOUBLE_COL * 0.75, DOUBLE_COL * 0.55))

    for model, label in zip(MODELS, MODEL_LABELS):
        means = []
        stds = []
        valid_counts = []
        for c in counts:
            vals = data[model].get(c, [])
            if vals:
                means.append(np.mean(vals))
                stds.append(np.std(vals))
                valid_counts.append(c)

        means = np.array(means)
        stds = np.array(stds)
        color = MODEL_COLORS[label]

        ax.plot(valid_counts, means, "o-", color=color, label=label,
                markersize=6, linewidth=3.0)
        ax.fill_between(valid_counts, means - stds, means + stds,
                        alpha=0.15, color=color)

    ax.set_xlabel("Ring Count", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_xticks(counts)
    ax.set_ylim(-0.05, 1.05)
    ax.tick_params(labelsize=11)
    leg = ax.legend(loc="upper right", fontsize=11)
    for line in leg.get_lines():
        line.set_linewidth(3.0)

    plt.tight_layout()
    plt.savefig(f"{args.output}.png")
    plt.savefig(f"{args.output}.svg")
    plt.close()

    caption = (
        "Figure 17: Accuracy on the ring counting task stratified by true ring count. "
        "All models degrade for molecules with 5+ rings, indicating that SMILES-based "
        "ring counting becomes combinatorially harder with structural complexity. "
        "Shaded regions: +/-1 std over 3--5 seeds."
    )
    print(caption)


if __name__ == "__main__":
    main()
