"""
Figure 14: LR × Model interaction plot.
If Mistral LR sweep data exists, shows whether the optimal LR differs by model.
Otherwise shows LR sweep for LLaMA with per-task lines.

Usage: python figures/fig14_lr_model_interaction.py \
       --llama-dir output/ablation_lr \
       --mistral-dir output/ablation_lr_mistral \
       --multi-seed-dir output/multi_seed
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from style import TASKS, TASK_SHORT, PALETTE, DOUBLE_COL, apply_style

LRS = ["1e-4", "2e-4", "5e-4"]


def load_lr_results(lr_dir):
    data = {}
    for lr in LRS:
        rp = lr_dir / f"lr_{lr}" / "results.json"
        if rp.exists():
            d = json.load(open(rp))
            data[lr] = np.mean([d[t]["accuracy"] for t in TASKS if t in d])
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llama-dir", type=Path, default=Path("output/ablation_lr"))
    parser.add_argument("--mistral-dir", type=Path, default=Path("output/ablation_lr_mistral"))
    parser.add_argument("--olmo-dir", type=Path, default=Path("output/ablation_lr_olmo"))
    parser.add_argument("--multi-seed-dir", type=Path, default=Path("output/multi_seed"))
    parser.add_argument("--output", type=Path, default=Path("figures/fig14_lr_model_interaction.png"))
    args = parser.parse_args()

    apply_style()

    fig, ax = plt.subplots(figsize=(DOUBLE_COL * 0.5, 2.5))

    x = np.arange(len(LRS))

    # LLaMA LR sweep
    llama_data = load_lr_results(args.llama_dir)
    if llama_data:
        vals = [llama_data.get(lr, None) for lr in LRS]
        valid = [(i, v) for i, v in enumerate(vals) if v is not None]
        if valid:
            xi, yi = zip(*valid)
            ax.plot(xi, yi, color=PALETTE["orange"], marker="o", markersize=6,
                   linewidth=1.5, label="LLaMA-8B")

    # Mistral LR sweep (if available)
    mistral_data = load_lr_results(args.mistral_dir)
    if mistral_data:
        vals = [mistral_data.get(lr, None) for lr in LRS]
        valid = [(i, v) for i, v in enumerate(vals) if v is not None]
        if valid:
            xi, yi = zip(*valid)
            ax.plot(xi, yi, color=PALETTE["blue"], marker="s", markersize=6,
                   linewidth=1.5, label="Mistral-7B")

    # OLMo LR sweep (if available)
    olmo_data = load_lr_results(args.olmo_dir)
    if olmo_data:
        vals = [olmo_data.get(lr, None) for lr in LRS]
        valid = [(i, v) for i, v in enumerate(vals) if v is not None]
        if valid:
            xi, yi = zip(*valid)
            ax.plot(xi, yi, color=PALETTE["green"], marker="D", markersize=6,
                   linewidth=1.5, label="OLMo-7B")

    # Add multi-seed baseline points at lr=1e-4
    model_colors = {"mistral-7b": PALETTE["blue"], "llama-8b": PALETTE["orange"],
                    "olmo-7b": PALETTE["green"], "qwen-7b": PALETTE["red"],
                    "qwen3-8b": PALETTE["purple"]}
    model_labels = {"mistral-7b": "Mistral", "llama-8b": "LLaMA",
                    "olmo-7b": "OLMo", "qwen-7b": "Qwen", "qwen3-8b": "Qwen3"}

    all_seeds = ["seed_42", "seed_137", "seed_2024", "seed_7", "seed_99"]
    for mk, color in model_colors.items():
        means = []
        for seed in all_seeds:
            rp = args.multi_seed_dir / mk / seed / "results.json"
            if rp.exists():
                d = json.load(open(rp))
                means.append(np.mean([d[t]["accuracy"] for t in TASKS if t in d]))
        if means and mk not in ["llama-8b", "mistral-7b", "olmo-7b"]:
            ax.scatter(0, np.mean(means), color=color, marker="^", s=40,
                      zorder=5, label=f"{model_labels[mk]} (lr=1e-4)")

    ax.set_xticks(x)
    ax.set_xticklabels(LRS)
    ax.set_xlabel("Learning Rate")
    ax.set_ylabel("Mean Accuracy")
    ax.legend(fontsize=6, loc="lower right")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    fig.savefig(args.output.with_suffix(".svg"))
    # fig.savefig(args.output.with_suffix(".pdf"))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
