"""Effective learning rate unification: LoRA + LR sweeps on a single axis."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from style import apply_style, DOUBLE_COL, PALETTE

BASE = Path(__file__).resolve().parent.parent / "output"

# LoRA configs: dynamically loaded from output/ablation_lora/r*/results.json
# LR used during LoRA ablation is 1e-4 (confirmed from training scripts and trainer_state)
LORA_LR = 1e-4

# LR configs: lr_value -> actual lr. Default LoRA for LR ablation is r=64, alpha=16
LR_CONFIGS = {
    "lr_1e-4": 1e-4,
    "lr_2e-4": 2e-4,
    "lr_5e-4": 5e-4,
}
LR_RANK = 64
LR_ALPHA = 16


def compute_effective_lr(alpha: float, rank: float, lr: float) -> float:
    """Effective LR = (alpha / rank) * lr."""
    return (alpha / rank) * lr


def load_mean_accuracy(results_path: Path) -> float | None:
    """Load mean accuracy across all tasks."""
    if not results_path.exists():
        return None
    with open(results_path) as f:
        data = json.load(f)
    accs = [v["accuracy"] for v in data.values() if "accuracy" in v]
    return np.mean(accs) if accs else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="fig19_effective_lr")
    args = parser.parse_args()

    apply_style()

    # Collect data points: dynamically discover all LoRA configs
    eff_lrs_lora = []
    accs_lora = []
    lora_labels = []
    lora_dir = BASE / "ablation_lora"
    for config_dir in sorted(lora_dir.iterdir()):
        results_file = config_dir / "results.json"
        if not results_file.exists():
            continue
        name = config_dir.name
        parts = name.split("_")
        rank = int(parts[0][1:])
        alpha = int(parts[1][1:])
        acc = load_mean_accuracy(results_file)
        if acc is not None:
            eff_lrs_lora.append(compute_effective_lr(alpha, rank, LORA_LR))
            accs_lora.append(acc)
            lora_labels.append(name)

    eff_lrs_lr = []
    accs_lr = []
    for name, lr in LR_CONFIGS.items():
        fp = BASE / "ablation_lr" / name / "results.json"
        acc = load_mean_accuracy(fp)
        if acc is not None:
            eff_lrs_lr.append(compute_effective_lr(LR_ALPHA, LR_RANK, lr))
            accs_lr.append(acc)

    fig, ax = plt.subplots(figsize=(DOUBLE_COL * 1.4, DOUBLE_COL * 0.55))

    ax.set_xscale("log")

    # Group all points by η_eff bin and shade alternating bands
    all_eff = sorted(set(round(x, 8) for x in eff_lrs_lora + eff_lrs_lr))
    colors_band = ["#F0F0F0", "#E0E0E0"]
    for idx, eta in enumerate(all_eff):
        band_lo = eta * 0.78
        band_hi = eta * 1.28
        ax.axvspan(band_lo, band_hi, color=colors_band[idx % 2],
                   alpha=0.5, zorder=0, linewidth=0)

    # Plot LoRA sweep points
    ax.scatter(eff_lrs_lora, accs_lora, marker="o", s=90, color="#00D4A0", alpha=0.7,
               label=r"LoRA sweep (vary r, $\alpha$)", zorder=3, edgecolors="black", linewidths=0.5)

    # Plot LR sweep points; nudge ones that overlap LoRA bins to the right
    lora_etas = set(round(x, 8) for x in eff_lrs_lora)
    eff_lrs_lr_nudged = []
    for x in eff_lrs_lr:
        rx = round(x, 8)
        if rx in lora_etas:
            eff_lrs_lr_nudged.append(x * 1.12)
        else:
            eff_lrs_lr_nudged.append(x)
    ax.scatter(eff_lrs_lr_nudged, accs_lr, marker="o", s=90, color="#FF8BBF", alpha=0.7,
               label="LR sweep (vary lr)", zorder=4, edgecolors="black", linewidths=0.5)

    ax.set_xlabel(r"Effective LR ($\eta_\mathrm{eff}$ = $\alpha$/r $\times$ lr)", fontsize=14)
    ax.set_ylabel("Mean Accuracy", fontsize=14)
    ax.tick_params(labelsize=12)
    ax.legend(loc="upper center", frameon=True, facecolor="white",
              edgecolor="#cccccc", fontsize=14,
              ncol=2, bbox_to_anchor=(0.5, 1.35), columnspacing=1.0)

    # Set ylim with room for labels above
    all_accs_combined = list(accs_lora) + list(accs_lr)
    ax.set_ylim(min(all_accs_combined) - 0.015, max(all_accs_combined) + 0.04)

    # Label each η_eff bin at the top of the plot (deduplicate rounded labels)
    y_top = max(all_accs_combined) + 0.02
    seen_labels = set()
    for eta in all_eff:
        lbl = f"{eta:.0e}".replace("e-0", "e-")
        if lbl in seen_labels:
            continue
        seen_labels.add(lbl)
        ax.text(eta, y_top, lbl, fontsize=14, ha="center", va="bottom",
                color="black", rotation=0, fontweight="bold")

    plt.tight_layout()
    plt.savefig(f"{args.output}.png")
    plt.close()

    print(f"Saved {args.output}.png ({len(lora_labels)} LoRA configs loaded)")


if __name__ == "__main__":
    main()
