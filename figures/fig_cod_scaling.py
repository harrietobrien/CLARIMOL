"""COD domain shift: 1K vs 82K training scale comparison (two panels)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from style import apply_style, DOUBLE_COL, TASKS, PALETTE

TASK_ABBREVS = ["FG", "RC", "CL", "CA", "FA"]

BASE_5K = Path(__file__).resolve().parent.parent / "output" / "cod_domain_shift"
BASE_82K = Path(__file__).resolve().parent.parent / "output" / "cod_domain_shift_82k"


def load_accs(filepath):
    if not filepath.exists():
        return None
    d = json.load(open(filepath))
    return [d[t]["accuracy"] for t in TASKS if t in d]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="figures/fig_cod_scaling")
    args = parser.parse_args()

    apply_style()

    zinc_on_cod_5k = load_accs(BASE_5K / "zinc_on_cod.json")
    cod_on_cod_5k = load_accs(BASE_5K / "cod_on_cod.json")
    cod_on_cod_82k = load_accs(BASE_82K / "cod_on_cod.json")
    cod_on_zinc_1k = load_accs(BASE_5K / "cod_on_zinc.json")
    cod_on_zinc_82k = load_accs(BASE_82K / "cod_on_zinc.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_COL * 1.3, 3.5),
                                    gridspec_kw={"wspace": 0.25})

    x = np.arange(len(TASKS))
    w = 0.25

    colors = {
        "zinc": "#5E2BFF",
        "cod_1k": "#AFB3F7",
        "cod_82k": "#05F140",
    }

    # Panel A: evaluated on COD
    ax1.bar(x - w, zinc_on_cod_5k, w, color=colors["zinc"], edgecolor="none", label="ZINC 250K $\\to$ COD")
    ax1.bar(x, cod_on_cod_5k, w, color=colors["cod_1k"], edgecolor="none", label="COD 1K $\\to$ COD")
    ax1.bar(x + w, cod_on_cod_82k, w, color=colors["cod_82k"], edgecolor="none", label="COD 82K $\\to$ COD")

    # Annotations removed for cleaner presentation

    ax1.set_xticks(x)
    ax1.set_xticklabels(TASK_ABBREVS, fontsize=12)
    ax1.set_xlabel("Parsing Task", fontsize=12)
    ax1.set_ylabel("Accuracy", fontsize=12)
    ax1.set_ylim(0, 1.05)
    ax1.tick_params(labelsize=11)
    ax1.set_title("A.  Evaluated on COD", fontsize=12, fontweight="bold", loc="left")

    # Panel B: reverse transfer (evaluated on ZINC) — colors match ring taxonomy B/C
    ax2.bar(x - w/2, cod_on_zinc_1k, w, color="#FF8BBF", edgecolor="none", label="COD 1K $\\to$ ZINC")
    ax2.bar(x + w/2, cod_on_zinc_82k, w, color="#00D4A0", edgecolor="none", label="COD 82K $\\to$ ZINC")

    # Annotations removed for cleaner presentation

    ax2.set_xticks(x)
    ax2.set_xticklabels(TASK_ABBREVS, fontsize=12)
    ax2.set_xlabel("Parsing Task", fontsize=12)
    ax2.set_ylim(0, 1.05)
    ax2.tick_params(labelsize=11)
    ax2.set_title("B.  Reverse Transfer (on ZINC)", fontsize=12, fontweight="bold", loc="left")

    # Panel A legend
    ax1.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.08, 1.0))

    # Panel B legend in top right
    ax2.legend(fontsize=8, loc="upper right")

    fig.suptitle("COD Domain Shift: Effect of Training Scale", fontsize=13, fontweight="bold", y=1.02)

    plt.savefig(f"{args.output}.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.savefig(f"{args.output}.svg", bbox_inches="tight", pad_inches=0.05)
    plt.close()
    print(f"Saved {args.output}.png")


if __name__ == "__main__":
    main()
