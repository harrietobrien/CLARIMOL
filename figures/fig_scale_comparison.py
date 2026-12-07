"""
Figure: Slope chart showing scaling behavior from 360M to 7-8B parameters.

Each line connects SmolLM2-360M, SmolLM2-1.7B, and 7-8B grand mean
accuracy across five models, with a shaded band for min-max model spread
at the 7-8B end. Zero-shot markers shown at 360M and 1.7B positions.

Usage: python figures/fig_scale_comparison.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, str(Path(__file__).parent))
from style import (
    TASKS, TASK_COLOR_MAP, TASK_LABELS, MODEL_COLORS,
    apply_style, SINGLE_COL,
)


MODELS_7B = {
    "mistral-7b": "Mistral-7B",
    "llama-8b": "LLaMA-8B",
    "olmo-7b": "OLMo-7B",
    "qwen-7b": "Qwen2.5-7B",
    "qwen3-8b": "Qwen3-8B",
}
SEEDS_7B = ["seed_42", "seed_137", "seed_2024", "seed_7", "seed_99"]
SEEDS_SMOL = ["seed_42", "seed_137", "seed_2024"]

PARAM_360M = 0.36
PARAM_1B = 1.7
PARAM_7B = 7.5  # geometric midpoint for display

SMOL_COLOR = MODEL_COLORS["SmolLM2-1.7B"]


def load_smol_results(base, model_dir="smolm2-1.7b"):
    """Load SmolLM2 per-seed results."""
    records = []
    for seed in SEEDS_SMOL:
        rp = base / "scale_sweep" / model_dir / seed / "results.json"
        if rp.exists():
            with open(rp) as f:
                d = json.load(f)
            accs = {t: d[t]["accuracy"] for t in TASKS}
            records.append(accs)
    return records


def load_smol_zeroshot(base, model_dir="smolm2-1.7b"):
    """Load SmolLM2 zero-shot results."""
    rp = base / "scale_sweep" / model_dir / "zero_shot" / "results.json"
    if rp.exists():
        with open(rp) as f:
            d = json.load(f)
        return {t: d[t]["accuracy"] for t in TASKS}
    return None


def load_7b_results(base):
    """Load 7-8B model per-seed results, skipping broken seeds."""
    data = {}
    for key, label in MODELS_7B.items():
        records = []
        for seed in SEEDS_7B:
            rp = base / "multi_seed" / key / seed / "results.json"
            if rp.exists():
                with open(rp) as f:
                    d = json.load(f)
                accs = {t: d[t]["accuracy"] for t in TASKS if t in d}
                if len(accs) == len(TASKS):
                    broken = any(
                        d[t]["accuracy"] == 0.0 and d[t].get("validity", 1.0) == 0.0
                        for t in TASKS if t in d
                    )
                    if not broken:
                        records.append(accs)
        if records:
            data[label] = records
    return data


def main():
    base = Path(__file__).parent.parent / "output"
    output = Path(__file__).parent / "fig_scale_comparison.png"

    apply_style()

    smol360_records = load_smol_results(base, "smolm2-360m")
    smol360_zeroshot = load_smol_zeroshot(base, "smolm2-360m")
    smol_records = load_smol_results(base, "smolm2-1.7b")
    smol_zeroshot = load_smol_zeroshot(base, "smolm2-1.7b")
    data_7b = load_7b_results(base)

    if not smol_records or not data_7b:
        print("Insufficient data.")
        return

    # Per-task means across seeds for each scale
    smol360_means = {t: np.mean([r[t] for r in smol360_records]) for t in TASKS} if smol360_records else None
    smol_means = {t: np.mean([r[t] for r in smol_records]) for t in TASKS}

    # Per-task, per-model means across seeds for the 7-8B tier
    per_model_means = {}
    for label, records in data_7b.items():
        per_model_means[label] = {
            t: np.mean([r[t] for r in records]) for t in TASKS
        }

    # Grand mean, min, max across 7-8B models for each task
    grand_mean_7b = {}
    min_7b = {}
    max_7b = {}
    for t in TASKS:
        vals = [per_model_means[lbl][t] for lbl in per_model_means]
        grand_mean_7b[t] = np.mean(vals)
        min_7b[t] = np.min(vals)
        max_7b[t] = np.max(vals)

    # X positions (log-scale, three discrete points)
    x_360m = PARAM_360M
    x_1b = PARAM_1B
    x_7b = PARAM_7B

    fig, ax = plt.subplots(figsize=(SINGLE_COL + 0.8, 3.8))

    ax.set_xscale("log")

    for i, t in enumerate(TASKS):
        color = TASK_COLOR_MAP[t]
        y_360m = smol360_means[t] if smol360_means else None
        y_1b = smol_means[t]
        y_7b = grand_mean_7b[t]
        y_lo = min_7b[t]
        y_hi = max_7b[t]

        # Build x/y arrays for the connecting line
        xs = []
        ys = []
        if y_360m is not None:
            xs.append(x_360m)
            ys.append(y_360m)
        xs.extend([x_1b, x_7b])
        ys.extend([y_1b, y_7b])

        # Connecting line across all scale points
        ax.plot(xs, ys, color=color, linewidth=1.4, zorder=3)

        # Shaded band at 7-8B end (min-max across models)
        band_width_factor = 0.08
        x_band_lo = x_7b * (1 - band_width_factor)
        x_band_hi = x_7b * (1 + band_width_factor)
        ax.fill_between([x_band_lo, x_band_hi], [y_lo, y_lo], [y_hi, y_hi],
                        color=color, alpha=0.18, zorder=2, linewidth=0)

        # Filled markers at each scale point
        if y_360m is not None:
            ax.scatter(x_360m, y_360m, color=color, s=28, zorder=5,
                       edgecolors="white", linewidths=0.3)
        ax.scatter(x_1b, y_1b, color=color, s=28, zorder=5,
                   edgecolors="white", linewidths=0.3)
        ax.scatter(x_7b, y_7b, color=color, s=28, zorder=5,
                   edgecolors="white", linewidths=0.3)

        # Add task to legend via a labeled plot
        ABBREVS = ["FG", "RC", "CL", "CA", "FA"]
        ax.plot([], [], color=color, linewidth=1.4, label=ABBREVS[i])

    # Zero-shot markers (hollow diamonds) at 360M and 1.7B
    if smol360_zeroshot is not None:
        for i, t in enumerate(TASKS):
            color = TASK_COLOR_MAP[t]
            y_zs = smol360_zeroshot[t]
            ax.scatter(x_360m, y_zs, s=22, zorder=4,
                       facecolors="none", edgecolors=color,
                       linewidths=0.9, marker="D")

    if smol_zeroshot is not None:
        for i, t in enumerate(TASKS):
            color = TASK_COLOR_MAP[t]
            y_zs = smol_zeroshot[t]
            ax.scatter(x_1b, y_zs, s=22, zorder=4,
                       facecolors="none", edgecolors=color,
                       linewidths=0.9, marker="D")

    # Single legend entry for zero-shot
    ax.scatter([], [], s=22, facecolors="none", edgecolors="black",
               linewidths=0.9, marker="D", label="ZS")

    # Axis formatting
    ax.set_xlim(0.25, 11)
    ax.set_xticks([PARAM_360M, PARAM_1B, PARAM_7B])
    ax.set_xticklabels(["360M", "1.7B", "7-8B"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["360M", "1.7B", "7-8B"]))

    ax.set_ylim(-0.02, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_xlabel("Parameters")

    leg = ax.legend(fontsize=8, loc="upper left", ncol=2, frameon=True,
              facecolor="white", edgecolor="#cccccc", borderpad=0.4,
              bbox_to_anchor=(0.02, 0.98), columnspacing=1.0, handletextpad=0.3)
    for line in leg.get_lines():
        line.set_linewidth(3.0)

    # Mini-table: pp deltas for both transitions, color-coded by task
    ABBREVS = ["FG", "RC", "CL", "CA", "FA"]
    col_headers = ["", "\u21921.7B", "\u21927-8B"]
    table_data = []
    cell_colors = []
    for i, t in enumerate(TASKS):
        color = TASK_COLOR_MAP[t]
        y_360m_val = smol360_means[t] if smol360_means else 0
        y_1b_val = smol_means[t]
        y_7b_val = grand_mean_7b[t]
        d1 = (y_1b_val - y_360m_val) * 100
        d2 = (y_7b_val - y_1b_val) * 100
        s1 = f"+{d1:.0f}" if d1 >= 0 else f"{d1:.0f}"
        s2 = f"+{d2:.0f}" if d2 >= 0 else f"{d2:.0f}"
        # Light version of task color for background
        from matplotlib.colors import to_rgba
        bg = to_rgba(color, alpha=0.2)
        table_data.append([f"$\\bf{{{ABBREVS[i]}}}$", s1, s2])
        cell_colors.append([bg, bg, bg])

    tbl = ax.table(
        cellText=table_data, colLabels=col_headers, cellColours=cell_colors,
        colColours=[(0.95, 0.95, 0.95, 1.0)] * 3,
        loc="lower right", bbox=[0.65, 0.06, 0.34, 0.36],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    # Narrow the task abbreviation column; center all text; add padding
    for key, cell in tbl.get_celld().items():
        cell.set_edgecolor("#dddddd")
        cell.set_linewidth(0.4)
        cell.set_text_props(color="black", fontweight="bold" if key[0] == 0 else "normal",
                            ha="center")
        cell._loc = "center"
        cell.PAD = 0.2  # internal padding all edges
        if key[1] == 0:  # first column (task abbrev)
            cell.set_width(0.22)
        else:
            cell.set_width(0.39)
        # Extra height for header row
        if key[0] == 0:
            cell.set_height(cell.get_height() * 1.3)

    plt.tight_layout()
    fig.savefig(str(output))
    print(f"Saved: {output}")
    plt.close(fig)


if __name__ == "__main__":
    main()
