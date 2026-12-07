"""
Figure 1: Multi-model task profile radar chart.
Each model is a polygon over 5 task axes, with shaded seed variance.

Usage: python figures/fig1_radar_multi_model.py --results-dir output/multi_seed
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from style import TASKS, TASK_SHORT, SINGLE_COL, apply_style

MODEL_COLORS = {
    "LLaMA-8B": "#05F140",
    "Mistral-7B": "#AFB3F7",
    "OLMo-7B": "#5E2BFF",
    "Qwen2.5-7B": "#F52F57",
    "Qwen3-8B": "#F65BE3",
}

MODEL_TINTS = {
    "LLaMA-8B": "#CDFCD9",
    "Mistral-7B": "#EFF0FD",
    "OLMo-7B": "#DFD5FF",
    "Qwen2.5-7B": "#FDD5DD",
    "Qwen3-8B": "#FDD5F6",
}

MODELS = {
    "mistral-7b": "Mistral-7B",
    "llama-8b": "LLaMA-8B",
    "olmo-7b": "OLMo-7B",
    "qwen-7b": "Qwen2.5-7B",
    "qwen3-8b": "Qwen3-8B",
}

SEEDS = ["seed_42", "seed_137", "seed_2024", "seed_7", "seed_99"]


def labels():
    t = [i.split("_") for i in TASKS]
    x = [" ".join(i) for i in t]
    return [a.title() for a in x]

LABELS = labels()

def abbreviations():
    abbrevs = []
    for label in LABELS:
        words = label.split()
        if len(words) == 1:
            abbrevs.append(words[0][:2].upper())
        else:
            abbrevs.append("".join(w[0].upper() for w in words))
    return abbrevs

ABBREVS = abbreviations()

def load_results(results_dir):
    data = {}
    for key, label in MODELS.items():
        seed_accs = []
        for seed in SEEDS:
            rp = results_dir / key / seed / "results.json"
            if rp.exists():
                d = json.load(open(rp))
                accs = [d[t]["accuracy"] for t in TASKS if t in d]
                if len(accs) == len(TASKS):
                    # Skip seeds where any task scored exactly 0.0 with
                    # validity 0.0 — indicates broken evaluation, not a
                    # genuinely poor model.
                    has_broken_task = False
                    for t in TASKS:
                        if t in d and d[t]["accuracy"] == 0.0:
                            validity = d[t].get("validity", 1.0)
                            if validity == 0.0:
                                has_broken_task = True
                                break
                    if has_broken_task:
                        continue
                    seed_accs.append(accs)
        if seed_accs:
            data[label] = {
                "mean": np.mean(seed_accs, axis=0),
                "std": np.std(seed_accs, axis=0),
                "n_seeds": len(seed_accs),
            }
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("output/multi_seed"))
    parser.add_argument("--output", type=Path, default=Path("figures/fig1_radar_multi_model.png"))
    args = parser.parse_args()

    apply_style()
    data = load_results(args.results_dir)
    if not data:
        print(f"No results found in {args.results_dir}")
        return

    n_tasks = len(TASKS)
    angles = np.linspace(0, 2 * np.pi, n_tasks, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(SINGLE_COL, SINGLE_COL), subplot_kw=dict(polar=True))

    def polygon_area(values, angle_list):
        """Compute area of a polar polygon using the shoelace formula."""
        n = len(values) - 1  # last point is closure
        area = 0.0
        for i in range(n):
            r1, r2 = values[i], values[i + 1]
            a1, a2 = angle_list[i], angle_list[i + 1]
            area += 0.5 * abs(r1 * r2 * np.sin(a2 - a1))
        return area

    # Sort by decreasing polygon area so largest is drawn first (back)
    # and smallest is drawn last (front), maximizing visibility.
    areas = {}
    for model, vals in data.items():
        mean_closed = vals["mean"].tolist() + [vals["mean"][0]]
        areas[model] = polygon_area(mean_closed, angles)
    sorted_models = sorted(data.items(), key=lambda x: areas[x[0]], reverse=True)

    for zidx, (model, vals) in enumerate(sorted_models):
        mean = vals["mean"].tolist() + [vals["mean"][0]]
        std = vals["std"].tolist() + [vals["std"][0]]
        color = MODEL_COLORS[model]
        n_seeds = vals.get("n_seeds", 1)
        z = zidx + 2  # z-order increases so smaller polygons are on top

        ax.fill(angles, mean, alpha=0.25, color=color, zorder=z)
        ax.plot(angles, mean, linewidth=1.5, label=model, color=color, zorder=z + 1)
        if n_seeds == 1:
            ax.plot(angles, mean, linewidth=1.5, color=color, linestyle="--", zorder=z + 1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(ABBREVS, fontsize=7, fontweight="bold")
    ax.set_ylim(0.80, 1.0)
    ax.set_yticks([0.82, 0.84, 0.86, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 1.0])
    ax.set_yticklabels([])
    ax.tick_params(pad=3)

    # Radial tick labels in white boxes placed directly on the gridlines
    # at 180 degrees (between CL and CA).
    r_min, r_max = ax.get_ylim()
    #labeled_ticks = {0.82: ".82", 0.86: ".86", 0.90: ".90",
                     #0.94: ".94", 0.98: ".98", 1.0: "1.0"}
    labeled_ticks = {0.84: ".84", 0.88: ".88",
                     0.92: ".92", 0.96: ".96", 1.0: "1.0"}
    # labeled_ticks = {0.84: ".84", 0.92: ".92", 1.0: "1.0"}
    for r_val, label in labeled_ticks.items():
        ax.text(np.pi, r_val, label, fontsize=5, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="0.6", lw=0.5),
                zorder=10)

    leg = ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.18), fontsize=6,
                    ncol=len(data), columnspacing=1.2, handletextpad=0.4, handlelength=1.2)
    for line in leg.get_lines():
        line.set_linewidth(3.0)

    abbrev_text = "\n".join(f"{a} = {l}" for a, l in zip(ABBREVS, LABELS))
    #fig.text(0, -0.05, abbrev_text, fontsize=6.5, family="monospace",
    #         verticalalignment="bottom")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    fig.savefig(args.output.with_suffix(".svg"))
    # fig.savefig(args.output.with_suffix(".pdf"))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
