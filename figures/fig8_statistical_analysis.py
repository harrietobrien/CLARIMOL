"""
Figure 8: Statistical significance and effect sizes.
Panel A: Pairwise model comparison (Cohen's d)
Panel B: Task correlation matrix (Pearson r)
Panel C: Model accuracy box plots (horizontal, full width beneath A+B)

Usage: python figures/fig8_statistical_analysis.py --results-dir output/multi_seed
"""
import argparse
import json
import warnings
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from itertools import combinations
from style import TASKS, TASK_SHORT, DOUBLE_COL, apply_style

MODELS = {
    "mistral-7b": "Mistral-7B",
    "llama-8b": "LLaMA-8B",
    "olmo-7b": "OLMo-7B",
    "qwen-7b": "Qwen2.5-7B",
    "qwen3-8b": "Qwen3-8B",
}
SEEDS = ["seed_42", "seed_137", "seed_2024", "seed_7", "seed_99"]

# Model colors matching fig1
MODEL_COLORS = {
    "Mistral-7B": "#AFB3F7",
    "LLaMA-8B": "#05F140",
    "OLMo-7B": "#5E2BFF",
    "Qwen2.5-7B": "#F52F57",
    "Qwen3-8B": "#F65BE3",
}


def load_all_results(results_dir):
    records = []
    for key, label in MODELS.items():
        for seed in SEEDS:
            rp = results_dir / key / seed / "results.json"
            if rp.exists():
                d = json.load(open(rp))
                accs = {t: d[t]["accuracy"] for t in TASKS if t in d}
                if len(accs) == len(TASKS):
                    # Skip broken seeds (validity=0 on any task)
                    has_broken = False
                    for t in TASKS:
                        if t in d and d[t]["accuracy"] == 0.0 and d[t].get("validity", 1.0) == 0.0:
                            has_broken = True
                            break
                    if not has_broken:
                        records.append({"model": label, "seed": seed, **accs})
    return records


def cohens_d(x, y):
    nx, ny = len(x), len(y)
    pooled_std = np.sqrt(((nx - 1) * np.std(x, ddof=1)**2 + (ny - 1) * np.std(y, ddof=1)**2) / (nx + ny - 2))
    if pooled_std == 0:
        return 0
    return (np.mean(x) - np.mean(y)) / pooled_std


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("output/multi_seed"))
    parser.add_argument("--output", type=Path, default=Path("figures/fig8_statistical_analysis.png"))
    args = parser.parse_args()

    apply_style()
    records = load_all_results(args.results_dir)

    if len(records) < 4:
        print(f"Insufficient data: {len(records)} records")
        return

    # Identify models that actually have data
    model_names = [m for m in MODELS.values() if any(r["model"] == m for r in records)]
    n_models = len(model_names)

    # Layout: A and B on top row, C (mini boxplots) spanning full width below
    fig = plt.figure(figsize=(DOUBLE_COL, 6.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 2.5], hspace=0.45, wspace=0.15)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    # Panel C: one mini subplot per model, evenly spaced
    gs_c = gs[1, :].subgridspec(1, n_models, wspace=0.55)
    ax_c_panels = [fig.add_subplot(gs_c[i]) for i in range(n_models)]

    # ---- Panel A: Pairwise model comparison ----
    model_means = {}
    for m in model_names:
        model_means[m] = [np.mean([r[t] for t in TASKS]) for r in records if r["model"] == m]

    pval_matrix = np.ones((n_models, n_models))
    d_matrix = np.zeros((n_models, n_models))

    for i, j in combinations(range(n_models), 2):
        mi, mj = model_names[i], model_names[j]
        xi, xj = model_means[mi], model_means[mj]
        if len(xi) >= 2 and len(xj) >= 2:
            _, pval = stats.ttest_ind(xi, xj)
            d = cohens_d(xi, xj)
            pval_matrix[i, j] = pval
            pval_matrix[j, i] = pval
            d_matrix[i, j] = d
            d_matrix[j, i] = -d

    mask = np.eye(n_models, dtype=bool)
    display = np.where(mask, np.nan, d_matrix)

    from matplotlib.colors import LinearSegmentedColormap
    cmap_a = LinearSegmentedColormap.from_list("effect",
        ["#5E2BFF", "#AFB3F7", "white", "#7CF0BD", "#05A335"], N=256)
    im = ax_a.imshow(display, cmap=cmap_a, vmin=-5, vmax=5, aspect="auto")
    for i in range(n_models):
        for j in range(n_models):
            if i == j:
                continue
            d_val = d_matrix[i, j]
            p_val = pval_matrix[i, j]
            sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
            color = "white" if abs(d_val) > 2.5 else "black"
            ax_a.text(j, i, f"{d_val:+.1f}{sig}", ha="center", va="center", fontsize=8, color=color)

    short_names = [m.split("-")[0] for m in model_names]
    ax_a.set_xticks(range(n_models))
    ax_a.set_xticklabels(short_names, fontsize=8, rotation=45, ha="right")
    ax_a.set_yticks(range(n_models))
    ax_a.set_yticklabels(short_names, fontsize=8)
    ax_a.set_title("A. Effect Size (Cohen's d)", fontsize=10, fontweight="bold", loc="left")
    ax_a.set_xticks([x - 0.5 for x in range(n_models + 1)], minor=True)
    ax_a.set_yticks([y - 0.5 for y in range(n_models + 1)], minor=True)
    ax_a.grid(which="minor", color="white", linewidth=0.5)
    ax_a.tick_params(which="minor", length=0)

    # ---- Panel B: Task correlation matrix ----
    task_matrix = np.array([[r[t] for t in TASKS] for r in records])
    corr = np.corrcoef(task_matrix.T)

    cmap_b = LinearSegmentedColormap.from_list("corr",
        ["white", "#C5F8E2", "#7CF0BD", "#05A335", "#023D1A"], N=256)
    im2 = ax_b.imshow(corr, cmap=cmap_b, vmin=0, vmax=1, aspect="auto")
    for i in range(len(TASKS)):
        for j in range(len(TASKS)):
            color = "white" if corr[i, j] > 0.7 else "black"
            ax_b.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=8.5, color=color)

    ABBREVS = ["FG", "RC", "CL", "CA", "FA"]
    ax_b.set_xticks(range(len(TASKS)))
    ax_b.set_xticklabels(ABBREVS, fontsize=8, rotation=45, ha="right")
    ax_b.set_yticks(range(len(TASKS)))
    ax_b.set_yticklabels(ABBREVS, fontsize=8)
    ax_b.set_title("B. Task Correlation (Pearson r)", fontsize=10, fontweight="bold", loc="left")
    ax_b.set_xticks([x - 0.5 for x in range(len(TASKS) + 1)], minor=True)
    ax_b.set_yticks([y - 0.5 for y in range(len(TASKS) + 1)], minor=True)
    ax_b.grid(which="minor", color="white", linewidth=0.5)
    ax_b.tick_params(which="minor", length=0)

    # ---- Panel C: Mini vertical boxplots, one per model ----
    box_data = []
    box_labels = []
    box_colors = []
    for m in model_names:
        means = [np.mean([r[t] for t in TASKS]) for r in records if r["model"] == m]
        box_data.append(means)
        box_labels.append(m)
        box_colors.append(MODEL_COLORS[m])

    # Sort by median (best on right)
    order = sorted(range(len(box_data)), key=lambda i: np.median(box_data[i]))
    box_data = [box_data[i] for i in order]
    box_labels = [box_labels[i] for i in order]
    box_colors = [box_colors[i] for i in order]

    for idx, ax_c in enumerate(ax_c_panels):
        vals = box_data[idx]
        bp = ax_c.boxplot(vals, vert=True, patch_artist=True, widths=0.6,
                          medianprops=dict(color="black", linewidth=1.2))
        bp["boxes"][0].set_facecolor(box_colors[idx])
        bp["boxes"][0].set_alpha(0.6)

        np.random.seed(42)
        jitter = np.random.normal(0, 0.08, len(vals))
        ax_c.scatter([1 + j for j in jitter], vals,
                     color=box_colors[idx], s=25, zorder=5,
                     edgecolor="black", linewidth=0.4)

        # Per-subplot y-limits with padding
        v_min, v_max = min(vals), max(vals)
        v_range = v_max - v_min if v_max > v_min else 0.005
        pad = max(v_range * 0.4, 0.001)
        y_lo = v_min - pad
        y_hi = v_max + pad

        mean_val = np.mean(vals)
        ax_c.text(1, y_hi + pad * 0.1, f"{mean_val:.3f}",
                  ha="center", va="bottom", fontsize=7.5, color="#333333", fontweight="bold",
                  bbox=dict(facecolor="white", edgecolor="#999999", boxstyle="round,pad=0.2",
                            linewidth=0.6))

        ax_c.set_ylim(y_lo, y_hi + pad * 0.5)
        ax_c.set_xticks([1])
        short = box_labels[idx].split("-")[0]
        n_seeds = len(vals)
        ax_c.set_xticklabels([f"$\\bf{{{short}}}$\n(n={n_seeds})"], fontsize=7)
        ax_c.tick_params(bottom=False)
        ax_c.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
        ax_c.tick_params(axis="y", labelsize=7)

        if idx == 0:
            ax_c.set_ylabel("Mean Accuracy", fontsize=9)

    ax_c_panels[0].set_title("C. Seed Variance", fontsize=10, fontweight="bold", loc="left", pad=8)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    fig.savefig(args.output.with_suffix(".svg"))
    print(f"Saved {args.output}")

    # Print significance table
    print("\n=== Pairwise Significance ===")
    for i, j in combinations(range(n_models), 2):
        mi, mj = model_names[i], model_names[j]
        d = d_matrix[i, j]
        p = pval_matrix[i, j]
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        print(f"  {mi} vs {mj}: d={d:+.2f}, p={p:.4f} ({sig})")

    print("\n=== Task Correlations ===")
    for i in range(len(TASKS)):
        for j in range(i + 1, len(TASKS)):
            print(f"  {TASK_SHORT[i]} ~ {TASK_SHORT[j]}: r={corr[i, j]:.3f}")


if __name__ == "__main__":
    main()
