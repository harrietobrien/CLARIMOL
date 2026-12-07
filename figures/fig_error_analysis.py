"""
Per-sample error analysis across models using predictions.jsonl files.

Panel A: Bootstrap 95% CIs for per-task accuracy (10,000 resamples).
Panel B: McNemar's test p-value heatmap (lower triangle) for model pairs.
Panel C: Jaccard similarity of error sets between model pairs.
Panel D: Accuracy vs. SMILES length (binned by 10 characters).

Usage:
    python figures/fig_error_analysis.py
    python figures/fig_error_analysis.py --output figures/fig_error_analysis
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy import stats as scipy_stats

from style import apply_style, DOUBLE_COL, TASKS, TASK_LABELS

TASK_ABBREVS = ["FG", "RC", "CL", "CA", "FA"]

MODELS = {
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


def load_predictions(base_dir: Path) -> dict[str, list[dict]]:
    """Load predictions.jsonl for each available model.

    Returns a dict mapping display label to list of prediction records.
    """
    data = {}
    for model_key, label in MODELS.items():
        pred_path = base_dir / "output" / "multi_seed" / model_key / "seed_42" / "predictions.jsonl"
        if not pred_path.exists():
            print(f"Skipping {label}: {pred_path} not found")
            continue
        records = []
        with open(pred_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        if records:
            data[label] = records
            print(f"Loaded {len(records)} predictions for {label}")
    return data


def bootstrap_ci(
    correctness: np.ndarray,
    n_boot: int = 10_000,
    ci: float = 0.95,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, float]:
    """Compute bootstrap mean and confidence interval for accuracy.

    Returns (mean, ci_lower, ci_upper).
    """
    if rng is None:
        rng = np.random.default_rng(42)
    n = len(correctness)
    boot_means = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_means[i] = correctness[idx].mean()
    alpha = (1 - ci) / 2
    lo = np.percentile(boot_means, alpha * 100)
    hi = np.percentile(boot_means, (1 - alpha) * 100)
    return float(correctness.mean()), float(lo), float(hi)


def mcnemar_test(correct_a: np.ndarray, correct_b: np.ndarray) -> float:
    """McNemar's test p-value for paired binary outcomes.

    Uses the chi-squared approximation with continuity correction.
    Falls back to exact binomial test when discordant count is small (<25).
    """
    # Discordant pairs
    b_only = np.sum((~correct_a) & correct_b)  # A wrong, B right
    a_only = np.sum(correct_a & (~correct_b))   # A right, B wrong
    n_disc = b_only + a_only
    if n_disc == 0:
        return 1.0
    if n_disc < 25:
        # Exact binomial test
        result = scipy_stats.binomtest(int(b_only), int(n_disc), 0.5)
        return float(result.pvalue)
    # Chi-squared with continuity correction
    chi2 = (abs(b_only - a_only) - 1) ** 2 / (b_only + a_only)
    return float(scipy_stats.chi2.sf(chi2, df=1))


def jaccard_similarity(errors_a: set, errors_b: set) -> float:
    """Jaccard index between two error sets."""
    if not errors_a and not errors_b:
        return 0.0
    intersection = len(errors_a & errors_b)
    union = len(errors_a | errors_b)
    return intersection / union if union > 0 else 0.0


def panel_a_bootstrap(ax, data: dict[str, list[dict]]):
    """Panel A: Forest plot with bootstrap CIs.

    Dots + CI whiskers per model, grouped by task with horizontal separators.
    X-axis auto-zooms to the data range so tight CIs remain visible.
    """
    model_labels = list(data.keys())
    rng = np.random.default_rng(42)

    # Collect CI data per task
    task_entries = []  # list of (task_label, [(model, mean, lo, hi), ...])
    for t_idx, task in enumerate(TASKS):
        entries = []
        for model in model_labels:
            records = [r for r in data[model] if r["task"] == task]
            if not records:
                continue
            correct = np.array([r["correct"] for r in records], dtype=bool)
            mean, lo, hi = bootstrap_ci(correct, n_boot=10_000, rng=rng)
            entries.append((model, mean, lo, hi))
        task_entries.append((TASK_ABBREVS[t_idx], entries))

    # Assign y positions with gaps between task groups
    y = 0
    task_centers = []
    task_separators = []

    for t_idx, (tlabel, entries) in enumerate(task_entries):
        if t_idx > 0:
            task_separators.append(y - 0.5)
            y += 0.4

        group_start = y
        for model, mean, lo, hi in entries:
            color = MODEL_COLORS[model]
            ax.plot([lo, hi], [y, y], color=color, linewidth=2.5,
                    solid_capstyle="round", zorder=2, alpha=0.8)
            ax.scatter(mean, y, color=color, s=60, zorder=3,
                       edgecolor="white", linewidth=0.5)
            y += 1
        group_end = y - 1
        task_centers.append((group_start + group_end) / 2)

    # Task labels on y-axis
    ax.set_yticks([c for c in task_centers])
    ax.set_yticklabels([te[0] for te in task_entries], fontsize=9, fontweight="bold")

    # Separators
    for sep_y in task_separators:
        ax.axhline(y=sep_y, color="#E0E0E0", linewidth=0.5)

    # Auto-zoom x to show CIs clearly
    all_lo = [lo for _, entries in task_entries for _, _, lo, _ in entries]
    all_hi = [hi for _, entries in task_entries for _, _, _, hi in entries]
    x_min = min(all_lo) - 0.02
    x_max = max(all_hi) + 0.04
    ax.set_xlim(x_min, x_max)

    ax.set_xlabel("Accuracy", fontsize=9)
    ax.set_title("A. Bootstrap 95% CIs", fontsize=10, loc="left", fontweight="bold")
    ax.invert_yaxis()
    ax.spines["left"].set_visible(True)
    ax.tick_params(left=False)

    # Legend
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker='o', color=MODEL_COLORS[m], markersize=5,
               linewidth=2.5, label=m)
        for m in model_labels
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=8, ncol=1,
              frameon=False)


def panel_b_mcnemar(ax, data: dict[str, list[dict]]):
    """Panel B: McNemar's test p-value heatmap (lower triangle)."""
    model_labels = list(data.keys())
    n = len(model_labels)

    # Align samples across models by (task, smiles) key
    sample_keys = set()
    model_correct = {}
    for model in model_labels:
        keyed = {}
        for r in data[model]:
            key = (r["task"], r["smiles"])
            keyed[key] = r["correct"]
        model_correct[model] = keyed
        sample_keys.update(keyed.keys())

    # Shared keys across all models
    shared_keys = sample_keys.copy()
    for model in model_labels:
        shared_keys &= set(model_correct[model].keys())
    shared_keys = sorted(shared_keys)

    pval_matrix = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i):
            ca = np.array([model_correct[model_labels[i]][k] for k in shared_keys], dtype=bool)
            cb = np.array([model_correct[model_labels[j]][k] for k in shared_keys], dtype=bool)
            pval_matrix[i, j] = mcnemar_test(ca, cb)

    # Mask upper triangle and diagonal
    mask = np.triu(np.ones_like(pval_matrix, dtype=bool))
    masked = np.ma.array(pval_matrix, mask=mask)

    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad("white")
    norm = mcolors.LogNorm(vmin=1e-10, vmax=1.0)
    im = ax.pcolormesh(
        np.arange(n + 1), np.arange(n + 1), masked,
        cmap=cmap, norm=norm, edgecolors="white", linewidth=0.5,
    )

    # Annotate cells
    for i in range(n):
        for j in range(i):
            p = pval_matrix[i, j]
            if np.isnan(p):
                continue
            sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
            if p == 0.0:
                text = f"<1e-300\n{sig}"
            else:
                text = f"{p:.1e}\n{sig}"
            # Luminance-based contrast: get cell color from cmap
            rgba = cmap(norm(p))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            color = "white" if lum < 0.5 else "black"
            ax.text(j + 0.5, i + 0.5, text, ha="center", va="center", fontsize=8, color=color, fontweight="bold")

    # Crop to lower triangle region only
    ax.set_xlim(0, n - 1)
    ax.set_ylim(n, 1)
    ax.set_xticks(np.arange(n - 1) + 0.5)
    ax.set_yticks(np.arange(1, n) + 0.5)
    ax.set_xticklabels(model_labels[:-1], rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(model_labels[1:], rotation=45, ha="right", fontsize=8)
    ax.set_title("B. McNemar's Test (p-values)", fontsize=10, loc="left", fontweight="bold")

    cbar = plt.colorbar(im, ax=ax, shrink=0.6, pad=0.01, location="right",
                         anchor=(-0.6, 1.0))
    cbar.set_label("p-value", fontsize=7, rotation=90)
    cbar.ax.yaxis.set_label_position("right")


def panel_c_jaccard(ax, data: dict[str, list[dict]]):
    """Panel C: Jaccard similarity of error sets between model pairs."""
    model_labels = list(data.keys())
    n = len(model_labels)

    # Collect error sets per model: set of (task, smiles) where prediction was wrong
    error_sets = {}
    for model in model_labels:
        error_sets[model] = {
            (r["task"], r["smiles"]) for r in data[model] if not r["correct"]
        }

    jacc_matrix = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i):
            jacc_matrix[i, j] = jaccard_similarity(
                error_sets[model_labels[i]], error_sets[model_labels[j]]
            )

    mask = np.triu(np.ones_like(jacc_matrix, dtype=bool))
    masked = np.ma.array(jacc_matrix, mask=mask)

    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad("white")
    im = ax.pcolormesh(
        np.arange(n + 1), np.arange(n + 1), masked,
        cmap=cmap, vmin=0, vmax=1, edgecolors="white", linewidth=0.5,
    )

    # Annotate
    for i in range(n):
        for j in range(i):
            v = jacc_matrix[i, j]
            if np.isnan(v):
                continue
            # Luminance-based contrast
            rgba_c = cmap(v)
            lum_c = 0.299 * rgba_c[0] + 0.587 * rgba_c[1] + 0.114 * rgba_c[2]
            color = "white" if lum_c < 0.5 else "black"
            ax.text(j + 0.5, i + 0.5, f"{v:.2f}", ha="center", va="center", fontsize=8, color=color, fontweight="bold")

    # Crop to lower triangle region only
    ax.set_xlim(0, n - 1)
    ax.set_ylim(n, 1)
    ax.set_xticks(np.arange(n - 1) + 0.5)
    ax.set_yticks(np.arange(1, n) + 0.5)
    ax.set_xticklabels(model_labels[:-1], rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(model_labels[1:], rotation=45, ha="right", fontsize=8)
    ax.set_title("C. Error Overlap (Jaccard)", fontsize=10, loc="left", fontweight="bold")

    cbar = plt.colorbar(im, ax=ax, shrink=0.6, pad=0.01, location="right",
                         anchor=(-0.6, 1.0))
    cbar.set_label("Jaccard similarity", fontsize=7, rotation=90)
    cbar.ax.yaxis.set_label_position("right")


def panel_d_length(ax, data: dict[str, list[dict]]):
    """Panel D: Accuracy vs. SMILES string length, binned by 10 characters."""
    model_labels = list(data.keys())

    # Determine global length range
    all_lengths = []
    for records in data.values():
        all_lengths.extend(r["smiles_length"] for r in records)

    if not all_lengths:
        return

    max_len = max(all_lengths)
    bin_edges = np.arange(0, max_len + 10, 10)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    for model in model_labels:
        records = data[model]
        lengths = np.array([r["smiles_length"] for r in records])
        correct = np.array([r["correct"] for r in records], dtype=float)

        bin_acc = []
        bin_x = []
        for i in range(len(bin_edges) - 1):
            mask = (lengths >= bin_edges[i]) & (lengths < bin_edges[i + 1])
            if mask.sum() >= 10:  # minimum sample count per bin
                bin_acc.append(correct[mask].mean())
                bin_x.append(bin_centers[i])

        ax.plot(
            bin_x, bin_acc,
            marker="o", markersize=3, linewidth=1.2,
            color=MODEL_COLORS[model], label=model, alpha=0.85,
        )

    ax.set_xlabel("SMILES Length (characters)")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.175, 1.05)
    ax.set_title("D. Accuracy vs. SMILES Length", fontsize=10, loc="left", fontweight="bold")
    ax.legend(fontsize=8, ncol=1, loc="lower left",
              markerscale=1.5)


def main():
    parser = argparse.ArgumentParser(
        description="Per-sample error analysis across CLARIMOL models."
    )
    parser.add_argument(
        "--output", default="figures/fig_error_analysis",
        help="Output path prefix (without extension).",
    )
    parser.add_argument(
        "--base-dir", default=".",
        help="Project root directory containing output/multi_seed/.",
    )
    args = parser.parse_args()

    apply_style()

    base_dir = Path(args.base_dir)
    data = load_predictions(base_dir)

    if len(data) < 2:
        print(
            f"Found predictions for {len(data)} model(s). "
            "Panels B and C require at least 2 models. "
            "Generate predictions.jsonl files first via: "
            "python -m clarimol evaluate --save-predictions <path>"
        )
        if len(data) == 0:
            return

    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_COL * 1.3, DOUBLE_COL * 1.3),
                             gridspec_kw={"width_ratios": [1, 1],
                                          "height_ratios": [1, 1],
                                          "hspace": 0.4, "wspace": 0.25})

    panel_a_bootstrap(axes[0, 0], data)

    if len(data) >= 2:
        panel_b_mcnemar(axes[0, 1], data)
        panel_c_jaccard(axes[1, 0], data)
    else:
        axes[0, 1].text(0.5, 0.5, "Requires >= 2 models", ha="center", va="center", transform=axes[0, 1].transAxes)
        axes[0, 1].set_title("B. McNemar's Test (p-values)", loc="left", fontweight="bold")
        axes[1, 0].text(0.5, 0.5, "Requires >= 2 models", ha="center", va="center", transform=axes[1, 0].transAxes)
        axes[1, 0].set_title("C. Error Overlap (Jaccard)", loc="left", fontweight="bold")

    panel_d_length(axes[1, 1], data)

    fig.tight_layout(pad=1.0)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{output}.png")
    fig.savefig(f"{output}.svg")
    plt.close(fig)
    print(f"Saved {output}.png and {output}.svg")


if __name__ == "__main__":
    main()
