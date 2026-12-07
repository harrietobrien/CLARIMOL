"""
Figure 13: Bootstrap confidence intervals for all key comparisons.
Forest plot showing mean ± 95% CI for each model and key ablation conditions.
More rigorous than ±std with n=3.

Usage: python figures/fig13_bootstrap_ci.py --results-dir output/multi_seed
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from style import TASKS, DOUBLE_COL, apply_style

MODEL_COLORS = {
    "LLaMA-8B": "#05F140",
    "Mistral-7B": "#AFB3F7",
    "OLMo-7B": "#5E2BFF",
    "Qwen2.5-7B": "#F52F57",
    "Qwen3-8B": "#F65BE3",
}

MODELS = {
    "mistral-7b": "Mistral-7B",
    "llama-8b": "LLaMA-8B",
    "olmo-7b": "OLMo-7B",
    "qwen-7b": "Qwen2.5-7B",
    "qwen3-8b": "Qwen3-8B",
}
SEEDS = ["seed_42", "seed_137", "seed_2024", "seed_7", "seed_99"]
N_BOOTSTRAP = 10000


def bootstrap_ci(values, n_boot=N_BOOTSTRAP, ci=0.95):
    """Compute bootstrap confidence interval."""
    values = np.array(values)
    n = len(values)
    boot_means = np.array([np.mean(np.random.choice(values, size=n, replace=True))
                           for _ in range(n_boot)])
    alpha = (1 - ci) / 2
    return np.percentile(boot_means, [alpha * 100, (1 - alpha) * 100])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("output/multi_seed"))
    parser.add_argument("--output", type=Path, default=Path("figures/fig13_bootstrap_ci.png"))
    args = parser.parse_args()

    apply_style()
    np.random.seed(42)

    # Load all model-seed mean accuracies
    entries = []
    for model_key, label in MODELS.items():
        means = []
        for seed in SEEDS:
            rp = args.results_dir / model_key / seed / "results.json"
            if rp.exists():
                d = json.load(open(rp))
                accs = [d[t]["accuracy"] for t in TASKS if t in d]
                if len(accs) == len(TASKS):
                    means.append(np.mean(accs))
        if means:
            ci = bootstrap_ci(means)
            entries.append({
                "label": label,
                "mean": np.mean(means),
                "ci_low": ci[0],
                "ci_high": ci[1],
                "n": len(means),
                "color": MODEL_COLORS[label],
            })

    if not entries:
        print("No data")
        return

    # Sort by mean accuracy (lowest to highest, left to right)
    entries.sort(key=lambda x: x["mean"])

    n = len(entries)
    fig, axes = plt.subplots(1, n, figsize=(DOUBLE_COL * 0.75, 2.0),
                              gridspec_kw={"wspace": 0.4})
    if n == 1:
        axes = [axes]

    for idx, (ax, e) in enumerate(zip(axes, entries)):
        color = e["color"]
        ci_err = [[e["mean"] - e["ci_low"]], [e["ci_high"] - e["mean"]]]
        ax.errorbar(e["mean"], 0, xerr=ci_err, fmt="o", color=color,
                    markersize=8, capsize=5, capthick=1.2, linewidth=1.2)

        # Per-panel x-limits zoomed to the CI
        span = e["ci_high"] - e["ci_low"]
        pad = max(span * 1.5, 0.002)
        ax.set_xlim(e["ci_low"] - pad, e["ci_high"] + pad)

        ax.set_ylim(-0.8, 0.8)
        ax.set_yticks([])

        short = e["label"].split("-")[0]
        ax.set_title(f"{short}\n(n={e['n']})", fontsize=7, fontweight="bold")
        ax.text(e["mean"], -0.5,
                f"{e['mean']:.3f}\n[{e['ci_low']:.3f}, {e['ci_high']:.3f}]",
                ha="center", va="top", fontsize=6, color="#333333")

        ax.xaxis.set_major_locator(plt.MaxNLocator(2))
        ax.xaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
        ax.tick_params(axis="x", labelsize=5.5, pad=2)

    fig.text(0.5, -0.01, "Mean Accuracy (95% Bootstrap CI)", ha="center", fontsize=8)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    fig.savefig(args.output.with_suffix(".svg"))
    # fig.savefig(args.output.with_suffix(".pdf"))
    print(f"Saved {args.output}")

    # Print results
    print("\n=== Bootstrap 95% CIs ===")
    for e in entries:
        print(f"  {e['label']}: {e['mean']:.4f} [{e['ci_low']:.4f}, {e['ci_high']:.4f}] (n={e['n']})")


if __name__ == "__main__":
    main()
