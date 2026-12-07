"""
Figure: accuracy vs molecular complexity quartile, multi-panel (one panel per task).

Reads the JSON summary produced by scripts/analyze_error_by_complexity.py.
Each panel plots Q1–Q4 accuracy for every model on one task. Lines represent
models; the x-axis is the complexity quartile for the selected metric.

Usage
-----
    # From repo root, after running the analysis script:
    python figures/fig_error_complexity.py

    # Select a different complexity metric:
    python figures/fig_error_complexity.py --metric heavy_atoms

    # Override input/output paths:
    python figures/fig_error_complexity.py \\
        --summary output/complexity_analysis/complexity_summary.json \\
        --distributions output/complexity_analysis/complexity_distributions.json \\
        --output figures/fig_error_complexity.png
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Allow import when run from the figures/ directory or from the repo root.
_figures_dir = Path(__file__).resolve().parent
if str(_figures_dir) not in sys.path:
    sys.path.insert(0, str(_figures_dir))

from style import (
    DOUBLE_COL,
    MODEL_COLORS,
    TASK_LABELS,
    TASKS,
    apply_style,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent

QUARTILE_LABELS: list[str] = ["Q1", "Q2", "Q3", "Q4"]
QUARTILE_X: list[int] = [1, 2, 3, 4]

# Ordered list of model display names matching MODEL_COLORS keys.
MODEL_ORDER: list[str] = [
    "LLaMA-8B",
    "Mistral-7B",
    "OLMo-7B",
    "Qwen2.5-7B",
    "Qwen3-8B",
]

# Marker styles cycled per model for print-safe distinction.
MODEL_MARKERS: dict[str, str] = {
    "LLaMA-8B": "o",
    "Mistral-7B": "s",
    "OLMo-7B": "D",
    "Qwen2.5-7B": "^",
    "Qwen3-8B": "v",
}

METRIC_LABELS: dict[str, str] = {
    "smiles_length": "SMILES Length",
    "heavy_atoms": "Heavy Atoms",
    "num_rings": "Ring Count",
    "rot_bonds": "Rotatable Bonds",
    "mol_weight": "Mol. Weight (Da)",
}


def load_json(path: Path) -> dict:
    """Load a JSON file and return its contents.

    Parameters
    ----------
    path : Path
        File path.

    Returns
    -------
    dict
        Parsed JSON object.
    """
    with open(path) as fh:
        return json.load(fh)


def extract_quartile_accuracies(
    summary: dict,
    model: str,
    task: str,
    metric: str,
) -> tuple[list[float], list[int]]:
    """Extract per-quartile accuracy and sample counts for one model/task/metric.

    Parameters
    ----------
    summary : dict
        Full complexity summary dict.
    model : str
        Model display name.
    task : str
        Task name.
    metric : str
        Complexity metric key.

    Returns
    -------
    accuracies : list[float]
        Accuracy for Q1–Q4.  NaN entries indicate empty quartile bins.
    counts : list[int]
        Sample count per quartile.
    """
    try:
        q_data = summary[model][task][metric]
    except KeyError:
        return [float("nan")] * 4, [0] * 4

    accuracies: list[float] = []
    counts: list[int] = []
    for q in QUARTILE_LABELS:
        entry = q_data.get(q, {"accuracy": float("nan"), "n": 0})
        accuracies.append(entry["accuracy"])
        counts.append(entry["n"])
    return accuracies, counts


def build_figure(
    summary: dict,
    distributions: dict,
    metric: str,
    output_path: Path,
) -> None:
    """Render and save the multi-panel complexity figure.

    Parameters
    ----------
    summary : dict
        Nested {model -> task -> metric -> quartile -> stats} dict.
    distributions : dict
        Per-task metric distribution metadata (boundaries, etc.).
    metric : str
        Complexity metric to plot on the x-axis.
    output_path : Path
        Output file path (.png).  An .svg sibling is saved automatically.
    """
    apply_style()
    n_tasks = len(TASKS)
    fig, axes = plt.subplots(
        1, n_tasks,
        figsize=(DOUBLE_COL, 2.2),
        sharey=False,
    )
    if n_tasks == 1:
        axes = [axes]

    metric_label = METRIC_LABELS.get(metric, metric)

    for ax, task, task_label in zip(axes, TASKS, TASK_LABELS):
        ax.set_title(task_label, fontsize=8, pad=3)
        ax.set_xticks(QUARTILE_X)
        ax.set_xticklabels(QUARTILE_LABELS, fontsize=6)
        ax.set_xlim(0.6, 4.4)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Accuracy" if ax is axes[0] else "", fontsize=8)
        ax.axhline(0.5, color="#cccccc", linewidth=0.4, linestyle="--", zorder=0)

        # Annotate quartile boundaries from distributions.
        if task in distributions and metric in distributions[task]:
            bnd = distributions[task][metric]["boundaries"]
            bnd_str = " | ".join(f"{b:.1f}" for b in bnd)
            ax.set_xlabel(f"Quartile\n({bnd_str})", fontsize=6, labelpad=2)
        else:
            ax.set_xlabel("Quartile", fontsize=6, labelpad=2)

        for model in MODEL_ORDER:
            if model not in summary:
                continue
            accs, counts = extract_quartile_accuracies(summary, model, task, metric)
            valid = [not np.isnan(a) for a in accs]
            x_vals = [QUARTILE_X[i] for i, v in enumerate(valid) if v]
            y_vals = [accs[i] for i, v in enumerate(valid) if v]
            if not y_vals:
                continue

            color = MODEL_COLORS.get(model, "#333333")
            marker = MODEL_MARKERS.get(model, "o")
            ax.plot(
                x_vals, y_vals,
                color=color,
                marker=marker,
                markersize=3.5,
                linewidth=0.9,
                label=model,
                zorder=3,
            )

    # Single shared legend below the panels.
    handles, labels = axes[0].get_legend_handles_labels()
    if not handles:
        # Collect from any panel that has data.
        for ax in axes:
            h, l = ax.get_legend_handles_labels()
            if h:
                handles, labels = h, l
                break

    fig.legend(
        handles, labels,
        loc="lower center",
        ncol=len(MODEL_ORDER),
        fontsize=6,
        bbox_to_anchor=(0.5, -0.18),
        frameon=False,
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=0.8,
    )

    fig.suptitle(
        f"Accuracy by Complexity Quartile — {metric_label}",
        fontsize=9,
        y=1.02,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    svg_path = output_path.with_suffix(".svg")
    fig.savefig(svg_path, bbox_inches="tight")
    log.info("Figure saved to %s and %s.", output_path, svg_path)
    plt.close(fig)


def main() -> None:
    """Entry point for CLI execution."""
    parser = argparse.ArgumentParser(
        description="Plot accuracy vs complexity quartile for each task and model."
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=REPO_ROOT / "output" / "complexity_analysis" / "complexity_summary.json",
        help="Path to complexity_summary.json produced by analyze_error_by_complexity.py.",
    )
    parser.add_argument(
        "--distributions",
        type=Path,
        default=REPO_ROOT / "output" / "complexity_analysis" / "complexity_distributions.json",
        help="Path to complexity_distributions.json.",
    )
    parser.add_argument(
        "--metric",
        default="heavy_atoms",
        choices=list(METRIC_LABELS.keys()),
        help="Complexity metric to use as the x-axis grouping variable.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "figures" / "fig_error_complexity.png",
        help="Output PNG path.  An SVG sibling is written automatically.",
    )
    args = parser.parse_args()

    if not args.summary.exists():
        log.error(
            "Summary file not found: %s\n"
            "Run scripts/analyze_error_by_complexity.py first.",
            args.summary,
        )
        sys.exit(1)

    summary = load_json(args.summary)
    distributions = load_json(args.distributions) if args.distributions.exists() else {}

    build_figure(
        summary=summary,
        distributions=distributions,
        metric=args.metric,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
