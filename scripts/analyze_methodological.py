"""
Methodological analyses for the CLARIMOL journal extension.

Analysis 1: CKA (Centered Kernel Alignment) between fine-tuned and untrained
LLaMA representations. The layerwise npz contains 9 layers from the fine-tuned
model; the baseline npz contains only the final layer from the untrained model.
Since matched layer pairs are unavailable, this computes:
  (a) Intra-model CKA across depth (fine-tuned layer 0 vs each subsequent layer)
  (b) Cross-model CKA at the final layer (fine-tuned layer 31 vs baseline final)
  (c) Per-task cosine similarity of mean representations at the final layer

Analysis 2: TOST (Two One-Sided Tests) equivalence testing for the curriculum
ordering null result. Uses per-task accuracies (n=5) as paired observations
across all ordering pairs, with delta=0.02 equivalence margin.

Outputs:
  figures/fig_cka_analysis.png
  figures/fig_tost_equivalence.png
  output/methodological_analysis.json
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "figures"))
from style import (
    apply_style,
    DOUBLE_COL,
    PALETTE,
    SINGLE_COL,
    TASK_COLOR_MAP,
    TASK_LABELS,
    TASK_SHORT,
    TASKS,
)

LAYER_INDICES = [0, 4, 8, 12, 16, 20, 24, 28, 31]
CURRICULUM_ORDERINGS = ["easy-hard", "hard-easy", "random", "none"]
TOST_DELTA = 0.02


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Compute linear CKA between two representation matrices.

    Parameters
    ----------
    X : (n, d1) representation matrix
    Y : (n, d2) representation matrix

    Returns
    -------
    cka : scalar CKA value in [0, 1]

    Uses the HSIC formulation with linear kernels:
        CKA(X, Y) = HSIC(X, Y) / sqrt(HSIC(X, X) * HSIC(Y, Y))
    where HSIC(X, Y) = trace(K_X H K_Y H) / (n-1)^2
          K_X = X X^T, H = I - (1/n) 11^T
    """
    n = X.shape[0]
    assert Y.shape[0] == n, "Sample counts must match."

    # Center the representations (equivalent to applying H to the kernel)
    X_c = X - X.mean(axis=0, keepdims=True)
    Y_c = Y - Y.mean(axis=0, keepdims=True)

    # Efficient HSIC computation avoiding n x n kernel matrices.
    # HSIC(X, Y) = ||Y_c^T X_c||_F^2 / (n-1)^2
    # This follows from: trace(K_X H K_Y H) = trace(X_c X_c^T Y_c Y_c^T)
    #                                        = ||X_c^T Y_c||_F^2
    cross = Y_c.T @ X_c
    hsic_xy = np.sum(cross ** 2) / (n - 1) ** 2

    xx = X_c.T @ X_c
    hsic_xx = np.sum(xx ** 2) / (n - 1) ** 2

    yy = Y_c.T @ Y_c
    hsic_yy = np.sum(yy ** 2) / (n - 1) ** 2

    denom = np.sqrt(hsic_xx * hsic_yy)
    if denom < 1e-12:
        return 0.0
    return float(hsic_xy / denom)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def run_cka_analysis() -> dict:
    """Run CKA and representation similarity analyses.

    Returns a dict of all computed metrics for JSON export.
    """
    layerwise_path = PROJECT_ROOT / "output" / "probing" / "llama_layerwise.npz"
    baseline_path = PROJECT_ROOT / "output" / "probing" / "llama_baseline.npz"

    print(f"Loading layerwise representations from {layerwise_path}")
    ft_data = np.load(str(layerwise_path), allow_pickle=True)
    print(f"Loading baseline representations from {baseline_path}")
    bl_data = np.load(str(baseline_path), allow_pickle=True)

    tasks = ft_data["tasks"]

    # Verify matched samples
    assert np.array_equal(ft_data["smiles"], bl_data["smiles"]), (
        "SMILES mismatch between layerwise and baseline files."
    )

    # Load layer arrays
    ft_layers = {}
    for idx in LAYER_INDICES:
        key = f"hidden_states_layer_{idx}"
        if key in ft_data:
            ft_layers[idx] = ft_data[key]
    available_layers = sorted(ft_layers.keys())
    print(f"Available fine-tuned layers: {available_layers}")

    # Baseline has only final layer
    bl_hidden = bl_data["hidden_states"]
    print(f"Baseline hidden states shape: {bl_hidden.shape}")

    results = {}

    # (a) Intra-model CKA: fine-tuned layer 0 vs each other layer
    print("\nComputing intra-model CKA (fine-tuned layer 0 as reference)...")
    ref_layer = ft_layers[0]
    intra_cka = {}
    for idx in available_layers:
        cka_val = linear_cka(ref_layer, ft_layers[idx])
        intra_cka[idx] = cka_val
        print(f"  Layer 0 vs Layer {idx}: CKA = {cka_val:.4f}")
    results["intra_model_cka_from_layer0"] = {str(k): v for k, v in intra_cka.items()}

    # Also compute full pairwise CKA matrix across fine-tuned layers
    print("\nComputing full pairwise CKA matrix (fine-tuned)...")
    n_layers = len(available_layers)
    cka_matrix = np.zeros((n_layers, n_layers))
    for i, li in enumerate(available_layers):
        for j, lj in enumerate(available_layers):
            if i <= j:
                cka_val = linear_cka(ft_layers[li], ft_layers[lj])
                cka_matrix[i, j] = cka_val
                cka_matrix[j, i] = cka_val
    results["pairwise_cka_matrix"] = {
        "layers": available_layers,
        "matrix": cka_matrix.tolist(),
    }

    # (b) Cross-model CKA at final layer
    print("\nComputing cross-model CKA at final layer...")
    cross_cka = linear_cka(ft_layers[31], bl_hidden)
    print(f"  Fine-tuned layer 31 vs Baseline final: CKA = {cross_cka:.4f}")
    results["cross_model_cka_final_layer"] = cross_cka

    # (c) Per-task cosine similarity of mean representations
    print("\nComputing per-task cosine similarity (final layer)...")
    per_task_cosine = {}
    for task_name in TASKS:
        mask = tasks == task_name
        ft_mean = ft_layers[31][mask].mean(axis=0)
        bl_mean = bl_hidden[mask].mean(axis=0)
        cos_sim = cosine_similarity(ft_mean, bl_mean)
        per_task_cosine[task_name] = cos_sim
        print(f"  {task_name}: cosine = {cos_sim:.4f}")
    results["per_task_cosine_similarity_final_layer"] = per_task_cosine

    # Global cosine similarity at final layer
    ft_global_mean = ft_layers[31].mean(axis=0)
    bl_global_mean = bl_hidden.mean(axis=0)
    global_cosine = cosine_similarity(ft_global_mean, bl_global_mean)
    results["global_cosine_similarity_final_layer"] = global_cosine
    print(f"  Global: cosine = {global_cosine:.4f}")

    return results, cka_matrix, available_layers, per_task_cosine


def plot_cka_analysis(
    cka_matrix: np.ndarray,
    available_layers: list[int],
    per_task_cosine: dict[str, float],
    results: dict,
) -> None:
    """Generate the CKA analysis figure with two panels.

    Panel (a): Pairwise CKA heatmap across fine-tuned layers.
    Panel (b): CKA vs depth with cross-model comparison.
    Per-task cosine similarities (former panel c) are reported textually.
    """
    apply_style()

    fig, (ax_heatmap, ax_depth) = plt.subplots(
        1, 2, figsize=(DOUBLE_COL * 1.2, DOUBLE_COL * 0.5),
        gridspec_kw={"width_ratios": [1.4, 0.8], "wspace": 0.25},
    )

    # Panel A: Pairwise CKA heatmap
    n_layers = len(available_layers)
    im = ax_heatmap.imshow(
        cka_matrix,
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        aspect="equal",
        interpolation="nearest",
    )
    ax_heatmap.set_xticks(range(n_layers))
    ax_heatmap.set_xticklabels(available_layers, fontsize=7)
    ax_heatmap.set_yticks(range(n_layers))
    ax_heatmap.set_yticklabels(available_layers, fontsize=7)
    ax_heatmap.set_xlabel("Layer")
    ax_heatmap.set_ylabel("Layer")
    ax_heatmap.set_title("A. Pairwise CKA (Fine-Tuned)", fontsize=10, fontweight="bold", loc="left", pad=12)

    # Restore spines for heatmap
    for spine in ax_heatmap.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.3)

    # White gridlines between cells
    for i in range(n_layers + 1):
        ax_heatmap.axhline(y=i - 0.5, color="white", linewidth=1.0)
        ax_heatmap.axvline(x=i - 0.5, color="white", linewidth=1.0)

    cbar = fig.colorbar(im, ax=ax_heatmap, shrink=0.85, pad=0.04)
    cbar.ax.tick_params(labelsize=6.5)
    cbar.set_label("CKA", fontsize=8)

    # Annotate cells
    for i in range(n_layers):
        for j in range(n_layers):
            val = cka_matrix[i, j]
            text_color = "white" if val > 0.6 else "black"
            ax_heatmap.text(
                j, i, f"{val:.2f}",
                ha="center", va="center", fontsize=5.5, color=text_color,
            )

    # Panel B: CKA vs depth (layer 0 as reference)
    intra_cka = results["intra_model_cka_from_layer0"]
    layers_sorted = sorted(int(k) for k in intra_cka.keys())
    cka_values = [intra_cka[str(l)] for l in layers_sorted]

    ax_depth.plot(
        layers_sorted, cka_values,
        color=PALETTE["blue"], linewidth=1.8, marker="o", markersize=5,
        zorder=3,
    )
    ax_depth.fill_between(
        layers_sorted, cka_values, alpha=0.15, color=PALETTE["blue"],
    )

    # Mark cross-model CKA at layer 31
    cross_cka = results["cross_model_cka_final_layer"]
    ax_depth.plot(
        31, cross_cka,
        marker="*", markersize=10, color="#E00000", zorder=5,
        label=f"Cross-model (layer 31): {cross_cka:.3f}",
    )

    ax_depth.set_xlabel("Layer")
    ax_depth.set_ylabel("CKA with Layer 0")
    ax_depth.set_title("B. Representational Drift", fontsize=10, fontweight="bold", loc="left", pad=12)
    ax_depth.set_xticks(layers_sorted[::2])
    ax_depth.set_ylim(0, 1.05)
    # Arrow annotation for baseline point instead of legend
    ax_depth.annotate(f"BL: {cross_cka:.3f}", xy=(31, cross_cka),
                      xytext=(16, cross_cka + 0.15), fontsize=10, color="#E00000",
                      fontweight="bold",
                      arrowprops=dict(arrowstyle="-", color="#E00000", linewidth=1.0))

    fig.tight_layout(pad=1.0)

    out_prefix = PROJECT_ROOT / "figures" / "fig_cka_analysis"
    for ext in ("png", "svg"):
        out_path = f"{out_prefix}.{ext}"
        fig.savefig(out_path)
        print(f"Saved {out_path}")
    plt.close(fig)

    # Report former panel (c) textually
    print("\nPer-task cosine similarity (fine-tuned vs baseline, layer 31):")
    for task, label in zip(TASKS, TASK_LABELS):
        print(f"  {label}: {per_task_cosine[task]:.3f}")
    print(f"  Global: {results['global_cosine_similarity_final_layer']:.3f}")


def tost_paired(
    x: np.ndarray,
    y: np.ndarray,
    delta: float,
) -> dict:
    """Run paired TOST (Two One-Sided Tests) for equivalence.

    Parameters
    ----------
    x, y : arrays of paired observations
    delta : equivalence margin (positive)

    Returns
    -------
    dict with test statistics, p-values, and equivalence conclusion
    """
    diff = x - y
    n = len(diff)
    mean_diff = np.mean(diff)
    se = np.std(diff, ddof=1) / np.sqrt(n)

    if se < 1e-15:
        # Zero variance: all differences identical
        if abs(mean_diff) < delta:
            return {
                "mean_diff": float(mean_diff),
                "se": 0.0,
                "n": n,
                "t_lower": float("inf"),
                "t_upper": float("inf"),
                "p_lower": 0.0,
                "p_upper": 0.0,
                "p_tost": 0.0,
                "equivalent": True,
                "delta": delta,
            }
        else:
            return {
                "mean_diff": float(mean_diff),
                "se": 0.0,
                "n": n,
                "t_lower": float("-inf"),
                "t_upper": float("-inf"),
                "p_lower": 1.0,
                "p_upper": 1.0,
                "p_tost": 1.0,
                "equivalent": False,
                "delta": delta,
            }

    df = n - 1

    # Lower test: H0: mean_diff <= -delta vs H1: mean_diff > -delta
    t_lower = (mean_diff - (-delta)) / se
    p_lower = 1.0 - stats.t.cdf(t_lower, df)

    # Upper test: H0: mean_diff >= delta vs H1: mean_diff < delta
    t_upper = (mean_diff - delta) / se
    p_upper = stats.t.cdf(t_upper, df)

    # TOST p-value is the larger of the two one-sided p-values
    p_tost = max(p_lower, p_upper)
    equivalent = p_tost < 0.05

    return {
        "mean_diff": float(mean_diff),
        "se": float(se),
        "n": n,
        "t_lower": float(t_lower),
        "t_upper": float(t_upper),
        "p_lower": float(p_lower),
        "p_upper": float(p_upper),
        "p_tost": float(p_tost),
        "equivalent": equivalent,
        "delta": delta,
    }


def run_tost_analysis() -> dict:
    """Run TOST equivalence tests across all curriculum ordering pairs.

    Returns a dict of all computed metrics for JSON export.
    """
    curriculum_dir = PROJECT_ROOT / "output" / "ablation_curriculum"

    # Load per-task accuracies for each ordering
    ordering_accuracies = {}
    for ordering in CURRICULUM_ORDERINGS:
        results_path = curriculum_dir / ordering / "results.json"
        print(f"Loading {results_path}")
        with open(results_path) as f:
            data = json.load(f)

        accs = []
        for task in TASKS:
            accs.append(data[task]["accuracy"])
        ordering_accuracies[ordering] = np.array(accs)
        print(f"  {ordering}: {[f'{a:.4f}' for a in accs]}")

    # Run TOST for all pairs
    pairs = list(combinations(CURRICULUM_ORDERINGS, 2))
    tost_results = {}
    print(f"\nTOST equivalence tests (delta={TOST_DELTA}):")
    for o1, o2 in pairs:
        key = f"{o1}_vs_{o2}"
        result = tost_paired(ordering_accuracies[o1], ordering_accuracies[o2], TOST_DELTA)
        tost_results[key] = result
        status = "EQUIVALENT" if result["equivalent"] else "NOT equivalent"
        print(
            f"  {o1} vs {o2}: "
            f"mean_diff={result['mean_diff']:+.4f}, "
            f"p_TOST={result['p_tost']:.4f}, "
            f"{status}"
        )

    # Summary statistics
    n_pairs = len(pairs)
    n_equivalent = sum(1 for r in tost_results.values() if r["equivalent"])

    # Mean accuracy per ordering
    mean_per_ordering = {
        o: float(np.mean(ordering_accuracies[o])) for o in CURRICULUM_ORDERINGS
    }
    print(f"\nMean accuracy per ordering: {mean_per_ordering}")
    print(f"Equivalence established: {n_equivalent}/{n_pairs} pairs")

    # Power analysis note
    print(
        f"\nNote: n=5 (tasks) provides limited statistical power for TOST. "
        f"With 5 paired observations and delta={TOST_DELTA}, the test is "
        f"conservative. Non-significant TOST results may reflect insufficient "
        f"sample size rather than genuine non-equivalence."
    )

    return {
        "ordering_accuracies": {o: accs.tolist() for o, accs in ordering_accuracies.items()},
        "mean_per_ordering": mean_per_ordering,
        "tost_results": tost_results,
        "n_pairs": n_pairs,
        "n_equivalent": n_equivalent,
        "delta": TOST_DELTA,
        "n_observations": 5,
        "power_note": (
            "With n=5 paired observations (one per task), the TOST procedure has "
            "limited power. A post-hoc power calculation indicates that detecting "
            "equivalence at delta=0.02 requires observed differences well below "
            "0.01 with this sample size. Non-significant results should be "
            "interpreted cautiously."
        ),
    }


def plot_tost_equivalence(tost_data: dict) -> None:
    """Generate the TOST equivalence figure.

    Two panels:
      (a) Observed differences with equivalence margins for each pair
      (b) Per-task accuracy across orderings (showing the underlying data)
    """
    apply_style()

    fig, (ax_tost, ax_tasks) = plt.subplots(
        1, 2, figsize=(DOUBLE_COL * 1.3, DOUBLE_COL * 0.45),
        gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.25},
    )

    tost_results = tost_data["tost_results"]
    delta = tost_data["delta"]
    ordering_accuracies = tost_data["ordering_accuracies"]

    # Panel A: Observed differences with equivalence margins
    pair_labels = []
    mean_diffs = []
    p_values = []
    equivalences = []

    # Match fig 9A legend: markers + colors per ordering
    COND_MARKERS = {"easy-hard": "o", "hard-easy": "s", "random": "D", "none": "^"}
    COND_COLORS = {"easy-hard": "#FF6B6B", "hard-easy": "#4ECDC4",
                   "random": "#A855F7", "none": "#F59E0B"}

    pair_orderings = []
    for key, result in tost_results.items():
        o1, o2 = key.split("_vs_")
        pair_orderings.append((o1, o2))
        mean_diffs.append(result["mean_diff"])
        p_values.append(result["p_tost"])
        equivalences.append(result["equivalent"])

    y_pos = np.arange(len(pair_orderings))

    # Equivalence region shading
    ax_tost.axvspan(-delta, delta, color=PALETTE["green"], alpha=0.12, zorder=0)
    ax_tost.axvline(-delta, color=PALETTE["green"], linestyle="--", linewidth=0.8, alpha=0.7)
    ax_tost.axvline(delta, color=PALETTE["green"], linestyle="--", linewidth=0.8, alpha=0.7)
    ax_tost.axvline(0, color=PALETTE["gray"], linestyle=":", linewidth=0.5)

    # Plot observed differences
    for i, (md, equiv, pval) in enumerate(zip(mean_diffs, equivalences, p_values)):
        color = PALETTE["green"] if equiv else PALETTE["red"]
        marker = "o" if equiv else "x"
        ax_tost.plot(md, i, marker=marker, color=color, markersize=6, zorder=5)

        # Standard error whisker
        se = tost_results[list(tost_results.keys())[i]]["se"]
        n_obs = tost_results[list(tost_results.keys())[i]]["n"]
        if se > 0:
            ax_tost.errorbar(
                md, i, xerr=se, fmt="none", ecolor=color, elinewidth=0.8,
                capsize=2, capthick=0.6, zorder=4,
            )

        # p-value annotation
        p_str = f"p={pval:.3f}" if pval >= 0.001 else "p<.001"
        label = f"{p_str} {'*' if equiv else ''}"
        ax_tost.text(
            max(abs(md) + se + 0.003, delta + 0.005), i, label.strip(),
            va="center", fontsize=8, color=color, fontweight="bold",
        )

    ax_tost.set_yticks(y_pos)
    ax_tost.set_yticklabels([""] * len(y_pos))  # blank text labels
    # Draw marker-pair symbols on y-axis with thin black outlines
    import matplotlib.transforms as mtransforms
    for i, (o1, o2) in enumerate(pair_orderings):
        # Use blended transform: x in axes fraction, y in data coords
        trans = mtransforms.blended_transform_factory(ax_tost.transAxes, ax_tost.transData)
        ax_tost.scatter(-0.15, i, marker=COND_MARKERS[o1], s=80,
                        color=COND_COLORS[o1], edgecolors="black", linewidths=0.5,
                        transform=trans, clip_on=False, zorder=10)
        ax_tost.text(-0.09, i, " vs. ", fontsize=8, color="black",
                     transform=trans, ha="center", va="center", clip_on=False)
        ax_tost.scatter(-0.03, i, marker=COND_MARKERS[o2], s=80,
                        color=COND_COLORS[o2], edgecolors="black", linewidths=0.5,
                        transform=trans, clip_on=False, zorder=10)
    ax_tost.set_xlabel("Mean Accuracy Difference")
    ax_tost.set_title("A. TOST Equivalence Test", fontsize=8, fontweight="bold", loc="left")
    ax_tost.invert_yaxis()

    # Set symmetric x-limits
    max_extent = max(abs(md) + 0.03 for md in mean_diffs)
    max_extent = max(max_extent, delta + 0.04)
    ax_tost.set_xlim(-0.03, 0.05)

    # Equivalence margin is conveyed by the shaded band and dashed lines;
    # no additional text annotation needed.

    # Panel B: Per-task accuracy across orderings
    ordering_labels = {
        "easy-hard": "Easy-Hard",
        "hard-easy": "Hard-Easy",
        "random": "Random",
        "none": "None",
    }
    ordering_colors = ["#FF6B6B", "#4ECDC4", "#A855F7", "#F59E0B"]  # match fig 9

    x_pos = np.arange(len(TASKS))
    width = 0.18

    for i, ordering in enumerate(CURRICULUM_ORDERINGS):
        accs = ordering_accuracies[ordering]
        offset = (i - 1.5) * width
        bars = ax_tasks.bar(
            x_pos + offset, accs,
            width=width, label=ordering_labels[ordering],
            color=ordering_colors[i], alpha=0.85, edgecolor="white", linewidth=0.3,
        )

    ax_tasks.set_xticks(x_pos)
    ax_tasks.set_xticklabels(TASK_SHORT, fontsize=6.5)
    ax_tasks.set_xlabel("Parsing Task")
    ax_tasks.set_ylabel("Accuracy")
    ax_tasks.set_title("B. Per-Task Accuracy by Ordering", fontsize=8, fontweight="bold", loc="left")
    ax_tasks.set_ylim(0.65, 1.02)
    ax_tasks.legend(fontsize=8, ncol=1, loc="upper right")

    fig.subplots_adjust(left=0.15)
    fig.tight_layout(pad=1.5, w_pad=2.0, rect=[0.08, 0, 1, 1])

    out_prefix = PROJECT_ROOT / "figures" / "fig_tost_equivalence"
    for ext in ("png", "svg"):
        out_path = f"{out_prefix}.{ext}"
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.15)
        print(f"Saved {out_path}")
    plt.close(fig)


def main() -> None:
    print("=" * 60)
    print("CLARIMOL Methodological Analyses")
    print("=" * 60)

    # Ensure output directories exist
    (PROJECT_ROOT / "figures").mkdir(exist_ok=True)
    (PROJECT_ROOT / "output").mkdir(exist_ok=True)

    # Analysis 1: CKA
    print("\n--- Analysis 1: CKA Layer-by-Layer ---\n")
    cka_results, cka_matrix, available_layers, per_task_cosine = run_cka_analysis()
    plot_cka_analysis(cka_matrix, available_layers, per_task_cosine, cka_results)

    # Analysis 2: TOST
    print("\n--- Analysis 2: TOST Equivalence Test ---\n")
    tost_data = run_tost_analysis()
    plot_tost_equivalence(tost_data)

    # Combine and save results
    combined = {
        "cka_analysis": cka_results,
        "tost_analysis": tost_data,
        "limitations": {
            "cka": (
                "The baseline npz contains only the final transformer layer. "
                "Matched layer-by-layer CKA between fine-tuned and untrained "
                "models is not possible with the available data. The intra-model "
                "CKA (fine-tuned only) characterizes representational drift "
                "across depth, while the single cross-model comparison at "
                "layer 31 quantifies how much fine-tuning altered the final "
                "representation."
            ),
            "tost": (
                "With n=5 paired observations (one per task), the TOST "
                "procedure has limited statistical power. Observed equivalence "
                "conclusions should be interpreted as suggestive rather than "
                "definitive. A more powerful test would require multiple "
                "seeds per ordering (providing n=15+ observations via "
                "per-task-per-seed pairing)."
            ),
        },
    }

    output_path = PROJECT_ROOT / "output" / "methodological_analysis.json"

    def _json_default(obj):
        """Handle numpy types during JSON serialization."""
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    with open(output_path, "w") as f:
        json.dump(combined, f, indent=2, default=_json_default)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
