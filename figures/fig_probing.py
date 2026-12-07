"""
Representation probing analysis for CLARIMOL.

Generates a four-panel figure analyzing the internal representations
learned by a SMILES-parsing LLM:
  A) Dimensionality reduction (UMAP / t-SNE) colored by task type
  B) Same embedding colored by prediction correctness
  C) Linear probe accuracy: task classification from hidden states
     vs. baseline from RDKit molecular fingerprints
  D) Linear probe for SMILES complexity (length regression)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score

# Add figures directory to path for style import
sys.path.insert(0, str(Path(__file__).parent))
from style import apply_style, DOUBLE_COL, TASK_COLOR_MAP, TASK_LABELS, TASKS

# Attempt UMAP import, fall back to t-SNE
try:
    from umap import UMAP
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False
from sklearn.manifold import TSNE


def load_representations(npz_path: str) -> dict[str, np.ndarray]:
    """Load the extracted representation data from an .npz file."""
    data = np.load(npz_path, allow_pickle=True)
    return {
        "hidden_states": data["hidden_states"],
        "smiles": data["smiles"],
        "tasks": data["tasks"],
        "correct": data["correct"],
        "difficulties": data["difficulties"],
        "smiles_lengths": data["smiles_lengths"] if "smiles_lengths" in data else None,
    }


def compute_embedding(hidden_states: np.ndarray, seed: int = 42) -> np.ndarray:
    """
    Compute a 2D embedding via UMAP (preferred) or t-SNE (fallback).

    Returns
    -------
    np.ndarray
        Array of shape (N, 2) with the 2D coordinates.
    """
    if HAS_UMAP:
        reducer = UMAP(n_components=2, random_state=seed, n_neighbors=30, min_dist=0.3)
        return reducer.fit_transform(hidden_states)
    else:
        reducer = TSNE(n_components=2, random_state=seed, perplexity=30, max_iter=1000)
        return reducer.fit_transform(hidden_states)


def compute_fingerprints(smiles_array: np.ndarray) -> np.ndarray:
    """
    Compute Morgan fingerprint vectors as a baseline representation.

    Returns
    -------
    np.ndarray
        Array of shape (N, 2048) with binary fingerprint bits.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    fps = []
    for smi in smiles_array:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is not None:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
            arr = np.zeros(2048, dtype=np.float32)
            fp_on = fp.GetOnBits()
            for bit in fp_on:
                arr[bit] = 1.0
            fps.append(arr)
        else:
            fps.append(np.zeros(2048, dtype=np.float32))
    return np.stack(fps, axis=0)


def panel_a_task_embedding(ax, embedding: np.ndarray, tasks: np.ndarray):
    """Panel A: 2D embedding colored by parsing task type."""
    for task_name, label in zip(TASKS, TASK_LABELS):
        mask = tasks == task_name
        if not np.any(mask):
            continue
        ax.scatter(
            embedding[mask, 0], embedding[mask, 1],
            c=TASK_COLOR_MAP[task_name],
            label=label,
            s=4, alpha=0.5, edgecolors="none", rasterized=True,
        )
    ax.set_xlabel("UMAP 1" if HAS_UMAP else "t-SNE 1")
    ax.set_ylabel("UMAP 2" if HAS_UMAP else "t-SNE 2")
    ax.set_title("Colored by Task")
    ax.legend(loc="upper left", markerscale=3, handletextpad=0.3)
    ax.set_xticks([])
    ax.set_yticks([])


def panel_b_correctness_embedding(ax, embedding: np.ndarray, correct: np.ndarray):
    """Panel B: 2D embedding colored by prediction correctness."""
    incorrect_mask = ~correct
    correct_mask = correct
    # Plot correct first (behind), then incorrect on top with larger markers
    ax.scatter(
        embedding[correct_mask, 0], embedding[correct_mask, 1],
        c="#009E73", label="Correct", s=4, alpha=0.3,
        edgecolors="none", rasterized=True, zorder=2,
    )
    ax.scatter(
        embedding[incorrect_mask, 0], embedding[incorrect_mask, 1],
        c="#E00000", label="Incorrect", s=4, alpha=0.9,
        edgecolors="none", rasterized=True, zorder=3,
    )
    ax.set_xlabel("UMAP 1" if HAS_UMAP else "t-SNE 1")
    ax.set_ylabel("UMAP 2" if HAS_UMAP else "t-SNE 2")
    ax.set_title("Colored by Correctness")
    ax.legend(loc="best", markerscale=3, handletextpad=0.3)
    ax.set_xticks([])
    ax.set_yticks([])


def panel_c_layerwise_probe(
    ax,
    layerwise_path: str,
    baseline_path: str | None,
    tasks: np.ndarray,
    smiles_lengths: np.ndarray,
):
    """
    Panel C: SMILES length prediction (R²) across transformer layers.

    Shows where SMILES structural information emerges in the network.
    Task classification is trivial at all layers (instruction template
    confound), so this probes for genuine molecular complexity encoding.
    """
    LAYER_INDICES = [0, 4, 8, 12, 16, 20, 24, 28, 31]

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scaler = StandardScaler()

    lw_data = np.load(layerwise_path, allow_pickle=True)

    layer_r2s = []
    layer_stds = []
    available_layers = []

    for idx in LAYER_INDICES:
        key = f"hidden_states_layer_{idx}"
        if key not in lw_data:
            continue
        X = scaler.fit_transform(lw_data[key])
        ridge = Ridge(alpha=1.0)
        scores = cross_val_score(ridge, X, smiles_lengths, cv=cv, scoring="r2")
        layer_r2s.append(scores.mean())
        layer_stds.append(scores.std())
        available_layers.append(idx)
        print(f"  Layer {idx}: complexity R² = {scores.mean():.3f} ± {scores.std():.3f}")

    layer_r2s = np.array(layer_r2s)
    layer_stds = np.array(layer_stds)

    # Fine-tuned curve
    ax.plot(available_layers, layer_r2s, color="#009E73", linewidth=1.8,
            marker="o", markersize=5, zorder=3, label="Fine-Tuned")
    ax.fill_between(available_layers, layer_r2s - layer_stds,
                    layer_r2s + layer_stds, color="#009E73", alpha=0.15)

    # Untrained baseline at layer 31
    if baseline_path and Path(baseline_path).exists():
        bl_data = np.load(baseline_path, allow_pickle=True)
        X_bl = scaler.fit_transform(bl_data["hidden_states"])
        bl_lengths = np.array([len(str(s)) for s in bl_data["smiles"]], dtype=np.float32)
        ridge_bl = Ridge(alpha=1.0)
        scores_bl = cross_val_score(ridge_bl, X_bl, bl_lengths, cv=cv, scoring="r2")
        ax.plot(31, scores_bl.mean(), marker="D", markersize=7, color="#E00000",
                zorder=5, label=f"Untrained (L31): {scores_bl.mean():.2f}")
        print(f"  Untrained layer 31: R² = {scores_bl.mean():.3f}")

    ax.set_xlabel("Layer")
    ax.set_ylabel("$R^2$ (SMILES Length)")
    ax.set_title("Layer-Wise Complexity Probe")
    ax.set_xticks(available_layers[::2])
    ax.set_ylim(-0.3, 1.05)
    ax.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0.02, 0.02))


def panel_d_difficulty_probe(
    ax,
    hidden_states: np.ndarray,
    smiles_lengths: np.ndarray,
    tasks: np.ndarray,
):
    """
    Panel D: Regression probe predicting SMILES length (complexity proxy)
    from hidden states. Horizontal dot-and-line strip, one row per task
    plus an overall row at the top.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(hidden_states)

    # Overall R^2
    ridge = Ridge(alpha=1.0)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scores_overall = cross_val_score(ridge, X_scaled, smiles_lengths, cv=cv, scoring="r2")

    # Per-task R^2
    task_r2 = {}
    for task_name in TASKS:
        mask = tasks == task_name
        if mask.sum() < 20:
            continue
        X_task = X_scaled[mask]
        y_task = smiles_lengths[mask]
        ridge_t = Ridge(alpha=1.0)
        cv_t = KFold(n_splits=min(5, mask.sum()), shuffle=True, random_state=42)
        try:
            s = cross_val_score(ridge_t, X_task, y_task, cv=cv_t, scoring="r2")
            task_r2[task_name] = (s.mean(), s.std())
        except ValueError:
            task_r2[task_name] = (0.0, 0.0)

    # Build lists bottom-to-top: tasks first (reversed so first task is higher), then overall
    labels_plot = []
    means_plot = []
    errs_plot = []
    colors_plot = []

    for task_name, task_label in zip(reversed(TASKS), reversed(TASK_LABELS)):
        if task_name in task_r2:
            labels_plot.append(task_label)
            means_plot.append(task_r2[task_name][0])
            errs_plot.append(task_r2[task_name][1])
            colors_plot.append(TASK_COLOR_MAP[task_name])

    # Overall removed — mixes cross-task confound with within-task signal

    y_pos = list(range(len(labels_plot)))

    # Thin lines from 0 to dot
    for yp, mean, color in zip(y_pos, means_plot, colors_plot):
        ax.hlines(yp, 0, mean, color=color, linewidth=1.2, zorder=2)

    # Dots
    ax.scatter(means_plot, y_pos, c=colors_plot, s=50, zorder=3, edgecolors="white", linewidths=0.5)

    # Error bars (horizontal)
    for yp, mean, err, color in zip(y_pos, means_plot, errs_plot, colors_plot):
        ax.errorbar(mean, yp, xerr=err, fmt="none", ecolor=color, capsize=3, linewidth=0.8, zorder=2)

    # R^2 = 0 reference line
    ax.axvline(0.0, color="#999999", linestyle="--", linewidth=0.5, zorder=1)

    # Annotate R^2 values
    for yp, mean in zip(y_pos, means_plot):
        ax.text(mean + 0.02, yp + 0.15, f"{mean:.2f}", fontsize=6, va="bottom", ha="left")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_plot)
    ax.set_xlabel("$R^2$ (SMILES Length)")
    ax.set_title("Complexity Probe")
    x_min = min(0, min(means_plot) - 0.1)
    ax.set_xlim(x_min, 1.08)
    ax.set_ylim(-0.5, len(labels_plot) - 0.3)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Generate probing analysis figure.")
    parser.add_argument(
        "--input", type=str,
        default="output/probing/llama_representations.npz",
        help="Path to the representations .npz file.",
    )
    parser.add_argument(
        "--layerwise", type=str,
        default="output/probing/llama_layerwise.npz",
        help="Path to layerwise representations .npz file.",
    )
    parser.add_argument(
        "--baseline", type=str,
        default="output/probing/llama_baseline.npz",
        help="Path to untrained baseline representations .npz file.",
    )
    parser.add_argument(
        "--output-prefix", type=str,
        default="figures/fig_probing",
        help="Output file prefix (without extension).",
    )
    args = parser.parse_args()

    apply_style()

    data = load_representations(args.input)
    hidden_states = data["hidden_states"]
    smiles = data["smiles"]
    tasks = data["tasks"]
    correct = data["correct"]
    difficulties = data["difficulties"]
    smiles_lengths = data["smiles_lengths"]

    # Fall back to SMILES string length if smiles_lengths not in file
    if smiles_lengths is None:
        smiles_lengths = np.array([len(str(s)) for s in smiles], dtype=np.int32)

    print(f"Loaded {len(hidden_states)} representations, hidden_dim={hidden_states.shape[1]}")
    print(f"Tasks: {np.unique(tasks, return_counts=True)}")
    print(f"Correct: {correct.sum()} / {len(correct)} ({correct.mean():.3f})")

    # Compute 2D embedding (shared across panels A and B)
    print("Computing 2D embedding...")
    embedding = compute_embedding(hidden_states)

    # Build figure
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_COL, DOUBLE_COL * 0.85))

    panel_a_task_embedding(axes[0, 0], embedding, tasks)
    panel_b_correctness_embedding(axes[0, 1], embedding, correct)
    print("Computing layer-wise complexity probe...")
    panel_c_layerwise_probe(axes[1, 0], args.layerwise, args.baseline, tasks, smiles_lengths)
    panel_d_difficulty_probe(axes[1, 1], hidden_states, smiles_lengths, tasks)

    # Panel labels
    for ax, label in zip(axes.flat, ["A.", "B.", "C.", "D."]):
        ax.text(
            -0.12, 1.08, label, transform=ax.transAxes,
            fontsize=11, fontweight="bold", va="top",
        )

    fig.tight_layout(pad=1.0)

    for ext in ("png", "svg"):
        out_path = f"{args.output_prefix}.{ext}"
        fig.savefig(out_path)
        print(f"Saved {out_path}")

    plt.close(fig)


if __name__ == "__main__":
    main()
