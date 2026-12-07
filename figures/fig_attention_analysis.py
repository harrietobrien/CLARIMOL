"""
Attention pattern analysis for CLARIMOL mechanistic evidence.

Four-panel figure showing how fine-tuning reshapes attention allocation
toward syntactically meaningful SMILES tokens:

  A: Heatmap of fine-tuned attention to ring-closure digits (layers x heads),
     averaged over ring_counting samples.
  B: Same heatmap for the untrained base model. Contrast with A reveals
     which heads were sharpened by fine-tuning.
  C: Per-task mean attention to ring digits (bar chart). Task-specific
     allocation indicates the model routes attention based on task demands.
  D: Scatter plot of (untrained, fine-tuned) per-head attention to ring digits.
     Points above the diagonal represent heads where fine-tuning increased
     attention to syntactically relevant tokens.

Expected input:
  - output/probing/attention_patterns.npz
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import matplotlib.cm as cm

sys.path.insert(0, str(Path(__file__).parent))
from style import apply_style, DOUBLE_COL, PALETTE, TASK_COLOR_MAP, TASK_LABELS, TASKS


def load_attention_data(npz_path: str) -> dict:
    """Load attention pattern arrays from the extraction output."""
    data = np.load(npz_path, allow_pickle=True)
    return {
        "ft_attention": data["ft_attention"],
        "bl_attention": data["bl_attention"],
        "categories": list(data["categories"]),
        "tasks": data["tasks"],
        "smiles": data["smiles"],
    }


def make_figure(data: dict, output_path: str):
    """Generate the four-panel attention analysis figure."""
    apply_style()

    ft_attn = data["ft_attention"]   # (n_samples, n_layers, n_heads, n_categories)
    bl_attn = data["bl_attention"]
    categories = data["categories"]
    tasks = data["tasks"]

    ring_idx = categories.index("ring_digits")
    ring_task_mask = tasks == "ring_counting"

    n_layers = ft_attn.shape[1]
    n_heads = ft_attn.shape[2]

    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_COL, DOUBLE_COL * 0.85))
    fig.suptitle("Attention to Ring Digits", fontsize=11, fontweight="bold", y=1.02)

    # Custom cubehelix ending at teal/green
    from matplotlib.colors import LinearSegmentedColormap
    import matplotlib.cm as cm
    _ch = cm.get_cmap("cubehelix", 256)
    # Skip dark end (start at 20%) and bright end (stop at 70%) → purple → teal
    ch_colors = _ch(np.linspace(1.0, 0.37, 256))
    cmap_teal = LinearSegmentedColormap.from_list("cubehelix_teal", ch_colors)

    # Panel A: Fine-tuned attention to ring digits (ring_counting samples)
    ax_a = axes[0, 0]
    ft_ring_attn = ft_attn[ring_task_mask, :, :, ring_idx].mean(axis=0)
    vmax = max(ft_ring_attn.max(), 0.01)
    im_a = ax_a.imshow(
        ft_ring_attn,
        aspect="auto",
        cmap=cmap_teal,
        interpolation="nearest",
        vmin=0,
        vmax=vmax,
    )
    ax_a.set_xlabel("Head")
    ax_a.set_ylabel("Layer")
    ax_a.set_title("A. Fine-Tuned", loc="left", fontweight="bold")
    cbar_a = fig.colorbar(im_a, ax=ax_a, fraction=0.046, pad=0.04)
    cbar_a.set_label("Mean attention", fontsize=7)

    # Mark the top-5 heads
    top_indices = np.unravel_index(np.argsort(ft_ring_attn.ravel())[-5:], ft_ring_attn.shape)
    for ly, hd in zip(top_indices[0], top_indices[1]):
        ax_a.plot(hd, ly, marker="*", color="white", markersize=6, markeredgecolor="black", markeredgewidth=0.3)

    # Panel B: Untrained attention to ring digits (ring_counting samples)
    ax_b = axes[0, 1]
    bl_ring_attn = bl_attn[ring_task_mask, :, :, ring_idx].mean(axis=0)
    im_b = ax_b.imshow(
        bl_ring_attn,
        aspect="auto",
        cmap=cmap_teal,
        interpolation="nearest",
        vmin=0,
        vmax=vmax,  # Same scale as panel A for direct comparison
    )
    ax_b.set_xlabel("Head")
    ax_b.set_ylabel("Layer")
    ax_b.set_title("B. Untrained", loc="left", fontweight="bold")
    cbar_b = fig.colorbar(im_b, ax=ax_b, fraction=0.046, pad=0.04)
    cbar_b.set_label("Mean attention", fontsize=7)

    # Panel C: Per-task mean attention to ring digits (fine-tuned only)
    ax_c = axes[1, 0]
    task_means = []
    task_sems = []
    task_colors = []
    for task_name in TASKS:
        mask = tasks == task_name
        if mask.sum() == 0:
            task_means.append(0)
            task_sems.append(0)
            task_colors.append(PALETTE["gray"])
            continue
        per_sample = ft_attn[mask, :, :, ring_idx].mean(axis=(1, 2))
        task_means.append(per_sample.mean())
        task_sems.append(per_sample.std() / np.sqrt(len(per_sample)))
        task_colors.append(TASK_COLOR_MAP[task_name])

    x_pos = np.arange(len(TASKS))
    bars = ax_c.bar(
        x_pos, task_means, yerr=task_sems,
        color=task_colors, edgecolor="black", linewidth=0.4,
        capsize=2, error_kw={"linewidth": 0.5},
    )
    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels(TASK_LABELS, rotation=30, ha="right")
    ax_c.set_xlabel("Parsing Task")
    ax_c.set_ylabel("Mean Attn to Ring Digits")
    ax_c.set_ylim(bottom=0.001)
    ax_c.set_title("C. Task-Specific Ring Attention", loc="left", fontweight="bold")

    # Panel D: Scatter of (untrained, fine-tuned) per-head attention
    ax_d = axes[1, 1]
    # Average across all samples for each head
    ft_per_head = ft_attn[:, :, :, ring_idx].mean(axis=0).ravel()
    bl_per_head = bl_attn[:, :, :, ring_idx].mean(axis=0).ravel()

    # Color by whether attention increased or decreased
    increased = ft_per_head > bl_per_head
    ax_d.scatter(
        bl_per_head[increased], ft_per_head[increased],
        s=8, alpha=0.6, color="#00D4A0", label="Increased", zorder=2,
    )
    ax_d.scatter(
        bl_per_head[~increased], ft_per_head[~increased],
        s=8, alpha=0.6, color="#FF8BBF", label="Decreased", zorder=2,
    )

    # Diagonal reference line
    lim_max = max(ft_per_head.max(), bl_per_head.max()) * 1.1
    ax_d.plot([0, lim_max], [0, lim_max], "k--", linewidth=0.5, alpha=0.5, zorder=1)
    ax_d.set_xlim(0, lim_max)
    ax_d.set_ylim(0, 0.025)
    ax_d.set_xlabel("Untrained Attn to Ring Digits")
    ax_d.set_ylabel("Fine-Tuned Attn to Ring Digits")
    ax_d.set_title("D. Attention Shift Per Head", loc="left", fontweight="bold")
    ax_d.legend(loc="upper left", fontsize=8)

    n_increased = increased.sum()
    n_total = len(increased)
    ax_d.text(
        0.95, 0.05,
        f"{n_increased}/{n_total} heads\nincreased",
        transform=ax_d.transAxes,
        ha="right", va="bottom", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", linewidth=0.3),
    )

    fig.tight_layout()
    fig.savefig(output_path)
    fig.savefig(output_path.replace(".pdf", ".png"))
    plt.close(fig)
    print(f"Saved attention analysis figure to {output_path}")


def main():
    input_path = "output/probing/attention_patterns.npz"
    output_path = "figures/fig_attention_analysis.pdf"

    if not Path(input_path).exists():
        print(f"Data file not found: {input_path}")
        print("Run scripts/extract_attention_patterns.sh first.")
        sys.exit(1)

    data = load_attention_data(input_path)
    print(f"Loaded attention data: ft={data['ft_attention'].shape}, bl={data['bl_attention'].shape}")
    print(f"Categories: {data['categories']}")
    print(f"Tasks: {np.unique(data['tasks'])}")

    make_figure(data, output_path)


if __name__ == "__main__":
    main()
