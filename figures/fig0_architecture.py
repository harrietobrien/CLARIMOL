"""
Figure 0 (Figure 1 in paper): Architecture diagram.
Shows SMILES input → 5 parsing tasks → LoRA fine-tuning → downstream transfer.
Uses matplotlib patches for a clean schematic.

Usage: python figures/fig0_architecture.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import PALETTE, DOUBLE_COL, apply_style


def rounded_box(ax, x, y, w, h, text, color, fontsize=7, textcolor="white"):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                          facecolor=color, edgecolor="none", alpha=0.9, zorder=2)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, color=textcolor, fontweight="bold", zorder=3)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.0),
                zorder=1)


def main():
    apply_style()
    fig, ax = plt.subplots(figsize=(DOUBLE_COL, 2.0))
    ax.set_xlim(-0.1, 10.1)
    ax.set_ylim(-0.3, 2.8)
    ax.axis("off")

    # Column 1: Input
    rounded_box(ax, 0, 1.0, 1.4, 0.8, "SMILES\nMolecule", "#444444", fontsize=7)
    ax.text(0.7, 0.7, "C1=CC=CC=C1", ha="center", fontsize=5, fontstyle="italic", color="#888888")

    # Arrow
    arrow(ax, 1.5, 1.4, 2.0, 1.4)

    # Column 2: Five parsing tasks (stacked)
    tasks = ["Func. Group", "Ring Count", "Chain Len.", "Canon.", "Frag. Asm."]
    task_colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["red"], PALETTE["purple"]]
    for i, (task, color) in enumerate(zip(tasks, task_colors)):
        y = 2.3 - i * 0.5
        rounded_box(ax, 2.1, y, 1.3, 0.35, task, color, fontsize=5.5)

    # Brace label
    ax.text(2.75, -0.1, "5 Parsing Tasks", ha="center", fontsize=6, fontstyle="italic", color="#666666")

    # Arrow
    arrow(ax, 3.5, 1.4, 4.1, 1.4)

    # Column 3: LLM + LoRA
    rounded_box(ax, 4.2, 0.8, 1.6, 1.2, "", "#2c3e50")
    ax.text(5.0, 1.55, "LLM", ha="center", fontsize=8, color="white", fontweight="bold")
    ax.text(5.0, 1.2, "(7-8B params)", ha="center", fontsize=5, color="#aaaaaa")
    # LoRA badge
    rounded_box(ax, 4.4, 0.85, 0.6, 0.3, "LoRA", "#e74c3c", fontsize=5.5)
    ax.text(5.4, 0.98, "r=128, α=256", ha="center", fontsize=4.5, color="#cccccc")

    # Arrow to evaluation
    arrow(ax, 5.9, 1.6, 6.5, 2.0)
    arrow(ax, 5.9, 1.2, 6.5, 0.8)

    # Column 4 top: Parsing evaluation
    rounded_box(ax, 6.6, 1.7, 1.5, 0.7, "Parsing\nEvaluation", "#27ae60", fontsize=6.5)
    ax.text(7.35, 1.5, "5-task accuracy", ha="center", fontsize=5, color="#666666")

    # Column 4 bottom: Downstream
    rounded_box(ax, 6.6, 0.4, 1.5, 0.7, "Downstream\nTransfer", "#8e44ad", fontsize=6.5)
    ax.text(7.35, 0.2, "Retrosynthesis, etc.", ha="center", fontsize=5, color="#666666")

    # Arrow to results
    arrow(ax, 8.2, 2.05, 8.7, 2.05)
    arrow(ax, 8.2, 0.75, 8.7, 0.75)

    # Column 5: Results
    rounded_box(ax, 8.8, 1.7, 1.2, 0.7, "90.4%\nmean acc.", "#16a085", fontsize=7)
    rounded_box(ax, 8.8, 0.4, 1.2, 0.7, "32.9%\nexact match", "#9b59b6", fontsize=7)

    fig.savefig("figures/fig0_architecture.png")
    fig.savefig("figures/fig0_architecture.svg")
    # fig.savefig("figures/fig0_architecture.pdf")
    print("Saved figures/fig0_architecture.png")


if __name__ == "__main__":
    main()
