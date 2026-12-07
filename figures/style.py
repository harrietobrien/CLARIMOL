"""
Shared style configuration for all CLARIMOL figures.
Ensures visual consistency across the paper.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl

TASKS = ["functional_group", "ring_counting", "chain_length", "canonicalization", "fragment_assembly"]
TASK_LABELS = ["FG", "RC", "CL", "CA", "FA"]
TASK_SHORT = ["FG", "RC", "CL", "CA", "FA"]

# Okabe-Ito colorblind-safe palette
PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "cyan": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#000000",
    "gray": "#999999",
}

TASK_COLORS = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["red"], PALETTE["purple"]]

TASK_COLOR_MAP = {
    "functional_group": "#05F140",
    "ring_counting": "#AFB3F7",
    "chain_length": "#5E2BFF",
    "canonicalization": "#F52F57",
    "fragment_assembly": "#FFB800",
}
TASK_MARKERS = ["o", "s", "D", "^", "v"]

MODEL_COLORS = {
    "Mistral-7B": PALETTE["blue"],
    "LLaMA-8B": PALETTE["orange"],
    "OLMo-7B": PALETTE["green"],
    "Qwen2.5-7B": PALETTE["red"],
    "Qwen3-8B": PALETTE["purple"],
    "SmolLM2-1.7B": "#7B2D8E",
    "SmolLM2-360M": "#7B2D8E",  # same violet family as 1.7B
}

# ACL single-column: 3.25", double-column: 6.75"
SINGLE_COL = 3.25
DOUBLE_COL = 6.75

def apply_style():
    """Apply publication-quality matplotlib style."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.pad": 4,
        "ytick.major.pad": 4,
        "axes.labelpad": 6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "legend.frameon": False,
        "legend.borderpad": 0.2,
        "legend.handlelength": 1.5,
    })
