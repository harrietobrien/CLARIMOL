"""
Figure 11: Training dynamics — loss curves parsed from SLURM log files.
Shows how different models/configs converge during training.

Usage: python figures/fig11_training_dynamics.py --logs-dir output/logs/multi_seed
"""
import argparse
import ast
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from style import PALETTE, DOUBLE_COL, apply_style

MODEL_COLORS = {
    "LLaMA-8B": "#05F140",
    "Mistral-7B": "#AFB3F7",
    "OLMo-7B": "#5E2BFF",
    "Qwen2.5-7B": "#F52F57",
    "Qwen3-8B": "#F65BE3",
    "ChemLLM-7B": "#56B4E9",
}

MODELS = {
    "mistral": ("Mistral-7B", MODEL_COLORS["Mistral-7B"]),
    "llama": ("LLaMA-8B", MODEL_COLORS["LLaMA-8B"]),
    "olmo": ("OLMo-7B", MODEL_COLORS["OLMo-7B"]),
    "qwen3": ("Qwen3-8B", MODEL_COLORS["Qwen3-8B"]),
    "qwen": ("Qwen2.5-7B", MODEL_COLORS["Qwen2.5-7B"]),
    "chemllm": ("ChemLLM-7B", MODEL_COLORS["ChemLLM-7B"]),
}


def parse_log_file(log_path, target_seed=42):
    """Parse a SLURM log file and extract loss/epoch for a specific seed.

    Log files contain multiple seed sections separated by
    '--- Seed N: ... ---' headers, with training metrics as
    Python dict literals on individual lines.
    """
    if not log_path.exists():
        return None

    lines = log_path.read_text().splitlines()
    in_target_seed = False
    epochs = []
    losses = []

    for line in lines:
        if line.startswith("--- Seed "):
            seed_str = line.split("Seed ")[1].split(":")[0].strip()
            in_target_seed = (seed_str == str(target_seed))
            continue

        if not in_target_seed:
            continue

        if line.startswith("{") and "'loss'" in line and "'epoch'" in line:
            # Skip eval lines
            if "'eval_loss'" in line:
                continue
            try:
                d = ast.literal_eval(line)
                epochs.append(float(d["epoch"]))
                losses.append(float(d["loss"]))
            except (ValueError, SyntaxError, KeyError):
                continue

    if not epochs:
        return None
    return {"epochs": epochs, "losses": losses}


def find_model_log(logs_dir, model_pattern):
    """Find the best log file for a model by matching filename patterns.

    Picks the file with the most training data lines among matches.
    """
    candidates = [p for p in sorted(logs_dir.glob(f"multi_seed_{model_pattern}_*.log"))
                  if f"multi_seed_{model_pattern}_" in p.name]
    # Avoid "qwen" matching "qwen3" files
    if model_pattern == "qwen":
        candidates = [c for c in candidates if "qwen3" not in c.name]
    if not candidates:
        return None

    best = None
    best_count = 0
    for c in candidates:
        text = c.read_text()
        count = text.count("'loss'")
        if count > best_count:
            best_count = count
            best = c
    return best


def _parse_lr_sweep_log(lr_logs_dir, model_name, lr_name):
    """Parse LR sweep SLURM logs for Mistral/OLMo.

    These logs have sections like '--- Training lr=2e-4 ---' with
    training metrics between sections.
    """
    model_patterns = {
        "LLaMA": "lr_lora_",
        "Mistral": "mistral_lr_",
        "OLMo": "olmo_lr_",
    }
    pattern = model_patterns.get(model_name)
    if not pattern:
        return [], []

    candidates = sorted(lr_logs_dir.glob(f"{pattern}*.log"))
    if not candidates:
        return [], []

    # Pick the log with the most data
    best_log = max(candidates, key=lambda p: p.stat().st_size)
    lines = best_log.read_text().splitlines()

    # Extract the LR value from lr_name (e.g., "lr_2e-4" -> "2e-4")
    target_lr = lr_name.replace("lr_", "")
    epochs, losses = [], []
    in_section = False

    for line in lines:
        # Detect section headers
        if f"lr={target_lr}" in line.lower() and ("training" in line.lower() or "---" in line):
            in_section = True
            continue
        # End of section: next LR or evaluation
        if in_section and ("--- Training" in line or "--- Seed" in line or "Evaluating lr=" in line or "=== " in line):
            if epochs:
                break
            in_section = False
            continue

        if not in_section:
            continue

        if line.startswith("{") and "'loss'" in line and "'epoch'" in line:
            if "'eval_loss'" in line:
                continue
            try:
                d = ast.literal_eval(line)
                epochs.append(float(d["epoch"]))
                losses.append(float(d["loss"]))
            except (ValueError, SyntaxError, KeyError):
                continue

    return epochs, losses


def load_training_log(model_dir):
    """Find and load trainer_state.json from checkpoints or final dir."""
    for candidate in [
        model_dir / "final" / "trainer_state.json",
        model_dir / "trainer_state.json",
    ]:
        if candidate.exists():
            return json.load(open(candidate))

    checkpoints = sorted(model_dir.glob("checkpoint-*/trainer_state.json"),
                         key=lambda p: int(p.parent.name.split("-")[1]))
    if checkpoints:
        return json.load(open(checkpoints[-1]))

    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs-dir", type=Path, default=Path("output/logs/multi_seed"))
    parser.add_argument("--results-dir", type=Path, default=Path("output/multi_seed"))
    parser.add_argument("--output", type=Path, default=Path("figures/fig11_training_dynamics.png"))
    args = parser.parse_args()

    apply_style()

    # Vertical stack: A (main only), then B (main only) — drop broken y-axis spike regions
    fig = plt.figure(figsize=(DOUBLE_COL * 1.8, 18.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1],
                          hspace=0.12)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0])

    # Panel A: Loss curves across models (seed_42), parsed from SLURM logs
    for model_pattern, (label, color) in MODELS.items():
        log_path = find_model_log(args.logs_dir, model_pattern)
        if log_path is None:
            continue
        parsed = parse_log_file(log_path, target_seed=42)
        if parsed is None:
            continue
        epochs = parsed["epochs"]
        losses = parsed["losses"]
        if epochs:
            window = max(1, len(losses) // 50)
            if window > 1:
                losses_smooth = np.convolve(losses, np.ones(window)/window, mode="valid")
                epochs_smooth = epochs[window-1:]
            else:
                losses_smooth = losses
                epochs_smooth = epochs
            ax_a.plot(epochs_smooth, losses_smooth, color=color, linewidth=2.0,
                      label=label, alpha=0.9)

    ax_a.set_ylim(0.22, 1.02)
    ax_a.tick_params(labelsize=14)
    ax_a.set_title("A.  Loss by Model", fontsize=16, fontweight="bold", loc="left", pad=10)
    handles, labels = ax_a.get_legend_handles_labels()
    seen = {}
    for h, l in zip(handles, labels):
        if l not in seen:
            seen[l] = h
    leg_a = ax_a.legend(seen.values(), seen.keys(),
                        fontsize=16, loc="upper right",
                        handlelength=3,
                        frameon=True, facecolor="white", edgecolor="0.6", framealpha=1.0,
                        borderpad=0.6)
    for line in leg_a.get_lines():
        line.set_linewidth(5.0)

    # Panel B: Loss curves across LRs for 3 models
    # Color = model, line style = LR
    lr_models = {
        "LLaMA": ("ablation_lr", MODEL_COLORS["LLaMA-8B"]),
        "Mistral": ("ablation_lr_mistral", MODEL_COLORS["Mistral-7B"]),
        "OLMo": ("ablation_lr_olmo", MODEL_COLORS["OLMo-7B"]),
    }
    lr_styles = {"lr_1e-4": "-", "lr_2e-4": "--", "lr_5e-4": ":"}
    lr_labels_map = {"lr_1e-4": "1e-4", "lr_2e-4": "2e-4", "lr_5e-4": "5e-4"}
    lr_logs_dir = args.logs_dir.parent / "lr_lora"

    for model_name, (lr_subdir, color) in lr_models.items():
        lr_dir = args.results_dir.parent / lr_subdir
        for lr_name, linestyle in lr_styles.items():
            epochs, losses = [], []

            state = load_training_log(lr_dir / lr_name)
            if state and "log_history" in state:
                logs = state["log_history"]
                epochs = [l["epoch"] for l in logs if "loss" in l and "eval_loss" not in l]
                losses = [l["loss"] for l in logs if "loss" in l and "eval_loss" not in l]

            if not epochs and lr_logs_dir.exists():
                epochs, losses = _parse_lr_sweep_log(lr_logs_dir, model_name, lr_name)

            if not epochs and lr_name == "lr_1e-4" and model_name != "LLaMA":
                ms_pattern = {"Mistral": "mistral", "OLMo": "olmo"}.get(model_name)
                if ms_pattern:
                    log_path = find_model_log(args.logs_dir, ms_pattern)
                    if log_path:
                        parsed = parse_log_file(log_path, target_seed=42)
                        if parsed:
                            epochs, losses = parsed["epochs"], parsed["losses"]

            if not epochs:
                continue

            window = max(1, len(losses) // 50)
            if window > 1:
                losses_smooth = np.convolve(losses, np.ones(window)/window, mode="valid")
                epochs_smooth = epochs[window-1:]
            else:
                losses_smooth = losses
                epochs_smooth = epochs
            ax_b.plot(epochs_smooth, losses_smooth, color=color, linewidth=1.8,
                      linestyle=linestyle,
                      label=f"{model_name} {lr_labels_map[lr_name]}", alpha=0.9)

    ax_b.set_ylim(0.22, 1.02)
    ax_b.set_xlabel("Epoch", fontsize=20)
    ax_b.tick_params(labelsize=14)
    subtitle = f"B.  Loss by Learning Rate"
    ax_b.set_title(subtitle, fontsize=16, fontweight="bold", loc="left", pad=10)

    # Build structured legend: one mini-legend per model, side by side
    from matplotlib.lines import Line2D
    handles, labels = ax_b.get_legend_handles_labels()
    seen = {}
    for h, l in zip(handles, labels):
        if l not in seen:
            seen[l] = h

    model_order = ["LLaMA", "Mistral", "OLMo"]
    lr_order = ["1e-4", "2e-4", "5e-4"]
    by_model = {m: {} for m in model_order}
    for label, handle in seen.items():
        for m in model_order:
            if label.startswith(m):
                lr = label.split()[-1]
                by_model[m][lr] = handle

    x_anchors = [0.22, 0.52, 0.82]
    legs = []
    for m, x_anc in zip(model_order, x_anchors):
        m_handles = []
        m_labels = []
        for lr in lr_order:
            h = by_model[m].get(lr)
            if h:
                m_handles.append(h)
                m_labels.append(lr)
        if m_handles:
            leg = ax_b.legend(m_handles, m_labels,
                                  fontsize=16, title=f"$\\bf{{{m}}}$",
                                  title_fontsize=16,
                                  loc="upper center", bbox_to_anchor=(x_anc, 0.85),
                                  handlelength=4.5, handletextpad=0.6,
                                  frameon=True, facecolor="white", edgecolor="0.6",
                                  framealpha=1.0, borderpad=0.4)
            for line in leg.get_lines():
                line.set_linewidth(5.0)
            legs.append(leg)
            ax_b.add_artist(leg)

    # Remove the last auto-legend (add_artist keeps the others)
    # The last legend() call is already on the axes; earlier ones need add_artist

    # Shared y-axis label centered between both panels
    fig.text(0.035, 0.5, "Training Loss", va="center", rotation="vertical", fontsize=20)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight", pad_inches=0.01)
    fig.savefig(args.output.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.01)
    # fig.savefig(args.output.with_suffix(".pdf"))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
