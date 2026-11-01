#!/bin/bash
#SBATCH --job-name=cm_lora_ms
#SBATCH -A scavenger-h200
#SBATCH -p scavenger-h200
#SBATCH --gres=gpu:h200:1
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --output=output/logs/lr_lora/lora_multiseed_%j.log
#SBATCH --error=output/logs/lr_lora/lora_multiseed_%j.err
#
# LoRA multi-seed replication for the 3 convergent configs (all eta_eff ~ 2e-4 at lr=1e-4).
# 3 configs x 3 seeds = 9 sequential training + evaluation runs.
#
# Configs:
#   r128/a256: eta_eff = 1e-4 * 256/128 = 2e-4
#   r64/a128:  eta_eff = 1e-4 * 128/64  = 2e-4
#   r32/a64:   eta_eff = 1e-4 * 64/32   = 2e-4
#
# Seeds: 42, 137, 2024
# Base model: LLaMA-3.1-8B-Instruct (matching single-seed LoRA grid)
#
# Submit: sbatch scripts/train_lora_multiseed.sh

set -euo pipefail
cd ~/storage/CLARIMOL
mkdir -p output/logs/lr_lora

export CONDARC=/work/gc237/.condarc
export HF_HOME=/work/gc237/.cache/huggingface
export HF_TOKEN=$(cat /work/gc237/.cache/huggingface/token 2>/dev/null || cat ~/.cache/huggingface/token)

source /opt/apps/rhel9/Anaconda3-2024.02/etc/profile.d/conda.sh
conda activate /work/gc237/conda_envs/clarimol

echo "=== LoRA Multi-Seed Replication (eta_eff ~ 2e-4) ==="
nvidia-smi
echo "Start: $(date)"

BASE_OUT="output/ablation_lora_multiseed"
COMPLETED=0
TOTAL=9

for R_A in "128 256" "64 128" "32 64"; do
    read -r R A <<< "$R_A"

    for SEED in 42 137 2024; do
        OUT_DIR="${BASE_OUT}/r${R}_a${A}/seed_${SEED}"
        TOTAL_LABEL="r${R}/a${A}/seed_${SEED}"

        echo ""
        echo "=== ${TOTAL_LABEL} ==="

        # Skip if results already exist
        if [ -f "$OUT_DIR/results.json" ]; then
            echo "SKIP: $OUT_DIR/results.json exists"
            COMPLETED=$((COMPLETED + 1))
            continue
        fi

        mkdir -p "$OUT_DIR"

        # Train
        if [ ! -d "$OUT_DIR/final" ]; then
            RESUME_FLAG=""
            if ls "$OUT_DIR"/checkpoint-* 1>/dev/null 2>&1; then
                echo "Checkpoint detected — resuming training for ${TOTAL_LABEL}"
                RESUME_FLAG="--resume"
            else
                echo "Starting training for ${TOTAL_LABEL}"
            fi
            python -m clarimol train \
                --model meta-llama/Llama-3.1-8B-Instruct \
                --data-dir data/clarimol \
                --output-dir "$OUT_DIR" \
                --no-unsloth \
                --max-length 512 \
                --batch-size 16 \
                --grad-accum 1 \
                --lr 1e-4 \
                --epochs 1 \
                --lora-r "$R" \
                --lora-alpha "$A" \
                --bf16 \
                --no-4bit \
                --no-wandb \
                --save-steps 500 \
                --seed "$SEED" \
                $RESUME_FLAG
        else
            echo "SKIP: training complete for ${TOTAL_LABEL}"
        fi

        # Evaluate
        if [ ! -f "$OUT_DIR/results.json" ]; then
            echo "Evaluating ${TOTAL_LABEL}"
            python -m clarimol evaluate \
                --model-path "$OUT_DIR/final" \
                --data-dir data/test \
                --output-file "$OUT_DIR/results.json" \
                --no-unsloth \
                --batch-size 16
        fi

        COMPLETED=$((COMPLETED + 1))
        echo "Progress: ${COMPLETED}/${TOTAL} runs complete"
    done
done

echo ""
echo "=== LoRA Multi-Seed Results Summary ==="
python3 << 'PYEOF'
import json, pathlib

base = pathlib.Path("output/ablation_lora_multiseed")
configs = [("128", "256"), ("64", "128"), ("32", "64")]
seeds = ["42", "137", "2024"]

print(f"{'Config':>12s}  {'Seed':>6s}  {'FG':>6s}  {'RC':>6s}  {'CL':>6s}  {'CA':>6s}  {'FA':>6s}  {'Mean':>6s}")
print("-" * 72)

for r, a in configs:
    accs_by_seed = []
    for seed in seeds:
        rpath = base / f"r{r}_a{a}" / f"seed_{seed}" / "results.json"
        label = f"r{r}/a{a}"
        if not rpath.exists():
            print(f"{label:>12s}  {seed:>6s}  {'---':>6s}  {'---':>6s}  {'---':>6s}  {'---':>6s}  {'---':>6s}  {'---':>6s}")
            continue
        results = json.load(open(rpath))
        tasks = ["functional_group", "ring_counting", "chain_length", "canonicalization", "fragment_assembly"]
        task_accs = [results.get(t, {}).get("accuracy", float("nan")) for t in tasks]
        mean_acc = sum(a for a in task_accs if a == a) / max(1, sum(1 for a in task_accs if a == a))
        accs_by_seed.append(mean_acc)
        print(f"{label:>12s}  {seed:>6s}", end="")
        for acc in task_accs:
            print(f"  {acc:6.4f}", end="")
        print(f"  {mean_acc:6.4f}")

    if len(accs_by_seed) == 3:
        import statistics
        m = statistics.mean(accs_by_seed)
        s = statistics.stdev(accs_by_seed)
        print(f"{'':>12s}  {'avg':>6s}  {'':>42s}  {m:.4f} +/- {s:.4f}")
    print()
PYEOF

echo "=== Complete at $(date) ==="
