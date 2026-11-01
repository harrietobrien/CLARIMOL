#!/bin/bash
#SBATCH --job-name=cm_coconut250k
#SBATCH -A scavenger-h200
#SBATCH -p scavenger-h200
#SBATCH --gres=gpu:h200:1
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --output=output/logs/domain_transfer/coconut_250k_%j.log
#SBATCH --error=output/logs/domain_transfer/coconut_250k_%j.err
#
# COCONUT matched-size domain transfer experiment.
# COCONUT training data already has 50K/task = 250K total, matching ZINC.
# This script verifies the size match, trains LLaMA on COCONUT,
# and runs bidirectional evaluation: COCONUT-trained on ZINC + ZINC-trained on COCONUT.
#
# Submit: sbatch scripts/train_coconut_matched_size.sh

set -euo pipefail
cd ~/storage/CLARIMOL
mkdir -p output/logs/domain_transfer

export CONDARC=/work/gc237/.condarc
export HF_HOME=/work/gc237/.cache/huggingface
export HF_TOKEN=$(cat /work/gc237/.cache/huggingface/token 2>/dev/null || cat ~/.cache/huggingface/token)

source /opt/apps/rhel9/Anaconda3-2024.02/etc/profile.d/conda.sh
conda activate /work/gc237/conda_envs/clarimol

echo "=== COCONUT Matched-Size Domain Transfer ==="
nvidia-smi
echo "Start: $(date)"

COCONUT_TRAIN="data/coconut_train"
COCONUT_250K="data/coconut_250k_train"
COCONUT_TEST="data/coconut_test"
OUT_DIR="output/domain_transfer/coconut_250k"
ZINC_MODEL="output/multi_seed/llama-8b/seed_42/final"

ALL_TASKS=("functional_group" "ring_counting" "chain_length" "canonicalization" "fragment_assembly")

# Step 1: Subsample COCONUT training data to 250K (50K/task) matching ZINC.
# If the source already has exactly 50K/task, this creates a verified copy.
if [ ! -f "$COCONUT_250K/functional_group.json" ]; then
    echo "=== Step 1: Subsampling COCONUT to 250K (50K/task) ==="
    mkdir -p "$COCONUT_250K"
    python3 << 'PYEOF'
import json
import random
import os

random.seed(42)
src = "data/coconut_train"
dst = "data/coconut_250k_train"
tasks = ["functional_group", "ring_counting", "chain_length", "canonicalization", "fragment_assembly"]
target_per_task = 50000

for task in tasks:
    src_path = os.path.join(src, f"{task}.json")
    dst_path = os.path.join(dst, f"{task}.json")
    if os.path.exists(dst_path):
        print(f"SKIP: {dst_path} exists")
        continue
    with open(src_path) as f:
        data = json.load(f)
    n = len(data)
    if n > target_per_task:
        data = random.sample(data, target_per_task)
        print(f"{task}: subsampled {n} -> {target_per_task}")
    elif n == target_per_task:
        print(f"{task}: already {target_per_task} samples, copying as-is")
    else:
        print(f"WARNING: {task} has only {n} samples (target {target_per_task}), using all")
    with open(dst_path, "w") as f:
        json.dump(data, f, indent=2)

total = 0
for task in tasks:
    with open(os.path.join(dst, f"{task}.json")) as f:
        n = len(json.load(f))
    total += n
print(f"Total samples in {dst}: {total}")
PYEOF
else
    echo "SKIP: COCONUT 250K training data exists"
fi

# Verify sample counts
echo "=== Verifying sample counts ==="
python3 << 'PYEOF'
import json, os, sys
for name, path in [("COCONUT 250K", "data/coconut_250k_train"), ("ZINC", "data/clarimol")]:
    total = 0
    for task in ["functional_group", "ring_counting", "chain_length", "canonicalization", "fragment_assembly"]:
        fpath = os.path.join(path, f"{task}.json")
        if not os.path.exists(fpath):
            print(f"WARNING: {fpath} not found")
            continue
        with open(fpath) as f:
            n = len(json.load(f))
        total += n
    print(f"{name}: {total} total samples")
PYEOF

# Step 2: Train LLaMA on subsampled COCONUT
mkdir -p "$OUT_DIR"
if [ ! -d "$OUT_DIR/final" ]; then
    echo "=== Step 2: Training LLaMA on COCONUT 250K ==="
    RESUME_FLAG=""
    if ls "$OUT_DIR"/checkpoint-* 1>/dev/null 2>&1; then
        echo "Checkpoint detected — resuming training"
        RESUME_FLAG="--resume"
    fi
    python -m clarimol train \
        --model meta-llama/Llama-3.1-8B-Instruct \
        --data-dir "$COCONUT_250K" \
        --output-dir "$OUT_DIR" \
        --no-unsloth \
        --max-length 512 \
        --batch-size 16 \
        --grad-accum 1 \
        --lr 1e-4 \
        --epochs 1 \
        --lora-r 64 \
        --lora-alpha 16 \
        --bf16 \
        --no-4bit \
        --no-wandb \
        --save-steps 500 \
        --seed 42 \
        $RESUME_FLAG
else
    echo "SKIP: COCONUT 250K training complete"
fi

# Step 3a: Eval COCONUT-250K-trained model on ZINC test
if [ ! -f "$OUT_DIR/coconut250k_on_zinc.json" ]; then
    echo "=== Step 3a: Eval COCONUT-250K model on ZINC test ==="
    python -m clarimol evaluate \
        --model-path "$OUT_DIR/final" \
        --data-dir data/test \
        --output-file "$OUT_DIR/coconut250k_on_zinc.json" \
        --no-unsloth \
        --batch-size 16
else
    echo "SKIP: coconut250k_on_zinc.json exists"
fi

# Step 3b: Eval COCONUT-250K-trained model on COCONUT test
if [ ! -f "$OUT_DIR/coconut250k_on_coconut.json" ]; then
    echo "=== Step 3b: Eval COCONUT-250K model on COCONUT test ==="
    python -m clarimol evaluate \
        --model-path "$OUT_DIR/final" \
        --data-dir "$COCONUT_TEST" \
        --output-file "$OUT_DIR/coconut250k_on_coconut.json" \
        --no-unsloth \
        --batch-size 16
else
    echo "SKIP: coconut250k_on_coconut.json exists"
fi

# Step 4: Eval ZINC-trained model on COCONUT test (skip if result already exists anywhere)
if [ -d "$ZINC_MODEL" ] && [ ! -f "$OUT_DIR/zinc_on_coconut.json" ]; then
    # Check if this result already exists in the original coconut dir
    if [ -f "output/domain_transfer/coconut/zinc_on_coconut.json" ]; then
        echo "=== Copying existing zinc_on_coconut.json from coconut dir ==="
        cp "output/domain_transfer/coconut/zinc_on_coconut.json" "$OUT_DIR/zinc_on_coconut.json"
    else
        echo "=== Step 4: Eval ZINC model on COCONUT test ==="
        python -m clarimol evaluate \
            --model-path "$ZINC_MODEL" \
            --data-dir "$COCONUT_TEST" \
            --output-file "$OUT_DIR/zinc_on_coconut.json" \
            --no-unsloth \
            --batch-size 16
    fi
elif [ ! -d "$ZINC_MODEL" ]; then
    echo "SKIP: ZINC model not found at $ZINC_MODEL"
else
    echo "SKIP: zinc_on_coconut.json exists"
fi

echo ""
echo "=== COCONUT Matched-Size Transfer Results ==="
for f in "$OUT_DIR"/*.json; do
    [ -f "$f" ] || continue
    echo "--- $(basename "$f") ---"
    python3 -c "
import json, sys
d = json.load(open('$f'))
for t in sorted(d.keys()):
    if 'accuracy' in d[t]:
        print(f'  {t}: {d[t][\"accuracy\"]:.4f}')
accs = [d[t]['accuracy'] for t in d if 'accuracy' in d[t]]
if accs: print(f'  mean: {sum(accs)/len(accs):.4f}')
" 2>/dev/null
done

echo "=== Complete at $(date) ==="
