#!/bin/bash
#SBATCH --job-name=cm_head_ablation
#SBATCH -A scavenger-h200
#SBATCH -p scavenger-h200
#SBATCH --gres=gpu:h200:1
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --output=output/logs/probing/head_ablation_%j.log
#SBATCH --error=output/logs/probing/head_ablation_%j.err

set -euo pipefail

export CONDARC=/work/gc237/.condarc
export HF_HOME=/work/gc237/.cache/huggingface
export HF_TOKEN=$(cat /work/gc237/.cache/huggingface/token 2>/dev/null || cat ~/.cache/huggingface/token 2>/dev/null || hf auth token 2>/dev/null || true)

source /opt/apps/rhel9/Anaconda3-2024.02/etc/profile.d/conda.sh
conda activate /work/gc237/conda_envs/clarimol

cd ~/storage/CLARIMOL

mkdir -p output/logs/probing
mkdir -p output/ablation_heads

echo "Causal head ablation experiment"
echo "Adapter: output/multi_seed/llama-8b/seed_42/final"
echo "Test data: data/test"
echo "Output: output/ablation_heads/ablation_results.json"

# Remove existing results to force re-run with updated control count
rm -f output/ablation_heads/ablation_results.json

python scripts/eval_causal_ablation.py \
    --adapter-path output/multi_seed/llama-8b/seed_42/final \
    --test-data data/test \
    --output-dir output/ablation_heads \
    --max-samples 500 \
    --batch-size 16 \
    --n-random-controls 50 \
    --seed 42

echo "Causal head ablation complete."
