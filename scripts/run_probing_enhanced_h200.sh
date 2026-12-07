#!/bin/bash
#SBATCH -A scavenger-h200
#SBATCH -p scavenger-h200
#SBATCH --gres=gpu:h200:1
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -o output/logs/probing_enhanced_%j.out
#SBATCH -e output/logs/probing_enhanced_%j.err

cd ~/storage/CLARIMOL

source /work/gc237/conda_envs/clarimol/bin/activate

python3 figures/fig_probing_enhanced.py \
    --input output/probing/llama_representations.npz \
    --output-prefix figures/fig_probing_enhanced

echo "Done: $(date)"
