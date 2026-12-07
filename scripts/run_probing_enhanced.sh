#!/bin/bash
#SBATCH -A vargheselab
#SBATCH -p common
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -o output/logs/probing_enhanced_%j.out
#SBATCH -e output/logs/probing_enhanced_%j.err

cd ~/storage/CLARIMOL

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /work/gc237/conda_envs/clarimol

python3 figures/fig_probing_enhanced.py \
    --input output/probing/llama_representations.npz \
    --output-prefix figures/fig_probing_enhanced

echo "Done: $(date)"
