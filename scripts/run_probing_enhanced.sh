#!/bin/bash
#SBATCH -A vargheselab
#SBATCH -p common
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -o output/logs/probing_enhanced_%j.out
#SBATCH -e output/logs/probing_enhanced_%j.err

set -euo pipefail

cd ~/storage/CLARIMOL
mkdir -p output/logs

# Initialize conda from known base path
eval "$(/hpc/group/vargheselab/gc237/miniconda3/bin/conda shell.bash hook)"
conda activate ~/miniconda3/envs/clarimol

# Verify environment
python3 --version
python3 -c "import numpy; print(f'numpy {numpy.__version__}')"
python3 -c "import sklearn; print(f'sklearn {sklearn.__version__}')"
python3 -c "import matplotlib; print(f'matplotlib {matplotlib.__version__}')"

# Verify required files exist
for f in figures/fig_probing_enhanced.py figures/style.py output/probing/llama_representations.npz; do
    if [[ ! -f "$f" ]]; then
        echo "MISSING: $f" >&2
        exit 1
    fi
done

python3 figures/fig_probing_enhanced.py \
    --input output/probing/llama_representations.npz \
    --output-prefix figures/fig_probing_enhanced

echo "Done: $(date)"
