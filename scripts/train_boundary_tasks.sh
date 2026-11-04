#!/bin/bash
#SBATCH --job-name=cm_boundary
#SBATCH -A scavenger-h200
#SBATCH -p scavenger-h200
#SBATCH --gres=gpu:h200:1
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --output=output/logs/boundary/boundary_%j.log
#SBATCH --error=output/logs/boundary/boundary_%j.err
#
# Train and evaluate LLaMA-8B on 5 boundary-probing tasks to map the
# learnability boundary between syntactically recoverable (TC0) and
# graph-reconstruction-dependent molecular properties.
#
# Tasks: molecular_formula, rotatable_bonds, hbond_donors,
#        max_atom_degree, aromatic_ring_count
#
# Submit: sbatch scripts/train_boundary_tasks.sh

set -euo pipefail
cd ~/storage/CLARIMOL

export CONDARC=/work/gc237/.condarc
export HF_HOME=/work/gc237/.cache/huggingface
export HF_TOKEN=$(cat /work/gc237/.cache/huggingface/token 2>/dev/null || cat ~/.cache/huggingface/token 2>/dev/null || true)

source /opt/apps/rhel9/Anaconda3-2024.02/etc/profile.d/conda.sh
conda activate /work/gc237/conda_envs/clarimol

mkdir -p output/logs/boundary
mkdir -p output/boundary_tasks

echo "=== Boundary Task Training ==="
nvidia-smi
echo "Start: $(date)"

TRAIN_DIR="data/boundary_tasks"
TEST_DIR="data/boundary_tasks"
MODEL="meta-llama/Llama-3.1-8B-Instruct"
OUT_BASE="output/boundary_tasks"

if [ ! -d "$TRAIN_DIR" ] || [ -z "$(ls $TRAIN_DIR/*.json 2>/dev/null)" ]; then
    echo "ERROR: Training data not found at $TRAIN_DIR"
    echo "Run: python3 scripts/prepare_boundary_tasks.py"
    exit 1
fi

# Prepare test data if not already split
# Use validation split from ZINC for test molecules
TEST_OUT="data/boundary_tasks_test"
if [ ! -d "$TEST_OUT" ] || [ -z "$(ls $TEST_OUT/*.json 2>/dev/null)" ]; then
    echo "=== Generating test data from ZINC validation split ==="
    python3 << 'PYEOF'
import json
import sys
import logging
sys.path.insert(0, ".")
from clarimol.data.dataset import load_zinc250k
from clarimol.data.tasks import TASK_REGISTRY
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

BOUNDARY_TASKS = ["molecular_formula", "rotatable_bonds", "hbond_donors", "max_atom_degree", "aromatic_ring_count"]
OUT = Path("data/boundary_tasks_test")
OUT.mkdir(parents=True, exist_ok=True)

smiles_list = load_zinc250k(split="validation")
logger.info("Loaded %d validation molecules", len(smiles_list))

task_samples = {t: [] for t in BOUNDARY_TASKS}
for i, smi in enumerate(smiles_list):
    if i % 5000 == 0 and i > 0:
        logger.info("Processing test molecule %d / %d", i, len(smiles_list))
    for task_name in BOUNDARY_TASKS:
        task_cls = TASK_REGISTRY[task_name]
        task_obj = task_cls()
        try:
            samples = task_obj.generate(smi)
            task_samples[task_name].extend([s.__dict__ for s in samples])
        except Exception:
            pass

for task_name, samples in task_samples.items():
    out_path = OUT / f"{task_name}.json"
    with open(out_path, "w") as f:
        json.dump(samples, f)
    logger.info("Saved %d test samples to %s", len(samples), out_path)
PYEOF
    echo "=== Test data generation done ==="
fi

# Train on all 5 boundary tasks jointly (matching existing 5-task setup)
SEED=42
RUN_DIR="$OUT_BASE/seed_${SEED}"

if [ -f "$RUN_DIR/results.json" ]; then
    echo "Results already exist at $RUN_DIR/results.json — skipping"
else
    echo "=== Training on boundary tasks (seed=$SEED) ==="
    python -m clarimol train \
        --model "$MODEL" \
        --data-dir "$TRAIN_DIR" \
        --output-dir "$RUN_DIR" \
        --seed "$SEED" \
        --lr 1e-4 \
        --lora-r 64 \
        --lora-alpha 16 \
        --batch-size 8 \
        --grad-accum 2 \
        --epochs 1 \
        --no-unsloth \
        --bf16 \
        --no-wandb

    echo "=== Evaluating on boundary tasks ==="
    python -m clarimol evaluate \
        --model-path "$RUN_DIR/final" \
        --data-dir "$TEST_OUT" \
        --output-file "$RUN_DIR/results.json" \
        --no-unsloth \
        --batch-size 16

    echo "=== Results ==="
    python3 -c "
import json
d = json.load(open('$RUN_DIR/results.json'))
for t in sorted(d):
    if 'accuracy' in d[t]:
        print(f'  {t}: {d[t][\"accuracy\"]:.4f}')
"
fi

echo "=== Boundary task training complete ==="
echo "End: $(date)"
