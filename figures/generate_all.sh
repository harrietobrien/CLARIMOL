#!/bin/bash
# Generate all figures for the CLARIMOL EMNLP paper.
# Run from the project root: bash figures/generate_all.sh
#
# Prerequisites:
#   rsync output/ from DCC to local output/

set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== Generating all figures ==="
echo "Working directory: $(pwd)"
echo ""

# Fig 1: Multi-model radar chart
echo "--- Fig 1: Multi-model radar ---"
python figures/fig1_radar_multi_model.py --results-dir output/multi_seed

# Fig 2: Cross-task transfer heatmap
echo "--- Fig 2: Transfer heatmap ---"
python figures/fig2_transfer_heatmap.py \
    --results-dir output/ablation_tasks \
    --multi-task output/ablation_lr/lr_1e-4/results.json

# Fig 3: Dataset scaling curves
echo "--- Fig 3: Dataset scaling ---"
python figures/fig3_dataset_scaling.py --results-dir output/ablation_dataset_size

# Fig 4: Domain shift comparison (COD + QM9)
echo "--- Fig 4: Domain shift ---"
python figures/fig4_domain_shift.py \
    --cod-dir output/cod_domain_shift \
    --qm9-dir output/qm9_domain_shift

# Fig 5: LoRA configuration landscape
echo "--- Fig 5: LoRA landscape ---"
python figures/fig5_lora_landscape.py \
    --results-dir output/ablation_lora \
    --baseline output/ablation_lr/lr_1e-4/results.json

# Fig 6: LR effect by task
echo "--- Fig 6: LR by task ---"
python figures/fig6_lr_by_task.py --results-dir output/ablation_lr

# Fig 7: Downstream transfer
echo "--- Fig 7: Downstream ---"
python figures/fig7_downstream.py --pretrained output/downstream_pretrained

# Fig 8: Statistical analysis (3-panel)
echo "--- Fig 8: Statistical analysis ---"
python figures/fig8_statistical_analysis.py --results-dir output/multi_seed

# Fig 9: Domain shift slope chart
echo "--- Fig 9: Domain slope ---"
python figures/fig9_domain_slope.py \
    --zinc-results output/ablation_lr/lr_1e-4/results.json \
    --cod-dir output/cod_domain_shift \
    --qm9-dir output/qm9_domain_shift

# Fig 10: Accuracy vs SMILES length
echo "--- Fig 10: SMILES length ---"
python figures/fig10_accuracy_vs_length.py --data-dir data/test

# Fig 11: Training dynamics
echo "--- Fig 11: Training dynamics ---"
python figures/fig11_training_dynamics.py --results-dir output/multi_seed

# Fig 12: Domain shift waterfall
echo "--- Fig 12: Waterfall ---"
python figures/fig12_waterfall_domain.py \
    --zinc output/ablation_lr/lr_1e-4/results.json \
    --cod-dir output/cod_domain_shift \
    --qm9-dir output/qm9_domain_shift

# Fig 13: Bootstrap confidence intervals
echo "--- Fig 13: Bootstrap CIs ---"
python figures/fig13_bootstrap_ci.py --results-dir output/multi_seed

# Fig 14: LR x Model interaction
echo "--- Fig 14: LR x Model ---"
python figures/fig14_lr_model_interaction.py \
    --llama-dir output/ablation_lr \
    --mistral-dir output/ablation_lr_mistral \
    --multi-seed-dir output/multi_seed

echo ""
echo "=== All figures generated in figures/ ==="
ls -la figures/*.png figures/*.svg 2>/dev/null
