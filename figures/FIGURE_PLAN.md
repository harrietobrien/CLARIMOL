# CLARIMOL Additional Figure Plan

Figures 0-15 already exist. The following figures (16-22) address gaps in the visual narrative.


## Fig 16: Per-Category Breakdown Heatmap (Functional Groups)

- **Label**: fig16_fg_breakdown
- **Scientific purpose**: Reveal which functional groups are hardest/easiest across models, exposing systematic failure modes tied to SMARTS pattern complexity or SMILES token rarity.
- **Variables**: 36 functional group categories (rows) x 4 models (columns), accuracy values averaged over 3 seeds.
- **Plot type**: Clustered heatmap with hierarchical row ordering (by mean accuracy).
- **Statistical method**: Mean +/- std across seeds shown via annotation; groups ranked by difficulty.
- **Placement**: Supplement (too detailed for main paper).
- **Expected interpretation**: Common groups (hydroxyl, amine, ether) near ceiling; rare/complex groups (azide, hydrazine, epoxide) show larger variance and lower accuracy. Model rankings may differ by category.
- **Limitations**: Only 3 seeds per cell; some categories have few test instances.
- **Caption**: "Per-functional-group accuracy across four models (mean of 3 seeds). Rows ordered by mean accuracy (hardest at top). Cell annotations show mean; color intensity encodes accuracy."


## Fig 17: Ring Counting Accuracy by Ring Count

- **Label**: fig17_ring_scaling
- **Scientific purpose**: Demonstrate that accuracy degrades with increasing ring count, quantifying the combinatorial challenge of counting substructures in SMILES.
- **Variables**: Ring count (1-7) x 4 models, accuracy per category.
- **Plot type**: Line plot with error bands (seed variance), x-axis = ring count.
- **Statistical method**: Mean +/- std over 3 seeds per model per ring count.
- **Placement**: Main paper (compact, strong narrative about difficulty scaling).
- **Expected interpretation**: Near-perfect for 1-2 rings, degrading monotonically for 5+ rings. Demonstrates SMILES parsing difficulty scales with structural complexity.
- **Limitations**: Few test samples at count=6,7 may cause noisy estimates.
- **Caption**: "Accuracy on the ring counting task stratified by true ring count. All models degrade for molecules with 5+ rings, indicating that SMILES-based ring counting becomes combinatorially harder with structural complexity. Shaded regions: +/-1 std over 3 seeds."


## Fig 18: Curriculum Null Result (Equivalence Plot)

- **Label**: fig18_curriculum_null
- **Scientific purpose**: Provide convincing visual evidence that curriculum ordering has no effect — a negative result important enough to warrant clear visualization rather than mere textual dismissal.
- **Variables**: 4 orderings x 5 tasks, accuracy values.
- **Plot type**: Dot plot with equivalence bounds. Each task is a row; dots show the 4 orderings; a shaded equivalence margin (+/-2%) is overlaid.
- **Statistical method**: All pairwise differences fall within a pre-specified equivalence margin (TOST at delta=0.02).
- **Placement**: Main paper (negative results must be shown clearly).
- **Expected interpretation**: All orderings cluster within the equivalence margin for every task, supporting the conclusion that curriculum order is irrelevant for this training setup.
- **Limitations**: Single seed per condition (no variance estimate within conditions).
- **Caption**: "Curriculum ordering produces no meaningful differences. Each dot represents accuracy for one ordering (easy-hard, hard-easy, random, none). Gray band: +/-2% equivalence margin around the grand mean. All conditions fall within this margin for every task."


## Fig 19: Effective Learning Rate Unification

- **Label**: fig19_effective_lr
- **Scientific purpose**: Unify the LoRA ablation (varying alpha/r) and LR ablation on a single axis by computing effective LR = (alpha/r) * lr, testing whether a single effective parameter governs performance.
- **Variables**: Effective LR (x-axis) vs. mean accuracy (y-axis) for both LoRA configs and LR configs.
- **Plot type**: Scatter plot with fitted curve (log-linear or sigmoid). Points colored by source (LoRA sweep vs LR sweep).
- **Statistical method**: Pearson/Spearman correlation between log(effective_lr) and accuracy; optionally fit logistic curve.
- **Placement**: Main paper (novel analysis unifying two ablation dimensions).
- **Expected interpretation**: If points from both sweeps collapse onto one curve, it demonstrates that LoRA rank and learning rate are interchangeable via the effective LR parameterization.
- **Limitations**: Limited data points (4 LoRA + 3 LR configs); confound that LoRA rank also affects capacity.
- **Caption**: "Unifying LoRA and learning rate ablations via effective learning rate (alpha/r * lr). Points from both sweeps fall on a common trend, suggesting performance is primarily governed by the effective update magnitude rather than rank or learning rate independently."


## Fig 20: Single-Task Transfer Matrix

- **Label**: fig20_task_transfer
- **Scientific purpose**: Quantify cross-task transfer by showing how training on a single task affects performance on all others. Reveals task relationships and the multi-task benefit.
- **Variables**: 5 single-task training conditions (+ leave-out-FG) as rows, 5 evaluation tasks as columns, accuracy values.
- **Plot type**: Annotated heatmap with diagonal highlighted (trained task) and off-diagonal showing transfer.
- **Statistical method**: Ratio to full-training baseline shown in parentheses.
- **Placement**: Main paper (directly supports multi-task synergy argument).
- **Expected interpretation**: Diagonal dominates; off-diagonal transfer is asymmetric. FG training helps ring counting (both involve substructure detection). Canon and Frag show mutual transfer. Chain length is isolated.
- **Limitations**: Single seed; some off-diagonal values reflect partial SMILES competency rather than true transfer.
- **Caption**: "Single-task training transfer matrix. Rows: model trained on one task only. Columns: evaluation accuracy on all five tasks. Diagonal (bold): target task performance. Off-diagonal: emergent transfer. FG generalizes broadly; fragment assembly and canonicalization share mutual benefit."


## Fig 21: Downstream Task Comparison (Three-Condition Bar Chart)

- **Label**: fig21_downstream_comparison
- **Scientific purpose**: Compare three conditions for downstream chemistry tasks: zero-shot instruction-tuned baseline, direct fine-tuning (no pretraining), and CLARIMOL-pretrained fine-tuning. Shows whether SMILES pretraining helps or hurts.
- **Variables**: 3 downstream tasks x 3 conditions, exact_match and validity metrics.
- **Plot type**: Grouped bar chart with 3 clusters (one per downstream task), 3 bars each.
- **Statistical method**: Direct comparison; percentage improvement annotated.
- **Placement**: Main paper (core result for transfer claim).
- **Expected interpretation**: Direct fine-tuning beats pretraining on some tasks (more capacity for task-specific learning), but pretraining provides massive improvement over zero-shot. Validity near-ceiling for all trained conditions.
- **Limitations**: Only one seed per downstream condition; zero-shot baselines from different model variants.
- **Caption**: "Downstream chemistry task performance under three training regimes: zero-shot (instruction-tuned LLaMA-3.1-8B), direct fine-tuning without SMILES pretraining, and fine-tuning after CLARIMOL pretraining. Pretraining provides the largest gain for retrosynthesis (0.0 to 0.329 exact match)."


## Fig 22: Dataset Size Power Law with Task-Specific Exponents

- **Label**: fig22_scaling_law
- **Scientific purpose**: Fit power-law or log-linear scaling curves per task, revealing which tasks benefit most from additional data and where diminishing returns set in.
- **Variables**: 4 dataset sizes (10K, 25K, 50K, 100K) x 5 tasks; log-log fit.
- **Plot type**: Log-log scatter with fitted power-law lines per task. Extrapolation to 250K shown as dashed.
- **Statistical method**: OLS on log(size) vs. log(1-accuracy) to estimate power-law exponent; R-squared per task.
- **Placement**: Main paper or supplement depending on fit quality.
- **Expected interpretation**: Canon and Fragment have steepest slopes (most data-hungry). FG saturates earliest. Chain length intermediate.
- **Limitations**: Only 4 data points per fit; 250K result missing prevents validation of extrapolation.
- **Caption**: "Scaling behavior per task. Log-log plot of error rate (1 - accuracy) vs. training set size. Lines: fitted power laws. Steeper slopes indicate greater data dependence. Canonicalization and fragment assembly show the steepest improvement with data, while functional group identification saturates early."
