#!/usr/bin/env python3
"""
Prepare boundary-probing task data from ZINC250K.

Generates 50K samples per task (matching the existing task pipeline)
with middle-difficulty pruning and easy-hard curriculum ordering.

Tasks:
    molecular_formula   — molecular formula from SMILES (boundary: implicit H)
    rotatable_bonds     — count rotatable bonds
    hbond_donors        — count hydrogen bond donors
    max_atom_degree     — maximum heavy-atom degree (scalar control for atom_degree)
    aromatic_ring_count — count aromatic rings

Usage:
    python scripts/prepare_boundary_tasks.py
    python scripts/prepare_boundary_tasks.py --max-molecules 1000  # dev run
    python scripts/prepare_boundary_tasks.py --output-dir data/boundary_tasks_dev --keep-n 1000
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import signal
import sys
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.logger().setLevel(RDLogger.ERROR)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

BOUNDARY_TASKS = [
    "molecular_formula",
    "rotatable_bonds",
    "hbond_donors",
    "max_atom_degree",
    "aromatic_ring_count",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare boundary-probing task data from ZINC250K"
    )
    parser.add_argument(
        "--output-dir",
        default="data/boundary_tasks",
        help="Output directory (default: data/boundary_tasks)",
    )
    parser.add_argument(
        "--keep-n",
        type=int,
        default=50_000,
        help="Samples to keep per task after pruning (default: 50000)",
    )
    parser.add_argument(
        "--subsample",
        default="middle",
        choices=["middle", "top", "bottom", "random"],
        help="Difficulty subsampling strategy (default: middle)",
    )
    parser.add_argument(
        "--trim-fraction",
        type=float,
        default=0.15,
        help="Fraction trimmed from each difficulty tail (default: 0.15)",
    )
    parser.add_argument(
        "--curriculum-order",
        default="easy-hard",
        choices=["easy-hard", "hard-easy", "random", "none"],
        help="Curriculum ordering strategy (default: easy-hard)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--max-molecules",
        type=int,
        default=None,
        help="Cap on molecules to process (for dev runs)",
    )
    parser.add_argument(
        "--split",
        default="train",
        help="ZINC250K split (default: train)",
    )
    args = parser.parse_args()

    # Lazy imports to keep CLI responsive
    from clarimol.data.dataset import load_zinc250k
    from clarimol.data.pruning import PruningConfig, prune_and_sort
    from clarimol.data.tasks import get_task
    from clarimol.data.sample import Sample

    logger.info("Loading ZINC250K (split=%s)", args.split)
    smiles_list = load_zinc250k(args.split)
    logger.info("Loaded %d molecules", len(smiles_list))

    if args.max_molecules is not None:
        smiles_list = smiles_list[: args.max_molecules]
        logger.info("Capped to %d molecules (--max-molecules)", len(smiles_list))

    tasks = [get_task(name) for name in BOUNDARY_TASKS]
    rng = random.Random(args.seed)

    # Collect raw samples per task
    raw: dict[str, list[Sample]] = {t.name: [] for t in tasks}
    n_total = len(smiles_list)
    mol_timeout = 30
    skipped = 0

    def _timeout_handler(signum, frame):
        raise TimeoutError

    for i, smi in enumerate(smiles_list):
        if (i + 1) % 10_000 == 0:
            logger.info(
                "Processing molecule %d / %d (skipped %d timeouts)",
                i + 1, n_total, skipped,
            )
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        try:
            signal.alarm(mol_timeout)
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                signal.alarm(0)
                continue
            for task in tasks:
                try:
                    for sample in task.generate(smi, mol, rng):
                        raw[sample.task].append(sample)
                except Exception as e:
                    logger.debug("Task %s failed on %s: %s", task.name, smi, e)
            signal.alarm(0)
        except TimeoutError:
            skipped += 1
            logger.debug("Timeout on molecule %d: %s", i, smi[:80])
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

    if skipped:
        logger.info("Skipped %d molecules due to timeout (%ds limit)", skipped, mol_timeout)

    logger.info(
        "Raw samples per task: %s",
        {k: len(v) for k, v in raw.items()},
    )

    # Prune and sort
    pruning = PruningConfig(
        keep_n=args.keep_n,
        subsample=args.subsample,
        trim_fraction=args.trim_fraction,
        curriculum_order=args.curriculum_order,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for task_name, samples in raw.items():
        pruned = prune_and_sort(samples, pruning, seed=args.seed)
        logger.info(
            "Task %s: %d raw -> %d after pruning",
            task_name, len(samples), len(pruned),
        )
        records = [
            {
                "smiles": s.smiles,
                "task": s.task,
                "question": s.question,
                "answer": s.answer,
                "difficulty": s.difficulty,
                "metadata": s.metadata,
            }
            for s in pruned
        ]
        path = out_dir / f"{task_name}.json"
        with open(path, "w") as f:
            json.dump(records, f, indent=2)
        logger.info("Saved %d samples to %s", len(records), path)

    # Summary
    total = 0
    print()
    print(f"{'Task':<25s} {'Raw':>8s} {'Pruned':>8s}")
    print("-" * 45)
    for task_name in BOUNDARY_TASKS:
        n_raw = len(raw[task_name])
        path = out_dir / f"{task_name}.json"
        with open(path) as f:
            n_pruned = len(json.load(f))
        total += n_pruned
        print(f"{task_name:<25s} {n_raw:>8d} {n_pruned:>8d}")
    print("-" * 45)
    print(f"{'TOTAL':<25s} {'':>8s} {total:>8d}")
    print(f"\nOutput directory: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
