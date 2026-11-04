from __future__ import annotations
import random
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from clarimol.data.parsing import Parsing
from clarimol.data.sample import Sample


class MolecularFormula(Parsing):
    """Molecular Formula: produce the molecular formula from SMILES.

    The key boundary task. Counting heavy atoms is straightforward from
    the SMILES string, but counting implicit hydrogens requires the model
    to reason about valence rules that are not encoded in the notation.
    """
    def __init__(self):
        super().__init__()
        self.name = "molecular_formula"

    def generate(self, smiles: str, mol: Chem.Mol, rng: random.Random) -> list[Sample]:
        formula = rdMolDescriptors.CalcMolFormula(mol)
        if not formula:
            return []

        # Count distinct elements for difficulty scoring
        n_elements = self._count_distinct_elements(mol)

        return [
            Sample(
                smiles=smiles,
                task=self.name,
                question=(
                    "What is the molecular formula of the molecule represented "
                    "by this SMILES? Answer with the formula only (e.g., C6H12O6)."
                ),
                answer=formula,
                difficulty=self.difficulty_key(mol, smiles),
                metadata={"formula": formula, "n_elements": n_elements},
            )
        ]

    @staticmethod
    def _count_distinct_elements(mol: Chem.Mol) -> int:
        """Count distinct element types including hydrogen if present."""
        elements = set()
        for atom in mol.GetAtoms():
            elements.add(atom.GetAtomicNum())
            if atom.GetTotalNumHs() > 0:
                elements.add(1)
        return len(elements)

    def difficulty_key(self, mol: Chem.Mol, smiles: str) -> float:
        """More distinct elements = harder to enumerate and count correctly."""
        return float(self._count_distinct_elements(mol))
