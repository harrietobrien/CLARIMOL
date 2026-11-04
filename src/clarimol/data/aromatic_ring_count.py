from __future__ import annotations
import random
from rdkit import Chem
from rdkit.Chem import Lipinski
from rdkit.Chem.rdMolDescriptors import CalcNumRings
from clarimol.data.parsing import Parsing
from clarimol.data.sample import Sample


class AromaticRingCount(Parsing):
    """Aromatic Ring Count: count the number of aromatic rings in the molecule."""
    def __init__(self):
        super().__init__()
        self.name = "aromatic_ring_count"

    def generate(self, smiles: str, mol: Chem.Mol, rng: random.Random) -> list[Sample]:
        count = Lipinski.NumAromaticRings(mol)
        return [
            Sample(
                smiles=smiles,
                task=self.name,
                question=(
                    "How many aromatic rings are in the molecule represented "
                    "by this SMILES? Answer with an integer only."
                ),
                answer=str(count),
                difficulty=self.difficulty_key(mol, smiles),
                metadata={"aromatic_rings": count},
            )
        ]

    def difficulty_key(self, mol: Chem.Mol, smiles: str) -> float:
        """Total ring count (aromatic + non-aromatic) = harder to distinguish."""
        return float(CalcNumRings(mol))
