from __future__ import annotations
import random
from rdkit import Chem
from rdkit.Chem import Lipinski
from clarimol.data.parsing import Parsing
from clarimol.data.sample import Sample


class RotatableBonds(Parsing):
    """Rotatable Bonds: count the number of rotatable bonds in the molecule."""
    def __init__(self):
        super().__init__()
        self.name = "rotatable_bonds"

    def generate(self, smiles: str, mol: Chem.Mol, rng: random.Random) -> list[Sample]:
        count = Lipinski.NumRotatableBonds(mol)
        return [
            Sample(
                smiles=smiles,
                task=self.name,
                question=(
                    "How many rotatable bonds are in the molecule represented "
                    "by this SMILES? Answer with an integer only."
                ),
                answer=str(count),
                difficulty=self.difficulty_key(mol, smiles),
                metadata={"rotatable_bonds": count},
            )
        ]

    def difficulty_key(self, mol: Chem.Mol, smiles: str) -> float:
        """Larger molecules have more bonds to reason about."""
        return float(mol.GetNumHeavyAtoms())
