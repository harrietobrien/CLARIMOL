from __future__ import annotations
import random
from rdkit import Chem
from rdkit.Chem import Lipinski
from clarimol.data.parsing import Parsing
from clarimol.data.sample import Sample


class HBondDonors(Parsing):
    """Hydrogen Bond Donors: count the number of H-bond donors in the molecule."""
    def __init__(self):
        super().__init__()
        self.name = "hbond_donors"

    def generate(self, smiles: str, mol: Chem.Mol, rng: random.Random) -> list[Sample]:
        count = Lipinski.NumHDonors(mol)
        return [
            Sample(
                smiles=smiles,
                task=self.name,
                question=(
                    "How many hydrogen bond donors are in the molecule represented "
                    "by this SMILES? Answer with an integer only."
                ),
                answer=str(count),
                difficulty=self.difficulty_key(mol, smiles),
                metadata={"hbond_donors": count},
            )
        ]

    def difficulty_key(self, mol: Chem.Mol, smiles: str) -> float:
        """More N/O atoms = more potential donors to reason about."""
        return float(
            sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() in (7, 8))
        )
