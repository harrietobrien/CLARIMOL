from __future__ import annotations
import random
from rdkit import Chem
from clarimol.data.parsing import Parsing
from clarimol.data.sample import Sample


class MaxAtomDegree(Parsing):
    """Max Atom Degree: report the maximum heavy-atom degree in the molecule.

    This is a scalar simplification of the atom_degree task (which outputs
    the full sorted degree sequence). Comparing performance between the two
    isolates whether the original atom_degree failure (0.6% accuracy) was
    caused by the output format (variable-length list) rather than the
    underlying reasoning difficulty.
    """
    def __init__(self):
        super().__init__()
        self.name = "max_atom_degree"

    def generate(self, smiles: str, mol: Chem.Mol, rng: random.Random) -> list[Sample]:
        degrees = [atom.GetDegree() for atom in mol.GetAtoms()]
        if not degrees:
            return []

        max_deg = max(degrees)

        return [
            Sample(
                smiles=smiles,
                task=self.name,
                question=(
                    "What is the maximum heavy-atom degree (number of heavy-atom "
                    "neighbors) of any atom in the molecule represented by this "
                    "SMILES? Answer with an integer only."
                ),
                answer=str(max_deg),
                difficulty=self.difficulty_key(mol, smiles),
                metadata={"max_degree": max_deg, "n_atoms": mol.GetNumHeavyAtoms()},
            )
        ]

    def difficulty_key(self, mol: Chem.Mol, smiles: str) -> float:
        """Higher max degree = harder (rarer connectivity patterns)."""
        degrees = [atom.GetDegree() for atom in mol.GetAtoms()]
        return float(max(degrees)) if degrees else 0.0
