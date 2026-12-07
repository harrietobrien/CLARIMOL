"""Recreate SMILES Parsing Tasks overview figure with molecule drawings."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from io import BytesIO
from PIL import Image

from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D

from style import apply_style, DOUBLE_COL, TASK_COLOR_MAP


def mol_to_array(smiles, size=(400, 300)):
    """Render molecule to numpy array with transparent background."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.ones((size[1], size[0], 3), dtype=np.uint8) * 255

    drawer = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    opts = drawer.drawOptions()
    opts.backgroundColour = (1, 1, 1, 1)
    opts.bondLineWidth = 2.5
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    png = drawer.GetDrawingText()
    img = Image.open(BytesIO(png))
    return np.array(img)


def main():
    apply_style()

    tasks = [
        {
            "title": "Functional Group\n(FG)",
            "color": TASK_COLOR_MAP["functional_group"],
            "smiles": "CC(=O)Oc1ccccc1C(=O)O",
            "q": "Q: Does aspirin contain\na hydroxyl (-OH)?",
            "a": "A: Yes",
        },
        {
            "title": "Ring Counting\n(RC)",
            "color": TASK_COLOR_MAP["ring_counting"],
            "smiles": "c1ccc2c(c1)-c1ccc3ccccc3c1-2",
            "q": "Q: How many\n6-membered rings?",
            "a": "A: 3",
        },
        {
            "title": "Chain Length\n(CL)",
            "color": TASK_COLOR_MAP["chain_length"],
            "smiles": "CCCCCC(O)CC",
            "q": "Q: Longest acyclic\ncarbon chain?",
            "a": "A: 6",
        },
        {
            "title": "Canonicalization\n(CA)",
            "color": TASK_COLOR_MAP["canonicalization"],
            "smiles": "OC(c1ccccc1)C",
            "q": "Q: Canonicalize this\nSMILES: c1cc(ccc1)C(O)C",
            "a": "A: CC(O)c1ccccc1",
        },
        {
            "title": "Fragment Assembly\n(FA)",
            "color": TASK_COLOR_MAP["fragment_assembly"],
            "smiles": "c1ccc(cc1)C(=O)O",
            "q": "Q: Assemble fragments:\n[4*]c1ccccc1 + [4*]C(=O)O",
            "a": "A: OC(=O)c1ccccc1",
        },
    ]

    diversity = [
        {"label": "Drug-like\n(Ibuprofen)", "smiles": "CC(C)Cc1ccc(cc1)C(C)C(=O)O"},
        {"label": "Multi-ring\n(Steroid core)", "smiles": "C1CCC2(CCCCC2)C2CCCCC12"},
        {"label": "Heterocyclic\n(Pyrimidine)", "smiles": "c1ccnc(n1)N"},
        {"label": "Branched\n(Vitamin E frag)", "smiles": "CC(C)CCCC(C)CCCC(C)C"},
        {"label": "Aromatic amine\n(Aniline deriv)", "smiles": "Nc1ccc(cc1)N(C)C"},
        {"label": "Macrocycle\n(Crown-like)", "smiles": "C1COCCOCCOCCOCC1"},
    ]

    fig = plt.figure(figsize=(DOUBLE_COL * 1.45, 5.8))

    # Overall layout: title, tasks, divider+subtitle, diversity
    outer = fig.add_gridspec(4, 1, height_ratios=[0.15, 1.5, 0.3, 1.3],
                              hspace=0.01, top=0.99, bottom=0.01,
                              left=0.01, right=0.99)

    # Title
    fig.text(0.5, 0.995, "SMILES Parsing Tasks: What the Model Learns",
             ha="center", va="top", fontsize=14, fontweight="bold")

    # Task panels
    gs_tasks = outer[1].subgridspec(3, 5, hspace=0.01, wspace=0.1,
                                     height_ratios=[0.2, 1.5, 0.6])

    for i, task in enumerate(tasks):
        # Task title
        ax_title = fig.add_subplot(gs_tasks[0, i])
        ax_title.axis("off")
        ax_title.text(0.5, 0.05, task["title"], transform=ax_title.transAxes,
                      ha="center", va="center", fontsize=11, fontweight="bold",
                      color=task["color"])

        # Molecule image
        ax_mol = fig.add_subplot(gs_tasks[1, i])
        img = mol_to_array(task["smiles"], size=(400, 300))
        ax_mol.imshow(img)
        ax_mol.axis("off")

        # Q&A text
        ax_qa = fig.add_subplot(gs_tasks[2, i])
        ax_qa.axis("off")
        ax_qa.text(0.5, 0.88, task["q"], transform=ax_qa.transAxes,
                   ha="center", va="top", fontsize=9, color="#333333",
                   family="monospace" if "SMILES" in task["q"] else "sans-serif")
        ax_qa.text(0.5, 0.12, task["a"], transform=ax_qa.transAxes,
                   ha="center", va="bottom", fontsize=10, fontweight="bold",
                   color=task["color"], family="monospace")

    # Divider section
    fig.text(0.5, 0.47, "Structural Diversity in Training Data (ZINC250K Examples)",
             ha="center", va="center", fontsize=13, fontweight="bold")
    fig.text(0.5, 0.41,
             "The model must learn to parse SMILES across diverse molecular architectures: "
             "rings, chains, branches, heteroatoms, and macrocycles",
             ha="center", va="center", fontsize=11, color="black", style="italic")

    # Diversity panels — single row, titles above each molecule
    gs_div = outer[3].subgridspec(1, 6, wspace=0.1)

    for i, mol_info in enumerate(diversity):
        ax_mol = fig.add_subplot(gs_div[0, i])
        img = mol_to_array(mol_info["smiles"], size=(300, 250))
        ax_mol.imshow(img)
        ax_mol.axis("off")
        ax_mol.set_title(mol_info["label"], fontsize=9, fontweight="bold", pad=2)

    plt.savefig("figures/fig0_task_examples.png", dpi=600, bbox_inches="tight", pad_inches=0.05)
    plt.savefig("figures/fig0_task_examples.svg", bbox_inches="tight", pad_inches=0.05)
    plt.close()
    print("Saved figures/fig0_task_examples.png")


if __name__ == "__main__":
    main()
