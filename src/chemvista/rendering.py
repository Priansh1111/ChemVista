"""Draw molecules as SVG, optionally shaded by per-atom attribution.

SVG rather than PNG: it stays sharp at any zoom, embeds directly in a page, and
needs no raster backend.
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D

from chemvista.attribution import AtomAttribution
from chemvista.features import mol_from_smiles

RDLogger.DisableLog("rdApp.*")

# Diverging red/blue. Chosen over red/green so it survives the common forms of
# colour blindness: red means the fragment raises the prediction, blue lowers it.
RAISES = (0.84, 0.19, 0.19)
LOWERS = (0.16, 0.38, 0.78)


def _blend(colour: tuple[float, float, float], strength: float) -> tuple[float, float, float]:
    """Mix a colour toward white; strength 0 is white, 1 is full colour."""
    s = float(np.clip(strength, 0.0, 1.0))
    return tuple(1.0 - s * (1.0 - c) for c in colour)


def molecule_svg(
    smiles: str,
    width: int = 420,
    height: int = 320,
    legend: str = "",
) -> str | None:
    """Plain 2D depiction. None if the molecule will not parse."""
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    drawer.drawOptions().addStereoAnnotation = True
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol, legend=legend)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def attribution_svg(
    attr: AtomAttribution,
    width: int = 420,
    height: int = 320,
    legend: str = "",
    min_relative_strength: float = 0.12,
) -> str:
    """Depiction with atoms shaded by how much the prediction leans on them.

    Shading is scaled to the molecule's own strongest atom, so the picture always
    uses its full colour range. That makes colours comparable *within* a molecule
    but not *between* molecules -- read the numbers for cross-molecule comparison.
    Atoms below `min_relative_strength` of the peak are left uncoloured so the
    eye is not drawn to noise.
    """
    mol = attr.mol
    peak = attr.max_magnitude
    highlight_atoms: list[int] = []
    colours: dict[int, tuple[float, float, float]] = {}

    if peak > 0:
        for idx in range(attr.n_atoms):
            score = float(attr.atom_scores[idx])
            relative = abs(score) / peak
            if relative < min_relative_strength:
                continue
            highlight_atoms.append(idx)
            colours[idx] = _blend(RAISES if score > 0 else LOWERS, relative)

    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    drawer.drawOptions().addStereoAnnotation = True
    drawer.drawOptions().fillHighlights = True
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        legend=legend,
        highlightAtoms=highlight_atoms,
        highlightAtomColors=colours,
    )
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def grid_svg(
    smiles_list: list[str],
    legends: list[str] | None = None,
    mols_per_row: int = 4,
    sub_image_size: tuple[int, int] = (200, 160),
) -> str | None:
    """A grid of depictions, for nearest-neighbour panels."""
    mols, kept_legends = [], []
    for i, smi in enumerate(smiles_list):
        mol = mol_from_smiles(smi)
        if mol is None:
            continue
        mols.append(mol)
        kept_legends.append(legends[i] if legends and i < len(legends) else "")
    if not mols:
        return None
    return Draw.MolsToGridImage(
        mols,
        molsPerRow=mols_per_row,
        subImgSize=sub_image_size,
        legends=kept_legends,
        useSVG=True,
    )
