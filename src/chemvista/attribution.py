"""Which part of the molecule drove the prediction.

Method
------
Fingerprint-bit ablation, the approach behind RDKit's similarity maps. Each atom
sets a known set of Morgan bits (RDKit reports the mapping). To score an atom,
switch off the bits it sets, re-predict, and take the difference from the
unmodified prediction. A positive score means the model's output falls when that
atom's environment is removed, i.e. the atom was pushing the prediction up.

Honest limits of this
---------------------
Bits are shared: one bit can be set by several atoms, and ablating an atom also
removes evidence its neighbours contributed. Per-atom scores therefore do **not**
sum to the prediction, and this is not an exact decomposition the way Shapley
values are. It is a local sensitivity measure -- "what does the model lean on
here" -- and should be read as a pointer for a chemist's eye, not as a
quantitative credit assignment.

Only the 2,048 fingerprint columns are ablated. The nine physicochemical
descriptors are global properties of the whole molecule with no single atom to
attribute them to, so they are held fixed; attribution explains the structural
part of the prediction only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from chemvista.features import mol_from_smiles, physchem_block

RDLogger.DisableLog("rdApp.*")


@dataclass
class AtomAttribution:
    smiles: str
    mol: Chem.Mol
    base_prediction: float
    atom_scores: np.ndarray  # signed, one per atom
    n_atoms: int

    @property
    def max_magnitude(self) -> float:
        if self.n_atoms == 0:
            return 0.0
        return float(np.max(np.abs(self.atom_scores)))

    def top_atoms(self, k: int = 5) -> list[tuple[int, float]]:
        """The k atoms the prediction leans on most, strongest first."""
        order = np.argsort(-np.abs(self.atom_scores))[:k]
        return [(int(i), float(self.atom_scores[i])) for i in order]


def atom_to_bits(
    mol: Chem.Mol, radius: int = 2, n_bits: int = 2048
) -> list[list[int]]:
    """For each atom, the fingerprint bits its environment switches on."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    output = rdFingerprintGenerator.AdditionalOutput()
    output.AllocateAtomToBits()
    gen.GetFingerprint(mol, additionalOutput=output)
    return [list(bits) for bits in output.GetAtomToBits()]


def _predict_rows(estimator, X: np.ndarray, kind: str) -> np.ndarray:
    if kind == "regression":
        return np.asarray(estimator.predict(X), dtype=np.float64)
    return np.asarray(estimator.predict_proba(X)[:, 1], dtype=np.float64)


def attribute(
    model,
    smiles: str,
    morgan_radius: int = 2,
    morgan_bits: int = 2048,
) -> AtomAttribution | None:
    """Per-atom sensitivity scores for one molecule under one PropertyModel.

    Returns None when the molecule will not parse. Costs one batched prediction
    over n_atoms + 1 rows, so it is cheap enough to run interactively.
    """
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None

    n_atoms = mol.GetNumAtoms()
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=morgan_radius, fpSize=morgan_bits
    )
    from rdkit import DataStructs

    fp = gen.GetFingerprint(mol)
    fp_arr = np.zeros((morgan_bits,), dtype=np.float64)
    DataStructs.ConvertToNumpyArray(fp, fp_arr)
    phys = physchem_block(mol)
    base_row = np.concatenate([fp_arr, phys])

    # Row 0 is the unmodified molecule; rows 1..n_atoms each ablate one atom.
    rows = np.repeat(base_row[None, :], n_atoms + 1, axis=0)
    bits_per_atom = atom_to_bits(mol, morgan_radius, morgan_bits)
    for atom_idx, bits in enumerate(bits_per_atom):
        for bit in bits:
            rows[atom_idx + 1, bit] = 0.0

    preds = _predict_rows(model.sklearn_estimator, rows, model.kind)
    base = float(preds[0])
    # Prediction drop when the atom is removed = how much it was pushing upward.
    scores = base - preds[1:]

    return AtomAttribution(
        smiles=smiles,
        mol=mol,
        base_prediction=base,
        atom_scores=scores,
        n_atoms=n_atoms,
    )


def fragment_summary(attr: AtomAttribution, k: int = 5) -> list[dict]:
    """Readable description of the atoms that mattered most."""
    rows = []
    for atom_idx, score in attr.top_atoms(k):
        atom = attr.mol.GetAtomWithIdx(atom_idx)
        neighbours = sorted(n.GetSymbol() for n in atom.GetNeighbors())
        rows.append(
            {
                "atom_index": atom_idx,
                "element": atom.GetSymbol(),
                "aromatic": atom.GetIsAromatic(),
                "in_ring": atom.IsInRing(),
                "bonded_to": "".join(neighbours),
                "score": score,
                "direction": "raises" if score > 0 else "lowers",
            }
        )
    return rows
