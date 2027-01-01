"""Molecular featurization: Morgan fingerprints + physicochemical descriptors.

A note on what was removed
--------------------------
An earlier version concatenated a 32-dim "SMILES text modality" built by seeding
a random generator with a hash of the whole SMILES string and then walking the
characters. The bucket each character landed in came from the RNG stream rather
than from the character, so the block was a deterministic pseudo-random vector
keyed to the exact string: change one atom and the entire vector changed, with no
correlation to the original. It carried no similarity structure, so it could not
generalise -- 32 columns of noise that also encoded a near-unique identifier for
each training row. It is gone. A real text modality means a chemistry tokenizer
or a pretrained embedding (ChemBERTa), not a hash.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

N_PHYSCHEM = 9


@lru_cache(maxsize=16)
def _morgan_generator(radius: int, fp_size: int):
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_size)


def mol_from_smiles(smiles: str) -> Chem.Mol | None:
    """Parse and sanitize, returning None for anything RDKit rejects."""
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    return m


def morgan_fingerprint(
    mol: Chem.Mol, radius: int = 2, n_bits: int = 2048
) -> np.ndarray:
    """ECFP-style circular fingerprint as a dense float array."""
    gen = _morgan_generator(radius, n_bits)
    fp = gen.GetFingerprint(mol)
    arr = np.zeros((n_bits,), dtype=np.float64)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def physchem_block(mol: Chem.Mol) -> np.ndarray:
    """Nine interpretable, roughly unit-scaled physicochemical descriptors."""
    return np.array(
        [
            np.log1p(Descriptors.MolWt(mol)) / 10.0,
            Descriptors.MolLogP(mol) / 5.0,
            rdMolDescriptors.CalcTPSA(mol) / 200.0,
            Lipinski.NumHDonors(mol) / 10.0,
            Lipinski.NumHAcceptors(mol) / 10.0,
            Lipinski.NumRotatableBonds(mol) / 15.0,
            Lipinski.RingCount(mol) / 8.0,
            Lipinski.NumAromaticRings(mol) / 6.0,
            rdMolDescriptors.CalcFractionCSP3(mol),
        ],
        dtype=np.float64,
    )


def featurize_smiles(
    smiles: str,
    morgan_radius: int = 2,
    morgan_bits: int = 2048,
) -> np.ndarray | None:
    """Feature vector for one molecule, or None if it will not parse."""
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    return np.concatenate(
        [
            morgan_fingerprint(mol, morgan_radius, morgan_bits),
            physchem_block(mol),
        ],
        axis=0,
    )


def featurize_batch(
    smiles_list: Iterable[str],
    **kwargs,
) -> tuple[np.ndarray, list[int]]:
    """Returns X (n_valid, n_features) and the indices of rows that featurized.

    Invalid molecules are dropped rather than imputed; callers align their labels
    using the returned index list.
    """
    rows: list[np.ndarray] = []
    valid_idx: list[int] = []
    for i, s in enumerate(smiles_list):
        v = featurize_smiles(s, **kwargs)
        if v is not None:
            rows.append(v)
            valid_idx.append(i)
    if not rows:
        return np.zeros((0, 0), dtype=np.float64), []
    return np.vstack(rows), valid_idx


def n_features(morgan_bits: int = 2048) -> int:
    return morgan_bits + N_PHYSCHEM


def feature_names(morgan_bits: int = 2048) -> list[str]:
    """Column names, so a prediction can be traced back to what drove it."""
    return [f"morgan_{i}" for i in range(morgan_bits)] + [
        "mw_log_scaled",
        "logp_scaled",
        "tpsa_scaled",
        "h_donors_scaled",
        "h_acceptors_scaled",
        "rotatable_bonds_scaled",
        "ring_count_scaled",
        "aromatic_rings_scaled",
        "fraction_csp3",
    ]
