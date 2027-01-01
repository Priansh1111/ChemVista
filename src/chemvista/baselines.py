"""Rule-based drug-likeness baselines (Lipinski, QED-style scores)."""

from __future__ import annotations

from dataclasses import dataclass

from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, QED, rdMolDescriptors


@dataclass
class LipinskiReport:
    violations: int
    mw_ok: bool
    logp_ok: bool
    hbd_ok: bool
    hba_ok: bool
    passes: bool


def lipinski_violations(mol: Chem.Mol) -> LipinskiReport:
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    v = 0
    mw_ok = mw <= 500
    logp_ok = logp <= 5
    hbd_ok = hbd <= 5
    hba_ok = hba <= 10
    if not mw_ok:
        v += 1
    if not logp_ok:
        v += 1
    if not hbd_ok:
        v += 1
    if not hba_ok:
        v += 1
    return LipinskiReport(
        violations=v,
        mw_ok=mw_ok,
        logp_ok=logp_ok,
        hbd_ok=hbd_ok,
        hba_ok=hba_ok,
        passes=v == 0,
    )


def veber_rules_ok(mol: Chem.Mol, rot_max: int = 10, tpsa_max: float = 140.0) -> bool:
    rot = Lipinski.NumRotatableBonds(mol)
    tpsa = rdMolDescriptors.CalcTPSA(mol)
    return rot <= rot_max and tpsa <= tpsa_max


def drug_likeness_score(smiles: str) -> dict:
    """
    Baseline scalar features for comparison with ML outputs.
    Returns QED [0,1], Lipinski pass flag, Veber pass, violation count.
    """
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return {"valid": False}
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return {"valid": False}
    lip = lipinski_violations(m)
    qed = QED.qed(m)
    return {
        "valid": True,
        "qed": float(qed),
        "lipinski_pass": lip.passes,
        "lipinski_violations": lip.violations,
        "veber_pass": veber_rules_ok(m),
        "mw": float(Descriptors.MolWt(m)),
        "logp": float(Descriptors.MolLogP(m)),
    }


def baseline_toxicity_hint(smiles: str) -> float:
    """
    Very rough structural-alert score in [0, 1] (higher = more alert patterns).
    Not a substitute for assays; used only as a rule baseline vs ML.
    """
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return 0.5
    # RDKit SMARTS examples: nitro, epoxide, azide-like patterns (simplified)
    patterns = [
        "[N+](=O)[O-]",  # nitro
        "C1OC1",  # epoxide (simple)
        "[N-]=[N+]=[N-]",  # azide
    ]
    hits = 0
    for smarts in patterns:
        p = Chem.MolFromSmarts(smarts)
        if p and m.HasSubstructMatch(p):
            hits += 1
    return min(1.0, hits / 3.0)


def baseline_solubility_proxy(smiles: str) -> float:
    """ESOL-like estimate using RDKit descriptors (rough log mol/L scale)."""
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return 0.0
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return 0.0
    logp = Descriptors.MolLogP(m)
    mw = Descriptors.MolWt(m)
    rot = Lipinski.NumRotatableBonds(m)
    ap = rdMolDescriptors.CalcNumAromaticRings(m)
    # Linear blend loosely inspired by ESOL coefficients
    est = 0.5 - 0.65 * logp - 0.0062 * mw - 0.74 * rot + 0.16 * ap
    return float(est)
