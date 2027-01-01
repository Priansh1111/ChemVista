"""Scaffold-aware data splitting.

Why this module exists
----------------------
Random cross-validation leaks on molecular datasets. Real collections contain
*analog series*: families of near-identical molecules differing by a single
substituent. A random split drops close cousins of every test molecule into the
training set, so the model scores well by recognising near-copies rather than by
learning structure-property relationships. Published numbers on these benchmarks
use scaffold splits for exactly this reason.

Grouping by Bemis-Murcko scaffold and keeping each scaffold wholly on one side of
the split gives an estimate of what the model does on genuinely unfamiliar
chemistry, which is the only number that predicts real-world use.

Expect scores to *drop* when switching from random to scaffold. That is the
point: the lower number was always the true one.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
)

RDLogger.DisableLog("rdApp.*")

SplitKind = str  # "scaffold" | "random"


def scaffold_key(smiles: str, include_chirality: bool = False) -> str:
    """Group key for one molecule.

    Normally the Bemis-Murcko scaffold: the ring systems plus the linkers joining
    them, with side chains stripped. Molecules sharing a scaffold are analogs and
    must never straddle a split.

    Acyclic molecules (alkanes, simple alcohols, short acids -- a real slice of
    ESOL) have an *empty* Murcko scaffold. Lumping them all under one key would
    build a single giant group that unbalances every fold; giving each its own
    key would scatter genuine analogs across the split. As a middle course they
    fall back to their generic skeleton -- every atom made carbon, every bond made
    single -- which groups molecules of the same shape regardless of heteroatoms.

    Returns an empty string only when the molecule cannot be parsed at all; such
    rows get a unique group so they never silently merge.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""

    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    except Exception:
        return ""

    if scaffold is not None and scaffold.GetNumAtoms() > 0:
        try:
            return Chem.MolToSmiles(scaffold, isomericSmiles=include_chirality)
        except Exception:
            return ""

    # Acyclic: fall back to the generic skeleton.
    try:
        generic = MurckoScaffold.MakeScaffoldGeneric(mol)
        return "acyclic:" + Chem.MolToSmiles(generic, isomericSmiles=False)
    except Exception:
        return ""


def scaffold_groups(
    smiles_list: list[str], include_chirality: bool = False
) -> np.ndarray:
    """Integer group id per molecule; molecules sharing a scaffold share an id.

    Unparseable molecules (empty key) each get their own id rather than being
    merged into a single bucket.
    """
    keys = [scaffold_key(s, include_chirality=include_chirality) for s in smiles_list]
    lookup: dict[str, int] = {}
    groups = np.empty(len(keys), dtype=np.int64)
    next_id = 0
    for i, k in enumerate(keys):
        if k == "":
            groups[i] = next_id
            next_id += 1
            continue
        if k not in lookup:
            lookup[k] = next_id
            next_id += 1
        groups[i] = lookup[k]
    return groups


def scaffold_stats(smiles_list: list[str]) -> dict:
    """Describe the scaffold structure of a dataset, for the metrics report."""
    groups = scaffold_groups(smiles_list)
    sizes = Counter(groups.tolist())
    counts = np.array(sorted(sizes.values(), reverse=True), dtype=np.int64)
    n = len(smiles_list)
    return {
        "n_molecules": int(n),
        "n_scaffolds": int(len(sizes)),
        "singleton_scaffolds": int((counts == 1).sum()),
        "largest_scaffold_size": int(counts[0]) if len(counts) else 0,
        # How concentrated the data is. A high share here is exactly the analog
        # redundancy that makes a random split flattering.
        "top_10_scaffold_share": float(counts[:10].sum() / n) if n else 0.0,
    }


def make_splitter(
    kind: SplitKind,
    n_splits: int,
    stratified: bool,
    random_state: int = 42,
):
    """Build a cross-validation splitter.

    Scaffold splits use sklearn's group-aware splitters with scaffold ids as the
    groups, so whole analog families move together. For classification,
    StratifiedGroupKFold additionally balances the positive rate across folds --
    necessary here, because at a 3.5% hit rate a naive grouped split can hand a
    fold zero positives and make its ROC-AUC undefined.
    """
    if kind == "scaffold":
        if stratified:
            return StratifiedGroupKFold(
                n_splits=n_splits, shuffle=True, random_state=random_state
            )
        # GroupKFold balances fold sizes and is deterministic; it takes no seed.
        return GroupKFold(n_splits=n_splits)
    if kind == "random":
        if stratified:
            return StratifiedKFold(
                n_splits=n_splits, shuffle=True, random_state=random_state
            )
        return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    raise ValueError(f"Unknown split kind {kind!r}; expected 'scaffold' or 'random'.")


def split_groups(kind: SplitKind, smiles_list: list[str]) -> np.ndarray | None:
    """Groups to hand the splitter: scaffold ids, or None for a random split."""
    if kind == "scaffold":
        return scaffold_groups(smiles_list)
    return None


def scaffold_train_test_split(
    smiles_list: list[str],
    test_fraction: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Single deterministic scaffold split, largest scaffolds to train first.

    This is the classic MoleculeNet arrangement: sort scaffold groups by size
    descending and fill training until it is full, so the common chemistry is
    learned and the rare tail is what gets tested.
    """
    groups = scaffold_groups(smiles_list)
    n = len(smiles_list)
    n_test_target = int(round(n * test_fraction))

    by_group: dict[int, list[int]] = {}
    for idx, g in enumerate(groups.tolist()):
        by_group.setdefault(g, []).append(idx)

    # Largest first, ties broken deterministically by group id.
    ordered = sorted(by_group.values(), key=lambda idxs: (-len(idxs), idxs[0]))

    # Fill training with the common chemistry; the rare tail becomes the test set.
    n_train_target = n - n_test_target
    train_idx: list[int] = []
    test_idx: list[int] = []
    for idxs in ordered:
        if len(train_idx) + len(idxs) <= n_train_target:
            train_idx.extend(idxs)
        else:
            test_idx.extend(idxs)

    return np.array(sorted(train_idx)), np.array(sorted(test_idx))
