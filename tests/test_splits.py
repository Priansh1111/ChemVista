"""The split must not leak. These tests are the guardrail for that claim."""

from __future__ import annotations

import numpy as np
import pytest

from chemvista.splits import (
    make_splitter,
    scaffold_groups,
    scaffold_key,
    scaffold_stats,
    scaffold_train_test_split,
    split_groups,
)

# Four benzamide analogs (same scaffold, different substituents) plus two
# unrelated molecules. A correct grouping puts the first four together.
ANALOGS = [
    "c1ccccc1C(=O)N",
    "Cc1ccccc1C(=O)N",
    "CCc1ccccc1C(=O)N",
    "Clc1ccccc1C(=O)N",
]
UNRELATED = [
    "C1CCNCC1",  # piperidine
    "c1ccc2[nH]ccc2c1",  # indole
]


def test_analogs_share_a_scaffold():
    keys = {scaffold_key(s) for s in ANALOGS}
    assert len(keys) == 1, f"analogs should collapse to one scaffold, got {keys}"


def test_unrelated_molecules_do_not_share_a_scaffold():
    assert scaffold_key(UNRELATED[0]) != scaffold_key(UNRELATED[1])


def test_acyclic_molecules_group_by_skeleton_not_into_one_bucket():
    # Ethanol and ethanethiol share a skeleton; hexane does not.
    assert scaffold_key("CCO") == scaffold_key("CCS")
    assert scaffold_key("CCO") != scaffold_key("CCCCCC")


def test_unparseable_molecules_get_unique_groups():
    groups = scaffold_groups(["not_a_molecule", "also_garbage", "c1ccccc1"])
    assert groups[0] != groups[1], "broken rows must not be silently merged"


def test_scaffold_groups_are_stable_across_calls():
    a = scaffold_groups(ANALOGS + UNRELATED)
    b = scaffold_groups(ANALOGS + UNRELATED)
    assert np.array_equal(a, b)


def test_scaffold_train_test_split_shares_no_scaffold():
    smiles = ANALOGS + UNRELATED + ["c1ccc(cc1)S(=O)(=O)N", "CC(C)Cc1ccc(cc1)C(C)C(=O)O"]
    train_idx, test_idx = scaffold_train_test_split(smiles, test_fraction=0.25)

    assert len(train_idx) + len(test_idx) == len(smiles)
    assert not set(train_idx) & set(test_idx)

    train_scaffolds = {scaffold_key(smiles[i]) for i in train_idx}
    test_scaffolds = {scaffold_key(smiles[i]) for i in test_idx}
    assert not (train_scaffolds & test_scaffolds), "a scaffold straddles the split"


def test_scaffold_cv_folds_share_no_scaffold():
    """The core anti-leak invariant, checked on every fold."""
    smiles = (ANALOGS * 3) + (UNRELATED * 3) + ["CCOC(=O)c1ccccc1"] * 4
    y = np.array([0, 1] * (len(smiles) // 2), dtype=np.int64)
    groups = split_groups("scaffold", smiles)
    splitter = make_splitter("scaffold", n_splits=2, stratified=True)

    folds = list(splitter.split(np.zeros((len(smiles), 2)), y, groups=groups))
    assert folds, "splitter produced no folds"

    for train_idx, test_idx in folds:
        train_scaffolds = {scaffold_key(smiles[i]) for i in train_idx}
        test_scaffolds = {scaffold_key(smiles[i]) for i in test_idx}
        assert not (train_scaffolds & test_scaffolds)


def test_random_split_takes_no_groups():
    assert split_groups("random", ANALOGS) is None


def test_unknown_split_kind_is_rejected():
    with pytest.raises(ValueError, match="Unknown split kind"):
        make_splitter("chronological", n_splits=3, stratified=False)


def test_scaffold_stats_reports_structure():
    stats = scaffold_stats(ANALOGS + UNRELATED)
    assert stats["n_molecules"] == 6
    assert stats["n_scaffolds"] == 3  # one analog group + two singletons
    assert stats["largest_scaffold_size"] == 4
    assert 0.0 <= stats["top_10_scaffold_share"] <= 1.0
