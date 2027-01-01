"""Featurization and applicability-domain tests."""

from __future__ import annotations

import numpy as np

from chemvista.cache import cache_key, featurize_cached
from chemvista.domain import ApplicabilityDomain
from chemvista.features import (
    N_PHYSCHEM,
    feature_names,
    featurize_batch,
    featurize_smiles,
    mol_from_smiles,
    n_features,
)

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"


def test_featurize_length_matches_declared_size():
    v = featurize_smiles(ASPIRIN)
    assert v is not None
    assert len(v) == n_features()
    assert len(v) == 2048 + N_PHYSCHEM


def test_feature_names_align_with_vector():
    assert len(feature_names()) == n_features()


def test_invalid_smiles_returns_none():
    assert featurize_smiles("this is not a molecule") is None
    assert mol_from_smiles("C(C(C") is None


def test_batch_drops_invalid_and_reports_surviving_indices():
    X, valid = featurize_batch([ASPIRIN, "garbage", CAFFEINE])
    assert X.shape == (2, n_features())
    assert valid == [0, 2], "indices must let the caller realign its labels"


def test_batch_of_all_invalid_returns_empty():
    X, valid = featurize_batch(["nope", "still nope"])
    assert X.shape[0] == 0
    assert valid == []


def test_identical_molecules_give_identical_features():
    a = featurize_smiles(ASPIRIN)
    b = featurize_smiles(ASPIRIN)
    assert np.array_equal(a, b)


def test_different_smiles_for_same_molecule_give_same_features():
    """Canonicalisation check: the removed hash block failed exactly here.

    Compared with a tolerance rather than bit-for-bit. RDKit sums per-atom logP
    contributions in atom order, and the two spellings of phenol order their
    atoms differently, so the descriptor can land 1 ULP apart. The fingerprint
    block is genuinely bit-identical; only the physicochemical tail wobbles.
    """
    a = featurize_smiles("c1ccccc1O")
    b = featurize_smiles("Oc1ccccc1")
    assert a is not None and b is not None
    assert np.array_equal(a[:2048], b[:2048]), "fingerprint must be exactly equal"
    assert np.allclose(a, b, rtol=0, atol=1e-12)


def test_similar_molecules_have_similar_features():
    """Also a regression test against a noise block: analogs must be close."""
    benzene = featurize_smiles("c1ccccc1")
    toluene = featurize_smiles("Cc1ccccc1")
    hexane = featurize_smiles("CCCCCC")
    d_analog = np.linalg.norm(benzene - toluene)
    d_unrelated = np.linalg.norm(benzene - hexane)
    assert d_analog < d_unrelated


def test_cache_returns_same_result_and_hits_disk(tmp_path):
    first_X, first_valid = featurize_cached([ASPIRIN, CAFFEINE], cache_dir=tmp_path)
    cached = list(tmp_path.glob("feat_*.npz"))
    assert len(cached) == 1, "expected one cache file"

    second_X, second_valid = featurize_cached([ASPIRIN, CAFFEINE], cache_dir=tmp_path)
    assert np.array_equal(first_X, second_X)
    assert first_valid == second_valid


def test_cache_key_depends_on_molecules_and_config():
    assert cache_key([ASPIRIN], {}) != cache_key([CAFFEINE], {})
    assert cache_key([ASPIRIN], {"morgan_bits": 1024}) != cache_key([ASPIRIN], {})


def test_corrupt_cache_file_is_recovered(tmp_path):
    featurize_cached([ASPIRIN], cache_dir=tmp_path)
    (cache_file,) = tmp_path.glob("feat_*.npz")
    cache_file.write_bytes(b"truncated garbage")
    X, valid = featurize_cached([ASPIRIN], cache_dir=tmp_path)
    assert X.shape == (1, n_features())


def test_domain_flags_a_familiar_molecule_as_in_domain():
    train = [ASPIRIN, "CC(=O)Oc1ccccc1C(=O)OC", "Cc1ccccc1C(=O)O", "c1ccccc1C(=O)O"]
    ad = ApplicabilityDomain.fit(train)
    assert ad.verdict(ad.nearest_similarity(ASPIRIN)) == "in_domain"


def test_domain_flags_an_alien_molecule_as_out_of_domain():
    train = ["c1ccccc1", "Cc1ccccc1", "CCc1ccccc1", "Clc1ccccc1", "c1ccc(cc1)O"]
    ad = ApplicabilityDomain.fit(train)
    # A long peptide-ish chain shares almost no Morgan bits with small aromatics.
    alien = "NC(CCCNC(N)=N)C(=O)NC(CC(N)=O)C(=O)NC(CCC(O)=O)C(=O)O"
    assert ad.verdict(ad.nearest_similarity(alien)) == "out_of_domain"


def test_domain_cutoffs_are_ordered():
    ad = ApplicabilityDomain.fit([ASPIRIN, CAFFEINE, "c1ccccc1", "CCO", "CCCC"])
    assert ad.out_of_domain_below <= ad.borderline_below


def test_domain_handles_unparseable_query():
    ad = ApplicabilityDomain.fit([ASPIRIN, CAFFEINE])
    assessment = ad.assess("definitely not a molecule")
    assert assessment["nearest_training_similarity"] is None
    assert assessment["domain"] == "out_of_domain"
