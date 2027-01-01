"""Attribution, rendering and chemical-space tests.

These build tiny models in-process rather than loading artifacts/, so the suite
stays fast and runs on a fresh clone with no trained models present.
"""

from __future__ import annotations

import numpy as np
import pytest

from chemvista.attribution import atom_to_bits, attribute, fragment_summary
from chemvista.embedding import ChemicalSpace
from chemvista.features import featurize_batch, mol_from_smiles
from chemvista.models import PropertyModel, build_rf_classifier, build_rf_regressor
from chemvista.rendering import attribution_svg, grid_svg, molecule_svg

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"

# A spread of small molecules, with a crude "solubility" signal: more oxygens,
# more soluble. Enough for a model that reacts to structure.
TRAIN = [
    "CCO", "CCCO", "CCCCO", "OCC(O)CO", "OCC1OC(O)C(O)C(O)C1O",
    "CCCCCC", "CCCCCCCC", "c1ccccc1", "Cc1ccccc1", "CCc1ccccc1",
    ASPIRIN, CAFFEINE, "CC(=O)O", "CC(C)O", "OCCO",
]
VALUES = np.array(
    [float(s.count("O") + s.count("o")) for s in TRAIN], dtype=np.float64
)
LABELS = (VALUES >= 2).astype(np.int64)


@pytest.fixture(scope="module")
def regressor() -> PropertyModel:
    X, valid = featurize_batch(TRAIN)
    est = build_rf_regressor()
    est.fit(X, VALUES[valid])
    return PropertyModel("solubility", "regression", est)


@pytest.fixture(scope="module")
def classifier() -> PropertyModel:
    X, valid = featurize_batch(TRAIN)
    est = build_rf_classifier()
    est.fit(X, LABELS[valid])
    return PropertyModel("toxicity", "classification", est)


# --- atom -> bit mapping ------------------------------------------------------
def test_atom_to_bits_covers_every_atom():
    mol = mol_from_smiles(ASPIRIN)
    bits = atom_to_bits(mol)
    assert len(bits) == mol.GetNumAtoms()
    assert all(isinstance(b, list) for b in bits)
    assert any(len(b) > 0 for b in bits), "no atom set any bit"


def test_atom_to_bits_indices_are_in_range():
    mol = mol_from_smiles(CAFFEINE)
    for bits in atom_to_bits(mol, n_bits=2048):
        assert all(0 <= b < 2048 for b in bits)


# --- attribution --------------------------------------------------------------
def test_attribution_returns_one_score_per_atom(regressor):
    attr = attribute(regressor, ASPIRIN)
    assert attr is not None
    assert attr.n_atoms == mol_from_smiles(ASPIRIN).GetNumAtoms()
    assert attr.atom_scores.shape == (attr.n_atoms,)


def test_attribution_base_prediction_matches_model(regressor):
    attr = attribute(regressor, ASPIRIN)
    assert attr.base_prediction == pytest.approx(
        float(regressor.predict([ASPIRIN])[0]), abs=1e-9
    )


def test_attribution_classifier_stays_in_probability_range(classifier):
    attr = attribute(classifier, CAFFEINE)
    assert 0.0 <= attr.base_prediction <= 1.0


def test_attribution_is_not_all_zero(regressor):
    """If ablation changed nothing, the method would be telling us nothing."""
    attr = attribute(regressor, "OCC1OC(O)C(O)C(O)C1O")
    assert attr.max_magnitude > 0.0


def test_hydroxyl_oxygens_raise_predicted_solubility(regressor):
    """A chemistry sanity check: OH groups should push solubility up."""
    attr = attribute(regressor, "OCC(O)CO")
    oxygen_scores = [
        float(attr.atom_scores[a.GetIdx()])
        for a in attr.mol.GetAtoms()
        if a.GetSymbol() == "O"
    ]
    assert sum(oxygen_scores) > 0, "oxygens should raise solubility, not lower it"


def test_top_atoms_are_sorted_by_magnitude(regressor):
    attr = attribute(regressor, ASPIRIN)
    top = attr.top_atoms(5)
    magnitudes = [abs(s) for _, s in top]
    assert magnitudes == sorted(magnitudes, reverse=True)
    assert len(top) <= attr.n_atoms


def test_attribution_rejects_invalid_smiles(regressor):
    assert attribute(regressor, "not a molecule") is None


def test_fragment_summary_describes_atoms(regressor):
    rows = fragment_summary(attribute(regressor, ASPIRIN), k=3)
    assert len(rows) == 3
    for row in rows:
        assert row["element"] in {"C", "O", "N"}
        assert row["direction"] in {"raises", "lowers"}
        assert isinstance(row["in_ring"], bool)


# --- rendering ----------------------------------------------------------------
def test_molecule_svg_is_svg():
    svg = molecule_svg(ASPIRIN)
    assert svg is not None
    assert "<svg" in svg
    assert "</svg>" in svg


def test_molecule_svg_rejects_invalid():
    assert molecule_svg("%%%") is None


def test_attribution_svg_contains_highlight_colour(regressor):
    attr = attribute(regressor, "OCC1OC(O)C(O)C(O)C1O")
    svg = attribution_svg(attr)
    assert "<svg" in svg
    # Highlighted atoms are drawn as filled ellipses/paths before the bonds.
    assert "ellipse" in svg or "path" in svg


def test_attribution_svg_survives_a_single_atom_molecule(regressor):
    attr = attribute(regressor, "C")
    assert attr is not None
    assert "<svg" in attribution_svg(attr)


def test_grid_svg_skips_unparseable_entries():
    svg = grid_svg([ASPIRIN, "garbage", CAFFEINE], legends=["a", "b", "c"])
    assert svg is not None and "<svg" in svg


def test_grid_svg_returns_none_when_nothing_parses():
    assert grid_svg(["nope", "also nope"]) is None


# --- chemical space -----------------------------------------------------------
@pytest.fixture(scope="module")
def space() -> ChemicalSpace:
    # PCA keeps the test fast and deterministic; UMAP is exercised by the CLI.
    return ChemicalSpace.fit(
        TRAIN, VALUES, endpoint="solubility", value_label="oxygens", use_umap=False
    )


def test_space_has_one_point_per_parseable_molecule(space):
    assert len(space) == len(TRAIN)
    assert space.coords.shape == (len(TRAIN), 2)
    assert space.method == "pca"


def test_neighbours_are_sorted_by_similarity(space):
    nb = space.neighbours(ASPIRIN, k=5)
    sims = [n["similarity"] for n in nb]
    assert sims == sorted(sims, reverse=True)
    assert len(nb) == 5


def test_a_training_molecule_is_its_own_closest_neighbour(space):
    nb = space.neighbours(CAFFEINE, k=1)
    assert nb[0]["smiles"] == CAFFEINE
    assert nb[0]["similarity"] == pytest.approx(1.0)


def test_neighbours_report_measured_values(space):
    nb = space.neighbours("OCCO", k=3)
    assert all("measured_value" in n for n in nb)


def test_projection_lands_inside_the_cloud(space):
    """By construction the query sits among its neighbours, never outside."""
    point = space.project(ASPIRIN)
    assert point is not None
    x, y = point
    assert space.coords[:, 0].min() <= x <= space.coords[:, 0].max()
    assert space.coords[:, 1].min() <= y <= space.coords[:, 1].max()


def test_projection_of_an_alien_molecule_still_returns_a_point(space):
    alien = "NC(CCCNC(N)=N)C(=O)NC(CC(N)=O)C(=O)NC(CCC(O)=O)C(=O)O"
    assert space.project(alien) is not None
    assert max(n["similarity"] for n in space.neighbours(alien, k=3)) < 0.5


def test_space_rejects_invalid_query(space):
    assert space.similarities("garbage") is None
    assert space.neighbours("garbage") == []
    assert space.project("garbage") is None


def test_space_subsamples_large_inputs():
    big = TRAIN * 20
    values = np.tile(VALUES, 20)
    small = ChemicalSpace.fit(
        big, values, endpoint="x", value_label="v", max_points=50, use_umap=False
    )
    assert len(small) == 50


def test_space_round_trips_through_disk(space, tmp_path):
    path = tmp_path / "space.joblib"
    space.save(path)
    loaded = ChemicalSpace.load(path)
    assert len(loaded) == len(space)
    assert np.allclose(loaded.coords, space.coords)
    assert loaded.value_label == space.value_label
