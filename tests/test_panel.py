"""Tests for the twelve-assay Tox21 panel.

The load-bearing claims here are that blank labels stay blank, that each assay is
scored only on the molecules it actually measured, that the panel flags with each
assay's own threshold rather than a shared 0.5, and that slicing one shared
feature matrix gives the same answer as featurizing each subset separately.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chemvista.data_io import TOX21_ASSAYS, load_tox21_panel, tox21_assay_labels
from chemvista.models import PropertyModel
from chemvista.panel import (
    ASSAY_INFO,
    AssayPanel,
    assay_correlation,
    assay_family,
    assay_label,
    label_coverage,
)

DATA_DIR = Path("data/raw")
HAVE_TOX21 = (DATA_DIR / "tox21.csv.gz").exists()
needs_tox21 = pytest.mark.skipif(
    not HAVE_TOX21, reason="Tox21 file not downloaded; run chemvista-train first"
)


# --- Assay metadata -----------------------------------------------------------
def test_every_assay_has_a_readable_label_and_family():
    """A bare 'NR-AR-LBD: 0.83' is unreadable, so every assay carries a gloss."""
    for assay in TOX21_ASSAYS:
        assert assay in ASSAY_INFO, f"{assay} has no entry in ASSAY_INFO"
        assert ASSAY_INFO[assay]["label"]
        assert ASSAY_INFO[assay]["description"]
        assert assay_family(assay) in ("Nuclear receptor", "Stress response")


def test_there_are_twelve_assays_seven_receptor_and_five_stress():
    assert len(TOX21_ASSAYS) == 12
    families = [assay_family(a) for a in TOX21_ASSAYS]
    assert families.count("Nuclear receptor") == 7
    assert families.count("Stress response") == 5


def test_unknown_assay_falls_back_to_its_own_name():
    assert assay_label("NOT-AN-ASSAY") == "NOT-AN-ASSAY"


# --- Loading: the blanks must survive -----------------------------------------
@needs_tox21
def test_panel_keeps_unmeasured_cells_blank():
    """A blank means 'never run in this assay'. Filling it with 0 invents a result."""
    panel = load_tox21_panel(DATA_DIR)
    matrix = panel[list(TOX21_ASSAYS)]
    n_blank = int(matrix.isna().sum().sum())

    assert n_blank > 0, "blanks were filled somewhere in the load path"
    assert int(matrix.notna().sum().sum()) == 77946
    assert n_blank == 7831 * 12 - 77946

    # Every present value is a clean 0/1, so NaN is the only 'unknown' marker.
    present = matrix.to_numpy(dtype=np.float64)
    present = present[np.isfinite(present)]
    assert set(np.unique(present).tolist()) == {0.0, 1.0}


@needs_tox21
def test_each_assay_is_scored_only_on_what_it_measured():
    panel = load_tox21_panel(DATA_DIR)
    for assay in TOX21_ASSAYS:
        smiles, y = tox21_assay_labels(panel, assay)
        assert len(smiles) == len(y)
        assert len(smiles) == int(panel[assay].notna().sum())
        assert set(np.unique(y).tolist()) == {0, 1}


@needs_tox21
def test_panel_uses_more_labels_than_any_single_task_load():
    """The point of the panel: 77,946 labels instead of NR-AR's 7,265."""
    panel = load_tox21_panel(DATA_DIR)
    single = int(panel["NR-AR"].notna().sum())
    total = int(panel[list(TOX21_ASSAYS)].notna().sum().sum())
    assert total > 10 * single


@needs_tox21
def test_unknown_assay_name_is_rejected_loudly():
    panel = load_tox21_panel(DATA_DIR)
    with pytest.raises(ValueError, match="Unknown Tox21 assay"):
        tox21_assay_labels(panel, "NR-NOPE")


@needs_tox21
def test_coverage_reports_the_sparsity_rather_than_hiding_it():
    cov = label_coverage(load_tox21_panel(DATA_DIR))
    assert cov["n_labels"] == 77946
    assert cov["n_cells"] == 7831 * 12
    assert 0.8 < cov["label_density"] < 0.85
    # Complete-case training would be a disaster: most molecules are incomplete.
    assert cov["molecules_with_full_panel"] < cov["n_molecules"] / 2


# --- Cross-assay correlation --------------------------------------------------
def _frame(**cols) -> pd.DataFrame:
    return pd.DataFrame(cols)


def test_phi_is_one_for_an_assay_against_itself():
    n = 100
    rng = np.random.default_rng(0)
    a = rng.integers(0, 2, n).astype(float)
    out = assay_correlation(_frame(A=a, B=a), assays=("A", "B"))
    assert out["phi"][0][0] == pytest.approx(1.0)
    assert out["phi"][0][1] == pytest.approx(1.0)


def test_phi_is_negative_one_for_opposed_assays():
    a = np.array([1.0, 0.0] * 50)
    out = assay_correlation(_frame(A=a, B=1 - a), assays=("A", "B"))
    assert out["phi"][0][1] == pytest.approx(-1.0)


def test_phi_is_measured_only_on_co_measured_molecules():
    """Where B was not run, those molecules must not enter the A-B comparison."""
    a = np.array([1.0] * 50 + [0.0] * 50)
    b = np.array([1.0] * 50 + [np.nan] * 50)  # B agrees, then goes unmeasured
    out = assay_correlation(_frame(A=a, B=b), assays=("A", "B"))

    assert out["n_co_measured"][0][1] == 50
    # On the 50 shared molecules B is constant, so phi is undefined -- not 0.
    assert np.isnan(out["phi"][0][1])


def test_a_constant_assay_gives_undefined_phi_not_zero():
    a = np.array([1.0, 0.0] * 40)
    b = np.zeros(80)
    out = assay_correlation(_frame(A=a, B=b), assays=("A", "B"))
    assert np.isnan(out["phi"][0][1])


def test_too_few_co_measured_molecules_is_left_unscored():
    a = np.array([1.0, 0.0] * 10)
    b = np.array([1.0, 0.0] * 10)
    out = assay_correlation(_frame(A=a, B=b), assays=("A", "B"))
    assert out["n_co_measured"][0][1] == 20
    assert np.isnan(out["phi"][0][1]), "20 molecules is below the n>=30 floor"


def test_correlation_matrix_is_symmetric():
    rng = np.random.default_rng(7)
    cols = {k: rng.integers(0, 2, 200).astype(float) for k in ("A", "B", "C")}
    out = assay_correlation(_frame(**cols), assays=("A", "B", "C"))
    phi = np.array(out["phi"], dtype=float)
    assert np.allclose(phi, phi.T, equal_nan=True)


# --- The panel object ---------------------------------------------------------
class _StubEstimator:
    """Returns a fixed probability for every molecule, so thresholds are testable."""

    def __init__(self, prob: float):
        self.prob = prob

    def predict_proba(self, X):
        n = X.shape[0]
        return np.column_stack([np.full(n, 1 - self.prob), np.full(n, self.prob)])


def _stub_panel() -> AssayPanel:
    return AssayPanel(
        models={
            # Same probability, different thresholds: only the second should flag.
            "NR-AR": PropertyModel(
                name="NR-AR",
                kind="classification",
                sklearn_estimator=_StubEstimator(0.30),
                decision_threshold=0.60,
            ),
            "SR-MMP": PropertyModel(
                name="SR-MMP",
                kind="classification",
                sklearn_estimator=_StubEstimator(0.30),
                decision_threshold=0.20,
            ),
        },
        assays=("NR-AR", "SR-MMP"),
    )


def test_panel_flags_with_each_assays_own_threshold_not_a_shared_half():
    """Both assays predict 0.30. Under a shared 0.5 neither would flag."""
    rows = _stub_panel().predict_panel(["CCO"])
    assays = rows[0]["assays"]

    assert assays["NR-AR"]["probability"] == pytest.approx(0.30)
    assert assays["SR-MMP"]["probability"] == pytest.approx(0.30)
    assert assays["NR-AR"]["flagged"] is False  # 0.30 < 0.60
    assert assays["SR-MMP"]["flagged"] is True  # 0.30 >= 0.20
    assert rows[0]["n_flagged"] == 1
    assert rows[0]["flagged_assays"] == ["SR-MMP"]


def test_panel_counts_flags_by_receptor_family():
    rows = _stub_panel().predict_panel(["CCO"])
    assert rows[0]["nuclear_receptor_flags"] == 0
    assert rows[0]["stress_response_flags"] == 1


def test_panel_carries_the_readable_label_alongside_the_code():
    rows = _stub_panel().predict_panel(["CCO"])
    assert rows[0]["assays"]["SR-MMP"]["label"] == "Mitochondrial toxicity"
    assert rows[0]["assays"]["SR-MMP"]["description"]


def test_unparseable_molecule_scores_nothing_and_flags_nothing():
    rows = _stub_panel().predict_panel(["not-a-molecule"])
    assert rows[0]["n_scored"] == 0
    assert rows[0]["n_flagged"] == 0
    assert rows[0]["max_probability"] is None
    assert all(v["probability"] is None for v in rows[0]["assays"].values())


def test_a_model_without_a_threshold_never_silently_flags():
    """A missing threshold must read as 'cannot say', not as 'flag everything'."""
    panel = AssayPanel(
        models={
            "NR-AR": PropertyModel(
                name="NR-AR",
                kind="classification",
                sklearn_estimator=_StubEstimator(0.99),
                decision_threshold=None,
            )
        },
        assays=("NR-AR",),
    )
    rows = panel.predict_panel(["CCO"])
    assert rows[0]["assays"]["NR-AR"]["probability"] == pytest.approx(0.99)
    assert rows[0]["assays"]["NR-AR"]["flagged"] is False
    assert rows[0]["n_flagged"] == 0


def test_panel_round_trips_through_disk(tmp_path):
    original = _stub_panel()
    original.correlation = {"assays": ["NR-AR", "SR-MMP"], "phi": [[1.0, 0.2], [0.2, 1.0]]}
    original.coverage = {"n_labels": 13075}
    original.save(tmp_path / "panel")

    loaded = AssayPanel.load(tmp_path / "panel")
    assert loaded.assays == ("NR-AR", "SR-MMP")
    assert set(loaded.models) == {"NR-AR", "SR-MMP"}
    assert loaded.correlation["phi"][0][1] == pytest.approx(0.2)
    assert loaded.coverage["n_labels"] == 13075
    # The per-assay threshold is the thing that must survive the trip.
    assert loaded.models["SR-MMP"].decision_threshold == pytest.approx(0.20)
    assert loaded.models["NR-AR"].decision_threshold == pytest.approx(0.60)


def test_missing_panel_directory_says_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="--panel"):
        AssayPanel.load(tmp_path / "nope")


def test_decision_threshold_survives_property_model_save_load(tmp_path):
    model = PropertyModel(
        name="x",
        kind="classification",
        sklearn_estimator=_StubEstimator(0.5),
        decision_threshold=0.37,
    )
    model.save(tmp_path / "x.joblib")
    assert PropertyModel.load(tmp_path / "x.joblib").decision_threshold == pytest.approx(0.37)


# --- The invariant the whole panel rests on -----------------------------------
SMOKE_SMILES = [
    "CCO", "CCCC", "c1ccccc1", "CC(=O)O", "CCN", "OCC1OC(O)C(O)C(O)C1O",
    "c1ccc2ccccc2c1", "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
    "CCOC(=O)C", "c1ccncc1", "CC(=O)Oc1ccccc1C(=O)O", "CCCCCCO", "ClCCl",
    "c1ccc(cc1)O", "CC(C)O", "CCCCN", "O=C(N)c1ccccc1", "c1ccc(cc1)Cl",
    "CCCCCCCC", "NCCO", "c1ccc(cc1)C=O", "CC(=O)N", "CCS", "c1ccsc1",
    "C1CCCCC1", "CCOCC", "CC#N", "c1ccc(cc1)N", "OC(=O)CC(O)C(=O)O",
    "CCCCCCCCCCCC", "Cc1ccccc1", "c1ccc(cc1)S(=O)(=O)N", "CCCO", "BrCCBr",
    "c1cc2ccccc2cc1", "CC(C)(C)O", "NC(=O)N", "CCCCCC(=O)O", "c1ccc(cc1)Br",
]


def test_slicing_a_shared_matrix_matches_featurizing_the_subset():
    """The panel slices one 7,831-row matrix twelve ways instead of featurizing
    twelve subsets. If that shortcut changed any number it would be worthless, so
    both paths are run on the same data and required to agree exactly."""
    from chemvista.cache import featurize_cached
    from chemvista.eval import cv_classification
    from chemvista.models import build_rf_classifier

    smiles = SMOKE_SMILES
    y = np.array([i % 3 == 0 for i in range(len(smiles))], dtype=np.int64)

    direct = cv_classification(
        build_rf_classifier(), smiles, y, cv=3, split="scaffold", cache_dir=None
    )

    X, valid = featurize_cached(smiles, cache_dir=None)
    smiles_valid = [smiles[i] for i in valid]
    y_valid = np.array([y[i] for i in valid], dtype=np.int64)
    sliced = cv_classification(
        build_rf_classifier(),
        smiles_valid,
        y_valid,
        cv=3,
        split="scaffold",
        cache_dir=None,
        precomputed=(X, smiles_valid),
    )

    assert direct["model"]["n"] == sliced["model"]["n"]
    assert direct["model"]["roc_auc"] == pytest.approx(sliced["model"]["roc_auc"])
    assert direct["model"]["avg_precision"] == pytest.approx(
        sliced["model"]["avg_precision"]
    )
    assert direct["model"]["tuned_threshold"] == pytest.approx(
        sliced["model"]["tuned_threshold"]
    )


def test_misaligned_precomputed_features_are_refused():
    """Silently scoring the wrong rows would be the worst possible failure here."""
    from chemvista.eval import cv_classification
    from chemvista.models import build_rf_classifier

    X = np.zeros((10, 2057), dtype=np.float64)
    with pytest.raises(ValueError, match="row-aligned"):
        cv_classification(
            build_rf_classifier(),
            ["CCO"] * 10,
            np.array([0, 1] * 5, dtype=np.int64),
            cv=2,
            precomputed=(X, ["CCO"] * 9),
        )


def test_a_shared_domain_is_searched_once_not_once_per_assay():
    """Twelve assays share one reference set. Assessing it twelve times per
    molecule would mean twelve nearest-neighbour searches over ~7,800 training
    fingerprints where one will do -- invisible for a single molecule, and the
    whole cost of the batch tab."""

    class _CountingDomain:
        def __init__(self):
            self.calls = 0

        def assess(self, smiles):
            self.calls += 1
            return {"domain": "in_domain", "nearest_training_similarity": 1.0}

    shared = _CountingDomain()
    panel = AssayPanel(
        models={
            a: PropertyModel(
                name=a,
                kind="classification",
                sklearn_estimator=_StubEstimator(0.5),
                applicability_domain=shared,
                decision_threshold=0.4,
            )
            for a in ("NR-AR", "SR-MMP", "NR-ER")
        },
        assays=("NR-AR", "SR-MMP", "NR-ER"),
    )

    rows = panel.predict_panel(["CCO", "c1ccccc1"])
    assert shared.calls == 2, f"2 molecules should mean 2 searches, got {shared.calls}"
    # And the verdict still reaches every assay.
    for row in rows:
        assert all(v["domain"] == "in_domain" for v in row["assays"].values())
        assert row["n_flagged"] == 3


def test_assays_with_different_domains_are_each_assessed():
    """The shortcut keys on object identity, so a hand-assembled panel with
    distinct reference sets must still get a per-assay answer."""

    class _FixedDomain:
        def __init__(self, verdict):
            self.verdict = verdict

        def assess(self, smiles):
            return {"domain": self.verdict}

    panel = AssayPanel(
        models={
            "NR-AR": PropertyModel(
                name="NR-AR",
                kind="classification",
                sklearn_estimator=_StubEstimator(0.5),
                applicability_domain=_FixedDomain("in_domain"),
                decision_threshold=0.4,
            ),
            "SR-MMP": PropertyModel(
                name="SR-MMP",
                kind="classification",
                sklearn_estimator=_StubEstimator(0.5),
                applicability_domain=_FixedDomain("out_of_domain"),
                decision_threshold=0.4,
            ),
        },
        assays=("NR-AR", "SR-MMP"),
    )
    row = panel.predict_panel(["CCO"])[0]
    assert row["assays"]["NR-AR"]["domain"] == "in_domain"
    assert row["assays"]["SR-MMP"]["domain"] == "out_of_domain"


def test_a_model_with_no_domain_still_predicts():
    panel = AssayPanel(
        models={
            "NR-AR": PropertyModel(
                name="NR-AR",
                kind="classification",
                sklearn_estimator=_StubEstimator(0.77),
                applicability_domain=None,
                decision_threshold=0.5,
            )
        },
        assays=("NR-AR",),
    )
    row = panel.predict_panel(["CCO"])[0]
    assert row["assays"]["NR-AR"]["probability"] == pytest.approx(0.77)
    assert row["assays"]["NR-AR"]["domain"] is None
    assert row["n_flagged"] == 1
