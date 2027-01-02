"""Metrics tests, centred on the rare-event behaviour that motivated them."""

from __future__ import annotations

import numpy as np
import pytest

from chemvista.metrics import (
    best_f1_threshold,
    classification_metrics,
    enrichment_factor,
    expected_calibration_error,
    hits_found_at_k,
    precision_at_k,
    regression_metrics,
)


def _rare_event(n=1000, n_pos=35, seed=0):
    """A 3.5%-positive problem, matching the HIV dataset's hit rate."""
    rng = np.random.default_rng(seed)
    y = np.zeros(n, dtype=int)
    y[rng.choice(n, size=n_pos, replace=False)] = 1
    return y


def test_perfect_ranking_maximises_enrichment():
    y = _rare_event()
    perfect = y.astype(float)  # hits ranked above everything else
    # Top 1% is 10 molecules, all hits; base rate is 3.5%.
    assert enrichment_factor(y, perfect, 0.01) > 25


def test_random_ranking_gives_enrichment_near_one():
    y = _rare_event()
    rng = np.random.default_rng(1)
    scores = rng.random(len(y))
    efs = [enrichment_factor(y, rng.random(len(y)), 0.10) for _ in range(40)]
    assert 0.6 < float(np.mean(efs)) < 1.5, "random ranking should sit around 1.0"


def test_inverted_ranking_gives_enrichment_near_zero():
    y = _rare_event()
    assert enrichment_factor(y, 1.0 - y.astype(float), 0.01) == 0.0


def test_enrichment_is_nan_without_positives():
    y = np.zeros(50, dtype=int)
    assert np.isnan(enrichment_factor(y, np.linspace(0, 1, 50)))


def test_precision_and_hit_count_agree():
    y = np.array([1, 1, 0, 0, 0, 1])
    scores = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.05])
    assert precision_at_k(y, scores, 2) == 1.0
    assert hits_found_at_k(y, scores, 2) == 2
    assert hits_found_at_k(y, scores, 6) == 3


def test_always_negative_model_scores_high_accuracy_and_zero_f1():
    """The exact failure mode that made the old report misleading."""
    y = _rare_event()
    never = np.zeros(len(y), dtype=float)
    m = classification_metrics(y, never)
    assert m["accuracy"] > 0.96, "accuracy flatters a useless model"
    assert m["f1_at_0.5"] == 0.0
    assert m["positive_rate"] < 0.05


def test_good_ranking_is_visible_even_when_f1_at_half_is_zero():
    """A model can rank well yet never cross 0.5. Ranking metrics must show it."""
    y = _rare_event()
    rng = np.random.default_rng(3)
    # Informative but small probabilities: hits get a boost, nothing reaches 0.5.
    scores = rng.uniform(0.0, 0.2, size=len(y)) + y * 0.25
    m = classification_metrics(y, scores)
    assert m["f1_at_0.5"] == 0.0, "fixed cutoff hides the signal"
    assert m["roc_auc"] > 0.9, "ranking metric reveals it"
    assert m["enrichment_top_1pct"] > 5
    assert m["f1_at_tuned_threshold"] > 0.5, "a tuned cutoff recovers it"


def test_tuned_threshold_beats_or_matches_half():
    y = _rare_event()
    rng = np.random.default_rng(4)
    scores = rng.uniform(0.0, 0.3, size=len(y)) + y * 0.2
    from sklearn.metrics import f1_score

    t, f1 = best_f1_threshold(y, scores)
    assert 0.0 <= t <= 1.0
    assert f1 >= f1_score(y, (scores >= 0.5).astype(int), zero_division=0)


def test_calibration_error_is_small_for_honest_probabilities():
    rng = np.random.default_rng(5)
    prob = rng.uniform(0, 1, size=20000)
    y = (rng.uniform(0, 1, size=20000) < prob).astype(int)  # truly calibrated
    assert expected_calibration_error(y, prob) < 0.02


def test_calibration_error_is_large_for_overconfident_probabilities():
    y = _rare_event()
    overconfident = np.full(len(y), 0.9)  # claims 90% on a 3.5% problem
    assert expected_calibration_error(y, overconfident) > 0.5


def test_regression_metrics_on_exact_predictions():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    m = regression_metrics(y, y.copy())
    assert m["rmse"] == 0.0
    assert m["mae"] == 0.0
    assert m["r2"] == 1.0
    assert m["n"] == 4


def test_regression_metrics_ignore_nans():
    y = np.array([1.0, 2.0, np.nan, 4.0])
    pred = np.array([1.0, 2.0, 3.0, np.nan])
    m = regression_metrics(y, pred)
    assert m["n"] == 2
    assert m["rmse"] == 0.0


def test_empty_input_does_not_crash():
    empty = np.array([], dtype=float)
    assert regression_metrics(empty, empty)["n"] == 0
    assert classification_metrics(empty, empty)["n"] == 0


# --- Enrichment is not comparable across prevalences --------------------------
def test_enrichment_ceiling_is_one_over_prevalence_when_hits_are_plentiful():
    from chemvista.metrics import enrichment_ceiling

    # 10% active, top 1% = 10 molecules, 100 hits available to fill them.
    assert enrichment_ceiling(1000, 100, 0.01) == pytest.approx(10.0)


def test_enrichment_ceiling_is_capped_by_the_number_of_hits_that_exist():
    from chemvista.metrics import enrichment_ceiling

    # Only 5 hits exist but the top 1% holds 10 slots, so 1/prevalence (200x) is
    # unreachable: 5 hits in 10 slots against a 0.5% base rate is 100x.
    assert enrichment_ceiling(1000, 5, 0.01) == pytest.approx(100.0)


def test_enrichment_ceiling_is_undefined_without_any_hits():
    from chemvista.metrics import enrichment_ceiling

    assert np.isnan(enrichment_ceiling(1000, 0, 0.01))


def test_a_perfect_ranking_reaches_exactly_the_ceiling():
    """The ceiling is only meaningful if it is actually attainable."""
    from chemvista.metrics import enrichment_ceiling, enrichment_factor

    rng = np.random.default_rng(3)
    y = np.zeros(1000, dtype=int)
    y[rng.choice(1000, 120, replace=False)] = 1
    perfect = y.astype(float)  # hits ranked strictly above misses

    observed = enrichment_factor(y, perfect, fraction=0.01)
    ceiling = enrichment_ceiling(1000, int(y.sum()), 0.01)
    assert observed == pytest.approx(ceiling)


def test_a_rare_endpoint_permits_far_more_enrichment_than_a_common_one():
    """The whole reason the panel reports a share rather than the raw factor."""
    from chemvista.metrics import enrichment_ceiling

    rare = enrichment_ceiling(6443, 186, 0.01)  # NR-PPAR-gamma, 2.9% active
    common = enrichment_ceiling(5825, 942, 0.01)  # SR-ARE, 16.2% active
    assert rare > 5 * common
