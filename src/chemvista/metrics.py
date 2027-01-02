"""Metrics that mean something on rare-event chemistry data.

Why not accuracy
----------------
Only 3.5% of the HIV molecules are active and ~4% of Tox21 NR-AR rows are
positive. A model that answers "inactive" to everything scores 96.5% accuracy and
is worth nothing. Accuracy on this data mostly measures the prevalence, which we
already know, so it is reported here only as a footnote and never as a headline.

What a chemist actually asks
----------------------------
"I can afford to test the top 100 of 40,000 candidates. If the model ranks them,
how many real hits do I get compared with picking at random?" That ratio is the
*enrichment factor*, and a model can be wrong most of the time and still be very
useful by this measure. It, precision@k, and average precision are the numbers
that belong at the top of the report.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[mask], y_pred[mask]
    if len(yt) == 0:
        return {"rmse": float("nan"), "mae": float("nan"), "r2": float("nan"), "n": 0}
    return {
        "rmse": float(root_mean_squared_error(yt, yp)),
        "mae": float(mean_absolute_error(yt, yp)),
        "r2": float(r2_score(yt, yp)) if len(yt) > 1 else float("nan"),
        "n": int(len(yt)),
    }


def enrichment_factor(
    y_true: np.ndarray, y_score: np.ndarray, fraction: float = 0.01
) -> float:
    """Hit rate in the model's top `fraction`, divided by the overall hit rate.

    EF = 1.0 means the ranking is no better than shuffling. EF = 10 means the top
    slice is ten times richer in real hits than a random sample of the same size,
    i.e. the screening budget goes ten times further.
    """
    n = len(y_true)
    if n == 0:
        return float("nan")
    base_rate = float(np.mean(y_true))
    if base_rate == 0.0:
        return float("nan")
    k = max(1, int(round(n * fraction)))
    top = y_true[np.argsort(-y_score, kind="stable")[:k]]
    return float(np.mean(top) / base_rate)



def enrichment_ceiling(n: int, n_positives: int, fraction: float = 0.01) -> float:
    """The largest enrichment factor this dataset's prevalence allows.

    Enrichment is not comparable across endpoints of different prevalence, and
    the Tox21 panel makes that impossible to ignore: its assays run from 2.9% to
    16.2% active. A top slice cannot hold more hits than it holds molecules, so
    at a 16.2% hit rate the best conceivable model scores 6.2x while at 3.5% it
    scores 28.6x. Reading the raw numbers side by side would rank the assays by
    their prevalence and call it model quality.

    Divide the observed enrichment by this to get the share of what was
    achievable -- which is the comparable quantity.
    """
    base_rate = n_positives / n if n else 0.0
    if base_rate <= 0.0:
        return float("nan")
    k = max(1, int(round(n * fraction)))
    return float(min(k, n_positives) / k / base_rate)


def precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    """Share of real hits among the k highest-ranked molecules."""
    if len(y_true) == 0 or k <= 0:
        return float("nan")
    k = min(k, len(y_true))
    top = y_true[np.argsort(-y_score, kind="stable")[:k]]
    return float(np.mean(top))


def hits_found_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> int:
    """Raw count of hits in the top k -- the number that survives a conversation."""
    if len(y_true) == 0 or k <= 0:
        return 0
    k = min(k, len(y_true))
    top = y_true[np.argsort(-y_score, kind="stable")[:k]]
    return int(np.sum(top))


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> float:
    """Mean gap between predicted confidence and observed frequency.

    0.0 is perfect: when the model says 30%, the thing happens 30% of the time.
    Matters because a probability nobody can trust is not useful for triage.
    """
    if len(y_true) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, edges[1:-1], right=False), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        in_bin = idx == b
        count = int(in_bin.sum())
        if count == 0:
            continue
        gap = abs(float(y_prob[in_bin].mean()) - float(y_true[in_bin].mean()))
        total += (count / len(y_true)) * gap
    return float(total)


def best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Threshold maximising F1, and that F1.

    Reported because a fixed 0.5 cutoff is meaningless at 3.5% prevalence -- the
    model can rank well and still never cross 0.5, scoring F1 ~ 0 while being
    genuinely useful. Tuned on the same out-of-fold predictions it is reported on,
    so read it as an optimistic ceiling, not a held-out result.
    """
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return 0.5, float("nan")
    candidates = np.unique(np.round(y_prob, 3))
    if len(candidates) > 200:
        candidates = np.quantile(y_prob, np.linspace(0.0, 1.0, 200))
        candidates = np.unique(np.round(candidates, 4))
    best_t, best_f1 = 0.5, -1.0
    for t in candidates:
        f1 = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = float(t), float(f1)
    return best_t, best_f1


def classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    ef_fractions: tuple[float, ...] = (0.01, 0.05, 0.10),
    top_k: tuple[int, ...] = (100,),
) -> dict[str, float]:
    """Screening-first metric bundle. Ranking quality leads; accuracy trails."""
    mask = np.isfinite(y_true) & np.isfinite(y_prob)
    yt = y_true[mask].astype(int)
    prob = y_prob[mask].astype(float)
    if len(yt) == 0:
        return {"n": 0}

    yp = (prob >= threshold).astype(int)
    out: dict[str, float] = {
        "n": int(len(yt)),
        "n_positives": int(yt.sum()),
        "positive_rate": float(yt.mean()),
    }

    if len(np.unique(yt)) > 1:
        # Ranking quality -- the part that decides whether the model is useful.
        out["roc_auc"] = float(roc_auc_score(yt, prob))
        out["avg_precision"] = float(average_precision_score(yt, prob))
        for frac in ef_fractions:
            out[f"enrichment_top_{int(frac * 100)}pct"] = enrichment_factor(
                yt, prob, frac
            )
        for k in top_k:
            if k <= len(yt):
                out[f"precision_at_{k}"] = precision_at_k(yt, prob, k)
                out[f"hits_in_top_{k}"] = hits_found_at_k(yt, prob, k)

        # Is the probability trustworthy as a number, not just as a rank?
        out["brier"] = float(brier_score_loss(yt, prob))
        out["calibration_error"] = expected_calibration_error(yt, prob)

        # Thresholded behaviour, both at the naive cutoff and at the best one.
        tuned_t, tuned_f1 = best_f1_threshold(yt, prob)
        out["tuned_threshold"] = tuned_t
        out["f1_at_tuned_threshold"] = tuned_f1

    out["f1_at_0.5"] = float(f1_score(yt, yp, zero_division=0))
    out["precision_at_0.5"] = float(precision_score(yt, yp, zero_division=0))
    out["recall_at_0.5"] = float(recall_score(yt, yp, zero_division=0))
    # Last, and deliberately so: at this prevalence it is close to meaningless.
    out["accuracy"] = float(accuracy_score(yt, yp))
    return out


def baseline_ranking_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """Same bundle for a rule-based baseline, so the comparison is like-for-like."""
    return classification_metrics(y_true, y_score)
