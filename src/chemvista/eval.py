"""Cross-validation under scaffold or random splits, with baseline comparison.

Every evaluation here can be run both ways on purpose. Reporting the random-split
number beside the scaffold-split one shows the size of the leak rather than
hiding it, and the gap between them is itself a result worth looking at.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import cross_val_predict

from chemvista.baselines import baseline_solubility_proxy, baseline_toxicity_hint
from chemvista.cache import featurize_cached
from chemvista.metrics import classification_metrics, regression_metrics
from chemvista.splits import make_splitter, scaffold_stats, split_groups


def _featurize_and_align(
    smiles: list[str], y: np.ndarray, dtype, cache_dir, precomputed=None
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Featurize, dropping unparseable molecules and aligning labels to survivors.

    `precomputed` is `(X, smiles_aligned)` from a library that was featurized once
    and sliced per task -- the assay panel's twelve subsets all come out of one
    7,831-molecule matrix rather than being featurized twelve times over. When it
    is given, `smiles` and `y` are already aligned to X's rows and nothing is
    dropped here.
    """
    if precomputed is not None:
        X, smiles_aligned = precomputed
        if X.shape[0] != len(smiles_aligned) or X.shape[0] != len(y):
            raise ValueError(
                "precomputed features must be row-aligned with smiles and y; got "
                f"X={X.shape[0]}, smiles={len(smiles_aligned)}, y={len(y)}"
            )
        return X, np.asarray(y, dtype=dtype), list(smiles_aligned)
    X, valid = featurize_cached(smiles, cache_dir=cache_dir)
    y_aligned = np.asarray([y[i] for i in valid], dtype=dtype)
    smiles_aligned = [smiles[i] for i in valid]
    return X, y_aligned, smiles_aligned


def cv_regression(
    model: Any,
    smiles: list[str],
    y: np.ndarray,
    cv: int = 5,
    random_state: int = 42,
    split: str = "scaffold",
    cache_dir=None,
    precomputed=None,
) -> dict[str, Any]:
    X, y_aligned, smiles_aligned = _featurize_and_align(
        smiles, y, np.float64, cache_dir, precomputed
    )
    groups = split_groups(split, smiles_aligned)
    splitter = make_splitter(split, n_splits=cv, stratified=False, random_state=random_state)

    y_pred = cross_val_predict(
        clone(model), X, y_aligned, cv=splitter, groups=groups, n_jobs=-1
    )

    baseline = np.array(
        [baseline_solubility_proxy(s) for s in smiles_aligned], dtype=np.float64
    )

    return {
        "split": split,
        "n_folds": cv,
        "model": regression_metrics(y_aligned, y_pred),
        "baseline_rule_based": regression_metrics(y_aligned, baseline),
        "n_dropped_unparseable": int(len(smiles) - len(smiles_aligned)),
    }


def cv_classification(
    model: Any,
    smiles: list[str],
    y: np.ndarray,
    cv: int = 5,
    random_state: int = 42,
    split: str = "scaffold",
    baseline_mode: str = "prevalence",
    cache_dir=None,
    precomputed=None,
) -> dict[str, Any]:
    X, y_aligned, smiles_aligned = _featurize_and_align(
        smiles, y, np.int64, cache_dir, precomputed
    )

    min_class = min(Counter(y_aligned.tolist()).values())
    n_splits = min(cv, min_class)
    if n_splits < 2:
        raise ValueError(
            "Stratified CV needs >=2 samples in the minority class; got "
            f"{dict(Counter(y_aligned.tolist()))}"
        )

    groups = split_groups(split, smiles_aligned)
    splitter = make_splitter(
        split, n_splits=n_splits, stratified=True, random_state=random_state
    )

    y_prob = cross_val_predict(
        clone(model),
        X,
        y_aligned,
        cv=splitter,
        groups=groups,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    if baseline_mode == "toxicity_alerts":
        baseline = np.array(
            [baseline_toxicity_hint(s) for s in smiles_aligned], dtype=np.float64
        )
    else:
        # Predicting the prevalence for every molecule: the "say no to everything"
        # strategy, which is the bar any real model has to clear.
        baseline = np.full(len(y_aligned), float(y_aligned.mean()), dtype=np.float64)

    return {
        "split": split,
        "n_folds": n_splits,
        "model": classification_metrics(y_aligned, y_prob),
        "baseline_rule_based": classification_metrics(y_aligned, baseline),
        "n_dropped_unparseable": int(len(smiles) - len(smiles_aligned)),
    }


def evaluate_both_splits(
    model_factory,
    smiles: list[str],
    y: np.ndarray,
    kind: str,
    cv: int = 5,
    random_state: int = 42,
    baseline_mode: str = "prevalence",
    cache_dir=None,
    precomputed=None,
) -> dict[str, Any]:
    """Run the same model under both split schemes and report the gap.

    `model_factory` is a zero-argument callable so each run gets a fresh, unfitted
    estimator rather than one carrying state from the previous split.
    """
    runner = cv_regression if kind == "regression" else cv_classification
    kwargs = {} if kind == "regression" else {"baseline_mode": baseline_mode}

    results = {}
    for split in ("scaffold", "random"):
        results[split] = runner(
            model_factory(),
            smiles,
            y,
            cv=cv,
            random_state=random_state,
            split=split,
            cache_dir=cache_dir,
            precomputed=precomputed,
            **kwargs,
        )

    headline = "rmse" if kind == "regression" else "roc_auc"
    scaffold_value = results["scaffold"]["model"].get(headline)
    random_value = results["random"]["model"].get(headline)
    leak = None
    if scaffold_value is not None and random_value is not None:
        # For RMSE lower is better, so the leak shows up as the random split
        # looking *better* (smaller). Sign is normalised to "how much the random
        # split flatters the model".
        leak = (
            float(scaffold_value - random_value)
            if kind == "regression"
            else float(random_value - scaffold_value)
        )

    return {
        "scaffold_split": results["scaffold"],
        "random_split": results["random"],
        "headline_metric": headline,
        "random_split_optimism": leak,
        "scaffold_stats": scaffold_stats(smiles),
    }
