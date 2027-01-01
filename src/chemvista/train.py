"""Train and persist models, with honest cross-validated metrics.

Each endpoint is evaluated under both a scaffold split and a random split. The
scaffold number is the one to quote; the random number is kept beside it to show
how much the easier split flatters the model.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from chemvista.cache import DEFAULT_CACHE_DIR
from chemvista.cache import featurize_cached
from chemvista.data_io import load_esol, load_hiv, load_tox21_task
from chemvista.domain import ApplicabilityDomain
from chemvista.eval import evaluate_both_splits
from chemvista.models import PropertyModel, build_rf_classifier, build_rf_regressor

ENDPOINTS = ("solubility", "toxicity", "bioactivity")


def train_all(
    data_dir: Path,
    artifact_dir: Path,
    report_path: Path | None = None,
    cv: int = 5,
    tox21_task: str = "NR-AR",
    hiv_max_rows: int | None = None,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    compare_splits: bool = True,
) -> dict:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"config": {"cv_folds": cv, "tox21_task": tox21_task}}

    specs = [
        {
            "name": "solubility",
            "kind": "regression",
            "frame": load_esol(data_dir),
            "factory": build_rf_regressor,
            "baseline_mode": None,
            "label_dtype": np.float64,
        },
        {
            "name": "toxicity",
            "kind": "classification",
            "frame": load_tox21_task(data_dir, task=tox21_task),
            "factory": build_rf_classifier,
            "baseline_mode": "toxicity_alerts",
            "label_dtype": np.int64,
        },
        {
            "name": "bioactivity",
            "kind": "classification",
            "frame": load_hiv(data_dir, max_rows=hiv_max_rows),
            "factory": build_rf_classifier,
            "baseline_mode": "prevalence",
            "label_dtype": np.int64,
        },
    ]

    for spec in specs:
        name = spec["name"]
        frame = spec["frame"]
        smiles = frame["smiles"].tolist()
        y = frame["y"].to_numpy(dtype=spec["label_dtype"])

        print(f"[{name}] {len(smiles)} molecules -- evaluating", flush=True)
        if compare_splits:
            report[name] = evaluate_both_splits(
                spec["factory"],
                smiles,
                y,
                kind=spec["kind"],
                cv=cv,
                baseline_mode=spec["baseline_mode"] or "prevalence",
                cache_dir=cache_dir,
            )
        else:
            from chemvista.eval import cv_classification, cv_regression

            runner = cv_regression if spec["kind"] == "regression" else cv_classification
            extra = (
                {}
                if spec["kind"] == "regression"
                else {"baseline_mode": spec["baseline_mode"] or "prevalence"}
            )
            report[name] = {
                "scaffold_split": runner(
                    spec["factory"](),
                    smiles,
                    y,
                    cv=cv,
                    split="scaffold",
                    cache_dir=cache_dir,
                    **extra,
                )
            }

        # Final model: fit on everything that featurizes, reusing the cached X.
        print(f"[{name}] fitting final model", flush=True)
        X, valid = featurize_cached(smiles, cache_dir=cache_dir)
        y_fit = np.array([y[i] for i in valid], dtype=spec["label_dtype"])
        estimator = spec["factory"]()
        estimator.fit(X, y_fit)

        print(f"[{name}] calibrating applicability domain", flush=True)
        ad = ApplicabilityDomain.fit([smiles[i] for i in valid])

        PropertyModel(
            name=name,
            kind=spec["kind"],
            sklearn_estimator=estimator,
            feature_config={},
            applicability_domain=ad,
            training_size=int(len(valid)),
        ).save(artifact_dir / f"{name}.joblib")

        report[name]["applicability_domain"] = {
            "out_of_domain_below": ad.out_of_domain_below,
            "borderline_below": ad.borderline_below,
            "n_reference_molecules": len(ad.train_fps),
        }

    payload = json.dumps(report, indent=2)
    (artifact_dir / "metrics.json").write_text(payload, encoding="utf-8")
    if report_path is not None:
        # artifacts/ is gitignored; a tracked copy makes score changes reviewable.
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(payload, encoding="utf-8")
    return report
