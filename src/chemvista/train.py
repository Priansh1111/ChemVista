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
from chemvista.data_io import (
    TOX21_ASSAYS,
    load_esol,
    load_hiv,
    load_tox21_panel,
    load_tox21_task,
)
from chemvista.domain import ApplicabilityDomain
from chemvista.eval import evaluate_both_splits
from chemvista.models import PropertyModel, build_rf_classifier, build_rf_regressor
from chemvista.panel import (
    AssayPanel,
    assay_correlation,
    assay_family,
    assay_label,
    label_coverage,
)

ENDPOINTS = ("solubility", "toxicity", "bioactivity")
PANEL_DIRNAME = "tox21_panel"


def train_all(
    data_dir: Path,
    artifact_dir: Path,
    report_path: Path | None = None,
    cv: int = 5,
    tox21_task: str = "NR-AR",
    hiv_max_rows: int | None = None,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    compare_splits: bool = True,
    panel: bool = False,
    panel_assays: tuple[str, ...] = TOX21_ASSAYS,
    panel_only: bool = False,
) -> dict:
    """Train the three headline endpoints, and optionally the Tox21 assay panel.

    `panel_only` retrains just the panel and merges it into the metrics already on
    disk, so adding or revisiting the twelve assays does not mean re-running the
    41k-molecule HIV evaluation that has not changed.
    """
    artifact_dir.mkdir(parents=True, exist_ok=True)

    report: dict = {}
    if panel_only:
        existing = artifact_dir / "metrics.json"
        if existing.exists():
            report = json.loads(existing.read_text(encoding="utf-8"))
        elif report_path is not None and Path(report_path).exists():
            report = json.loads(Path(report_path).read_text(encoding="utf-8"))
        panel = True

    report.setdefault("config", {})
    report["config"].update(
        {"cv_folds": cv, "tox21_task": tox21_task, "tox21_panel": bool(panel)}
    )

    specs = [] if panel_only else [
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

    if panel:
        print("[panel] training the full Tox21 assay panel", flush=True)
        report["tox21_panel"] = train_panel(
            data_dir=data_dir,
            artifact_dir=artifact_dir,
            cv=cv,
            assays=panel_assays,
            cache_dir=cache_dir,
            compare_splits=compare_splits,
        )

    payload = json.dumps(report, indent=2)
    (artifact_dir / "metrics.json").write_text(payload, encoding="utf-8")
    if report_path is not None:
        # artifacts/ is gitignored; a tracked copy makes score changes reviewable.
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(payload, encoding="utf-8")
    return report


def train_panel(
    data_dir: Path,
    artifact_dir: Path,
    cv: int = 5,
    assays: tuple[str, ...] = TOX21_ASSAYS,
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    compare_splits: bool = True,
) -> dict:
    """Train and evaluate all twelve Tox21 assays as one panel.

    The library is featurized once and sliced twelve ways. Keying the feature
    cache on the exact SMILES list means each assay's subset would otherwise miss
    the cache and be featurized from scratch -- about 72,000 RDKit passes instead
    of 7,831, and twelve ~100 MB cache files instead of one.
    """
    panel_df = load_tox21_panel(data_dir)
    all_smiles = panel_df["smiles"].tolist()

    coverage = label_coverage(panel_df, assays)
    print(
        f"[panel] {coverage['n_molecules']} molecules x {coverage['n_assays']} assays "
        f"= {coverage['n_labels']} real labels "
        f"({coverage['label_density']:.1%} of the matrix)",
        flush=True,
    )

    print("[panel] featurizing the library once", flush=True)
    X_all, valid = featurize_cached(all_smiles, cache_dir=cache_dir)
    row_of = {orig_i: row for row, orig_i in enumerate(valid)}
    smiles_valid = [all_smiles[i] for i in valid]

    # One applicability domain for the whole panel. Every assay draws from the
    # same Tox21 library, and the per-assay subsets cover 74-93% of it, so a
    # shared reference set is a fair description of "chemistry this panel has
    # seen". The cost is that a molecule's nearest-neighbour similarity is
    # measured against the library rather than against one assay's own subset,
    # which is marginally generous for the sparsest assays.
    print("[panel] calibrating the shared applicability domain", flush=True)
    shared_ad = ApplicabilityDomain.fit(smiles_valid)

    results: dict = {}
    models: dict[str, PropertyModel] = {}

    for assay in assays:
        labels = panel_df[assay].to_numpy(dtype=np.float64)
        rows, y_list = [], []
        for orig_i, value in enumerate(labels):
            row = row_of.get(orig_i)
            if row is None or not np.isfinite(value):
                continue
            rows.append(row)
            y_list.append(int(value))
        if len(rows) < 50 or len(set(y_list)) < 2:
            print(f"[panel] {assay}: too few usable labels, skipped", flush=True)
            continue

        X_a = X_all[rows]
        smiles_a = [smiles_valid[r] for r in rows]
        y_a = np.array(y_list, dtype=np.int64)

        print(
            f"[panel] {assay} ({assay_label(assay)}): {len(y_a)} labeled, "
            f"{int(y_a.sum())} active -- evaluating",
            flush=True,
        )

        if compare_splits:
            block = evaluate_both_splits(
                build_rf_classifier,
                smiles_a,
                y_a,
                kind="classification",
                cv=cv,
                baseline_mode="toxicity_alerts",
                cache_dir=cache_dir,
                precomputed=(X_a, smiles_a),
            )
        else:
            from chemvista.eval import cv_classification

            block = {
                "scaffold_split": cv_classification(
                    build_rf_classifier(),
                    smiles_a,
                    y_a,
                    cv=cv,
                    split="scaffold",
                    baseline_mode="toxicity_alerts",
                    cache_dir=cache_dir,
                    precomputed=(X_a, smiles_a),
                )
            }

        block["label"] = assay_label(assay)
        block["family"] = assay_family(assay)
        results[assay] = block

        # The flagging threshold comes from the scaffold-split out-of-fold
        # predictions, never from the final fit -- tuning it on data the model
        # was fitted to would put the leak straight back in.
        threshold = block["scaffold_split"]["model"].get("tuned_threshold")

        estimator = build_rf_classifier()
        estimator.fit(X_a, y_a)
        models[assay] = PropertyModel(
            name=assay,
            kind="classification",
            sklearn_estimator=estimator,
            feature_config={},
            applicability_domain=shared_ad,
            training_size=int(len(y_a)),
            decision_threshold=float(threshold) if threshold is not None else None,
        )

    print("[panel] measuring cross-assay structure", flush=True)
    correlation = assay_correlation(panel_df, assays)

    AssayPanel(
        models=models,
        assays=tuple(assays),
        correlation=correlation,
        coverage=coverage,
    ).save(artifact_dir / PANEL_DIRNAME)

    return {
        "coverage": coverage,
        "correlation": correlation,
        "assays": results,
        "applicability_domain": {
            "out_of_domain_below": shared_ad.out_of_domain_below,
            "borderline_below": shared_ad.borderline_below,
            "n_reference_molecules": len(shared_ad.train_fps),
            "shared_across_panel": True,
        },
    }
