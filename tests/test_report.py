"""The report renderer must not crash on partial or odd metrics files."""

from __future__ import annotations

from chemvista.report import render

REGRESSION = {
    "config": {"cv_folds": 5, "tox21_task": "NR-AR"},
    "solubility": {
        "scaffold_split": {
            "model": {"rmse": 1.05, "mae": 0.78, "r2": 0.74, "n": 1128},
            "baseline_rule_based": {"rmse": 2.39, "mae": 1.67, "r2": 0.1, "n": 1128},
        },
        "random_split": {
            "model": {"rmse": 0.75, "mae": 0.56, "r2": 0.87, "n": 1128},
            "baseline_rule_based": {"rmse": 2.39, "mae": 1.67, "r2": 0.1, "n": 1128},
        },
        "random_split_optimism": 0.30,
        "scaffold_stats": {
            "n_molecules": 1128,
            "n_scaffolds": 371,
            "largest_scaffold_size": 254,
            "top_10_scaffold_share": 0.39,
            "singleton_scaffolds": 200,
        },
    },
}

CLASSIFICATION = {
    "bioactivity": {
        "scaffold_split": {
            "model": {
                "n": 41127,
                "n_positives": 1443,
                "positive_rate": 0.035,
                "roc_auc": 0.78,
                "avg_precision": 0.21,
                "enrichment_top_1pct": 9.4,
                "enrichment_top_5pct": 5.1,
                "enrichment_top_10pct": 3.6,
                "precision_at_100": 0.42,
                "hits_in_top_100": 42,
                "f1_at_0.5": 0.05,
                "f1_at_tuned_threshold": 0.31,
                "tuned_threshold": 0.18,
                "brier": 0.03,
                "calibration_error": 0.02,
            },
            "baseline_rule_based": {
                "n": 41127,
                "roc_auc": 0.5,
                "avg_precision": 0.035,
                "enrichment_top_1pct": 1.0,
            },
        }
    }
}


def test_renders_regression_block():
    text = render(REGRESSION)
    assert "SOLUBILITY" in text
    assert "RMSE 1.050" in text
    assert "flatters RMSE by 0.300" in text
    assert "371 scaffolds" in text


def test_renders_classification_block_with_enrichment():
    text = render(CLASSIFICATION)
    assert "BIOACTIVITY" in text
    assert "9.4x" in text
    assert "42 real hits" in text
    assert "F1@tuned 0.310" in text


def test_scaffold_only_run_renders_without_random_split():
    trimmed = {"bioactivity": {"scaffold_split": CLASSIFICATION["bioactivity"]["scaffold_split"]}}
    text = render(trimmed)
    assert "BIOACTIVITY" in text
    assert "flatters" not in text


def test_missing_optional_fields_do_not_crash():
    sparse = {"toxicity": {"scaffold_split": {"model": {"n": 10}, "baseline_rule_based": {"n": 10}}}}
    text = render(sparse)
    assert "TOXICITY" in text
    assert "--" in text or "n/a" in text


def test_empty_metrics_still_renders_header():
    assert "ChemVista" in render({})
