"""Trained models per endpoint, bundled with their applicability domain."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from chemvista.domain import ApplicabilityDomain
from chemvista.features import featurize_batch

TaskKind = Literal["regression", "classification"]


@dataclass
class PropertyModel:
    name: str
    kind: TaskKind
    sklearn_estimator: Any
    feature_config: dict = field(default_factory=dict)
    applicability_domain: ApplicabilityDomain | None = None
    training_size: int | None = None
    # For classifiers: the threshold that maximised F1 on out-of-fold predictions
    # during cross-validation. Kept with the model because 0.5 is the wrong cut
    # for a rare-event classifier and the right one differs per endpoint.
    decision_threshold: float | None = None

    def predict(self, smiles_list: list[str]) -> np.ndarray:
        """Raw predictions, NaN for molecules RDKit cannot parse."""
        X, valid = featurize_batch(smiles_list, **self.feature_config)
        out = np.full(len(smiles_list), np.nan, dtype=np.float64)
        if X.shape[0] == 0:
            return out
        if self.kind == "regression":
            pred = self.sklearn_estimator.predict(X)
        else:
            pred = self.sklearn_estimator.predict_proba(X)[:, 1]
        for value, orig_i in zip(pred, valid, strict=True):
            out[orig_i] = value
        return out

    def predict_with_domain(self, smiles_list: list[str]) -> list[dict]:
        """Predictions carrying an honest flag about whether to trust them."""
        values = self.predict(smiles_list)
        rows = []
        for i, smi in enumerate(smiles_list):
            row: dict[str, Any] = {
                "value": float(values[i]) if np.isfinite(values[i]) else None
            }
            if self.applicability_domain is not None:
                row.update(self.applicability_domain.assess(smi))
            rows.append(row)
        return rows

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "name": self.name,
                "kind": self.kind,
                "model": self.sklearn_estimator,
                "feature_config": self.feature_config,
                "applicability_domain": self.applicability_domain,
                "training_size": self.training_size,
                "decision_threshold": self.decision_threshold,
            },
            path,
        )

    @staticmethod
    def load(path: Path) -> "PropertyModel":
        d = joblib.load(path)
        return PropertyModel(
            name=d["name"],
            kind=d["kind"],
            sklearn_estimator=d["model"],
            feature_config=d.get("feature_config", {}),
            applicability_domain=d.get("applicability_domain"),
            training_size=d.get("training_size"),
            decision_threshold=d.get("decision_threshold"),
        )


def build_rf_regressor(random_state: int = 42) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=random_state,
    )


def build_rf_classifier(random_state: int = 42) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=random_state,
    )
