"""Batch prediction API loading saved PropertyModel bundles."""

from __future__ import annotations

from pathlib import Path

from chemvista.baselines import (
    baseline_solubility_proxy,
    baseline_toxicity_hint,
    drug_likeness_score,
)
from chemvista.models import PropertyModel


class ChemVistaPredictor:
    """Predicts all three endpoints, each flagged with its applicability domain."""

    def __init__(self, artifact_dir: Path):
        self.artifact_dir = Path(artifact_dir)
        self.models = {
            name: PropertyModel.load(self.artifact_dir / f"{name}.joblib")
            for name in ("solubility", "toxicity", "bioactivity")
        }

    def predict(self, smiles_list: list[str]) -> list[dict]:
        per_model = {
            name: model.predict_with_domain(smiles_list)
            for name, model in self.models.items()
        }

        rows: list[dict] = []
        for i, smi in enumerate(smiles_list):
            sol = per_model["solubility"][i]
            tox = per_model["toxicity"][i]
            bio = per_model["bioactivity"][i]
            rows.append(
                {
                    "smiles": smi,
                    "solubility_log_mol_per_L": sol["value"],
                    "solubility_domain": sol.get("domain"),
                    "toxicity_probability": tox["value"],
                    "toxicity_domain": tox.get("domain"),
                    "bioactivity_probability": bio["value"],
                    "bioactivity_domain": bio.get("domain"),
                    "nearest_training_similarity": sol.get(
                        "nearest_training_similarity"
                    ),
                    "baselines": {
                        "solubility_proxy": baseline_solubility_proxy(smi),
                        "toxicity_alert_score": baseline_toxicity_hint(smi),
                    },
                    "drug_likeness": drug_likeness_score(smi),
                }
            )
        return rows
