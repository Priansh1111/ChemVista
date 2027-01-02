"""Batch prediction API loading saved PropertyModel bundles."""

from __future__ import annotations

from pathlib import Path

from chemvista.baselines import (
    baseline_solubility_proxy,
    baseline_toxicity_hint,
    drug_likeness_score,
)
from chemvista.models import PropertyModel
from chemvista.panel import AssayPanel


class ChemVistaPredictor:
    """Predicts all three endpoints, each flagged with its applicability domain.

    If a trained Tox21 panel is present, every row also carries the twelve-assay
    toxicity profile. The panel is optional rather than required so that artifacts
    trained before it existed still load.
    """

    def __init__(self, artifact_dir: Path, with_panel: bool = True):
        self.artifact_dir = Path(artifact_dir)
        self.models = {
            name: PropertyModel.load(self.artifact_dir / f"{name}.joblib")
            for name in ("solubility", "toxicity", "bioactivity")
        }
        self.panel: AssayPanel | None = None
        if with_panel:
            try:
                self.panel = AssayPanel.load(self.artifact_dir / "tox21_panel")
            except FileNotFoundError:
                self.panel = None

    def predict(self, smiles_list: list[str]) -> list[dict]:
        per_model = {
            name: model.predict_with_domain(smiles_list)
            for name, model in self.models.items()
        }

        panel_rows = (
            self.panel.predict_panel(smiles_list) if self.panel is not None else None
        )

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
            if panel_rows is not None:
                pr = panel_rows[i]
                rows[-1]["tox21_panel"] = {
                    "n_flagged": pr["n_flagged"],
                    "n_scored": pr["n_scored"],
                    "flagged_assays": pr["flagged_assays"],
                    "max_probability": pr["max_probability"],
                    "nuclear_receptor_flags": pr["nuclear_receptor_flags"],
                    "stress_response_flags": pr["stress_response_flags"],
                    "assays": {
                        a: {
                            "probability": v["probability"],
                            "threshold": v["threshold"],
                            "flagged": v["flagged"],
                        }
                        for a, v in pr["assays"].items()
                    },
                }
        return rows
