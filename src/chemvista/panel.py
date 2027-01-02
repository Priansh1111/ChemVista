"""The Tox21 assay panel: twelve endpoints trained and read as one object.

Why a panel of twelve single-task models rather than one twelve-output model.
RandomForest (and every other sklearn multi-output estimator) needs a complete
label matrix. Tox21's is not complete: 16,026 of its 93,972 cells are blank, and
a blank means the compound was never run in that assay, not that it came back
clean. The two ways to force a complete matrix both cost more than they buy --
filling blanks with 0 fabricates 16,026 negatives and drags every assay toward
"inactive", while keeping only complete rows throws away 4,752 of the 7,831
molecules. Masked per-assay training uses all 77,946 real labels and invents
none, so that is what this module does.

What stays genuinely multi-task is everything around the estimators: one shared
featurization (computed once for all 7,831 molecules and reused twelve times),
one scaffold-split protocol, one applicability-domain reference set, and the
cross-assay structure measured in `assay_correlation` -- which is the part that
says something about toxicology rather than about software.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from chemvista.data_io import TOX21_ASSAYS
from chemvista.features import featurize_batch
from chemvista.models import PropertyModel

NUCLEAR_RECEPTOR = "Nuclear receptor"
STRESS_RESPONSE = "Stress response"

# What each assay actually measures. The short label is for axes and tables; the
# description is what gets shown next to a prediction, because "NR-AR-LBD: 0.83"
# means nothing to anyone who does not already know the panel.
ASSAY_INFO: dict[str, dict[str, str]] = {
    "NR-AR": {
        "label": "Androgen receptor",
        "family": NUCLEAR_RECEPTOR,
        "description": "Activates the androgen receptor -- the hormone pathway for male sex characteristics.",
    },
    "NR-AR-LBD": {
        "label": "Androgen receptor (LBD)",
        "family": NUCLEAR_RECEPTOR,
        "description": "Binds the androgen receptor's ligand-binding domain specifically.",
    },
    "NR-AhR": {
        "label": "Aryl hydrocarbon receptor",
        "family": NUCLEAR_RECEPTOR,
        "description": "Trips the dioxin-sensing receptor, which regulates detox enzymes.",
    },
    "NR-Aromatase": {
        "label": "Aromatase",
        "family": NUCLEAR_RECEPTOR,
        "description": "Interferes with the enzyme that converts androgens into oestrogens.",
    },
    "NR-ER": {
        "label": "Oestrogen receptor",
        "family": NUCLEAR_RECEPTOR,
        "description": "Activates the oestrogen receptor -- the classic endocrine-disruption route.",
    },
    "NR-ER-LBD": {
        "label": "Oestrogen receptor (LBD)",
        "family": NUCLEAR_RECEPTOR,
        "description": "Binds the oestrogen receptor's ligand-binding domain specifically.",
    },
    "NR-PPAR-gamma": {
        "label": "PPAR-gamma",
        "family": NUCLEAR_RECEPTOR,
        "description": "Modulates the receptor governing fat storage and insulin sensitivity.",
    },
    "SR-ARE": {
        "label": "Oxidative stress (ARE)",
        "family": STRESS_RESPONSE,
        "description": "Triggers the antioxidant response -- the cell reacting to oxidative damage.",
    },
    "SR-ATAD5": {
        "label": "DNA damage (ATAD5)",
        "family": STRESS_RESPONSE,
        "description": "Raises a genome-instability marker, a signal of DNA damage.",
    },
    "SR-HSE": {
        "label": "Heat-shock response",
        "family": STRESS_RESPONSE,
        "description": "Triggers the heat-shock response to misfolded or damaged proteins.",
    },
    "SR-MMP": {
        "label": "Mitochondrial toxicity",
        "family": STRESS_RESPONSE,
        "description": "Collapses mitochondrial membrane potential -- disrupts cellular energy.",
    },
    "SR-p53": {
        "label": "p53 response",
        "family": STRESS_RESPONSE,
        "description": "Activates p53, the damage sensor that halts division or kills the cell.",
    },
}


def assay_label(assay: str) -> str:
    return ASSAY_INFO.get(assay, {}).get("label", assay)


def assay_family(assay: str) -> str:
    return ASSAY_INFO.get(assay, {}).get("family", "Other")


def assay_description(assay: str) -> str:
    return ASSAY_INFO.get(assay, {}).get("description", "")


def assay_correlation(
    panel: pd.DataFrame, assays: tuple[str, ...] = TOX21_ASSAYS
) -> dict:
    """Phi coefficient between every pair of assays, on co-measured molecules only.

    Each pair is scored on the molecules run in *both* assays, which ranges from a
    few thousand pairs down to far fewer -- so the count is returned alongside the
    coefficient rather than left implicit. Restricting to co-measured molecules is
    the whole point: a pair scored over the union, with blanks read as negatives,
    would mostly measure which assays happen to have been run together.
    """
    n = len(assays)
    corr = np.full((n, n), np.nan, dtype=np.float64)
    counts = np.zeros((n, n), dtype=np.int64)

    cols = {a: panel[a].to_numpy(dtype=np.float64) for a in assays}
    for i, a in enumerate(assays):
        for j, b in enumerate(assays):
            both = np.isfinite(cols[a]) & np.isfinite(cols[b])
            counts[i, j] = int(both.sum())
            if i == j:
                corr[i, j] = 1.0 if both.sum() else np.nan
                continue
            if both.sum() < 30:
                continue
            x = cols[a][both].astype(np.int64)
            y = cols[b][both].astype(np.int64)
            n11 = int(np.sum((x == 1) & (y == 1)))
            n10 = int(np.sum((x == 1) & (y == 0)))
            n01 = int(np.sum((x == 0) & (y == 1)))
            n00 = int(np.sum((x == 0) & (y == 0)))
            denom = float((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
            if denom <= 0:
                continue  # one assay is constant here; phi is undefined, not zero
            corr[i, j] = (n11 * n00 - n10 * n01) / np.sqrt(denom)

    return {
        "assays": list(assays),
        "phi": corr.tolist(),
        "n_co_measured": counts.tolist(),
    }


def label_coverage(panel: pd.DataFrame, assays: tuple[str, ...] = TOX21_ASSAYS) -> dict:
    """How much of the label matrix is real, and how it is spread across molecules."""
    m = panel[list(assays)]
    per_molecule = m.notna().sum(axis=1)
    return {
        "n_molecules": int(len(panel)),
        "n_assays": len(assays),
        "n_labels": int(m.notna().sum().sum()),
        "n_cells": int(len(panel) * len(assays)),
        "label_density": float(m.notna().sum().sum() / (len(panel) * len(assays))),
        "molecules_with_full_panel": int((per_molecule == len(assays)).sum()),
        "median_assays_per_molecule": int(per_molecule.median()),
        "molecules_with_any_positive": int((m.fillna(0).sum(axis=1) > 0).sum()),
    }


@dataclass
class AssayPanel:
    """Twelve trained assay models plus the metadata needed to read them together."""

    models: dict[str, PropertyModel] = field(default_factory=dict)
    assays: tuple[str, ...] = TOX21_ASSAYS
    correlation: dict | None = None
    coverage: dict | None = None

    def predict_panel(self, smiles_list: list[str]) -> list[dict]:
        """One row per molecule: every assay's probability, flag and domain verdict.

        A flag uses that assay's own threshold, tuned on out-of-fold predictions
        during training. A single 0.5 across the panel would be wrong twice over:
        the assays differ in prevalence by almost six-fold, and RandomForest
        probabilities are not calibrated to begin with.

        Featurization and the applicability-domain lookup each happen once, not
        once per assay. Calling the twelve models' `predict_with_domain` in a loop
        would re-featurize the input twelve times and -- because the panel shares
        one reference set -- repeat the same nearest-neighbour search over ~7,800
        training fingerprints twelve times for every molecule.
        """
        assays = [a for a in self.assays if a in self.models]
        X, valid = featurize_batch(smiles_list)

        # Probability per assay, NaN where RDKit could not parse the molecule.
        probs: dict[str, np.ndarray] = {}
        for assay in assays:
            column = np.full(len(smiles_list), np.nan, dtype=np.float64)
            if X.shape[0]:
                estimator = self.models[assay].sklearn_estimator
                predicted = estimator.predict_proba(X)[:, 1]
                for value, orig_i in zip(predicted, valid, strict=True):
                    column[orig_i] = value
            probs[assay] = column

        # train_panel gives every assay the same domain object; assess once if so.
        domains_by_assay = self._assess_domains(smiles_list, assays)

        rows: list[dict] = []
        for i, smi in enumerate(smiles_list):
            assay_rows: dict[str, dict] = {}
            flagged: list[str] = []
            scored: list[float] = []
            for assay in assays:
                raw = probs[assay][i]
                value = float(raw) if np.isfinite(raw) else None
                threshold = self.models[assay].decision_threshold
                is_flagged = (
                    value is not None and threshold is not None and value >= threshold
                )
                assay_rows[assay] = {
                    "probability": value,
                    "threshold": threshold,
                    "flagged": bool(is_flagged),
                    "domain": domains_by_assay[assay][i].get("domain"),
                    "nearest_training_similarity": domains_by_assay[assay][i].get(
                        "nearest_training_similarity"
                    ),
                    "label": assay_label(assay),
                    "family": assay_family(assay),
                    "description": assay_description(assay),
                }
                if is_flagged:
                    flagged.append(assay)
                if value is not None:
                    scored.append(value)

            rows.append(
                {
                    "smiles": smi,
                    "assays": assay_rows,
                    "n_flagged": len(flagged),
                    "flagged_assays": flagged,
                    "n_scored": len(scored),
                    "max_probability": max(scored) if scored else None,
                    "nuclear_receptor_flags": sum(
                        1 for a in flagged if assay_family(a) == NUCLEAR_RECEPTOR
                    ),
                    "stress_response_flags": sum(
                        1 for a in flagged if assay_family(a) == STRESS_RESPONSE
                    ),
                }
            )
        return rows

    def _assess_domains(
        self, smiles_list: list[str], assays: list[str]
    ) -> dict[str, list[dict]]:
        """Domain verdicts per assay, computed once per distinct reference set.

        Identity, not equality: two assays share the work only when they literally
        hold the same fitted domain object, which is what `train_panel` arranges.
        A panel assembled some other way still gets a correct per-assay answer.
        """
        cache: dict[int, list[dict]] = {}
        out: dict[str, list[dict]] = {}
        for assay in assays:
            ad = self.models[assay].applicability_domain
            if ad is None:
                out[assay] = [{} for _ in smiles_list]
                continue
            key = id(ad)
            if key not in cache:
                cache[key] = [ad.assess(s) for s in smiles_list]
            out[assay] = cache[key]
        return out

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for assay, model in self.models.items():
            model.save(directory / f"{_slug(assay)}.joblib")
        joblib.dump(
            {
                "assays": list(self.assays),
                "correlation": self.correlation,
                "coverage": self.coverage,
            },
            directory / "panel_meta.joblib",
        )

    @staticmethod
    def load(directory: Path) -> "AssayPanel":
        directory = Path(directory)
        meta_path = directory / "panel_meta.joblib"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"No assay panel at {directory}. Run chemvista-train --panel first."
            )
        meta = joblib.load(meta_path)
        assays = tuple(meta.get("assays", TOX21_ASSAYS))
        models = {}
        for assay in assays:
            path = directory / f"{_slug(assay)}.joblib"
            if path.exists():
                models[assay] = PropertyModel.load(path)
        return AssayPanel(
            models=models,
            assays=assays,
            correlation=meta.get("correlation"),
            coverage=meta.get("coverage"),
        )


def _slug(assay: str) -> str:
    """Filename-safe assay name. Hyphens are fine on every OS; this just lowers."""
    return assay.lower().replace("-", "_")
