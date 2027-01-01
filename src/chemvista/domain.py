"""Applicability domain: when the model should decline to answer.

A property predictor that answers every query with the same confidence is
dangerous. Trained on 1,128 small organics, it will still return a crisp number
for a peptide or an organometallic it has no business judging.

The check here is deliberately simple and standard: Tanimoto similarity between
the query's Morgan fingerprint and its nearest training molecule. Low similarity
means the model is extrapolating.

The cutoffs are not magic numbers. They are calibrated from the training set
itself -- the distribution of each training molecule's nearest-neighbour
similarity to the rest. A query is "out of domain" when it sits further from the
training data than all but a few percent of the training molecules sit from each
other. That phrasing survives a reviewer's question; "we used 0.4" does not.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

Verdict = Literal["in_domain", "borderline", "out_of_domain"]


def _generator(radius: int, n_bits: int):
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)


def fingerprints(
    smiles_list: list[str], radius: int = 2, n_bits: int = 2048
) -> tuple[list, list[int]]:
    """Bit-vector fingerprints (for fast Tanimoto) and the rows that parsed."""
    gen = _generator(radius, n_bits)
    fps, valid = [], []
    for i, s in enumerate(smiles_list):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        try:
            Chem.SanitizeMol(m)
        except Exception:
            continue
        fps.append(gen.GetFingerprint(m))
        valid.append(i)
    return fps, valid


@dataclass
class ApplicabilityDomain:
    """Nearest-neighbour Tanimoto check against a stored training set."""

    train_fps: list
    out_of_domain_below: float
    borderline_below: float
    radius: int = 2
    n_bits: int = 2048

    @staticmethod
    def fit(
        smiles_list: list[str],
        radius: int = 2,
        n_bits: int = 2048,
        out_percentile: float = 1.0,
        borderline_percentile: float = 5.0,
        sample_size: int = 2000,
        random_state: int = 42,
    ) -> "ApplicabilityDomain":
        """Store the training fingerprints and calibrate cutoffs from them.

        The cutoffs come from the leave-one-out nearest-neighbour similarity
        distribution, estimated on a random sample when the set is large (the full
        computation is quadratic and adds nothing at this precision).
        """
        fps, _ = fingerprints(smiles_list, radius=radius, n_bits=n_bits)
        if len(fps) < 2:
            # Nothing to calibrate against; fall back to literature-ish defaults.
            return ApplicabilityDomain(fps, 0.25, 0.40, radius, n_bits)

        rng = np.random.default_rng(random_state)
        n_sample = min(sample_size, len(fps))
        sample_idx = rng.choice(len(fps), size=n_sample, replace=False)

        loo_sims = np.empty(n_sample, dtype=np.float64)
        for j, i in enumerate(sample_idx):
            sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], fps))
            sims[i] = -1.0  # exclude self
            loo_sims[j] = sims.max()

        return ApplicabilityDomain(
            train_fps=fps,
            out_of_domain_below=float(np.percentile(loo_sims, out_percentile)),
            borderline_below=float(np.percentile(loo_sims, borderline_percentile)),
            radius=radius,
            n_bits=n_bits,
        )

    def nearest_similarity(self, smiles: str) -> float:
        """Tanimoto to the most similar training molecule; NaN if unparseable."""
        m = Chem.MolFromSmiles(smiles)
        if m is None or not self.train_fps:
            return float("nan")
        try:
            Chem.SanitizeMol(m)
        except Exception:
            return float("nan")
        fp = _generator(self.radius, self.n_bits).GetFingerprint(m)
        return float(max(DataStructs.BulkTanimotoSimilarity(fp, self.train_fps)))

    def verdict(self, similarity: float) -> Verdict:
        if not np.isfinite(similarity) or similarity < self.out_of_domain_below:
            return "out_of_domain"
        if similarity < self.borderline_below:
            return "borderline"
        return "in_domain"

    def assess(self, smiles: str) -> dict:
        sim = self.nearest_similarity(smiles)
        return {
            "nearest_training_similarity": None if not np.isfinite(sim) else sim,
            "domain": self.verdict(sim),
            "out_of_domain_below": self.out_of_domain_below,
            "borderline_below": self.borderline_below,
        }
