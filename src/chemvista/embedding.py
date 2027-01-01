"""A 2D map of chemical space, with nearest-neighbour lookup.

What this is for
----------------
A prediction on its own is a number with no context. Showing where a molecule
sits among the training data, and what its closest neighbours actually *measured*
in a lab, is often more persuasive than the prediction -- and it exposes
extrapolation at a glance: a query that lands in empty space is one the model is
guessing about.

Projection of new molecules
---------------------------
A query is placed at the Tanimoto-weighted centroid of its nearest training
neighbours, rather than pushed through a fitted reducer's `transform`. This is
deliberate. It needs no reducer to be stored or re-run, it behaves predictably
for molecules far outside the training distribution, and its meaning is exactly
the claim being made: *this molecule sits among these neighbours*. The honest
consequence is that a query can never land anywhere the training data is not, so
read the neighbour similarities -- not the dot's position -- to judge novelty.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from rdkit import DataStructs

from chemvista.domain import fingerprints


def _reduce(X: np.ndarray, random_state: int, use_umap: bool) -> tuple[np.ndarray, str]:
    """Project high-dimensional fingerprints to 2D. UMAP when available, else PCA."""
    if use_umap:
        try:
            import umap

            reducer = umap.UMAP(
                n_components=2,
                metric="jaccard",  # the right metric for binary fingerprints
                n_neighbors=25,
                min_dist=0.25,
                random_state=random_state,
            )
            return np.asarray(reducer.fit_transform(X), dtype=np.float64), "umap"
        except Exception:
            pass  # fall through to PCA

    from sklearn.decomposition import PCA

    coords = PCA(n_components=2, random_state=random_state).fit_transform(X)
    return np.asarray(coords, dtype=np.float64), "pca"


@dataclass
class ChemicalSpace:
    endpoint: str
    smiles: list[str]
    coords: np.ndarray
    values: np.ndarray
    fps: list[Any]
    method: str
    value_label: str

    def __len__(self) -> int:
        return len(self.smiles)

    def similarities(self, query_smiles: str) -> np.ndarray | None:
        """Tanimoto from the query to every molecule on the map."""
        fps, valid = fingerprints([query_smiles])
        if not fps:
            return None
        return np.asarray(
            DataStructs.BulkTanimotoSimilarity(fps[0], self.fps), dtype=np.float64
        )

    def neighbours(self, query_smiles: str, k: int = 6) -> list[dict]:
        """The k most similar training molecules, with their measured values."""
        sims = self.similarities(query_smiles)
        if sims is None:
            return []
        order = np.argsort(-sims)[:k]
        return [
            {
                "smiles": self.smiles[i],
                "similarity": float(sims[i]),
                "measured_value": float(self.values[i]),
                "x": float(self.coords[i, 0]),
                "y": float(self.coords[i, 1]),
            }
            for i in order
        ]

    def project(self, query_smiles: str, k: int = 12) -> tuple[float, float] | None:
        """Place the query at the similarity-weighted centroid of its neighbours."""
        sims = self.similarities(query_smiles)
        if sims is None:
            return None
        order = np.argsort(-sims)[:k]
        weights = sims[order]
        if float(weights.sum()) <= 0:
            # Nothing resembles it at all; fall back to the unweighted centroid of
            # the nearest few, and let the neighbour similarities tell the story.
            point = self.coords[order].mean(axis=0)
        else:
            point = np.average(self.coords[order], axis=0, weights=weights)
        return float(point[0]), float(point[1])

    @staticmethod
    def fit(
        smiles: list[str],
        values: np.ndarray,
        endpoint: str,
        value_label: str,
        max_points: int = 6000,
        random_state: int = 42,
        use_umap: bool = True,
    ) -> "ChemicalSpace":
        """Build the map, subsampling large datasets.

        41k points render as an undifferentiated blob and cost minutes to embed;
        a few thousand shows the same structure. The subsample is seeded, so the
        map is reproducible.
        """
        fps, valid = fingerprints(smiles)
        kept_smiles = [smiles[i] for i in valid]
        kept_values = np.asarray([values[i] for i in valid], dtype=np.float64)

        if len(fps) > max_points:
            rng = np.random.default_rng(random_state)
            pick = np.sort(rng.choice(len(fps), size=max_points, replace=False))
            fps = [fps[i] for i in pick]
            kept_smiles = [kept_smiles[i] for i in pick]
            kept_values = kept_values[pick]

        X = np.zeros((len(fps), fps[0].GetNumBits()), dtype=np.float64)
        for i, fp in enumerate(fps):
            DataStructs.ConvertToNumpyArray(fp, X[i])

        coords, method = _reduce(X, random_state, use_umap)

        return ChemicalSpace(
            endpoint=endpoint,
            smiles=kept_smiles,
            coords=coords,
            values=kept_values,
            fps=fps,
            method=method,
            value_label=value_label,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "ChemicalSpace":
        return joblib.load(path)


ENDPOINT_LABELS = {
    "solubility": "measured log solubility (mol/L)",
    "toxicity": "Tox21 NR-AR outcome",
    "bioactivity": "HIV active",
}


def build_all_spaces(
    data_dir: Path,
    out_dir: Path,
    max_points: int = 6000,
    use_umap: bool = True,
    tox21_task: str = "NR-AR",
) -> dict[str, str]:
    """Precompute and cache one map per endpoint."""
    from chemvista.data_io import load_esol, load_hiv, load_tox21_task

    frames = {
        "solubility": load_esol(data_dir),
        "toxicity": load_tox21_task(data_dir, task=tox21_task),
        "bioactivity": load_hiv(data_dir),
    }

    written: dict[str, str] = {}
    for endpoint, frame in frames.items():
        print(f"[{endpoint}] embedding {len(frame)} molecules", flush=True)
        space = ChemicalSpace.fit(
            frame["smiles"].tolist(),
            frame["y"].to_numpy(dtype=np.float64),
            endpoint=endpoint,
            value_label=ENDPOINT_LABELS[endpoint],
            max_points=max_points,
            use_umap=use_umap,
        )
        path = out_dir / f"{endpoint}_space.joblib"
        space.save(path)
        written[endpoint] = f"{len(space)} points via {space.method}"
        print(f"[{endpoint}] {written[endpoint]}", flush=True)
    return written


def embed_main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Precompute chemical-space maps.")
    p.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--max-points", type=int, default=6000)
    p.add_argument("--tox21-task", type=str, default="NR-AR")
    p.add_argument("--pca", action="store_true", help="Use PCA instead of UMAP.")
    args = p.parse_args()
    build_all_spaces(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        max_points=args.max_points,
        use_umap=not args.pca,
        tox21_task=args.tox21_task,
    )


if __name__ == "__main__":
    embed_main()
