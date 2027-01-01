"""On-disk cache for featurized datasets.

Featurization is the slow step: 41k HIV molecules through RDKit takes minutes,
and the previous training flow paid that cost twice per dataset -- once inside
cross-validation and again to fit the final model. Caching on a content hash of
the SMILES list means a rerun, or a second pass over the same molecules, is free.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from chemvista.features import featurize_batch

DEFAULT_CACHE_DIR = Path("data/cache")


def cache_key(smiles_list: Iterable[str], config: dict) -> str:
    """Content hash of the molecules plus the featurizer settings."""
    h = hashlib.blake2b(digest_size=16)
    h.update(json.dumps(config, sort_keys=True).encode("utf-8"))
    for s in smiles_list:
        h.update(s.encode("utf-8", errors="ignore"))
        h.update(b"\x00")
    return h.hexdigest()


def featurize_cached(
    smiles_list: list[str],
    cache_dir: Path | None = DEFAULT_CACHE_DIR,
    **config,
) -> tuple[np.ndarray, list[int]]:
    """featurize_batch with a disk cache. Pass cache_dir=None to bypass."""
    if cache_dir is None:
        return featurize_batch(smiles_list, **config)

    cache_dir = Path(cache_dir)
    path = cache_dir / f"feat_{cache_key(smiles_list, config)}.npz"
    if path.exists():
        try:
            with np.load(path) as z:
                return z["X"], z["valid_idx"].tolist()
        except Exception:
            # A truncated or stale cache file should never break a run.
            path.unlink(missing_ok=True)

    X, valid_idx = featurize_batch(smiles_list, **config)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Write to a temp file and rename, so an interrupted run cannot leave a
    # half-written cache entry behind. Note savez_compressed is handed an open
    # file object: given a *path* not ending in .npz it silently appends the
    # suffix, which would defeat the rename.
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, X=X, valid_idx=np.array(valid_idx, dtype=np.int64))
    tmp.replace(path)
    return X, valid_idx
