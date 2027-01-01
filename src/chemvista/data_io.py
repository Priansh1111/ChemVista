"""Download and load benchmark CSVs for training."""

from __future__ import annotations

import gzip
from pathlib import Path

import pandas as pd
import requests

# MoleculeNet-style sources (public, stable URLs used by DeepChem ecosystem)
URLS = {
    "esol": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv",
    "tox21": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz",
    "hiv": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/HIV.csv",
}


def ensure_file(url: str, dest: Path, timeout: int = 120) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    dest.write_bytes(r.content)


def load_esol(data_dir: Path) -> pd.DataFrame:
    """ESOL: measured water solubility (log mol/L). Column 'measured log solubility in mols per litre'."""
    path = data_dir / "delaney-processed.csv"
    ensure_file(URLS["esol"], path)
    df = pd.read_csv(path)
    df = df.rename(
        columns={
            "smiles": "smiles",
            "measured log solubility in mols per litre": "y",
        }
    )
    return df[["smiles", "y"]].dropna()


def load_tox21_task(data_dir: Path, task: str = "NR-AR") -> pd.DataFrame:
    """Tox21: binary toxicity-related assay outcomes. Many tasks; default NR-AR."""
    gz = data_dir / "tox21.csv.gz"
    ensure_file(URLS["tox21"], gz)
    raw = gzip.open(gz, "rt", encoding="utf-8")
    df = pd.read_csv(raw)
    if task not in df.columns:
        raise ValueError(f"Unknown Tox21 task {task!r}. Available: {[c for c in df.columns if c not in ('smiles',)]}")
    out = df[["smiles", task]].rename(columns={task: "y"})
    out = out.dropna(subset=["smiles"])
    out = out[out["y"].notna()]
    out["y"] = out["y"].astype(int)
    return out[["smiles", "y"]]


def load_hiv(data_dir: Path, max_rows: int | None = None) -> pd.DataFrame:
    """HIV: binary HIV replication inhibition (proxy for bioactivity screening).

    Defaults to the full 41,127 rows. Subsampling to 8,000 -- the previous default
    -- discarded about 80% of the data and with it most of the 1,443 actives,
    which is the main reason the bioactivity model was so weak. `max_rows` is kept
    for fast smoke tests only.
    """
    path = data_dir / "HIV.csv"
    ensure_file(URLS["hiv"], path)
    df = pd.read_csv(path)
    df = df.rename(columns={"smiles": "smiles", "HIV_active": "y"})
    df = df.dropna(subset=["smiles", "y"])
    df["y"] = df["y"].astype(int)
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=42)
    return df[["smiles", "y"]].reset_index(drop=True)
