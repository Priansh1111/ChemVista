"""CLI entry points."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from chemvista.cache import DEFAULT_CACHE_DIR
from chemvista.data_io import TOX21_ASSAYS
from chemvista.predict import ChemVistaPredictor
from chemvista.train import train_all


def train_main() -> None:
    p = argparse.ArgumentParser(description="Train ChemVista models (downloads benchmark data).")
    p.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--artifact-dir", type=Path, default=Path("artifacts"))
    p.add_argument(
        "--report",
        type=Path,
        default=Path("reports/metrics.json"),
        help="Tracked copy of the metrics (artifacts/ is gitignored).",
    )
    p.add_argument("--cv", type=int, default=5)
    p.add_argument("--tox21-task", type=str, default="NR-AR")
    p.add_argument(
        "--hiv-max-rows",
        type=int,
        default=None,
        help="Subsample HIV for a fast smoke test. Default: use all 41k rows.",
    )
    p.add_argument(
        "--no-cache",
        action="store_true",
        help="Skip the on-disk feature cache.",
    )
    p.add_argument(
        "--scaffold-only",
        action="store_true",
        help="Skip the random-split comparison run (roughly halves runtime).",
    )
    p.add_argument(
        "--panel",
        action="store_true",
        help="Also train all 12 Tox21 assays as a panel (adds ~25 min).",
    )
    p.add_argument(
        "--panel-only",
        action="store_true",
        help="Train only the Tox21 panel, merging into the metrics already on disk.",
    )
    p.add_argument(
        "--panel-assays",
        nargs="+",
        default=None,
        metavar="ASSAY",
        help="Restrict the panel to these assays (default: all 12).",
    )
    args = p.parse_args()
    report = train_all(
        data_dir=args.data_dir,
        artifact_dir=args.artifact_dir,
        report_path=args.report,
        cv=args.cv,
        tox21_task=args.tox21_task,
        hiv_max_rows=args.hiv_max_rows,
        cache_dir=None if args.no_cache else DEFAULT_CACHE_DIR,
        compare_splits=not args.scaffold_only,
        panel=args.panel or args.panel_only,
        panel_only=args.panel_only,
        panel_assays=tuple(args.panel_assays) if args.panel_assays else TOX21_ASSAYS,
    )
    print(json.dumps(report, indent=2))


def predict_main() -> None:
    p = argparse.ArgumentParser(description="Predict properties for SMILES strings.")
    p.add_argument("--artifact-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--smiles", nargs="+", help="One or more SMILES")
    p.add_argument("--file", type=Path, help="Text file with one SMILES per line")
    args = p.parse_args()
    smiles: list[str] = []
    if args.smiles:
        smiles.extend(args.smiles)
    if args.file:
        smiles.extend(s.strip() for s in args.file.read_text(encoding="utf-8").splitlines() if s.strip())
    if not smiles:
        p.error("Provide --smiles and/or --file")
    pred = ChemVistaPredictor(args.artifact_dir)
    rows = pred.predict(smiles)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    train_main()
