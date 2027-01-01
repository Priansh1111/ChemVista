"""Render metrics.json as something a human can read at a glance."""

from __future__ import annotations

import json
from pathlib import Path


def _fmt(value, nd: int = 3) -> str:
    if value is None:
        return "--"
    if isinstance(value, float):
        if value != value:  # NaN
            return "n/a"
        return f"{value:.{nd}f}"
    return str(value)


def _regression_lines(name: str, block: dict) -> list[str]:
    scaffold = block["scaffold_split"]
    random = block.get("random_split")
    model = scaffold["model"]
    base = scaffold["baseline_rule_based"]

    lines = [f"  scaffold split   RMSE {_fmt(model['rmse'])}   "
             f"MAE {_fmt(model['mae'])}   R2 {_fmt(model['r2'])}   n={model['n']}"]
    if random:
        rm = random["model"]
        lines.append(
            f"  random split     RMSE {_fmt(rm['rmse'])}   "
            f"MAE {_fmt(rm['mae'])}   R2 {_fmt(rm['r2'])}"
        )
        lines.append(
            f"  -> the random split flatters RMSE by "
            f"{_fmt(block.get('random_split_optimism'))} log units"
        )
    lines.append(
        f"  rule baseline    RMSE {_fmt(base['rmse'])}   MAE {_fmt(base['mae'])}"
    )
    return lines


def _classification_lines(name: str, block: dict) -> list[str]:
    scaffold = block["scaffold_split"]
    random = block.get("random_split")
    m = scaffold["model"]
    base = scaffold["baseline_rule_based"]

    lines = [
        f"  scaffold split   ROC-AUC {_fmt(m.get('roc_auc'))}   "
        f"AP {_fmt(m.get('avg_precision'))}   n={m['n']}  "
        f"positives={m.get('n_positives')} ({_fmt(m.get('positive_rate'))})",
        f"    enrichment     top 1% {_fmt(m.get('enrichment_top_1pct'), 1)}x   "
        f"top 5% {_fmt(m.get('enrichment_top_5pct'), 1)}x   "
        f"top 10% {_fmt(m.get('enrichment_top_10pct'), 1)}x",
    ]
    if "precision_at_100" in m:
        lines.append(
            f"    top 100        {m.get('hits_in_top_100')} real hits   "
            f"(precision {_fmt(m.get('precision_at_100'))})"
        )
    lines.append(
        f"    thresholds     F1@0.5 {_fmt(m.get('f1_at_0.5'))}   "
        f"F1@tuned {_fmt(m.get('f1_at_tuned_threshold'))} "
        f"(t={_fmt(m.get('tuned_threshold'), 2)})"
    )
    lines.append(
        f"    calibration    Brier {_fmt(m.get('brier'))}   "
        f"ECE {_fmt(m.get('calibration_error'))}"
    )
    if random:
        rm = random["model"]
        lines.append(f"  random split     ROC-AUC {_fmt(rm.get('roc_auc'))}   "
                     f"AP {_fmt(rm.get('avg_precision'))}")
        lines.append(
            f"  -> the random split flatters ROC-AUC by "
            f"{_fmt(block.get('random_split_optimism'))}"
        )
    lines.append(
        f"  rule baseline    ROC-AUC {_fmt(base.get('roc_auc'))}   "
        f"AP {_fmt(base.get('avg_precision'))}   "
        f"enrichment top 1% {_fmt(base.get('enrichment_top_1pct'), 1)}x"
    )
    return lines


def render(metrics: dict) -> str:
    out: list[str] = ["ChemVista -- cross-validated results", "=" * 60, ""]
    cfg = metrics.get("config", {})
    if cfg:
        out.append(
            f"folds: {cfg.get('cv_folds')}    tox21 assay: {cfg.get('tox21_task')}"
        )
        out.append("")

    for name, block in metrics.items():
        if name == "config" or not isinstance(block, dict):
            continue
        if "scaffold_split" not in block:
            continue
        kind = "rmse" in block["scaffold_split"]["model"]
        out.append(f"{name.upper()}")
        out.extend(
            _regression_lines(name, block) if kind else _classification_lines(name, block)
        )

        stats = block.get("scaffold_stats")
        if stats:
            out.append(
                f"  chemistry        {stats['n_molecules']} molecules across "
                f"{stats['n_scaffolds']} scaffolds   "
                f"(largest {stats['largest_scaffold_size']}, "
                f"top-10 hold {_fmt(stats['top_10_scaffold_share'])})"
            )
        ad = block.get("applicability_domain")
        if ad:
            out.append(
                f"  domain cutoffs   out-of-domain below Tanimoto "
                f"{_fmt(ad['out_of_domain_below'])}, borderline below "
                f"{_fmt(ad['borderline_below'])}"
            )
        out.append("")

    out.append("Scaffold-split numbers are the ones to quote. Accuracy is omitted")
    out.append("here on purpose: at these hit rates it measures prevalence, not skill.")
    return "\n".join(out)


def report_main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Pretty-print ChemVista metrics.")
    p.add_argument("--metrics", type=Path, default=Path("reports/metrics.json"))
    args = p.parse_args()
    if not args.metrics.exists():
        raise SystemExit(f"No metrics at {args.metrics}. Run chemvista-train first.")
    print(render(json.loads(args.metrics.read_text(encoding="utf-8"))))


if __name__ == "__main__":
    report_main()
