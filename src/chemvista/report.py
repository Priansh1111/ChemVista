"""Render metrics.json as something a human can read at a glance."""

from __future__ import annotations

import json
from pathlib import Path

from chemvista.metrics import enrichment_ceiling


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


def _enrichment_share(model_metrics: dict) -> float | None:
    """Observed enrichment as a fraction of what this prevalence permitted."""
    ef = model_metrics.get("enrichment_top_1pct")
    n = model_metrics.get("n")
    pos = model_metrics.get("n_positives")
    if ef is None or not n or not pos:
        return None
    ceiling = enrichment_ceiling(int(n), int(pos), 0.01)
    if not ceiling or ceiling != ceiling:
        return None
    return float(ef) / ceiling


def _panel_lines(block: dict) -> list[str]:
    """The twelve-assay table, plus the cross-assay structure underneath it."""
    out: list[str] = []
    cov = block.get("coverage") or {}
    if cov:
        out.append(
            f"  {cov['n_molecules']} molecules x {cov['n_assays']} assays = "
            f"{cov['n_labels']} real labels ({_fmt(cov['label_density'] * 100, 1)}% of "
            f"the matrix); {cov['molecules_with_full_panel']} molecules were run in all "
            f"{cov['n_assays']}."
        )
        out.append(
            "  Blanks are left blank. Filling them with 0 would invent "
            f"{cov['n_cells'] - cov['n_labels']} negatives; keeping only complete rows "
            f"would drop {cov['n_molecules'] - cov['molecules_with_full_panel']} molecules."
        )
        out.append("")

    assays = block.get("assays") or {}
    if assays:
        out.append(
            "  assay            n      pos    rate   scaffold  random  optimism  "
            "EF@1%  of max   thr"
        )
        out.append("  " + "-" * 84)
        for assay, ab in assays.items():
            m = ab["scaffold_split"]["model"]
            rnd = (ab.get("random_split") or {}).get("model", {})
            out.append(
                f"  {assay:14s} {m['n']:6d} {m.get('n_positives', 0):6d}  "
                f"{_fmt(m.get('positive_rate'))}    "
                f"{_fmt(m.get('roc_auc')):>6s}  {_fmt(rnd.get('roc_auc')):>6s}  "
                f"{_fmt(ab.get('random_split_optimism')):>8s}  "
                f"{_fmt(m.get('enrichment_top_1pct'), 1):>5s}x "
                f"{_fmt(_enrichment_share(m)):>7s}   "
                f"{_fmt(m.get('tuned_threshold'), 2)}"
            )

        aucs = [
            ab["scaffold_split"]["model"].get("roc_auc")
            for ab in assays.values()
            if ab["scaffold_split"]["model"].get("roc_auc") is not None
        ]
        leaks = [
            ab.get("random_split_optimism")
            for ab in assays.values()
            if ab.get("random_split_optimism") is not None
        ]
        out.append("")
        if aucs:
            best = max(assays.items(), key=lambda kv: kv[1]["scaffold_split"]["model"].get("roc_auc", 0))
            worst = min(assays.items(), key=lambda kv: kv[1]["scaffold_split"]["model"].get("roc_auc", 1))
            out.append(
                f"  scaffold ROC-AUC spans {_fmt(min(aucs))} ({worst[0]}) to "
                f"{_fmt(max(aucs))} ({best[0]}); mean {_fmt(sum(aucs) / len(aucs))}"
            )
        if leaks:
            out.append(
                f"  the random split flatters ROC-AUC by "
                f"{_fmt(sum(leaks) / len(leaks))} on average "
                f"(worst {_fmt(max(leaks))})"
            )
        out.append(
            "  'of max' is the share of the enrichment this assay's prevalence"
        )
        out.append(
            "  allowed: a 16% hit rate caps the top 1% at 6.2x, a 3% one at 34x,"
        )
        out.append(
            "  so the raw EF column ranks assays largely by how rare their hits are."
        )

    corr = block.get("correlation")
    if corr:
        out.append("")
        out.extend(_correlation_lines(corr))
    return out


def _correlation_lines(corr: dict, top: int = 5) -> list[str]:
    """The assay pairs that co-fire most, measured on co-measured molecules only."""
    assays = corr.get("assays") or []
    phi = corr.get("phi") or []
    counts = corr.get("n_co_measured") or []

    pairs = []
    for i in range(len(assays)):
        for j in range(i + 1, len(assays)):
            value = phi[i][j]
            if value is None or value != value:  # None or NaN
                continue
            pairs.append((value, assays[i], assays[j], counts[i][j]))
    if not pairs:
        return []

    pairs.sort(key=lambda t: -abs(t[0]))
    lines = ["  strongest cross-assay agreement (phi, on co-measured molecules):"]
    for value, a, b, n in pairs[:top]:
        lines.append(f"    {_fmt(value):>6s}   {a} + {b}   (n={n})")
    lines.append(
        "  A compound active in one assay is more likely active in its neighbours,"
    )
    lines.append(
        "  which is why the panel is read as a profile rather than twelve verdicts."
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

    panel_block = metrics.get("tox21_panel")
    if isinstance(panel_block, dict) and panel_block.get("assays"):
        out.append("TOX21 PANEL -- all 12 assays")
        out.extend(_panel_lines(panel_block))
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
