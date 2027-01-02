"""ChemVista's visual front end.

Run with:  streamlit run src/chemvista/app.py

Three panels: a single molecule in depth, batch screening, and the model report.
The design rule throughout is that nothing is shown without the context needed to
judge it -- every prediction carries its applicability-domain verdict, and the
chemical-space map shows what the query's neighbours actually measured.
"""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from chemvista.attribution import attribute, fragment_summary
from chemvista.baselines import drug_likeness_score
from chemvista.embedding import ChemicalSpace
from chemvista.models import PropertyModel
from chemvista.panel import AssayPanel, assay_label
from chemvista.rendering import attribution_svg, molecule_svg

# --- Palette (validated reference instance; see the dataviz skill) -------------
SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
SERIES_1 = "#257de0"  # blue  -- inactive / low
SERIES_2 = "#f47230"  # orange -- active / high
# Sequential blue, but started at step 250 rather than 100. The lightest steps of
# the ramp are meant to recede toward the surface, which is right for a heatmap
# cell and wrong for a scatter dot: at step 100 the low-value points disappear
# against white entirely.
SEQUENTIAL_BLUE = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]
GRID = "#e8e8e8"

# The same ramp for heatmap cells, this time including the lightest steps. The
# scatter-dot problem is the reverse here: a cell is a large filled area against
# the surface, so the pale end recedes the way it is meant to.
SEQUENTIAL_CELLS = ["#eaf2fe", "#cce3fd", "#a6cdf8", "#519ced", "#257de0", "#1b64be", "#0f4a96"]

# The saved spaces carry long descriptive labels; a legend needs a short one or
# Vega truncates it with an ellipsis.
LEGEND_TITLES = {
    "solubility": "log solubility",
    "toxicity": "NR-AR outcome",
    "bioactivity": "HIV screen",
}

ARTIFACT_DIR = Path("artifacts")
REPORT_PATH = Path("reports/metrics.json")

ENDPOINTS = {
    "solubility": {
        "label": "Water solubility",
        "unit": "log mol/L",
        "kind": "regression",
        "help": "Higher dissolves more readily. A pill that will not dissolve never reaches the bloodstream.",
    },
    "toxicity": {
        "label": "Toxicity (Tox21 NR-AR)",
        "unit": "probability",
        "kind": "classification",
        "help": "Probability of activity in the androgen-receptor assay. Not general toxicity.",
    },
    "bioactivity": {
        "label": "HIV bioactivity",
        "unit": "probability",
        "kind": "classification",
        "help": "Probability of inhibiting HIV replication in the MoleculeNet screen.",
    },
}

EXAMPLES = {
    "Aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "Caffeine": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "Glucose": "OCC1OC(O)C(O)C(O)C1O",
    "Hexane (insoluble)": "CCCCCC",
    "Testosterone": "CC12CCC3C(CCC4=CC(=O)CCC34C)C1CCC2O",
    "A peptide (out of domain)": "NC(CCCNC(N)=N)C(=O)NC(CC(N)=O)C(=O)NC(CCC(O)=O)C(=O)O",
}

# Status colours, one rule for all three states: white text on a dark step of
# that state's own hue. The bright steps cannot carry white text at this size --
# amber #f2a600 measures 2.05:1 and red #ec4647 3.79:1 against the 4.5:1 a
# 0.75rem label needs, and green #008a17 only scraped past at 4.52:1. Darkening
# the fill fixes all three at once (6.72, 6.92, 6.45:1) without splitting them
# into separate treatments, keeps each state on its own hue, and keeps the badge
# filled -- the panel status pill beside it is outlined, so the two stay
# distinguishable by shape rather than by borrowing each other's colours. The
# green and amber steps are the same ones STATUS_STYLE uses as ink, so no new
# colour enters the palette.
DOMAIN_STYLE = {
    "in_domain": ("In domain", "#0a6b14"),
    "borderline": ("Borderline", "#7a5200"),
    "out_of_domain": ("Out of domain", "#b3282a"),
}


# --- Loading ------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_models() -> dict[str, PropertyModel]:
    models = {}
    for name in ENDPOINTS:
        path = ARTIFACT_DIR / f"{name}.joblib"
        if path.exists():
            models[name] = PropertyModel.load(path)
    return models


@st.cache_resource(show_spinner=False)
def load_spaces() -> dict[str, ChemicalSpace]:
    spaces = {}
    for name in ENDPOINTS:
        path = ARTIFACT_DIR / f"{name}_space.joblib"
        if path.exists():
            spaces[name] = ChemicalSpace.load(path)
    return spaces


@st.cache_resource(show_spinner=False)
def load_panel() -> AssayPanel | None:
    try:
        return AssayPanel.load(ARTIFACT_DIR / "tox21_panel")
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def load_report() -> dict:
    if REPORT_PATH.exists():
        return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    return {}


def svg_panel(svg: str, height: int = 340) -> None:
    st.components.v1.html(
        f'<div style="background:{SURFACE};display:flex;justify-content:center">{svg}</div>',
        height=height,
    )


def domain_badge(verdict: str | None) -> str:
    if verdict is None:
        return ""
    text, colour = DOMAIN_STYLE.get(verdict, ("Unknown", TEXT_SECONDARY))
    return (
        f'<span style="background:{colour};color:#fff;padding:2px 8px;'
        f'border-radius:10px;font-size:0.75rem;font-weight:600">{text}</span>'
    )



# --- Panel summary tile -------------------------------------------------------
# Status colours, reserved for state and always shipped with their own label --
# never as colour alone, and never reused as a series hue.
# Each status is a border hue, a light tint to sit on, and an ink dark enough to
# read on that tint. The hue alone as text would fail contrast on white -- amber
# at #f2a600 lands near 2:1, well under the 4.5:1 a small label needs.
# The border is held to 3:1 as well, the floor for non-text parts: it is the only
# thing that makes this pill read as outlined rather than filled, which is how it
# stays distinct from the domain badge beside it, so it is carrying meaning rather
# than decorating. Bright amber #f2a600 was 2.05:1 on the surface -- the same
# failure as the text, one step up the component. Measured on white: 4.52:1 good,
# 4.10:1 warning; on their own tints, 3.74:1 for the warning border.
STATUS_STYLE = {
    "good": ("#008a17", "#e8f5ea", "#0a6b14"),
    "warning": ("#a87300", "#fdf4dd", "#7a5200"),
}


def panel_status_pill(n_flagged: int, n_scored: int) -> str:
    """Outlined, where the domain badge is filled.

    The two sit side by side and mean different things -- this one is the panel's
    verdict, the other is whether the verdict can be trusted at all. As two
    identical green pills they read as one statement, so they are given different
    shapes rather than different colours, which the status palette reserves.
    """
    if n_scored == 0:
        return ""
    if n_flagged == 0:
        text, key = f"Clean across all {n_scored}", "good"
    else:
        text, key = f"{n_flagged} flagged", "warning"
    border, tint, ink = STATUS_STYLE[key]
    return (
        f'<span style="border:1.5px solid {border};background:{tint};color:{ink};'
        f'padding:1px 8px;border-radius:10px;font-size:0.75rem;'
        f'font-weight:600">{text}</span>'
    )


def panel_summary_tile(row: dict) -> str:
    """The twelve-assay verdict as one stat tile.

    The count sits in the text ink rather than in a colour that tracks its value;
    the state is carried by the pill beside it, which says in words what it means.
    """
    n_flagged, n_scored = row["n_flagged"], row["n_scored"]
    scored = [
        (v["probability"], v["label"])
        for v in row["assays"].values()
        if v["probability"] is not None
    ]
    if n_scored == 0:
        body = (
            f"<div style='font-size:1.7rem;font-weight:650;color:{TEXT_PRIMARY};"
            f"line-height:1.2'>--</div>"
        )
        detail = "RDKit could not score this molecule."
    else:
        top_value, top_label = max(scored)
        body = (
            f"<div style='font-size:1.7rem;font-weight:650;color:{TEXT_PRIMARY};"
            f"line-height:1.2'>{n_flagged}"
            f"<span style='font-size:0.8rem;font-weight:400;color:{TEXT_SECONDARY}'>"
            f" of {n_scored} flagged</span></div>"
        )
        detail = f"Highest: {top_label} {top_value:.0%}"
        if n_flagged:
            # A family split of "0 and 0" is noise; it only says something once
            # there is something to split.
            detail += (
                f" · {row['nuclear_receptor_flags']} hormone-receptor, "
                f"{row['stress_response_flags']} stress-response"
            )

    verdict = next(
        (v.get("domain") for v in row["assays"].values() if v.get("domain")), None
    )
    return (
        f"<div style='border:1px solid {GRID};border-radius:8px;"
        f"padding:10px 14px;margin-bottom:8px'>"
        f"<div style='color:{TEXT_SECONDARY};font-size:0.8rem'>"
        f"Tox21 panel (12 assays)</div>"
        f"{body}"
        f"<div style='color:{TEXT_SECONDARY};font-size:0.75rem;margin:4px 0 6px'>"
        f"{detail}</div>"
        f"{panel_status_pill(n_flagged, n_scored)} {domain_badge(verdict)}</div>"
    )


# --- Chemical space map -------------------------------------------------------
def space_chart(
    space: ChemicalSpace,
    endpoint: str,
    query_smiles: str | None,
    neighbours: list[dict],
    query_point: tuple[float, float] | None,
) -> alt.LayerChart:
    """Training molecules in 2D, with the query and its neighbours marked.

    Axes are hidden on purpose: UMAP coordinates carry no units and no
    interpretation, so labelling them would imply a meaning they do not have.
    Position relative to the cloud is the whole message.
    """
    kind = ENDPOINTS[endpoint]["kind"]
    frame = pd.DataFrame(
        {
            "x": space.coords[:, 0],
            "y": space.coords[:, 1],
            "value": space.values,
            "smiles": space.smiles,
        }
    )

    legend_title = LEGEND_TITLES.get(endpoint, space.value_label)
    if kind == "regression":
        colour = alt.Color(
            "value:Q",
            scale=alt.Scale(range=SEQUENTIAL_BLUE),
            legend=alt.Legend(title=legend_title, orient="right"),
        )
    else:
        frame["class"] = np.where(frame["value"] > 0.5, "Active", "Inactive")
        colour = alt.Color(
            "class:N",
            scale=alt.Scale(domain=["Inactive", "Active"], range=[SERIES_1, SERIES_2]),
            legend=alt.Legend(title=legend_title, orient="right"),
        )

    tooltip = [
        alt.Tooltip("smiles:N", title="SMILES"),
        alt.Tooltip("value:Q", title=space.value_label, format=".3f"),
    ]

    def points(data: pd.DataFrame, size: int, opacity: float) -> alt.Chart:
        return (
            alt.Chart(data)
            .mark_circle(size=size, opacity=opacity)
            .encode(
                x=alt.X("x:Q", axis=None),
                y=alt.Y("y:Q", axis=None),
                color=colour,
                tooltip=tooltip,
            )
        )

    if kind == "regression":
        layers = [points(frame, 34, 0.55)]
    else:
        # Actives are ~3.5% of the data. Drawn in one pass they are buried under
        # the inactive mass by z-order alone, which hides the only thing this
        # panel exists to show. Splitting the layers puts them on top at full
        # opacity -- emphasis, not a change to the data.
        inactive = frame[frame["class"] == "Inactive"]
        active = frame[frame["class"] == "Active"]
        layers = [points(inactive, 30, 0.40), points(active, 60, 0.95)]

    # Neighbours get a ring rather than another hue -- the palette's scatter cap
    # is three slots, and shape/stroke is the free channel here.
    if neighbours:
        nb = pd.DataFrame(neighbours)
        layers.append(
            alt.Chart(nb)
            .mark_point(size=150, shape="circle", filled=False, strokeWidth=2.5)
            .encode(
                x="x:Q",
                y="y:Q",
                color=alt.value(TEXT_PRIMARY),
                tooltip=[
                    alt.Tooltip("smiles:N", title="Neighbour"),
                    alt.Tooltip("similarity:Q", title="Tanimoto", format=".3f"),
                    alt.Tooltip("measured_value:Q", title="Measured", format=".3f"),
                ],
            )
        )

    if query_point is not None:
        q = pd.DataFrame(
            {"x": [query_point[0]], "y": [query_point[1]], "smiles": [query_smiles or ""]}
        )
        layers.append(
            alt.Chart(q)
            .mark_point(
                size=700,
                shape="diamond",
                filled=True,
                stroke=SURFACE,
                strokeWidth=3.5,
                opacity=1.0,
            )
            .encode(
                x="x:Q",
                y="y:Q",
                color=alt.value(TEXT_PRIMARY),
                tooltip=[alt.Tooltip("smiles:N", title="Your molecule")],
            )
        )

    return (
        alt.layer(*layers)
        .properties(height=420)
        .configure_view(strokeWidth=0)
        .configure_legend(labelColor=TEXT_SECONDARY, titleColor=TEXT_SECONDARY)
    )


# --- Panels -------------------------------------------------------------------
def single_molecule_panel(models, spaces, panel=None) -> None:
    st.markdown("#### Enter a molecule")
    cols = st.columns([3, 2])
    with cols[1]:
        choice = st.selectbox("Or pick an example", ["--"] + list(EXAMPLES))
    with cols[0]:
        default = EXAMPLES.get(choice, "CC(=O)Oc1ccccc1C(=O)O")
        smiles = st.text_input("SMILES", value=default, key=f"smi_{choice}")

    if not smiles.strip():
        return
    smiles = smiles.strip()

    svg = molecule_svg(smiles, width=420, height=300)
    if svg is None:
        st.error(
            f"RDKit could not parse `{smiles}`. Check for unbalanced rings or brackets."
        )
        return

    left, right = st.columns([1, 1])
    with left:
        svg_panel(svg, height=320)
        dl = drug_likeness_score(smiles)
        if dl.get("valid"):
            st.caption(
                f"QED {dl['qed']:.2f} · MW {dl['mw']:.0f} · logP {dl['logp']:.2f} · "
                f"Lipinski violations {dl['lipinski_violations']}"
            )

    with right:
        st.markdown("##### Predictions")
        panel_row = panel.predict_panel([smiles])[0] if panel is not None else None

        for name, meta in ENDPOINTS.items():
            # The single NR-AR tile used to sit here as one of three equals. It is
            # the second-weakest of the twelve assays (0.762 against a panel mean
            # of 0.819), so as a headline it was the least representative number
            # on the page. The panel answers the same question better.
            if name == "toxicity" and panel_row is not None:
                st.markdown(panel_summary_tile(panel_row), unsafe_allow_html=True)
                continue

            model = models.get(name)
            if model is None:
                continue
            row = model.predict_with_domain([smiles])[0]
            value, verdict = row["value"], row.get("domain")
            shown = "--" if value is None else (
                f"{value:.2f}" if meta["kind"] == "regression" else f"{value:.1%}"
            )
            st.markdown(
                f"<div style='border:1px solid {GRID};border-radius:8px;"
                f"padding:10px 14px;margin-bottom:8px'>"
                f"<div style='color:{TEXT_SECONDARY};font-size:0.8rem'>{meta['label']}</div>"
                f"<div style='font-size:1.7rem;font-weight:650;color:{TEXT_PRIMARY};"
                f"line-height:1.2'>{shown} "
                f"<span style='font-size:0.8rem;font-weight:400;color:{TEXT_SECONDARY}'>"
                f"{meta['unit']}</span></div>"
                f"{domain_badge(verdict)}</div>",
                unsafe_allow_html=True,
            )
            sim = row.get("nearest_training_similarity")
            if verdict == "out_of_domain":
                st.caption(
                    f"↳ Nearest training molecule is only "
                    f"{(sim or 0):.2f} similar. Treat this number as a guess."
                )

    st.divider()
    st.markdown("#### Which fragments drove the prediction")
    st.caption(
        "Red raises the prediction, blue lowers it, shading scaled to this "
        "molecule's strongest atom. Scores come from switching off each atom's "
        "fingerprint bits and re-predicting, so they are a local sensitivity "
        "measure, not an exact decomposition -- they do not sum to the prediction."
    )
    endpoint = st.radio(
        "Endpoint", list(ENDPOINTS), horizontal=True,
        format_func=lambda k: ENDPOINTS[k]["label"], key="attr_endpoint",
    )
    model = models.get(endpoint)
    if model is not None:
        attr = attribute(model, smiles)
        if attr is not None and attr.n_atoms:
            acols = st.columns([1, 1])
            with acols[0]:
                svg_panel(attribution_svg(attr, width=420, height=300), height=320)
            with acols[1]:
                rows = fragment_summary(attr, k=6)
                if rows:
                    st.dataframe(
                        pd.DataFrame(rows)[
                            ["atom_index", "element", "in_ring", "aromatic",
                             "bonded_to", "direction", "score"]
                        ].style.format({"score": "{:+.4f}"}),
                        hide_index=True,
                        use_container_width=True,
                    )

    space = spaces.get(endpoint)
    if space is None:
        st.info(
            "No chemical-space map yet. Build one with "
            "`python -m chemvista.embedding`."
        )
        return

    st.divider()
    st.markdown("#### Where it sits in chemical space")
    neighbours = space.neighbours(smiles, k=8)
    point = space.project(smiles)
    st.caption(
        f"{len(space)} training molecules, projected with {space.method.upper()} on "
        "Morgan fingerprints. Your molecule (diamond) is placed at the "
        "similarity-weighted centre of its nearest neighbours (rings), so it can "
        "never land outside the cloud -- judge novelty from the similarities below, "
        "not from the position."
    )
    st.altair_chart(space_chart(space, endpoint, smiles, neighbours, point),
                    use_container_width=True)

    if neighbours:
        st.markdown("##### Nearest training molecules, and what they actually measured")
        nb = pd.DataFrame(neighbours)[["smiles", "similarity", "measured_value"]]
        st.dataframe(
            nb.style.format({"similarity": "{:.3f}", "measured_value": "{:.3f}"}),
            hide_index=True,
            use_container_width=True,
        )


def batch_panel(models) -> None:
    st.markdown("#### Screen a library")
    st.caption(
        "Upload a CSV with a `smiles` column, or paste one SMILES per line. "
        "Pick what to rank by and which end you care about -- for a screen that "
        "is usually the highest bioactivity, but for a solubility triage it may "
        "be the worst offenders."
    )
    upload = st.file_uploader("CSV with a `smiles` column", type=["csv"])
    pasted = st.text_area("Or paste SMILES, one per line", height=120)

    smiles: list[str] = []
    if upload is not None:
        frame = pd.read_csv(upload)
        col = next((c for c in frame.columns if c.strip().lower() == "smiles"), None)
        if col is None:
            st.error(f"No `smiles` column. Found: {list(frame.columns)}")
            return
        smiles = frame[col].dropna().astype(str).tolist()
    elif pasted.strip():
        smiles = [s.strip() for s in pasted.splitlines() if s.strip()]

    if not smiles:
        return

    rcols = st.columns([2, 1])
    with rcols[0]:
        rank_by = st.selectbox(
            "Rank by", list(ENDPOINTS), format_func=lambda k: ENDPOINTS[k]["label"]
        )
    with rcols[1]:
        direction = st.radio(
            "Show first", ["Highest", "Lowest"], horizontal=True, key="rank_dir"
        )
    with st.spinner(f"Scoring {len(smiles)} molecules"):
        out = pd.DataFrame({"smiles": smiles})
        for name, meta in ENDPOINTS.items():
            model = models.get(name)
            if model is None:
                continue
            rows = model.predict_with_domain(smiles)
            out[meta["label"]] = [r["value"] for r in rows]
            out[f"{meta['label']} domain"] = [r.get("domain") for r in rows]

    target = ENDPOINTS[rank_by]["label"]
    if target in out.columns:
        out = out.sort_values(
            target, ascending=(direction == "Lowest"), na_position="last"
        )

    n_bad = int(out[f"{target} domain"].eq("out_of_domain").sum()) if f"{target} domain" in out else 0
    if n_bad:
        st.warning(
            f"{n_bad} of {len(out)} molecules are outside the "
            f"{ENDPOINTS[rank_by]['label'].lower()} model's domain. "
            "Their scores are extrapolation."
        )

    st.dataframe(out, hide_index=True, use_container_width=True)
    st.download_button(
        "Download ranked CSV",
        out.to_csv(index=False).encode("utf-8"),
        file_name="chemvista_ranked.csv",
        mime="text/csv",
    )


def report_panel() -> None:
    report = load_report()
    if not report:
        st.info("No metrics yet. Run `chemvista-train`.")
        return

    st.markdown("#### Cross-validated performance")
    st.caption(
        "Scaffold-split numbers are the honest ones: molecules sharing a "
        "Bemis-Murcko scaffold never straddle a split, so the test set is "
        "genuinely unfamiliar chemistry. The random-split column is kept beside "
        "it to show how much the easier split flatters the model."
    )

    rows = []
    for name in ENDPOINTS:
        block = report.get(name)
        if not isinstance(block, dict) or "scaffold_split" not in block:
            continue
        m = block["scaffold_split"]["model"]
        r = (block.get("random_split") or {}).get("model", {})
        metric = "RMSE" if "rmse" in m else "ROC-AUC"
        rows.append(
            {
                "Endpoint": ENDPOINTS[name]["label"],
                "Metric": metric,
                "Scaffold split": m.get("rmse", m.get("roc_auc")),
                "Random split": r.get("rmse", r.get("roc_auc")),
                "Molecules": m.get("n"),
            }
        )
    if rows:
        st.dataframe(
            pd.DataFrame(rows).style.format(
                {"Scaffold split": "{:.3f}", "Random split": "{:.3f}"}, na_rep="--"
            ),
            hide_index=True,
            use_container_width=True,
        )

    st.markdown("##### Screening performance (scaffold split)")
    st.caption(
        "At a 3.5% hit rate, answering \"inactive\" to everything scores 96.5% "
        "accuracy. Enrichment is the number that matters: how much richer the "
        "model's top slice is in real hits than a random draw of the same size."
    )
    srows = []
    for name in ("toxicity", "bioactivity"):
        block = report.get(name)
        if not isinstance(block, dict) or "scaffold_split" not in block:
            continue
        m = block["scaffold_split"]["model"]
        srows.append(
            {
                "Endpoint": ENDPOINTS[name]["label"],
                "Enrichment, top 1%": m.get("enrichment_top_1pct"),
                "Hits in top 100": m.get("hits_in_top_100"),
                "Avg precision": m.get("avg_precision"),
                "Calibration error": m.get("calibration_error"),
            }
        )
    if srows:
        st.dataframe(
            pd.DataFrame(srows).style.format(
                {
                    "Enrichment, top 1%": "{:.1f}x",
                    "Avg precision": "{:.3f}",
                    "Calibration error": "{:.3f}",
                },
                na_rep="--",
            ),
            hide_index=True,
            use_container_width=True,
        )

    panel_block = report.get("tox21_panel")
    if isinstance(panel_block, dict) and panel_block.get("assays"):
        st.markdown("##### Every Tox21 assay, both splits")
        st.caption(
            "Twelve assays, each cross-validated under both schemes. The gap "
            "between the two dots is that assay's leak: how much an analog-"
            "series split would have flattered it."
        )
        pchart = panel_performance_chart(panel_block)
        if pchart is not None:
            st.altair_chart(pchart, use_container_width=True)
        cov = panel_block.get("coverage") or {}
        if cov:
            st.caption(
                f"Trained on {cov['n_labels']:,} real labels across "
                f"{cov['n_molecules']:,} molecules "
                f"({cov['label_density']:.0%} of the label matrix). The blanks are "
                f"left blank: only {cov['molecules_with_full_panel']:,} molecules "
                f"were run in all twelve assays, so filling them in or dropping "
                f"them would both cost more than they buy."
            )

    with st.expander("Raw metrics.json"):
        st.json(report)



# --- Tox21 panel --------------------------------------------------------------
def assay_profile_chart(row: dict) -> alt.LayerChart | None:
    """One molecule's twelve assay probabilities, each against its own threshold.

    Colour carries the receptor family, which is nominal -- two hues in fixed
    order, never a ramp. The probability is already encoded by bar length, so a
    second magnitude channel would be redundant. The tick is each assay's tuned
    threshold: a bar reaching past its tick is what "flagged" means, shown
    geometrically rather than asserted.
    """
    records = []
    for assay, info in row["assays"].items():
        if info["probability"] is None:
            continue
        records.append(
            {
                "assay": info["label"],
                "code": assay,
                "family": info["family"],
                "probability": info["probability"],
                "threshold": info["threshold"],
                "flagged": "flagged" if info["flagged"] else "below threshold",
                "description": info["description"],
            }
        )
    if not records:
        return None

    df = pd.DataFrame(records)
    # Group by family, then by probability inside each family: the families stay
    # legible as blocks while the ordering within one still says something.
    order = (
        df.sort_values(["family", "probability"], ascending=[True, False])["assay"]
        .tolist()
    )

    base = alt.Chart(df)
    bars = base.mark_bar(height=16, cornerRadiusEnd=4).encode(
        x=alt.X(
            "probability:Q",
            title="Predicted probability of activity",
            scale=alt.Scale(domain=[0, 1]),
            # Default tick density puts a gridline every 5%: 21 labels under a
            # 12-bar chart, which reads as noise rather than as a scale.
            axis=alt.Axis(format="%", tickCount=6, gridColor=GRID, domainColor=GRID, tickColor=GRID),
        ),
        y=alt.Y(
            "assay:N",
            title=None,
            sort=order,
            # Without an explicit labelLimit Vega clips names to "Androgen
            # recept...", and at 26px a row it silently drops every other label.
            axis=alt.Axis(domainColor=GRID, tickColor=GRID, labelLimit=220, labelFontSize=12),
        ),
        color=alt.Color(
            "family:N",
            title="Assay family",
            scale=alt.Scale(
                domain=["Nuclear receptor", "Stress response"],
                range=[SERIES_1, SERIES_2],
            ),
            legend=alt.Legend(orient="top", direction="horizontal"),
        ),
        tooltip=[
            alt.Tooltip("assay:N", title="Assay"),
            alt.Tooltip("code:N", title="Tox21 code"),
            alt.Tooltip("description:N", title="What it measures"),
            alt.Tooltip("probability:Q", title="Probability", format=".1%"),
            alt.Tooltip("threshold:Q", title="Flag threshold", format=".2f"),
            alt.Tooltip("flagged:N", title="Verdict"),
        ],
    )
    ticks = base.mark_tick(
        color=TEXT_PRIMARY, thickness=2, size=24, opacity=0.8
    ).encode(
        x=alt.X("threshold:Q"),
        y=alt.Y("assay:N", sort=order),
        tooltip=[alt.Tooltip("threshold:Q", title="Flag threshold", format=".2f")],
    )

    return (bars + ticks).properties(height=36 * len(df))


def correlation_heatmap(correlation: dict) -> alt.Chart | None:
    """Which assays co-fire, measured only on molecules run in both.

    The coefficients run from -0.02 to 0.57, so this is a sequential scale, not a
    diverging one: nothing here meaningfully crosses zero, and a diverging ramp
    would invent a polarity the data does not have.
    """
    assays = correlation.get("assays") or []
    phi = correlation.get("phi") or []
    counts = correlation.get("n_co_measured") or []
    if not assays:
        return None

    records = []
    for i, a in enumerate(assays):
        for j, b in enumerate(assays):
            value = phi[i][j]
            if value is None or value != value:
                value = None
            records.append(
                {
                    "row": assay_label(a),
                    "col": assay_label(b),
                    "row_code": a,
                    "col_code": b,
                    "phi": value,
                    "n": counts[i][j] if counts else None,
                    "self": i == j,
                }
            )
    df = pd.DataFrame(records)
    labels = [assay_label(a) for a in assays]

    # Rows carry the readable name; columns carry the Tox21 code. Angled full
    # names overlap at twelve columns and Vega silently drops every other one,
    # which leaves half the matrix unidentifiable. The codes all fit, and the
    # table below maps them.
    return (
        alt.Chart(df[~df["self"]])
        .mark_rect(stroke=SURFACE, strokeWidth=2)
        .encode(
            x=alt.X(
                "col_code:N",
                title=None,
                sort=list(assays),
                axis=alt.Axis(
                    labelAngle=-45, labelLimit=200, domainColor=GRID, tickColor=GRID
                ),
            ),
            y=alt.Y(
                "row:N",
                title=None,
                sort=labels,
                axis=alt.Axis(labelLimit=200, domainColor=GRID, tickColor=GRID),
            ),
            color=alt.Color(
                "phi:Q",
                title="Agreement (phi)",
                scale=alt.Scale(range=SEQUENTIAL_CELLS, domain=[0, 0.6], clamp=True),
                legend=alt.Legend(orient="right", gradientLength=160),
            ),
            tooltip=[
                alt.Tooltip("row_code:N", title="Assay"),
                alt.Tooltip("col_code:N", title="Compared with"),
                alt.Tooltip("phi:Q", title="Phi", format=".3f"),
                alt.Tooltip("n:Q", title="Molecules in both", format=","),
            ],
        )
        .properties(height=440)
    )


def top_correlated_pairs(correlation: dict, top: int = 8) -> pd.DataFrame:
    """The heatmap's table view -- identity is never left to colour alone."""
    assays = correlation.get("assays") or []
    phi = correlation.get("phi") or []
    counts = correlation.get("n_co_measured") or []
    rows = []
    for i in range(len(assays)):
        for j in range(i + 1, len(assays)):
            value = phi[i][j]
            if value is None or value != value:
                continue
            rows.append(
                {
                    "Assay": assay_label(assays[i]),
                    "Co-fires with": assay_label(assays[j]),
                    "Agreement (phi)": value,
                    "Molecules in both": counts[i][j] if counts else None,
                }
            )
    if not rows:
        return pd.DataFrame()
    return (
        pd.DataFrame(rows)
        .sort_values("Agreement (phi)", ascending=False)
        .head(top)
        .reset_index(drop=True)
    )


def panel_performance_chart(panel_block: dict) -> alt.LayerChart | None:
    """Scaffold versus random ROC-AUC for each assay -- the leak, twelve times over.

    Both dots are the same measure on the same scale, so they share one axis. The
    axis starts at 0.5 because that is where a ROC-AUC stops meaning anything, and
    the rule marks it rather than leaving a bare truncated axis.
    """
    assays = panel_block.get("assays") or {}
    records = []
    for assay, block in assays.items():
        scaffold = block["scaffold_split"]["model"].get("roc_auc")
        random = (block.get("random_split") or {}).get("model", {}).get("roc_auc")
        if scaffold is None:
            continue
        label = block.get("label") or assay_label(assay)
        records.append({"assay": label, "split": "Scaffold split", "auc": scaffold, "code": assay})
        if random is not None:
            records.append({"assay": label, "split": "Random split", "auc": random, "code": assay})
    if not records:
        return None

    df = pd.DataFrame(records)
    order = (
        df[df["split"] == "Scaffold split"]
        .sort_values("auc", ascending=False)["assay"]
        .tolist()
    )
    lo = max(0.5, float(df["auc"].min()) - 0.03)
    # Both layers must carry the same scale. Leaving it off the connector layer
    # lets Vega's zero-baseline default win the shared resolve, which stretches
    # the axis to 0-1 and squashes every pair of dots into the same pixel -- the
    # gap this chart exists to show.
    auc_scale = alt.Scale(domain=[lo, 1.0], zero=False, nice=False)
    y_axis = alt.Axis(domainColor=GRID, tickColor=GRID, labelLimit=220, labelFontSize=12)

    connectors = (
        alt.Chart(df)
        .mark_rule(color=GRID, strokeWidth=3)
        .encode(
            y=alt.Y("assay:N", sort=order, title=None, axis=y_axis),
            x=alt.X("min(auc):Q", scale=auc_scale, title="ROC-AUC"),
            x2=alt.X2("max(auc):Q"),
        )
    )
    dots = (
        alt.Chart(df)
        .mark_circle(size=120, stroke=SURFACE, strokeWidth=2)
        .encode(
            y=alt.Y("assay:N", sort=order, title=None, axis=y_axis),
            x=alt.X(
                "auc:Q",
                title="ROC-AUC",
                scale=auc_scale,
                axis=alt.Axis(
                    tickCount=6, gridColor=GRID, domainColor=GRID, tickColor=GRID
                ),
            ),
            color=alt.Color(
                "split:N",
                title="Split",
                scale=alt.Scale(
                    domain=["Scaffold split", "Random split"],
                    range=[SERIES_1, SERIES_2],
                ),
                legend=alt.Legend(orient="top", direction="horizontal"),
            ),
            tooltip=[
                alt.Tooltip("assay:N", title="Assay"),
                alt.Tooltip("code:N", title="Tox21 code"),
                alt.Tooltip("split:N", title="Split"),
                alt.Tooltip("auc:Q", title="ROC-AUC", format=".3f"),
            ],
        )
    )
    # 28px a row drops every other label once the names are at full length.
    return (connectors + dots).properties(height=38 * len(order))


def toxicity_panel(panel: AssayPanel) -> None:
    st.markdown("#### Twelve-assay toxicity profile")
    st.caption(
        "Tox21 measures twelve separate things, and a compound can be clean in "
        "eleven of them. Each assay has its own model, trained only on the "
        "molecules that assay actually measured, and its own flag threshold -- "
        "the assays differ in hit rate by almost six-fold, so one shared cutoff "
        "would be wrong nearly everywhere."
    )

    cols = st.columns([3, 2])
    with cols[1]:
        choice = st.selectbox("Or pick an example", ["--"] + list(EXAMPLES), key="panel_ex")
    with cols[0]:
        default = EXAMPLES.get(choice, "CC12CCC3C(CCC4=CC(=O)CCC34C)C1CCC2O")
        smiles = st.text_input("SMILES", value=default, key=f"panel_smi_{choice}")

    smiles = smiles.strip()
    if not smiles:
        return

    svg = molecule_svg(smiles, width=380, height=260)
    if svg is None:
        st.error(f"RDKit could not parse `{smiles}`.")
        return

    row = panel.predict_panel([smiles])[0]

    left, right = st.columns([3, 2])
    with left:
        svg_panel(svg, height=280)
    with right:
        # The same tile as the Single molecule tab, so the two tabs cannot drift
        # apart on what "flagged" looks like. The earlier version here coloured
        # the count itself by its value, which is a job for the labelled status
        # pill, not for the number's ink.
        st.markdown(panel_summary_tile(row), unsafe_allow_html=True)
        domains = {v.get("domain") for v in row["assays"].values()}
        if "out_of_domain" in domains:
            st.warning(
                "This molecule is outside the Tox21 library's chemistry. The "
                "profile below is extrapolation, not prediction."
            )

    chart = assay_profile_chart(row)
    if chart is not None:
        st.altair_chart(chart, use_container_width=True)
        st.caption(
            "The dark tick on each bar is that assay's flag threshold, tuned on "
            "out-of-fold predictions. A bar reaching past its tick is what "
            "\"flagged\" means."
        )

    st.markdown("##### Every assay, in full")
    table = pd.DataFrame(
        [
            {
                "Assay": info["label"],
                "Code": assay,
                "What it measures": info["description"],
                "Probability": info["probability"],
                "Threshold": info["threshold"],
                "Flagged": "yes" if info["flagged"] else "no",
            }
            for assay, info in row["assays"].items()
        ]
    )
    st.dataframe(
        table.style.format(
            {"Probability": "{:.1%}", "Threshold": "{:.2f}"}, na_rep="--"
        ),
        hide_index=True,
        use_container_width=True,
    )

    if panel.correlation:
        st.markdown("##### Which assays agree with each other")
        st.caption(
            "Measured on the molecules run in both assays of each pair, never on "
            "the union -- scoring a pair over molecules one of them never tested "
            "would mostly measure which assays happened to be run together."
        )
        hm = correlation_heatmap(panel.correlation)
        if hm is not None:
            st.altair_chart(hm, use_container_width=True)
            st.caption(
                "Rows are named in full, columns by their Tox21 code -- the codes "
                "are in the table above. The diagonal is left blank: an assay's "
                "agreement with itself is 1.0 by construction and tells you nothing."
            )
            pairs = top_correlated_pairs(panel.correlation)
            if not pairs.empty:
                cols2 = st.columns([1, 1])
                with cols2[0]:
                    st.dataframe(
                        pairs.style.format(
                            {"Agreement (phi)": "{:.3f}", "Molecules in both": "{:,.0f}"}
                        ),
                        hide_index=True,
                        use_container_width=True,
                    )
                with cols2[1]:
                    st.caption(
                        "The two strongest pairs are the same receptor read two "
                        "ways -- androgen and oestrogen each appear as a whole-"
                        "receptor assay and a ligand-binding-domain assay. The "
                        "panel agreeing with itself there is a sanity check. The "
                        "stress-response assays cluster next, because general "
                        "cytotoxicity trips several damage sensors at once."
                    )


def main() -> None:
    st.set_page_config(page_title="ChemVista", page_icon="⌬", layout="wide")
    st.title("ChemVista")
    st.caption(
        "Molecular property prediction from SMILES, with the evidence behind each "
        "number: which fragments drove it, where the molecule sits among the "
        "training data, and whether the model should be trusted on it at all."
    )

    models = load_models()
    if not models:
        st.error(
            "No trained models in `artifacts/`. Run `chemvista-train` first."
        )
        st.stop()
    missing = [n for n in ENDPOINTS if n not in models]
    if missing:
        st.warning(f"Missing models: {', '.join(missing)}. Some panels are reduced.")

    spaces = load_spaces()
    panel = load_panel()

    names = ["Single molecule", "Toxicity panel", "Batch screening", "Model report"]
    tab1, tab2, tab3, tab4 = st.tabs(names)
    with tab1:
        single_molecule_panel(models, spaces, panel)
    with tab2:
        if panel is None:
            st.info(
                "No Tox21 panel in `artifacts/`. Run "
                "`chemvista-train --panel-only` to train all twelve assays."
            )
        else:
            toxicity_panel(panel)
    with tab3:
        batch_panel(models)
    with tab4:
        report_panel()


main()
