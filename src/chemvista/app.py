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

DOMAIN_STYLE = {
    "in_domain": ("In domain", "#008a17"),
    "borderline": ("Borderline", "#f2a600"),
    "out_of_domain": ("Out of domain", "#ec4647"),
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
def single_molecule_panel(models, spaces) -> None:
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
        for name, meta in ENDPOINTS.items():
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

    with st.expander("Raw metrics.json"):
        st.json(report)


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
    tab1, tab2, tab3 = st.tabs(["Single molecule", "Batch screening", "Model report"])
    with tab1:
        single_molecule_panel(models, spaces)
    with tab2:
        batch_panel(models)
    with tab3:
        report_panel()


main()
