"""SmartCart Customer Segmentation: Royal Noir & Gold Streamlit dashboard."""

from __future__ import annotations

import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances

from src.features import (
    EDUCATION_LEVELS,
    MARITAL_STATUSES,
    NUMERIC_FEATURES,
    engineer_features,
    read_customer_csv,
    summarize_segments,
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "segmentation_pipeline.joblib"
DATA_PATH = ROOT / "data" / "raw" / "customers.csv"

GOLD = "#D4AF37"
SEGMENT_COLORS = [
    "#D4AF37",
    "#E0604F",
    "#2FB8A6",
    "#8E7CC3",
    "#4F9FD9",
    "#D9709F",
    "#8FBF5A",
    "#C98B4B",
]
MAX_PLOT_POINTS = 4_000

DEFAULT_PROFILE = {
    "income": 60,
    "spending": 30,
    "orders": 15,
    "age": 45,
    "recency": 50,
    "education": "Graduate",
    "marital": "Partnered",
}
PRESETS: dict[str, dict | None] = {
    "Custom": None,
    "Affluent Connoisseur": dict(
        income=135,
        spending=82,
        orders=28,
        age=46,
        recency=12,
        education="Postgraduate",
        marital="Partnered",
    ),
    "Budget-Savvy Family": dict(
        income=34,
        spending=9,
        orders=9,
        age=41,
        recency=55,
        education="Graduate",
        marital="Partnered",
    ),
    "Young Urban Professional": dict(
        income=68,
        spending=38,
        orders=17,
        age=29,
        recency=21,
        education="Graduate",
        marital="Single",
    ),
    "Lapsed Big Spender": dict(
        income=92,
        spending=61,
        orders=20,
        age=58,
        recency=210,
        education="Postgraduate",
        marital="Single",
    ),
    "Fresh Starter": dict(
        income=24,
        spending=5,
        orders=2,
        age=23,
        recency=9,
        education="Undergraduate",
        marital="Single",
    ),
}

st.set_page_config(
    page_title="SmartCart Customer Segmentation",
    page_icon="👑",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"], .stApp {
  font-family: 'Inter', sans-serif;
}
.stApp {
  background: radial-gradient(1200px 600px at 12% -10%, #1a1626 0%, #0B0B10 55%);
}
[data-testid="stSidebar"] {
  background: #0E0E15;
  border-right: 1px solid #2a2618;
}
#MainMenu, footer {
  visibility: hidden;
}
.block-container {
  padding-top: 2rem;
  max-width: 1280px;
}
.hero h1 {
  font-family: 'Playfair Display', serif;
  font-size: 2.6rem;
  margin: 0;
  background: linear-gradient(90deg, #F5E6A8, #D4AF37 60%, #A8841E);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}
.hero p {
  color: #A9A18A;
  margin: .25rem 0 0 0;
  font-size: 1.02rem;
}
.model-pill {
  display: inline-block;
  margin-top: .7rem;
  padding: .25rem .8rem;
  border-radius: 999px;
  border: 1px solid #5c4d1a;
  color: #D4AF37;
  font-size: .78rem;
  letter-spacing: .04em;
}
.result {
  border: 1px solid var(--accent);
  border-radius: 18px;
  padding: 1.4rem 1.6rem;
  margin: 1.2rem 0;
  background: linear-gradient(135deg, #17161f 0%, #101016 100%);
  box-shadow: 0 0 40px -18px var(--accent);
}
.result .eyebrow {
  color: #8d8671;
  font-size: .75rem;
  letter-spacing: .18em;
  text-transform: uppercase;
}
.result .name {
  font-family: 'Playfair Display', serif;
  font-size: 2rem;
  color: var(--accent);
  margin: .2rem 0;
}
.result .tag {
  color: #CFC8B2;
}
.result .action {
  margin-top: .8rem;
  padding-top: .8rem;
  border-top: 1px solid #2a2a33;
  color: #EDE6D2;
}
.result .action b {
  color: var(--accent);
}
.kpi {
  background: #14141C;
  border: 1px solid #25252f;
  border-radius: 14px;
  padding: .9rem 1.1rem;
}
.kpi .v {
  font-family: 'Playfair Display', serif;
  font-size: 1.7rem;
  color: #F5E6A8;
}
.kpi .l {
  color: #8d8671;
  font-size: .72rem;
  letter-spacing: .12em;
  text-transform: uppercase;
}
.section {
  font-family: 'Playfair Display', serif;
  font-size: 1.5rem;
  color: #F5E6A8;
  margin: 1.8rem 0 .6rem;
}
.persona {
  background: #14141C;
  border: 1px solid #25252f;
  border-top: 3px solid var(--accent);
  border-radius: 14px;
  padding: 1rem 1.1rem;
  height: 100%;
}
.persona.active {
  border-color: var(--accent);
  box-shadow: 0 0 28px -12px var(--accent);
}
.persona .rank {
  color: var(--accent);
  font-size: .7rem;
  letter-spacing: .18em;
}
.persona .nm {
  font-family: 'Playfair Display', serif;
  font-size: 1.2rem;
  color: #F3ECD6;
  margin: .15rem 0 .3rem;
}
.persona .tg {
  color: #A9A18A;
  font-size: .85rem;
  min-height: 2.4rem;
}
.persona .st {
  display: flex;
  gap: 1.1rem;
  margin-top: .7rem;
  flex-wrap: wrap;
}
.persona .st div {
  color: #8d8671;
  font-size: .68rem;
  text-transform: uppercase;
  letter-spacing: .08em;
}
.persona .st span {
  display: block;
  color: #EDE6D2;
  font-size: 1.05rem;
  letter-spacing: 0;
  text-transform: none;
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# Cached loaders
# --------------------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_pipeline(path: str, modified: float):
    return joblib.load(path)


@st.cache_data(show_spinner="Reading customer data...")
def load_local_cohort(path: str, modified: float) -> pd.DataFrame:
    return read_customer_csv(path)


@st.cache_data(show_spinner="Reading uploaded CSV...")
def load_uploaded_cohort(content: bytes) -> pd.DataFrame:
    return read_customer_csv(io.BytesIO(content))


@st.cache_data(show_spinner="Segmenting customers...")
def analyse_features(_pipeline, modified: float, features: pd.DataFrame):
    labels = _pipeline.predict(features)
    matrix = _pipeline.named_steps["preprocess"].transform(features)
    pca = PCA(n_components=3, random_state=42).fit(matrix)
    return labels, pca.transform(matrix), pca


# --------------------------------------------------------------------------------------
# Persona logic
# --------------------------------------------------------------------------------------
PERSONAS: dict[str, tuple[str, str]] = {
    "Gold Tier Elites": (
        "Top income, top spend, frequent orders.",
        "Launch invite-only rewards, early access, and concierge service.",
    ),
    "Premium Loyalists": (
        "Strong income and consistently above-average spend.",
        "Reward loyalty with tiered points and exclusive member perks.",
    ),
    "Passionate Enthusiasts": (
        "Spend well above what their income would suggest.",
        "Bundle premium upsells and referral incentives.",
    ),
    "Untapped Affluents": (
        "Strong earning power but modest basket value.",
        "Personalize recommendations and offer premium trials.",
    ),
    "Fading Regulars": (
        "Previously engaged shoppers who are going quiet.",
        "Trigger win-back campaigns with time-limited offers.",
    ),
    "Steady Core": (
        "Balanced, dependable shoppers.",
        "Sustain engagement with loyalty points and cross-sell.",
    ),
    "Reliable Regulars": (
        "Consistent mid-level shoppers with room to grow.",
        "Cross-sell adjacent categories and encourage repeat orders.",
    ),
    "Budget Conscious": (
        "Price-sensitive with lighter, occasional spend.",
        "Lead with value bundles, discounts, and free-shipping thresholds.",
    ),
    "Occasional Browsers": (
        "Low engagement and small baskets; still exploring.",
        "Nurture with onboarding journeys and first-order incentives.",
    ),
}


def persona_candidates(row: pd.Series, overall: pd.Series) -> list[str]:
    """Persona names that fit a segment, best match first."""
    spend = row["spending_score"] / max(overall["spending_score"], 1e-9)
    income = row["annual_income_k"] / max(overall["annual_income_k"], 1e-9)
    recency = row["recency"] / max(overall["recency"], 1e-9)
    if spend >= 1.15 and income >= 1.0:
        return ["Gold Tier Elites", "Premium Loyalists", "Passionate Enthusiasts"]
    if spend >= 1.15:
        return ["Passionate Enthusiasts", "Premium Loyalists"]
    if income >= 1.15 and spend < 0.85:
        return ["Untapped Affluents", "Reliable Regulars"]
    if recency >= 1.25:
        return ["Fading Regulars", "Occasional Browsers"]
    if spend < 0.85:
        return ["Budget Conscious", "Occasional Browsers"]
    return ["Steady Core", "Reliable Regulars"]


def build_segment_meta(profiles: pd.DataFrame) -> pd.DataFrame:
    """Rank segments by spending score and give each a unique persona, label, and color."""
    weights = profiles["customers"].to_numpy(dtype=float)
    if weights.sum() == 0:
        weights = np.ones(len(profiles))
    overall = pd.Series({c: np.average(profiles[c], weights=weights) for c in NUMERIC_FEATURES})
    order = profiles.sort_values("spending_score", ascending=False).index
    used: set[str] = set()
    rows = []
    for rank, seg in enumerate(order, start=1):
        candidates = persona_candidates(profiles.loc[seg], overall)
        # Highest-ranked segments pick first, so every segment ends up with a distinct name.
        name = next((n for n in candidates if n not in used), None)
        if name is None:
            name = next(n for n in PERSONAS if n not in used)
        used.add(name)
        desc, action = PERSONAS[name]
        rows.append(
            {
                "segment": seg,
                "rank": rank,
                "persona": name,
                "description": desc,
                "action": action,
                "label": f"S{rank} · {name}",
                "color": SEGMENT_COLORS[(rank - 1) % len(SEGMENT_COLORS)],
            }
        )
    return pd.DataFrame(rows).set_index("segment")


# --------------------------------------------------------------------------------------
# UI helpers
# --------------------------------------------------------------------------------------
def style_figure(fig: go.Figure, height: int = 520) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        font=dict(color="#CFC8B2"),
        legend=dict(title="", bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def apply_preset() -> None:
    preset = PRESETS.get(st.session_state["preset"])
    if preset:
        for key, value in preset.items():
            st.session_state[f"sim_{key}"] = value


def mark_custom() -> None:
    st.session_state["preset"] = "Custom"


def kpi(value: str, label: str) -> str:
    return f'<div class="kpi"><div class="v">{value}</div><div class="l">{label}</div></div>'


for _key, _value in DEFAULT_PROFILE.items():
    st.session_state.setdefault(f"sim_{_key}", _value)
st.session_state.setdefault("preset", "Custom")

# --------------------------------------------------------------------------------------
# Load model
# --------------------------------------------------------------------------------------
if not MODEL_PATH.exists():
    st.error("No trained model found. Train one first, then reload this page.")
    st.code(
        "uv run python -m src.train --data data/raw/customers.csv "
        "--output models/segmentation_pipeline.joblib",
        language="bash",
    )
    st.stop()

model_mtime = MODEL_PATH.stat().st_mtime
pipeline = load_pipeline(str(MODEL_PATH), model_mtime)
preprocessor = pipeline.named_steps["preprocess"]
clusterer = pipeline.named_steps["cluster"]
report = getattr(clusterer, "report_", None)

# --------------------------------------------------------------------------------------
# Sidebar: live customer simulator
# --------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 👑 Live Customer Simulator")
    st.selectbox("Preset archetype", list(PRESETS), key="preset", on_change=apply_preset)
    st.slider("Yearly income ($k)", 5, 200, key="sim_income", on_change=mark_custom)
    st.slider("Spending level (0–100)", 0, 100, key="sim_spending", on_change=mark_custom)
    st.slider("Total orders", 0, 60, key="sim_orders", on_change=mark_custom)

    uploaded = None
    with st.expander("Optional: Fine-Tune Extra Profile Details or Upload Your Own CSV"):
        st.slider("Customer age", 18, 95, key="sim_age", on_change=mark_custom)
        st.slider("Days since last order", 0, 365, key="sim_recency", on_change=mark_custom)
        st.selectbox("Education", EDUCATION_LEVELS, key="sim_education", on_change=mark_custom)
        st.selectbox("Marital status", MARITAL_STATUSES, key="sim_marital", on_change=mark_custom)
        st.divider()
        uploaded = st.file_uploader("Customer CSV", type=["csv", "tsv", "txt"])

# --------------------------------------------------------------------------------------
# Resolve cohort (upload > local file > none) and compute analytics
# --------------------------------------------------------------------------------------
raw_cohort, cohort_source = None, None
if uploaded is not None:
    try:
        raw_cohort, cohort_source = load_uploaded_cohort(uploaded.getvalue()), "uploaded CSV"
    except Exception as exc:  # noqa: BLE001 - surface any parser error to the user
        st.sidebar.error(f"Could not read that file: {exc}")
if raw_cohort is None and DATA_PATH.exists():
    raw_cohort = load_local_cohort(str(DATA_PATH), DATA_PATH.stat().st_mtime)
    cohort_source = "data/raw/customers.csv"

features = labels = coords = pca = None
using_sample = False
if raw_cohort is not None:
    features = engineer_features(raw_cohort)
    unmapped = [c for c in NUMERIC_FEATURES if features[c].notna().sum() == 0]
    if unmapped:
        st.warning(
            "These engineered fields could not be derived from the CSV and were imputed: "
            + ", ".join(unmapped)
        )
elif report and report.get("sample") is not None:
    # Deployed apps have no raw CSV, so fall back to the sample bundled with the model.
    features, cohort_source, using_sample = report["sample"], "the model's built-in sample", True
if features is not None:
    labels, coords, pca = analyse_features(pipeline, model_mtime, features)

segment_ids = list(clusterer.classes_)
model_profiles = report["profiles"] if report else None
if features is not None and not using_sample:
    profiles = summarize_segments(features, labels).reindex(segment_ids)
    if model_profiles is not None:
        profiles = profiles.fillna(model_profiles.reindex(segment_ids))
    profiles["customers"] = profiles["customers"].fillna(0)
elif model_profiles is not None:
    profiles = model_profiles.reindex(segment_ids)
else:
    st.error("This model has no stored profiles and no customer data is available.")
    st.stop()
meta = build_segment_meta(profiles)

# --------------------------------------------------------------------------------------
# Score the simulated customer
# --------------------------------------------------------------------------------------
sim_raw = pd.DataFrame(
    [
        {
            "age": st.session_state["sim_age"],
            "annual_income_k": st.session_state["sim_income"],
            "spending_score": st.session_state["sim_spending"],
            "total_purchases": st.session_state["sim_orders"],
            "recency": st.session_state["sim_recency"],
            "education": st.session_state["sim_education"],
            "marital_status": st.session_state["sim_marital"],
        }
    ]
)
sim_features = engineer_features(sim_raw)
sim_matrix = preprocessor.transform(sim_features)
sim_segment = pipeline.predict(sim_features)[0]
distances = np.sort(pairwise_distances(sim_matrix, clusterer.cluster_centers_)[0])
fit_strength = 1.0 - distances[0] / distances[1] if len(distances) > 1 and distances[1] > 0 else 1.0
sim_meta = meta.loc[sim_segment]
sim_profile = profiles.loc[sim_segment]

# --------------------------------------------------------------------------------------
# Header and live result
# --------------------------------------------------------------------------------------
pill = "Model not annotated"
if report:
    algo = report["algorithm"].capitalize()
    pill = f"{algo} · k={report['k']} · silhouette {report['silhouette']:.3f}"
st.markdown(
    f'<div class="hero"><h1>SmartCart Customer Segmentation</h1>'
    f"<p>Understand who your customers are and how to serve each one best.</p>"
    f'<span class="model-pill">{pill}</span></div>',
    unsafe_allow_html=True,
)

st.markdown(
    f'<div class="result" style="--accent:{sim_meta["color"]}">'
    f'<div class="eyebrow">Simulated customer belongs to · Segment {sim_meta["rank"]} '
    f"· fit {fit_strength:.0%}</div>"
    f'<div class="name">{sim_meta["persona"]}</div>'
    f'<div class="tag">{sim_meta["description"]}</div>'
    f'<div class="action"><b>Recommended play:</b> {sim_meta["action"]}</div></div>',
    unsafe_allow_html=True,
)

cols = st.columns(5)
comparisons = [
    ("Income ($k)", st.session_state["sim_income"], sim_profile["annual_income_k"]),
    ("Spending score", st.session_state["sim_spending"], sim_profile["spending_score"]),
    ("Orders", st.session_state["sim_orders"], sim_profile["total_purchases"]),
    ("Age", st.session_state["sim_age"], sim_profile["age"]),
    ("Days since order", st.session_state["sim_recency"], sim_profile["recency"]),
]
for col, (label, value, segment_avg) in zip(cols, comparisons, strict=True):
    col.metric(
        label, f"{value:,.0f}", f"{value - segment_avg:+.0f} vs segment avg", delta_color="off"
    )

# --------------------------------------------------------------------------------------
# KPI row
# --------------------------------------------------------------------------------------
total = int(profiles["customers"].sum())
weights = profiles["customers"].to_numpy(dtype=float)
weights = weights if weights.sum() else np.ones(len(profiles))
kpis = [
    (f"{total:,}", "Customers analysed"),
    (str(len(segment_ids)), "Segments"),
    (f"${np.average(profiles['annual_income_k'], weights=weights):,.0f}k", "Avg yearly income"),
    (f"{np.average(profiles['spending_score'], weights=weights):.0f}/100", "Avg spending score"),
    (f"{report['silhouette']:.2f}" if report else "n/a", "Silhouette score"),
]
for col, (value, label) in zip(st.columns(5), kpis, strict=True):
    col.markdown(kpi(value, label), unsafe_allow_html=True)

# --------------------------------------------------------------------------------------
# Persona cards
# --------------------------------------------------------------------------------------
st.markdown('<div class="section">Customer Personas</div>', unsafe_allow_html=True)
ranked = meta.sort_values("rank")
for start in range(0, len(ranked), 4):
    chunk = ranked.iloc[start : start + 4]
    for col, (seg, info) in zip(st.columns(4), chunk.iterrows(), strict=False):
        p = profiles.loc[seg]
        share = p["customers"] / total if total else 0
        active = " active" if seg == sim_segment else ""
        col.markdown(
            f'<div class="persona{active}" style="--accent:{info["color"]}">'
            f'<div class="rank">SEGMENT {info["rank"]}</div>'
            f'<div class="nm">{info["persona"]}</div>'
            f'<div class="tg">{info["description"]}</div>'
            f'<div class="st"><div><span>{share:.0%}</span>of customers</div>'
            f"<div><span>${p['annual_income_k']:,.0f}k</span>income</div>"
            f"<div><span>{p['spending_score']:.0f}</span>spend score</div>"
            f"<div><span>{p['total_purchases']:.0f}</span>orders</div></div></div>",
            unsafe_allow_html=True,
        )

# --------------------------------------------------------------------------------------
# Charts and tables
# --------------------------------------------------------------------------------------
st.markdown('<div class="section">Segment Explorer</div>', unsafe_allow_html=True)
if features is None:
    st.info(
        "Add `data/raw/customers.csv` or upload a CSV in the left panel to unlock the 2D map, "
        "3D view, distribution charts, and full table. The simulator above already works from "
        "the statistics stored in the trained model."
    )
else:
    if using_sample:
        st.caption(
            f"Charts show a representative sample of {len(features):,} of {total:,} customers. "
            "Upload a CSV in the left panel to analyse your own data."
        )
    else:
        st.caption(f"Analytics based on {len(features):,} customers from {cohort_source}.")
    label_of = meta["label"]
    color_map = dict(zip(meta["label"], meta["color"], strict=True))
    order = list(ranked["label"])
    sample = np.random.default_rng(42).permutation(len(features))[:MAX_PLOT_POINTS]
    plot_df = pd.DataFrame(coords[sample], columns=["PC1", "PC2", "PC3"])
    plot_df["Segment"] = pd.Series(labels[sample]).map(label_of).to_numpy()
    sim_xyz = pca.transform(sim_matrix)[0]
    var = pca.explained_variance_ratio_

    tab_2d, tab_3d, tab_dist, tab_table = st.tabs(
        ["2D Map", "3D View", "Group Size & Spend Spread", "Full Numbers Table"]
    )

    with tab_2d:
        fig = px.scatter(
            plot_df,
            x="PC1",
            y="PC2",
            color="Segment",
            color_discrete_map=color_map,
            category_orders={"Segment": order},
            opacity=0.7,
        )
        fig.add_trace(
            go.Scatter(
                x=[sim_xyz[0]],
                y=[sim_xyz[1]],
                mode="markers",
                name="Simulated customer",
                marker=dict(symbol="star", size=20, color=GOLD, line=dict(color="white", width=2)),
            )
        )
        fig.update_xaxes(title=f"PC1 ({var[0]:.0%} of variance)")
        fig.update_yaxes(title=f"PC2 ({var[1]:.0%} of variance)")
        st.plotly_chart(style_figure(fig), width="stretch")

    with tab_3d:
        fig = px.scatter_3d(
            plot_df,
            x="PC1",
            y="PC2",
            z="PC3",
            color="Segment",
            color_discrete_map=color_map,
            category_orders={"Segment": order},
            opacity=0.75,
        )
        fig.update_traces(marker_size=3)
        fig.add_trace(
            go.Scatter3d(
                x=[sim_xyz[0]],
                y=[sim_xyz[1]],
                z=[sim_xyz[2]],
                mode="markers",
                name="Simulated customer",
                marker=dict(
                    symbol="diamond", size=9, color=GOLD, line=dict(color="white", width=2)
                ),
            )
        )
        st.plotly_chart(style_figure(fig, height=600), width="stretch")

    with tab_dist:
        left, right = st.columns(2)
        sizes = pd.DataFrame(
            {
                "Segment": ranked["label"].to_numpy(),
                "Customers": profiles.loc[ranked.index, "customers"].astype(int).to_numpy(),
            }
        )
        bar = px.bar(
            sizes,
            x="Segment",
            y="Customers",
            color="Segment",
            color_discrete_map=color_map,
            text="Customers",
            title="Group size",
        )
        bar.update_layout(showlegend=False)
        left.plotly_chart(style_figure(bar, height=440), width="stretch")

        spread = features.assign(Segment=pd.Series(labels, index=features.index).map(label_of))
        box = px.box(
            spread,
            x="Segment",
            y="spending_score",
            color="Segment",
            color_discrete_map=color_map,
            category_orders={"Segment": order},
            title="Spend spread",
            points=False,
        )
        box.update_layout(showlegend=False)
        box.update_yaxes(title="Spending score (0–100)")
        right.plotly_chart(style_figure(box, height=440), width="stretch")

    with tab_table:
        table = pd.DataFrame(
            {
                "Segment": ranked["label"],
                "Customers": profiles.loc[ranked.index, "customers"].astype(int),
                "Share": profiles.loc[ranked.index, "customers"] / total,
                "Avg income ($k)": profiles.loc[ranked.index, "annual_income_k"],
                "Avg spending score": profiles.loc[ranked.index, "spending_score"],
                "Avg orders": profiles.loc[ranked.index, "total_purchases"],
                "Avg age": profiles.loc[ranked.index, "age"],
                "Avg days since order": profiles.loc[ranked.index, "recency"],
            }
        ).reset_index(drop=True)
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={"Share": st.column_config.NumberColumn(format="percent")},
        )
        st.download_button(
            "Download table as CSV",
            table.round(3).to_csv(index=False).encode(),
            file_name="segment_summary.csv",
            mime="text/csv",
        )

st.caption("SmartCart Customer Segmentation · Built with scikit-learn, Plotly, and Streamlit.")
