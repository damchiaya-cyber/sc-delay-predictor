"""SC Delay Predictor - Streamlit dashboard.

    streamlit run app.py

Scoring is done by src.predict (the same code used everywhere else) and risk
thresholds come from src.common, so numbers here always match the rest of
the project.
"""
import json
import math
from datetime import date, datetime, time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.common import (
    FEATURES_CSV, FIGURES_DIR, HIGH_RISK_THRESHOLD, MEDIUM_RISK_THRESHOLD, METRICS_PATH, TARGET,
)
from src.predict import known_routes, load_artifact, predict_batch, predict_delay_risk

st.set_page_config(page_title="Supply Chain Delay Predictor", page_icon="📦", layout="wide")

# ---------------------------------------------------------------------------
# Identity: "Dispatch Desk" - ink navy + warm paper, hot-magenta accent.
# Risk colours (green / amber / red) are reserved for the model's verdict only.
# ---------------------------------------------------------------------------
PALETTE = {
    "navy": "#0B1F3A", "paper": "#F5EEE1", "sand": "#E8DDC8", "card": "#FFFBF3",
    "accent": "#FF2E88", "muted": "#5A6577", "low": "#17795A", "medium": "#F2A900", "high": "#C1121F",
}
DISPLAY_STACK = "'Bebas Neue', 'Oswald', 'Arial Narrow', sans-serif"
FONT_IMPORT = (
    "@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue"
    "&family=Inter:wght@400;500;600;700&display=swap');"
)

CSS = """
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { visibility: hidden; }
[data-testid="stHeader"] { background: transparent; }
.stApp { background: var(--paper); color: var(--navy); }
.stApp, .stApp p, .stApp label, .stApp input, .stApp li, .stApp button,
.stApp [data-baseweb="select"] div { font-family: 'Inter', sans-serif; }
.stApp .block-container { max-width: 1240px; padding-top: 1.5rem; padding-bottom: 3rem; }

[data-testid="stSidebar"] { background: var(--sand); border-right: 2px solid var(--navy); }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    font-family: var(--display); font-weight: 400; text-transform: uppercase;
    letter-spacing: 0.04em; color: var(--navy);
}
[data-testid="stSidebar"] h2 { font-size: 2rem; line-height: 1; }
[data-testid="stSidebar"] h3 { font-size: 1.35rem; margin-top: 0.8rem; padding-top: 0.7rem; border-top: 2px solid var(--navy); }
[data-testid="stWidgetLabel"] p {
    font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.12em; color: var(--navy);
}

.stApp .hero { position: relative; overflow: hidden; background: var(--navy); color: var(--paper); padding: 2rem 2.4rem 2.1rem; margin-bottom: 1.2rem; }
.hero-kicker { font-size: 0.75rem; font-weight: 700; letter-spacing: 0.24em; text-transform: uppercase; color: var(--accent); }
.stApp .hero h1 {
    font-family: var(--display); font-weight: 400; color: var(--paper);
    font-size: clamp(3.4rem, 9vw, 6.6rem); line-height: 0.9; letter-spacing: 0.01em;
    padding: 0; margin: 0.5rem 0 1rem; text-transform: uppercase;
}
.stApp .hero h1 em { font-style: normal; color: var(--accent); }
.hero-lede { max-width: 36rem; margin: 0 0 1.2rem; font-size: 1rem; line-height: 1.55; color: #D7D0BF; }
.hero-tags { display: flex; flex-wrap: wrap; gap: 0.5rem; }
.hero-tag { border: 1px solid rgba(245, 238, 225, 0.5); padding: 0.25rem 0.7rem; font-size: 0.7rem; font-weight: 600; letter-spacing: 0.14em; text-transform: uppercase; }
.hero-ghost {
    position: absolute; right: 1.5rem; bottom: -2.4rem; pointer-events: none;
    font-family: var(--display); font-size: 15rem; line-height: 1;
    color: transparent; -webkit-text-stroke: 2px rgba(245, 238, 225, 0.16);
}
@media (max-width: 800px) { .hero-ghost { display: none; } .stApp .hero { padding: 1.4rem 1.3rem 1.5rem; } }

.notice { background: var(--card); border: 2px solid var(--accent); padding: 0.7rem 1.1rem; margin-bottom: 1.4rem; font-size: 0.88rem; }

.sec { display: flex; align-items: baseline; gap: 0.7rem; margin: 0 0 0.7rem; }
.sec-n { font-family: var(--display); font-size: 1.15rem; letter-spacing: 0.1em; color: var(--accent); }
.sec-t { font-family: var(--display); font-size: 2.1rem; line-height: 1; letter-spacing: 0.02em; text-transform: uppercase; color: var(--navy); }
.sec-sub { margin: -0.3rem 0 0.6rem; font-size: 0.85rem; color: var(--muted); }
.sec-gap { height: 1.6rem; }

.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 0.9rem; margin-bottom: 1.8rem; }
.kpi { background: var(--card); border: 2px solid var(--navy); padding: 0.9rem 1.1rem; }
.kpi-label { font-size: 0.68rem; font-weight: 700; letter-spacing: 0.14em; text-transform: uppercase; color: var(--muted); }
.kpi-value { font-family: var(--display); font-size: clamp(1.6rem, 2.2vw, 2.4rem); line-height: 1.1; color: var(--navy); white-space: nowrap; }
.kpi-sub { font-size: 0.78rem; color: var(--muted); }

.manifest { background: var(--card); border: 2px solid var(--navy); padding: 0.5rem 1.3rem; }
.manifest-row { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; padding: 0.6rem 0; border-bottom: 1px solid rgba(11, 31, 58, 0.18); }
.manifest-row:last-child { border-bottom: none; }
.manifest-label { font-size: 0.72rem; font-weight: 600; letter-spacing: 0.12em; text-transform: uppercase; color: var(--muted); }
.manifest-value { font-size: 1rem; font-weight: 700; font-variant-numeric: tabular-nums; text-align: right; }

.verdict { background: var(--v-bg); color: var(--v-fg); border: 2px solid var(--navy); padding: 1.2rem 1.5rem 1.4rem; margin-top: 0.4rem; }
.verdict-label { font-size: 0.72rem; font-weight: 700; letter-spacing: 0.2em; text-transform: uppercase; opacity: 0.85; }
.verdict-level { font-family: var(--display); font-size: 3rem; line-height: 1; letter-spacing: 0.02em; text-transform: uppercase; margin: 0.15rem 0 0.4rem; }
.verdict-text { font-size: 1.02rem; font-weight: 500; line-height: 1.45; }

.foot { margin-top: 2.2rem; padding-top: 1rem; border-top: 2px solid var(--navy); font-size: 0.8rem; color: var(--muted); }
"""

# One entry per risk level returned by src.predict: label, colour, text colour, advice.
LEVELS = {
    "HIGH": ("High risk", PALETTE["high"], "#FFFFFF",
             "This shipment is likely to miss its SLA. Consider another dispatch slot or expediting."),
    "MEDIUM": ("Medium risk", PALETTE["medium"], PALETTE["navy"],
               "Elevated delay risk. Worth a check-in with the carrier before dispatch."),
    "LOW": ("Low risk", PALETTE["low"], "#FFFFFF", "Low risk. No action needed."),
}


def inject_css() -> None:
    root = ":root{" + "".join(f"--{k}:{v};" for k, v in PALETTE.items()) + f"--display:{DISPLAY_STACK};" + "}"
    minified = "".join(line.strip() for line in CSS.splitlines())
    st.markdown(f"<style>{FONT_IMPORT}{root}{minified}</style>", unsafe_allow_html=True)


def section(number: str, title: str) -> None:
    st.markdown(f'<div class="sec"><span class="sec-n">{number}</span><span class="sec-t">{title}</span></div>',
                unsafe_allow_html=True)


def show_chart(fig) -> None:
    """Render a Plotly figure full-width, across Streamlit versions."""
    config = {"displayModeBar": False}
    try:
        st.plotly_chart(fig, width="stretch", theme=None, config=config)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, theme=None, config=config)


def show_image(path, caption: str) -> None:
    if not path.exists():
        st.info(f"{path.name} not found. Run `python run_pipeline.py` to create it.")
        return
    try:
        st.image(str(path), caption=caption, width="stretch")
    except TypeError:
        st.image(str(path), caption=caption, use_column_width=True)


def kpi(label: str, value: str, sub: str) -> str:
    return (f'<div class="kpi"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>')


inject_css()

st.markdown(
    '<div class="hero"><div class="hero-kicker">Supply Chain &amp; Logistics</div>'
    "<h1>Delay <em>Predictor</em></h1>"
    '<p class="hero-lede">Estimates the risk that a German FMCG shipment misses its SLA, '
    "from route, carrier, dispatch time and weather.</p>"
    '<div class="hero-tags"><span class="hero-tag">Synthetic data</span>'
    '<span class="hero-tag">SLA watch</span><span class="hero-tag">XGBoost</span></div>'
    '<div class="hero-ghost" aria-hidden="true">SLA</div></div>'
    '<div class="notice"><b>Portfolio demo.</b> Shipments are simulated, so these predictions illustrate '
    "the workflow and are not real-world forecasts.</div>",
    unsafe_allow_html=True,
)

try:
    artifact = load_artifact()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

routes = known_routes()
ranges = artifact["training_ranges"]

# ---------------------------------------------------------------------------
# Sidebar inputs
# ---------------------------------------------------------------------------
st.sidebar.header("Shipment")


def route_label(route_id: str) -> str:
    r = routes.loc[route_id]
    return f"{r['origin_hub_id'][4:]} to {r['destination_hub_id'][4:]} ({r['distance_km']:.0f} km)"


route_id = st.sidebar.selectbox("Route", list(routes.index), format_func=route_label)
carrier_name = st.sidebar.selectbox("Carrier", artifact["carriers"])

st.sidebar.subheader("Dispatch schedule")
dispatch_date = st.sidebar.date_input("Planned dispatch date", value=date.today())
dispatch_hour = st.sidebar.slider("Planned dispatch hour", 0, 23, 14)
planned_dispatch = datetime.combine(dispatch_date, time(dispatch_hour))

st.sidebar.subheader("Weather at origin hub")
rain_max = math.floor(ranges["precipitation_mm"][1] * 10) / 10
wind_max = math.floor(ranges["wind_speed_kmh"][1] * 10) / 10
precipitation_mm = st.sidebar.slider("Rain in dispatch hour (mm)", 0.0, rain_max, 0.0, step=0.1)
wind_speed_kmh = st.sidebar.slider("Wind speed (km/h)", 0.0, wind_max, 10.0, step=0.5)
st.sidebar.caption("Sliders are limited to the weather range the model was trained on.")

tab_predict, tab_data, tab_model = st.tabs(["Predict", "Data explorer", "Model & limitations"])

# ---------------------------------------------------------------------------
# Tab 1: prediction
# ---------------------------------------------------------------------------
with tab_predict:
    try:
        result = predict_delay_risk(route_id, carrier_name, planned_dispatch, precipitation_mm, wind_speed_kmh)
    except ValueError as error:
        st.error(f"Prediction failed: {error}")
        st.stop()

    probability = result["delay_probability"]
    level_label, color, on_color, advice = LEVELS[result["risk_level"]]
    medium_pct, high_pct = MEDIUM_RISK_THRESHOLD * 100, HIGH_RISK_THRESHOLD * 100
    for message in result["warnings"]:
        st.warning(message)

    left, right = st.columns([2, 3], gap="large")

    with left:
        section("01", "Delay risk")
        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%", "valueformat": ".1f",
                    "font": {"size": 56, "family": "Bebas Neue, Oswald, Arial Narrow, sans-serif", "color": PALETTE["navy"]}},
            gauge={
                "axis": {"range": [0, 100], "tickvals": [0, medium_pct, high_pct, 100], "tickwidth": 2,
                         "tickcolor": PALETTE["navy"], "tickfont": {"size": 12, "color": PALETTE["navy"]}},
                "bar": {"color": color, "thickness": 0.4},
                "bgcolor": PALETTE["card"], "borderwidth": 2, "bordercolor": PALETTE["navy"],
                "steps": [
                    {"range": [0, medium_pct], "color": "#D5E6DC"},
                    {"range": [medium_pct, high_pct], "color": "#F8E4B0"},
                    {"range": [high_pct, 100], "color": "#EDC3C5"},
                ],
            },
        ))
        gauge.update_layout(height=260, margin=dict(l=30, r=30, t=20, b=10), paper_bgcolor="rgba(0,0,0,0)",
                            font=dict(family="Inter, sans-serif", color=PALETTE["navy"]))
        show_chart(gauge)
        st.markdown(
            f'<div class="verdict" style="--v-bg: {color}; --v-fg: {on_color};">'
            '<div class="verdict-label">Verdict</div>'
            f'<div class="verdict-level">{level_label}</div>'
            f'<div class="verdict-text">{advice}</div></div>',
            unsafe_allow_html=True,
        )

    with right:
        route = routes.loc[route_id]
        sla_buffer = route["sla_max_hours"] - route["expected_duration_hours"]
        speed = route["distance_km"] / route["expected_duration_hours"]
        is_weekend = planned_dispatch.weekday() >= 5
        st.markdown(
            '<div class="kpi-grid">'
            + kpi("SLA buffer", f"+{sla_buffer:.1f} h", "Slack before the SLA is breached")
            + kpi("Planned speed", f"{speed:.0f} km/h", "Distance / expected duration")
            + kpi("Day type", "Weekend" if is_weekend else "Weekday", f"{planned_dispatch:%A} dispatch")
            + "</div>",
            unsafe_allow_html=True,
        )

        section("02", "Route manifest")
        rows = [
            ("Route", route_label(route_id)),
            ("Carrier", carrier_name),
            ("Expected duration", f"{route['expected_duration_hours']:.1f} hrs"),
            ("SLA window", f"{route['sla_max_hours']:.1f} hrs"),
            ("Dispatch", f"{planned_dispatch:%a %d %b, %H:00}"),
            ("Rain / wind", f"{precipitation_mm:.1f} mm / {wind_speed_kmh:.0f} km/h"),
        ]
        rows_html = "".join(
            f'<div class="manifest-row"><span class="manifest-label">{label}</span>'
            f'<span class="manifest-value">{value}</span></div>' for label, value in rows
        )
        st.markdown(f'<div class="manifest">{rows_html}</div>', unsafe_allow_html=True)

    st.markdown('<div class="sec-gap"></div>', unsafe_allow_html=True)
    section("03", "Risk by dispatch hour")
    st.markdown(
        '<div class="sec-sub">Same route, carrier, date and weather; only the dispatch hour changes. '
        "Computed with the same model and thresholds as the verdict above.</div>",
        unsafe_allow_html=True,
    )
    what_if = pd.DataFrame({
        "route_id": route_id, "carrier_name": carrier_name,
        "planned_dispatch": [datetime.combine(dispatch_date, time(h)) for h in range(24)],
        "precipitation_mm": precipitation_mm, "wind_speed_kmh": wind_speed_kmh,
    })
    by_hour = predict_batch(what_if)
    bar_colors = [LEVELS[level][1] for level in by_hour["risk_level"]]
    hours_fig = go.Figure(go.Bar(
        x=list(range(24)), y=by_hour["delay_probability"] * 100, marker_color=bar_colors,
        marker_line_color=[PALETTE["navy"] if h == dispatch_hour else "rgba(0,0,0,0)" for h in range(24)],
        marker_line_width=3, hovertemplate="%{x}:00 - %{y:.1f}%<extra></extra>",
    ))
    hours_fig.add_hline(y=medium_pct, line_dash="dot", line_color=PALETTE["muted"])
    hours_fig.add_hline(y=high_pct, line_dash="dot", line_color=PALETTE["muted"])
    hours_fig.update_layout(
        height=300, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=PALETTE["navy"]), bargap=0.25,
        xaxis=dict(title="Planned dispatch hour (selected hour outlined)", tickmode="linear", dtick=1),
        yaxis=dict(title="Violation probability (%)", range=[0, 100], gridcolor="rgba(11,31,58,0.12)"),
    )
    show_chart(hours_fig)

# ---------------------------------------------------------------------------
# Tab 2: exploratory analysis
# ---------------------------------------------------------------------------
with tab_data:
    section("04", "Data explorer")
    if FEATURES_CSV.exists():
        data = pd.read_csv(FEATURES_CSV, parse_dates=["planned_dispatch"])
        rush = data["dispatch_hour"].isin([7, 8, 9, 16, 17, 18]) & (data["dispatch_dayofweek"] < 5)
        st.markdown(
            '<div class="kpi-grid">'
            + kpi("Shipments", f"{len(data):,}", "synthetic")
            + kpi("Period", f"{data['planned_dispatch'].min():%d %b} - {data['planned_dispatch'].max():%d %b}", "planned dispatch")
            + kpi("SLA violations", f"{data[TARGET].mean():.1%}", "of all shipments")
            + kpi("Weekday rush hours", f"{data.loc[rush, TARGET].mean():.0%}", f"vs {data.loc[~rush, TARGET].mean():.0%} otherwise")
            + "</div>",
            unsafe_allow_html=True,
        )
    else:
        st.info("Processed data not found. Run `python run_pipeline.py` first.")
    show_image(FIGURES_DIR / "violation_by_hour.png", "Violation rate by planned dispatch hour")
    show_image(FIGURES_DIR / "violation_by_route_carrier.png", "Violation rate by route and carrier")
    show_image(FIGURES_DIR / "violation_by_weather.png", "Violation rate by weather (off-peak shipments only)")

# ---------------------------------------------------------------------------
# Tab 3: model quality and limitations
# ---------------------------------------------------------------------------
with tab_model:
    section("05", "Model & limitations")
    if not METRICS_PATH.exists():
        st.info("metrics.json not found. Run `python run_pipeline.py` first.")
    else:
        m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        d, x = m["data"], m["xgboost"]
        st.markdown(
            f"Trained on the first **{d['n_train']:,}** shipments and tested on the most recent "
            f"**{d['n_test']:,}** ({d['violation_rate_test']:.1%} violations). "
            f"ROC-AUC 95% interval for XGBoost (bootstrap): {x['roc_auc_ci95_bootstrap'][0]:.3f} - {x['roc_auc_ci95_bootstrap'][1]:.3f}."
        )
        comparison = pd.DataFrame(
            [
                {"Model": "XGBoost", **{k: x[k] for k in ("roc_auc", "pr_auc", "brier")}},
                {"Model": "Logistic regression", **m["logistic_regression"]},
                {"Model": "Prevalence only (no skill)", **m["prevalence_baseline"]},
            ]
        ).rename(columns={"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "brier": "Brier (lower is better)"})
        st.dataframe(comparison.round(3), hide_index=True)

        st.markdown("**Risk levels on the test set**: do the labels mean what they say?")
        levels = pd.DataFrame(m["risk_levels"]).rename(columns={
            "risk_level": "Risk level", "n_shipments": "Shipments",
            "observed_violation_rate": "Observed violation rate", "mean_predicted_probability": "Mean predicted"})
        st.dataframe(levels.round(3), hide_index=True)

        hi, med = x["at_high_risk_threshold"], x["at_medium_risk_threshold"]
        st.markdown(
            f"Flagging only HIGH (probability >= {hi['threshold']:.2f}): precision {hi['precision']:.0%}, recall {hi['recall']:.0%}. "
            f"Flagging MEDIUM and HIGH (>= {med['threshold']:.2f}): precision {med['precision']:.0%}, recall {med['recall']:.0%}."
        )

        importance = pd.Series({k: v["mean"] for k, v in m["permutation_importance_roc_auc"].items()}).sort_values()
        importance_fig = go.Figure(go.Bar(x=importance.values, y=importance.index, orientation="h", marker_color=PALETTE["navy"]))
        importance_fig.update_layout(
            height=300, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif", color=PALETTE["navy"]),
            xaxis=dict(title="Drop in test ROC-AUC when the feature is shuffled", gridcolor="rgba(11,31,58,0.12)"),
        )
        show_chart(importance_fig)
        show_image(FIGURES_DIR / "model_evaluation.png", "ROC curve and calibration on the test set")

        weather = m["weather_ablation"]
        st.markdown(
            "**Limitations**\n"
            "- All shipments are **simulated**. The model recovers the simulator's rules (rush hours, carriers, "
            "rain); it says nothing about real-world accuracy.\n"
            f"- A plain logistic regression performs about as well as XGBoost here, and weather adds almost nothing "
            f"(ROC-AUC {weather['roc_auc_with_weather']:.3f} with vs {weather['roc_auc_without_weather']:.3f} without), "
            "because the 15-day weather window was calm and dry.\n"
            "- Weather is the observed value at dispatch time; a real system would use a forecast.\n"
            "- Only 4 routes, 5 carriers and 15 days of data; weekend patterns rest on few examples."
        )

st.markdown(
    '<div class="foot">Model: XGBoost classifier trained on synthetic German FMCG shipments. '
    "Predictions are estimates, not guarantees.</div>",
    unsafe_allow_html=True,
)
