"""Streamlit dashboard: fleet overview, unit detail, alert list, cost-savings view.

Run: ``streamlit run dashboard/app.py``. Needs trained artifacts (``python -m pm.train``).
Fleet = the 100 official TEST engines (truncated before failure); true RUL (RUL_FD001.txt) is shown for validation only.
"""
from __future__ import annotations

import dataclasses

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pm import config, cost, data
from pm.predict import RulPredictor

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
STATUS_ICON = {"red": "🔴 red", "yellow": "🟡 yellow", "green": "🟢 green"}

st.set_page_config(page_title="Turbofan Predictive Maintenance", page_icon="✈️", layout="wide")


def status_for(rul: float) -> str:
    """Traffic-light status (thresholds in config)."""
    return "red" if rul < config.STATUS_RED_RUL else "yellow" if rul < config.STATUS_YELLOW_RUL else "green"


@st.cache_resource
def load_predictor() -> RulPredictor:
    return RulPredictor.load()


@st.cache_data
def load_fleet() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    test = data.load_test()
    preds = pd.read_csv(config.REPORTS_DIR / config.TEST_PREDICTIONS_FILE)
    return test, preds, data.load_test_rul()


@st.cache_data
def load_oof() -> pd.DataFrame:
    return pd.read_csv(config.REPORTS_DIR / config.OOF_PREDICTIONS_FILE)


def fleet_table(test: pd.DataFrame, preds: pd.DataFrame, true_rul: pd.Series) -> pd.DataFrame:
    last = preds.sort_values(["unit", "cycle"]).groupby("unit").tail(1).set_index("unit")
    df = pd.DataFrame(
        {
            "unit": last.index,
            "last_cycle": last["cycle"].to_numpy(),
            "predicted_rul": last["pred_rul"].round(1).to_numpy(),
            "alert_probability": last["alert_proba"].round(3).to_numpy(),
            "true_rul (validation)": true_rul.loc[last.index].to_numpy(),
        }
    )
    df["status"] = df["predicted_rul"].map(lambda r: STATUS_ICON[status_for(r)])
    return df.sort_values("predicted_rul").reset_index(drop=True)


test, preds, true_rul = load_fleet()
table = fleet_table(test, preds, true_rul)
predictor = load_predictor()

st.sidebar.title("✈️ Turbofan PM")
page = st.sidebar.radio("View", ["Fleet overview", "Unit detail", "Alert list", "Cost savings"])
st.sidebar.caption(f"Model: **{predictor.meta['best_model']}** · trained {predictor.meta['train_date'][:10]}")
st.sidebar.caption("Status: 🔴 RUL<%d · 🟡 RUL<%d · 🟢 otherwise" % (config.STATUS_RED_RUL, config.STATUS_YELLOW_RUL))

if page == "Fleet overview":
    st.title("Fleet overview")
    counts = table["status"].value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Engines", len(table))
    c2.metric("🔴 Red", int(counts.get(STATUS_ICON["red"], 0)))
    c3.metric("🟡 Yellow", int(counts.get(STATUS_ICON["yellow"], 0)))
    c4.metric("🟢 Green", int(counts.get(STATUS_ICON["green"], 0)))
    st.dataframe(table, hide_index=True, use_container_width=True, height=520)
    fig = go.Figure(go.Histogram(x=table["predicted_rul"], xbins=dict(size=10), marker_color=BLUE))
    fig.update_layout(title="Distribution of predicted RUL", xaxis_title="predicted RUL (cycles)", yaxis_title="engines", height=320, margin=dict(t=50, b=30))
    st.plotly_chart(fig, use_container_width=True)

elif page == "Unit detail":
    st.title("Unit detail")
    unit = st.selectbox("Engine unit", table["unit"].sort_values().tolist(), index=0)
    u = test[test["unit"] == unit]
    p = preds[preds["unit"] == unit].sort_values("cycle")
    last_cycle = int(u["cycle"].max())
    true_series = (true_rul.loc[unit] + last_cycle - p["cycle"]).clip(upper=config.RUL_CLIP)
    row = table[table["unit"] == unit].iloc[0]
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted RUL", f"{row['predicted_rul']:.0f} cycles")
    m2.metric("Status", row["status"])
    m3.metric("True RUL (validation)", f"{row['true_rul (validation)']:.0f}")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=p["cycle"], y=true_series, name="true RUL (clipped)", line=dict(color=GRAY, dash="dash", width=2)))
    fig.add_trace(go.Scatter(x=p["cycle"], y=p["pred_rul"], name="predicted RUL", line=dict(color=BLUE, width=2)))
    fig.add_hline(y=config.STATUS_RED_RUL, line_color=ORANGE, line_width=1, annotation_text="red zone")
    fig.update_layout(title="Predicted vs true RUL over the observed life", xaxis_title="cycle", yaxis_title="RUL (cycles)", height=360, hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    sensors = st.multiselect("Sensors", predictor.required_columns, default=predictor.required_columns[:4])
    if sensors:
        fig2 = go.Figure()
        for s, color in zip(sensors, [BLUE, ORANGE, AQUA, "#6a4ce2", "#ee7fac", "#008a17", "#f2a600", "#ec4647"] * 2):
            fig2.add_trace(go.Scatter(x=u["cycle"], y=(u[s] - u[s].mean()) / (u[s].std() or 1), name=s, line=dict(color=color, width=1.6)))
        fig2.update_layout(title="Sensor trends (z-scored within this unit)", xaxis_title="cycle", yaxis_title="z-score", height=380, hovermode="x unified")
        st.plotly_chart(fig2, use_container_width=True)
    out = predictor.predict_unit(u)
    st.subheader("Top contributing sensors (SHAP)")
    st.dataframe(pd.DataFrame(out["top_sensors"]), hide_index=True, use_container_width=True)

elif page == "Alert list":
    st.title("Alert list")
    horizon = st.slider("Show engines with predicted RUL below", 10, 100, int(config.STATUS_YELLOW_RUL), 5)
    alerts = table[table["predicted_rul"] < horizon].copy()
    st.write(f"**{len(alerts)}** engines need attention ({(alerts['predicted_rul'] < config.STATUS_RED_RUL).sum()} red).")
    tops = []
    for unit in alerts["unit"]:
        top = predictor.predict_unit(test[test["unit"] == unit], top_k=3)["top_sensors"]
        tops.append(", ".join(f"{t['sensor']} ({t['contribution']:+.1f})" for t in top))
    alerts["top contributing sensors (SHAP, cycles)"] = tops
    st.dataframe(alerts, hide_index=True, use_container_width=True)

else:
    st.title("Cost savings")
    st.warning("All cost inputs are **ASSUMPTIONS** for illustration — adjust them to your own numbers.")
    d = config.COSTS
    cols = st.columns(3)
    unplanned = cols[0].number_input("Unplanned failure cost", value=float(d.unplanned_failure_cost), step=5000.0)
    planned = cols[1].number_input("Planned maintenance cost", value=float(d.planned_maintenance_cost), step=1000.0)
    downtime = cols[2].number_input("Downtime cost / cycle", value=float(d.downtime_cost_per_cycle), step=100.0)
    cols = st.columns(3)
    unp_cycles = cols[0].number_input("Unplanned downtime (cycles)", value=int(d.unplanned_downtime_cycles), step=1)
    pl_cycles = cols[1].number_input("Planned downtime (cycles)", value=int(d.planned_downtime_cycles), step=1)
    lost = cols[2].number_input("Value of useful life / cycle", value=float(d.lost_life_cost_per_cycle), step=10.0)
    threshold = st.slider("Predictive threshold (maintain when predicted RUL <)", 5, 120, config.DEFAULT_RUL_THRESHOLD, 5)
    costs = dataclasses.replace(d, unplanned_failure_cost=unplanned, planned_maintenance_cost=planned, downtime_cost_per_cycle=downtime,
                                unplanned_downtime_cycles=int(unp_cycles), planned_downtime_cycles=int(pl_cycles), lost_life_cost_per_cycle=lost)
    oof = load_oof()
    comp = cost.compare_strategies(oof, threshold, costs)
    show = comp[["strategy", "total_cost", "n_failures", "n_planned", "avg_lost_life_cycles", "savings_vs_run_to_failure_pct", "savings_vs_fixed_pct"]].round(1)
    st.dataframe(show, hide_index=True, use_container_width=True)
    fig = go.Figure()
    for col, name, color in [("unplanned_failure_cost", "Unplanned failures", ORANGE), ("planned_maintenance_cost", "Planned maintenance", BLUE), ("lost_life_cost", "Useful life discarded", AQUA)]:
        fig.add_trace(go.Bar(x=comp["strategy"], y=comp[col], name=name, marker_color=color))
    fig.update_layout(barmode="stack", title="Total cost by strategy (out-of-fold predictions, 100 engines)", yaxis_title="cost (assumed units)", height=380)
    st.plotly_chart(fig, use_container_width=True)
    sweep = cost.threshold_sweep(oof, c=costs)
    fig2 = go.Figure(go.Scatter(x=sweep["threshold"], y=sweep["total_cost"], mode="lines+markers", line=dict(color=BLUE), name="Predictive"))
    fig2.add_hline(y=comp.loc[0, "total_cost"], line_dash="dash", line_color=ORANGE, annotation_text="run-to-failure")
    fig2.add_hline(y=comp.loc[1, "total_cost"], line_dash="dash", line_color=GRAY, annotation_text="best fixed interval")
    fig2.update_layout(title="Threshold sweep", xaxis_title="threshold (cycles)", yaxis_title="total cost", height=360)
    st.plotly_chart(fig2, use_container_width=True)
