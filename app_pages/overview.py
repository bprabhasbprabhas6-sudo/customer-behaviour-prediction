from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from webmining.app_utils import (
    COLORS,
    axis_style,
    chart_base,
    dataset_label,
    fmt_int,
    fmt_metric,
    fmt_money,
    fmt_pct,
    insight,
    load_metrics,
    load_mining,
    load_sessions,
    page_header,
    section_header,
    with_title,
)
from webmining.config import TARGET_COLUMN

dataset = st.session_state.get("dataset", "synthetic")
sessions = load_sessions(dataset)
mining = load_mining(dataset)
metrics = load_metrics(dataset)
summary = mining["metrics_summary"]
is_synthetic = dataset == "synthetic"

st.markdown(
    f"""
    <div class="page-head">
      <div class="eyebrow">Executive overview</div>
      <h1>{dataset_label(dataset)}</h1>
      <p>How visitors arrive, how far they travel and which sessions are worth
      acting on — summarised from {fmt_int(summary['n_sessions'])} cleaned sessions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# KPI row
# ---------------------------------------------------------------------------

kpi_cols = st.columns(5 if is_synthetic else 4)
with kpi_cols[0]:
    st.metric(
        "Sessions",
        fmt_int(summary["n_sessions"]),
        help="Sessions after removing bots, failed requests and duplicate hits.",
    )
with kpi_cols[1]:
    st.metric(
        "Purchase rate",
        fmt_pct(summary["conversion_rate"]),
        help=f"Holdout rate {fmt_pct(metrics['test_positive_rate'])} · base rate across all sessions.",
    )
if is_synthetic:
    with kpi_cols[2]:
        st.metric("Revenue", fmt_money(summary["revenue"]), help="Sum of attributed order values.")
    with kpi_cols[3]:
        st.metric("Pages / session", f"{summary['avg_pages']:.1f}", help="Mean pageviews per session.")
    with kpi_cols[4]:
        st.metric("Bounce rate", fmt_pct(summary["bounce_rate"]), help="Share of single-page sessions.")
else:
    with kpi_cols[2]:
        st.metric("Pages / session", f"{summary['avg_pages']:.1f}", help="Mean pageviews per session.")
    with kpi_cols[3]:
        st.metric("Bounce rate", fmt_pct(summary["bounce_rate"]), help="Share of single-page sessions.")

st.write("")

# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def trend_option() -> tuple[dict, str]:
    base = chart_base()
    base["tooltip"] = {**base["tooltip"], "trigger": "axis"}
    base["legend"] = {
        "data": ["Sessions", "Purchase rate"],
        "right": 0,
        "top": 0,
        "itemWidth": 10,
        "itemHeight": 10,
        "textStyle": {"color": COLORS["slate"], "fontSize": 11},
    }
    if is_synthetic:
        frame = sessions.dropna(subset=["start_time"]).copy()
        frame["label"] = frame["start_time"].dt.strftime("%b %d")
        daily = (
            frame.groupby("label", observed=True)
            .agg(sessions=("session_id", "nunique"), rate=(TARGET_COLUMN, "mean"))
            .reset_index()
        )
        daily["rate"] = (daily["rate"] * 100).round(2)
        return (
            {
                **base,
                "dataset": {"source": daily.to_dict("records")},
                "xAxis": {"type": "category", **axis_style(), "boundaryGap": False},
                "yAxis": [
                    {"type": "value", **axis_style(), "name": "Sessions", "nameTextStyle": {"color": COLORS["slate"]}},
                    {
                        "type": "value",
                        **axis_style(),
                        "name": "Rate (%)",
                        "nameTextStyle": {"color": COLORS["slate"]},
                        "splitLine": {"show": False},
                    },
                ],
                "series": [
                    {
                        "name": "Sessions",
                        "type": "bar",
                        "encode": {"x": "label", "y": "sessions"},
                        "itemStyle": {"color": "#E0E7FF", "borderRadius": [3, 3, 0, 0]},
                    },
                    {
                        "name": "Purchase rate",
                        "type": "line",
                        "yAxisIndex": 1,
                        "smooth": True,
                        "showSymbol": False,
                        "encode": {"x": "label", "y": "rate"},
                        "lineStyle": {"width": 2.4, "color": COLORS["teal"]},
                        "itemStyle": {"color": COLORS["teal"]},
                    },
                ],
            },
            "Sessions and purchase rate over time",
        )

    frame = sessions.copy()
    frame["month"] = pd.Categorical(frame["month"], categories=MONTH_ORDER, ordered=True)
    grouped = (
        frame.groupby("month", observed=True)
        .agg(sessions=("session_id", "nunique"), rate=(TARGET_COLUMN, "mean"))
        .reset_index()
    )
    grouped["rate"] = (grouped["rate"] * 100).round(2)
    grouped["label"] = grouped["month"].astype(str)
    return (
        {
            **base,
            "dataset": {"source": grouped[["label", "sessions", "rate"]].to_dict("records")},
            "xAxis": {"type": "category", **axis_style()},
            "yAxis": [
                {"type": "value", **axis_style(), "name": "Sessions", "nameTextStyle": {"color": COLORS["slate"]}},
                {
                    "type": "value",
                    **axis_style(),
                    "name": "Rate (%)",
                    "nameTextStyle": {"color": COLORS["slate"]},
                    "splitLine": {"show": False},
                },
            ],
            "series": [
                {
                    "name": "Sessions",
                    "type": "bar",
                    "encode": {"x": "label", "y": "sessions"},
                    "itemStyle": {"color": "#E0E7FF", "borderRadius": [3, 3, 0, 0]},
                },
                {
                    "name": "Purchase rate",
                    "type": "line",
                    "yAxisIndex": 1,
                    "smooth": True,
                    "encode": {"x": "label", "y": "rate"},
                    "lineStyle": {"width": 2.4, "color": COLORS["teal"]},
                    "itemStyle": {"color": COLORS["teal"]},
                },
            ],
        },
        "Sessions and purchase rate by month",
    )


left, right = st.columns([2.15, 1], gap="large")
with left:
    option, title = trend_option()
    section_header(title, "Bars show traffic; the line shows the share of visits that end in a purchase.")
    st.echarts_chart(
        with_title(option, title),
        height=330,
        alt="Combo chart of sessions and purchase rate over time.",
    )

with right:
    with st.container(border=True):
        st.markdown("**Model signal**")
        st.caption(
            f"{metrics['best_model']} · {metrics['split']['type']} split · "
            f"{metrics['n_test']:,} holdout sessions"
        )
        c1, c2 = st.columns(2)
        c1.metric("ROC-AUC", fmt_metric(metrics["holdout"]["roc_auc"]))
        c2.metric("PR-AUC", fmt_metric(metrics["holdout"]["pr_auc"]))
        c3, c4 = st.columns(2)
        c3.metric("F1", fmt_metric(metrics["holdout"]["f1"]))
        c4.metric("Lift @10%", f"{metrics['curves']['lift']['lift_at_10']:.1f}x")
        st.caption(
            "Targeting the top decile captures "
            f"{fmt_pct(metrics['curves']['lift']['capture_at_10'])} of all buyers."
        )
        st.page_link("app_pages/model_lab.py", label="Open the model lab", icon=":material/arrow_forward:")

    st.write("")
    drivers = metrics.get("shap", {}).get("mean_abs", [])[:5]
    if drivers:
        with st.container(border=True):
            st.markdown("**Top model drivers**")
            st.caption("Mean absolute SHAP contribution, aggregated to input features.")
            labels = [d["feature"].replace("_", " ") for d in reversed(drivers)]
            values = [d["mean_abs_shap"] for d in reversed(drivers)]
            st.echarts_chart(
                {
                    **chart_base(),
                    "grid": {"left": 4, "right": 12, "top": 8, "bottom": 4, "containLabel": True},
                    "xAxis": {"type": "value", "show": False},
                    "yAxis": {
                        "type": "category",
                        "data": labels,
                        "axisLine": {"show": False},
                        "axisTick": {"show": False},
                        "axisLabel": {"fontSize": 10, "color": COLORS["ink"]},
                    },
                    "series": [
                        {
                            "type": "bar",
                            "data": values,
                            "itemStyle": {"color": COLORS["primary"], "borderRadius": [0, 4, 4, 0]},
                            "barWidth": 9,
                        }
                    ],
                },
                height=190,
                alt="Top five SHAP feature importances.",
            )

# ---------------------------------------------------------------------------
# Conversion breakdown + funnel
# ---------------------------------------------------------------------------


def breakdown_option() -> dict:
    dimension = (
        "traffic_source"
        if is_synthetic
        else ("visitor_type" if sessions["visitor_type"].nunique() > 1 else "month")
    )
    grouped = (
        sessions.groupby(dimension, observed=True)
        .agg(sessions=("session_id", "nunique"), rate=(TARGET_COLUMN, "mean"))
        .sort_values("sessions", ascending=False)
        .head(8)
        .sort_values("rate")
        .reset_index()
    )
    grouped["rate"] = (grouped["rate"] * 100).round(2)
    grouped["label"] = grouped[dimension].astype(str)
    return {
        **chart_base(),
        "dataset": {"source": grouped[["label", "rate", "sessions"]].to_dict("records")},
        "grid": {"left": 4, "right": 46, "top": 16, "bottom": 8, "containLabel": True},
        "xAxis": {"type": "value", "axisLabel": {"formatter": "{value}%"}, **axis_style()},
        "yAxis": {
            "type": "category",
            "axisLine": {"show": False},
            "axisTick": {"show": False},
            "axisLabel": {"color": COLORS["ink"], "fontSize": 11},
        },
        "tooltip": {
            **chart_base()["tooltip"],
            "trigger": "item",
            "formatter": "{b}: {@rate}% of {@sessions} sessions",
        },
        "series": [
            {
                "type": "bar",
                "encode": {"x": "rate", "y": "label", "tooltip": ["rate", "sessions"]},
                "itemStyle": {"color": COLORS["primary"], "borderRadius": [0, 4, 4, 0]},
                "label": {
                    "show": True,
                    "position": "right",
                    "formatter": "{@rate}%",
                    "color": COLORS["slate"],
                    "fontSize": 10,
                },
                "barWidth": 12,
            }
        ],
    }, dimension.replace("_", " ").title()


chart_cols = st.columns(2, gap="large")
with chart_cols[0]:
    option, dim_label = breakdown_option()
    section_header(f"Conversion by {dim_label.lower()}", "Minimum 1 session per group; top eight groups shown.")
    st.echarts_chart(
        with_title(option, f"Conversion by {dim_label.lower()}"),
        height=310,
        alt=f"Horizontal bar chart of conversion rate by {dim_label}.",
    )

with chart_cols[1]:
    funnel = mining.get("funnel") or []
    if funnel and any(row["sessions"] for row in funnel):
        section_header("Purchase funnel", "Share of sessions that reach each stage of the journey.")
        colors = ["#4F46E5", "#6366F1", "#0EA5E9", "#38BDF8", "#F59E0B", "#F43F5E"]
        data = [
            {
                "name": row["stage"],
                "value": row["sessions"],
                "itemStyle": {"color": colors[i % len(colors)]},
            }
            for i, row in enumerate(funnel)
        ]
        st.echarts_chart(
            with_title(
                {
                    **chart_base(),
                    "tooltip": {**chart_base()["tooltip"], "trigger": "item", "formatter": "{b}: {c} sessions"},
                    "series": [
                        {
                            "type": "funnel",
                            "left": "4%",
                            "width": "88%",
                            "top": 44,
                            "bottom": 8,
                            "minSize": "22%",
                            "sort": "descending",
                            "gap": 3,
                            "label": {
                                "show": True,
                                "position": "inside",
                                "color": "white",
                                "fontSize": 11,
                                "formatter": "{b} · {c}",
                            },
                            "data": data,
                        }
                    ],
                },
                "Purchase funnel",
            ),
            height=310,
            alt="Funnel chart of sessions reaching each purchase stage.",
        )
    else:
        section_header("What this dataset can answer", "The UCI data is already session-level.")
        st.markdown(
            """
            <div class="hero">
              <h3>No click paths in the public dataset</h3>
              <p>The UCI extract stores aggregate page counts and durations, not the
              ordered page sequence. Beacon still trains and explains a purchase
              model, but navigation mining stays in the synthetic workspace.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.page_link("app_pages/mining.py", label="See session segmentation", icon=":material/arrow_forward:")

# ---------------------------------------------------------------------------
# Automated highlights
# ---------------------------------------------------------------------------


def best_group(column: str, minimum: int = 50) -> tuple[str, float] | None:
    if column not in sessions:
        return None
    grouped = sessions.groupby(column, observed=True).agg(
        n=("session_id", "nunique"), rate=(TARGET_COLUMN, "mean")
    )
    grouped = grouped[grouped["n"] >= minimum]
    if grouped.empty:
        return None
    name = grouped["rate"].idxmax()
    return str(name), float(grouped.loc[name, "rate"])


highlights: list[str] = []
source = best_group("traffic_source")
if source:
    highlights.append(f"**{source[0]}** converts best at **{fmt_pct(source[1])}**, well above the site average.")
device = best_group("device_type") if sessions["device_type"].nunique() > 1 else None
if device:
    highlights.append(f"**{device[0]}** sessions convert at **{fmt_pct(device[1])}**; check the mobile checkout experience.")
visitor = best_group("visitor_type")
if visitor:
    highlights.append(f"**{visitor[0]} visitors** convert at **{fmt_pct(visitor[1])}**.")
if is_synthetic:
    top_path = (mining.get("frequent_paths") or [None])[0]
    if top_path:
        highlights.append(
            f"The path **{top_path['label']}** appears in {fmt_pct(top_path['support'])} of sessions "
            f"and converts at {fmt_pct(top_path['conversion_rate'])}."
        )
else:
    highlights.append(
        f"The strongest single predictor is **{metrics['shap']['mean_abs'][0]['feature'].replace('_', ' ')}**, "
        "consistent with published results on this dataset."
    )

section_header("What stands out", "Automated highlights computed from the current dataset.")
cols = st.columns(len(highlights))
for col, text in zip(cols, highlights, strict=False):
    with col:
        st.markdown(
            f'<div class="hero" style="height:100%"><p style="color:#0F172A;font-size:0.9rem">{text}</p></div>',
            unsafe_allow_html=True,
        )

st.caption(
    "All figures describe the processed dataset. Model metrics come from a holdout set that was never used for training or calibration."
)
