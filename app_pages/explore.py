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
    fmt_money,
    fmt_pct,
    load_sessions,
    page_header,
    section_header,
    with_title,
)
from webmining.config import TARGET_COLUMN

dataset = st.session_state.get("dataset", "synthetic")
sessions = load_sessions(dataset)
is_synthetic = dataset == "synthetic"

page_header(
    "Explore",
    f"Session explorer · {dataset_label(dataset)}",
    "Filter the cleaned sessions, compare converters with non-converters and inspect the exact rows behind the model.",
)

# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------

filter_cols = st.columns([1.2, 1.2, 1.6, 1.4])
with filter_cols[0]:
    sources = sessions["traffic_source"].astype(str).value_counts().index.tolist()
    chosen_sources = st.multiselect("Traffic source", sources, placeholder="All sources")
with filter_cols[1]:
    dimension = "device_type" if sessions["device_type"].nunique() > 1 else "visitor_type"
    values = sessions[dimension].astype(str).value_counts().index.tolist()
    chosen_values = st.multiselect(dimension.replace("_", " ").title(), values, placeholder="All")
with filter_cols[2]:
    outcome = st.segmented_control(
        "Outcome",
        ["All", "Converted", "Not converted"],
        default="All",
        label_visibility="visible",
    )
with filter_cols[3]:
    if is_synthetic and sessions["start_time"].notna().any():
        min_day = sessions["start_time"].min().date()
        max_day = sessions["start_time"].max().date()
        date_range = st.date_input("Date range", value=(min_day, max_day), min_value=min_day, max_value=max_day)
    else:
        date_range = None
        st.caption("The UCI extract has no timestamps, so date filtering is unavailable.")

filtered = sessions.copy()
if chosen_sources:
    filtered = filtered[filtered["traffic_source"].isin(chosen_sources)]
if chosen_values:
    filtered = filtered[filtered[dimension].isin(chosen_values)]
if outcome == "Converted":
    filtered = filtered[filtered[TARGET_COLUMN] == 1]
elif outcome == "Not converted":
    filtered = filtered[filtered[TARGET_COLUMN] == 0]
if date_range and isinstance(date_range, (tuple, list)) and len(date_range) == 2 and filtered["start_time"].notna().any():
    start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]) + pd.Timedelta(days=1)
    filtered = filtered[(filtered["start_time"] >= start) & (filtered["start_time"] < end)]

if filtered.empty:
    st.warning("No sessions match the current filters.", icon=":material/filter_alt_off:")
    st.stop()

# ---------------------------------------------------------------------------
# KPIs
# ---------------------------------------------------------------------------

kpis = st.columns(5 if is_synthetic else 4)
kpis[0].metric("Sessions", fmt_int(len(filtered)), help=f"of {fmt_int(len(sessions))} total")
kpis[1].metric(
    "Purchase rate",
    fmt_pct(filtered[TARGET_COLUMN].mean()),
    delta=f"{(filtered[TARGET_COLUMN].mean() - sessions[TARGET_COLUMN].mean()) * 100:+.1f} pp vs all"
    if len(filtered) < len(sessions)
    else None,
)
if is_synthetic:
    kpis[2].metric("Revenue", fmt_money(float(filtered["revenue"].sum())))
    kpis[3].metric("Median pages", f"{filtered['n_pageviews'].median():.0f}")
    kpis[4].metric("Median duration", f"{filtered['duration_min'].median():.1f} min")
else:
    kpis[2].metric("Median pages", f"{filtered['n_pageviews'].median():.0f}")
    kpis[3].metric("Median duration", f"{filtered['duration_min'].median():.1f} min")

st.write("")

# ---------------------------------------------------------------------------
# Distribution helpers
# ---------------------------------------------------------------------------


def distribution_option(column: str, bins: np.ndarray, label: str, unit: str = "") -> dict:
    converted = filtered.loc[filtered[TARGET_COLUMN] == 1, column].clip(bins[0], bins[-1])
    not_converted = filtered.loc[filtered[TARGET_COLUMN] == 0, column].clip(bins[0], bins[-1])
    c_counts, _ = np.histogram(converted, bins=bins)
    n_counts, _ = np.histogram(not_converted, bins=bins)
    c_share = c_counts / max(c_counts.sum(), 1) * 100
    n_share = n_counts / max(n_counts.sum(), 1) * 100
    labels = [f"{bins[i]:g}–{bins[i + 1]:g}{unit}" for i in range(len(bins) - 1)]
    return {
        **chart_base(),
        "legend": {
            "data": ["Converted", "Not converted"],
            "right": 0,
            "top": 0,
            "itemWidth": 10,
            "itemHeight": 10,
            "textStyle": {"color": COLORS["slate"], "fontSize": 11},
        },
        "tooltip": {**chart_base()["tooltip"], "trigger": "axis"},
        "xAxis": {"type": "category", "data": labels, **axis_style()},
        "yAxis": {"type": "value", "name": "% of group", "nameTextStyle": {"color": COLORS["slate"]}, **axis_style()},
        "series": [
            {
                "name": "Converted",
                "type": "bar",
                "data": np.round(c_share, 2).tolist(),
                "itemStyle": {"color": COLORS["primary"], "borderRadius": [3, 3, 0, 0]},
                "barGap": "12%",
            },
            {
                "name": "Not converted",
                "type": "bar",
                "data": np.round(n_share, 2).tolist(),
                "itemStyle": {"color": "#CBD5E1", "borderRadius": [3, 3, 0, 0]},
            },
        ],
    }


tab_engagement, tab_drivers, tab_table = st.tabs(
    [":material/insights: Engagement", ":material/percent: Conversion drivers", ":material/table_rows: Session browser"]
)

with tab_engagement:
    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        section_header("Pageviews per session", "Distribution within each outcome group.")
        bins = np.array([1, 2, 3, 4, 5, 6, 7, 8, 10, 13, 30])
        st.echarts_chart(
            with_title(distribution_option("n_pageviews", bins, "Pageviews"), "Pageviews per session"),
            height=320,
            alt="Histogram comparing pageviews for converted and non-converted sessions.",
        )
    with col_b:
        section_header("Time on site", "Distribution of session duration, in minutes.")
        bins = np.array([0, 0.25, 0.5, 1, 2, 3, 5, 8, 12, 20, 60])
        st.echarts_chart(
            with_title(distribution_option("duration_min", bins, "Duration", "m"), "Session duration"),
            height=320,
            alt="Histogram comparing session duration for converted and non-converted sessions.",
        )

    section_header("Engagement versus outcome", "Median values by outcome, with the difference in plain numbers.")
    compare_cols = ["n_pageviews", "unique_pages", "duration_min", "pages_per_min"]
    if dataset == "uci":
        compare_cols += ["product_related", "page_values", "bounce_rates"]
    rows = []
    for column in compare_cols:
        if column not in filtered:
            continue
        conv = filtered.loc[filtered[TARGET_COLUMN] == 1, column]
        non = filtered.loc[filtered[TARGET_COLUMN] == 0, column]
        rows.append(
            {
                "Feature": column.replace("_", " "),
                "Converted": round(float(conv.median()), 2),
                "Not converted": round(float(non.median()), 2),
                "Difference": round(float(conv.median() - non.median()), 2),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

with tab_drivers:
    categorical = [
        c
        for c in ["traffic_source", "device_type", "browser", "country", "visitor_type", "month", "campaign"]
        if c in filtered and filtered[c].nunique() > 1
    ]
    numeric = [
        c
        for c in ["n_pageviews", "duration_min", "pages_per_min", "recency_days", "conversion_history", "page_values", "exit_rates"]
        if c in filtered and filtered[c].notna().sum() > 20
    ]
    left, right = st.columns([1, 1], gap="large")
    with left:
        section_header("Categorical lift", "Conversion rate and volume for each level.")
        chosen = st.selectbox("Dimension", categorical, index=0, label_visibility="collapsed")
        grouped = (
            filtered.groupby(chosen, observed=True)
            .agg(sessions=("session_id", "nunique"), rate=(TARGET_COLUMN, "mean"))
            .query("sessions >= 20")
            .sort_values("rate", ascending=False)
            .head(12)
            .reset_index()
        )
        grouped["rate_pct"] = (grouped["rate"] * 100).round(2)
        chart = {
            **chart_base(),
            "dataset": {"source": grouped[[chosen, "rate_pct", "sessions"]].to_dict("records")},
            "grid": {"left": 4, "right": 16, "top": 16, "bottom": 8, "containLabel": True},
            "xAxis": {
                "type": "category",
                "axisLabel": {"rotate": 28, "color": COLORS["slate"], "fontSize": 10},
                "axisLine": {"lineStyle": {"color": COLORS["muted"]}},
                "axisTick": {"show": False},
            },
            "yAxis": {"type": "value", "axisLabel": {"formatter": "{value}%"}, **axis_style()},
            "tooltip": {
                **chart_base()["tooltip"],
                "trigger": "item",
                "formatter": "{b}: {@rate_pct}% of {@sessions} sessions",
            },
            "series": [
                {
                    "type": "bar",
                    "encode": {"x": chosen, "y": "rate_pct", "tooltip": ["rate_pct", "sessions"]},
                    "itemStyle": {"color": COLORS["teal"], "borderRadius": [3, 3, 0, 0]},
                    "label": {"show": True, "position": "top", "formatter": "{@rate_pct}%", "fontSize": 9, "color": COLORS["slate"]},
                }
            ],
        }
        st.echarts_chart(chart, height=330, alt=f"Conversion rate by {chosen}.")
    with right:
        section_header("Numerical gradient", "Conversion across deciles of a numeric feature.")
        chosen_num = st.selectbox("Feature", numeric, index=0, label_visibility="collapsed")
        working = filtered[[chosen_num, TARGET_COLUMN]].dropna()
        try:
            working["bucket"] = pd.qcut(working[chosen_num], 8, duplicates="drop")
        except ValueError:
            working["bucket"] = pd.cut(working[chosen_num], 8)
        grouped = (
            working.groupby("bucket", observed=True)
            .agg(sessions=(TARGET_COLUMN, "size"), rate=(TARGET_COLUMN, "mean"))
            .reset_index()
        )
        grouped["label"] = [f"{interval.left:.2g}–{interval.right:.2g}" for interval in grouped["bucket"]]
        grouped["rate_pct"] = (grouped["rate"] * 100).round(2)
        line = {
            **chart_base(),
            "dataset": {"source": grouped[["label", "rate_pct", "sessions"]].to_dict("records")},
            "grid": {"left": 4, "right": 16, "top": 22, "bottom": 8, "containLabel": True},
            "xAxis": {
                "type": "category",
                "axisLabel": {"rotate": 28, "color": COLORS["slate"], "fontSize": 10},
                "axisLine": {"lineStyle": {"color": COLORS["muted"]}},
                "axisTick": {"show": False},
            },
            "yAxis": {"type": "value", "axisLabel": {"formatter": "{value}%"}, **axis_style()},
            "tooltip": {
                **chart_base()["tooltip"],
                "trigger": "axis",
            },
            "series": [
                {
                    "name": "Conversion rate",
                    "type": "line",
                    "smooth": True,
                    "symbolSize": 7,
                    "encode": {"x": "label", "y": "rate_pct"},
                    "lineStyle": {"width": 2.4, "color": COLORS["primary"]},
                    "itemStyle": {"color": COLORS["primary"]},
                    "areaStyle": {"color": "rgba(79, 70, 229, 0.10)"},
                }
            ],
        }
        st.echarts_chart(
            with_title(line, chosen_num.replace("_", " ").title()),
            height=330,
            alt=f"Conversion rate across deciles of {chosen_num}.",
        )

with tab_table:
    section_header("Session browser", "A sample of the underlying rows. Download the filtered set as CSV.")
    columns = [
        "session_id",
        "start_time",
        "n_pageviews",
        "unique_pages",
        "duration_min",
        "traffic_source",
        "device_type",
        "entry_page",
        "exit_page",
        "max_funnel_stage",
        TARGET_COLUMN,
    ]
    if is_synthetic:
        columns += ["revenue", "visitor_type", "past_sessions"]
    available = [c for c in columns if c in filtered.columns]
    display = filtered[available].sort_values(available[1] if available[1] in filtered else "session_id", ascending=False)
    st.dataframe(
        display.head(400),
        hide_index=True,
        width="stretch",
        column_config={
            TARGET_COLUMN: st.column_config.CheckboxColumn("Converted"),
            "duration_min": st.column_config.NumberColumn("Duration (min)", format="%.2f"),
            "revenue": st.column_config.NumberColumn("Revenue", format="$%.2f"),
            "start_time": st.column_config.DatetimeColumn("Started", format="YYYY-MM-DD HH:mm"),
            "max_funnel_stage": st.column_config.NumberColumn("Funnel stage", help="0 = landing, 3 = product, 4 = cart, 5 = checkout"),
        },
    )
    st.download_button(
        "Download filtered sessions",
        data=display.to_csv(index=False).encode("utf-8"),
        file_name=f"beacon_{dataset}_sessions.csv",
        mime="text/csv",
        icon=":material/download:",
    )
    st.caption(f"Showing {min(len(display), 400):,} of {len(display):,} matching sessions.")
