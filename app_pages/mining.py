from __future__ import annotations

import pandas as pd
import streamlit as st

from webmining.app_utils import (
    COLORS,
    SERIES_COLORS,
    axis_style,
    chart_base,
    dataset_label,
    fmt_int,
    fmt_pct,
    load_mining,
    page_header,
    section_header,
    with_title,
)
from webmining.config import PAGE_TYPE_LABELS

dataset = st.session_state.get("dataset", "synthetic")
mining = load_mining(dataset)
report_ready = mining.get("page_mining_available", False)
is_synthetic = dataset == "synthetic"

page_header(
    "Pattern mining",
    "Web usage mining",
    "Frequent page combinations, navigation paths, a Markov next-page model and behavioural segments — all mined from the clickstream without external ML libraries.",
)

associations = mining.get("associations", {})
paths = mining.get("frequent_paths", [])
markov_eval = mining.get("markov_evaluation", {})
clusters = mining.get("clusters", {})
customers = mining.get("customers", {})

metrics = st.columns(4)
metrics[0].metric("Association rules", fmt_int(len(associations.get("rules", []))), help="Single-consequent rules above the support and confidence floors.")
metrics[1].metric("Frequent paths", fmt_int(len(paths)), help="Repeated 2–4 page n-grams.")
metrics[2].metric("Markov top-1", fmt_pct(markov_eval.get("top1")) if report_ready else "—", help="Next-page accuracy on held-out traffic.")
metrics[3].metric(
    "Behaviour segments",
    fmt_int(clusters.get("k")) if clusters.get("available") else "—",
    help=f"Silhouette {clusters.get('silhouette', '—')}" if clusters.get("available") else None,
)

if not report_ready:
    st.info(
        "The UCI extract has no ordered page sequence, so association rules, paths and the Markov "
        "chain are unavailable. Session segmentation is still shown below.",
        icon=":material/info:",
    )

tabs = st.tabs(
    [
        ":material/route: Funnel & paths",
        ":material/join_inner: Association rules",
        ":material/alt_route: Markov chain",
        ":material/scatter_plot: Session segments",
        ":material/groups: Customer segments",
    ]
)

# ---------------------------------------------------------------------------
# Funnel and paths
# ---------------------------------------------------------------------------
with tabs[0]:
    funnel = mining.get("funnel") or []
    if funnel and any(row["sessions"] for row in funnel):
        left, right = st.columns([1, 1.15], gap="large")
        with left:
            section_header("Funnel", "Maximum stage reached by each session.")
            colors = ["#4F46E5", "#6366F1", "#0EA5E9", "#38BDF8", "#F59E0B", "#F43F5E"]
            st.echarts_chart(
                {
                    **chart_base(),
                    "tooltip": {**chart_base()["tooltip"], "trigger": "item", "formatter": "{b}: {c} sessions"},
                    "series": [
                        {
                            "type": "funnel",
                            "left": "2%",
                            "width": "92%",
                            "top": 12,
                            "bottom": 8,
                            "minSize": "20%",
                            "gap": 3,
                            "label": {
                                "show": True,
                                "position": "inside",
                                "color": "white",
                                "fontSize": 11,
                                "formatter": "{b} · {c}",
                            },
                            "data": [
                                {
                                    "name": row["stage"],
                                    "value": row["sessions"],
                                    "itemStyle": {"color": colors[i % len(colors)]},
                                }
                                for i, row in enumerate(funnel)
                            ],
                        }
                    ],
                },
                height=340,
                alt="Purchase funnel chart.",
            )
        with right:
            section_header("Most frequent paths", "Paths are counted once per session; lift compares their conversion rate with the overall rate.")
            if paths:
                table = pd.DataFrame(
                    [
                        {
                            "Path": row["label"],
                            "Sessions": row["count"],
                            "Support": row["support"],
                            "Conversion": row["conversion_rate"],
                            "Lift": row["lift_vs_overall"],
                        }
                        for row in paths[:12]
                    ]
                )
                st.dataframe(
                    table,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Support": st.column_config.ProgressColumn("Support", format="percent", min_value=0, max_value=float(table["Support"].max() or 1)),
                        "Conversion": st.column_config.NumberColumn("Conversion", format="percent"),
                        "Lift": st.column_config.NumberColumn("Lift", format="%.2fx"),
                    },
                )
            else:
                st.caption("No path reached the support floor.")
    else:
        st.caption("No navigation data is available for this dataset.")

# ---------------------------------------------------------------------------
# Association rules
# ---------------------------------------------------------------------------
with tabs[1]:
    rules = associations.get("rules", [])
    if rules:
        section_header("Rules worth acting on", "Read as: visitors who saw the antecedent pages also saw the consequent.")
        controls = st.columns([1.4, 1, 1])
        minimum_lift = controls[0].slider("Minimum lift", 1.0, max(8.0, float(max(r["lift"] for r in rules))), 1.0, 0.1)
        minimum_confidence = controls[1].slider("Minimum confidence", 0.0, 1.0, 0.25, 0.05)
        limit = controls[2].slider("Rows", 5, min(60, len(rules)), min(15, len(rules)))
        filtered = [
            r
            for r in rules
            if r["lift"] >= minimum_lift and r["confidence"] >= minimum_confidence
        ]
        if not filtered:
            st.warning("No rules pass those filters.", icon=":material/filter_alt_off:")
        else:
            display = pd.DataFrame(
                [
                    {
                        "If the visitor saw": " + ".join(PAGE_TYPE_LABELS.get(p, p) for p in rule["antecedent"]),
                        "Then": PAGE_TYPE_LABELS.get(rule["consequent"], rule["consequent"]),
                        "Support": rule["support"],
                        "Confidence": rule["confidence"],
                        "Lift": rule["lift"],
                        "Sessions": rule["count"],
                    }
                    for rule in filtered[:limit]
                ]
            )
            st.dataframe(
                display,
                hide_index=True,
                width="stretch",
                column_config={
                    "Support": st.column_config.NumberColumn("Support", format="percent"),
                    "Confidence": st.column_config.NumberColumn("Confidence", format="percent"),
                    "Lift": st.column_config.NumberColumn("Lift", format="%.2fx"),
                },
            )

            top = filtered[:12][::-1]
            st.echarts_chart(
                with_title(
                    {
                        **chart_base(),
                        "grid": {"left": 8, "right": 30, "top": 26, "bottom": 8, "containLabel": True},
                        "xAxis": {"type": "value", **axis_style()},
                        "yAxis": {
                            "type": "category",
                            "data": [
                                " + ".join(PAGE_TYPE_LABELS.get(p, p) for p in rule["antecedent"])
                                + f" → {PAGE_TYPE_LABELS.get(rule['consequent'], rule['consequent'])}"
                                for rule in top
                            ],
                            "axisLine": {"show": False},
                            "axisTick": {"show": False},
                            "axisLabel": {"fontSize": 10, "color": COLORS["ink"]},
                        },
                        "series": [
                            {
                                "type": "bar",
                                "data": [rule["lift"] for rule in top],
                                "itemStyle": {"color": COLORS["amber"], "borderRadius": [0, 4, 4, 0]},
                                "label": {"show": True, "position": "right", "formatter": "{c}x", "fontSize": 9, "color": COLORS["slate"]},
                            }
                        ],
                    },
                    "Strongest associations by lift",
                ),
                height=340,
                alt="Bar chart of association rule lift.",
            )
        st.caption(
            f"Mined from {fmt_int(associations.get('n_transactions', 0))} session baskets with "
            f"{fmt_int(associations.get('n_items', 0))} distinct page types."
        )
    else:
        st.caption("Association rules need an ordered clickstream. Use the synthetic workspace to explore them.")

# ---------------------------------------------------------------------------
# Markov chain
# ---------------------------------------------------------------------------
with tabs[2]:
    markov = mining.get("markov", {})
    labels = markov.get("labels_pretty") or markov.get("labels") or []
    matrix = markov.get("values") or []
    if labels and matrix:
        left, right = st.columns([1.3, 1], gap="large")
        with left:
            section_header("Page-to-page transition matrix", "Each row sums to 100%: where visitors go next from the current page.")
            data = []
            for y, row in enumerate(matrix):
                for x, value in enumerate(row):
                    data.append([x, y, round(float(value), 4)])
            max_value = max(max(row) for row in matrix)
            st.echarts_chart(
                {
                    **chart_base(),
                    "grid": {"left": 8, "right": 8, "top": 8, "bottom": 30, "containLabel": True},
                    "tooltip": {
                        **chart_base()["tooltip"],
                        "position": "top",
                        "formatter": "{b}",
                    },
                    "xAxis": {
                        "type": "category",
                        "data": labels,
                        "axisLabel": {"rotate": 35, "fontSize": 9, "color": COLORS["slate"]},
                        "axisLine": {"lineStyle": {"color": COLORS["muted"]}},
                        "axisTick": {"show": False},
                        "splitArea": {"show": True},
                    },
                    "yAxis": {
                        "type": "category",
                        "data": labels,
                        "axisLabel": {"fontSize": 9, "color": COLORS["slate"]},
                        "axisLine": {"lineStyle": {"color": COLORS["muted"]}},
                        "axisTick": {"show": False},
                        "splitArea": {"show": True},
                    },
                    "visualMap": {
                        "min": 0,
                        "max": round(float(max_value), 2),
                        "calculable": True,
                        "orient": "horizontal",
                        "left": "center",
                        "bottom": 0,
                        "inRange": {"color": ["#F8FAFC", "#C7D2FE", "#4F46E5", "#312E81"]},
                        "textStyle": {"fontSize": 10, "color": COLORS["slate"]},
                    },
                    "series": [
                        {
                            "type": "heatmap",
                            "data": data,
                            "emphasis": {"itemStyle": {"borderColor": "#0F172A", "borderWidth": 1}},
                        }
                    ],
                },
                height=400,
                alt="Heatmap of page-to-page transition probabilities.",
            )
        with right:
            section_header("Next-page accuracy", "Evaluated on the most recent 20% of sessions.")
            eval_cols = st.columns(2)
            eval_cols[0].metric("Top-1", fmt_pct(markov_eval.get("top1")))
            eval_cols[1].metric("Top-3", fmt_pct(markov_eval.get("top3")))
            eval_cols[0].metric("Baseline", fmt_pct(markov_eval.get("baseline_top1")), help="Always predicting the most common final page.")
            eval_cols[1].metric("Test sessions", fmt_int(markov_eval.get("n")))

            section_header("Where do visitors go next?", "Pick a page to see its outgoing distribution.")
            page_labels = [label for label in labels]
            chosen = st.selectbox("Current page", page_labels, index=page_labels.index("Product") if "Product" in page_labels else 0)
            idx = page_labels.index(chosen)
            row = matrix[idx]
            pairs = sorted(zip(labels, row, strict=True), key=lambda kv: -kv[1])[:8]
            st.echarts_chart(
                {
                    **chart_base(),
                    "grid": {"left": 4, "right": 40, "top": 12, "bottom": 4, "containLabel": True},
                    "xAxis": {"type": "value", "axisLabel": {"formatter": "{value}%"}, **axis_style()},
                    "yAxis": {
                        "type": "category",
                        "data": [p[0] for p in reversed(pairs)],
                        "axisLine": {"show": False},
                        "axisTick": {"show": False},
                        "axisLabel": {"fontSize": 10, "color": COLORS["ink"]},
                    },
                    "tooltip": {**chart_base()["tooltip"], "trigger": "item", "formatter": "{b}: {c}%"},
                    "series": [
                        {
                            "type": "bar",
                            "data": [round(p[1] * 100, 1) for p in reversed(pairs)],
                            "itemStyle": {"color": COLORS["teal"], "borderRadius": [0, 4, 4, 0]},
                            "label": {"show": True, "position": "right", "formatter": "{c}%", "fontSize": 9, "color": COLORS["slate"]},
                        }
                    ],
                },
                height=250,
                alt=f"Next-page distribution from {chosen}.",
            )

        if is_synthetic:
            counts = markov.get("counts") or []
            if counts:
                section_header("Traffic flow", "The strongest transitions between page types.")
                transitions = []
                for y, row in enumerate(counts):
                    for x, value in enumerate(row):
                        if x != y and value >= 100:
                            transitions.append((int(value), labels[y], labels[x]))
                transitions.sort(reverse=True)
                links = [
                    {"source": source, "target": target, "value": value}
                    for value, source, target in transitions[:35]
                ]
                st.echarts_chart(
                    {
                        **chart_base(),
                        "tooltip": {**chart_base()["tooltip"], "trigger": "item", "formatter": "{b}: {c} transitions"},
                        "series": [
                            {
                                "type": "sankey",
                                "left": 8,
                                "right": 8,
                                "top": 12,
                                "bottom": 12,
                                "data": [{"name": label} for label in labels],
                                "links": links,
                                "emphasis": {"focus": "adjacency"},
                                "lineStyle": {"color": "gradient", "curveness": 0.5, "opacity": 0.28},
                                "label": {"fontSize": 10, "color": COLORS["ink"]},
                            }
                        ],
                    },
                    height=360,
                    alt="Sankey diagram of page transitions.",
                )
    else:
        st.caption("The Markov chain needs ordered pageviews. Use the synthetic workspace to explore it.")

# ---------------------------------------------------------------------------
# Session segments
# ---------------------------------------------------------------------------
with tabs[3]:
    if clusters.get("available"):
        profiles = pd.DataFrame(clusters["profiles"])
        points = pd.DataFrame(clusters["points"])
        top = st.columns(3)
        top[0].metric("Segments", clusters["k"])
        top[1].metric("Silhouette", f"{clusters['silhouette']:.3f}")
        top[2].metric("Sessions clustered", fmt_int(len(points)), help="Scatter is downsampled for rendering.")

        left, right = st.columns([1.35, 1], gap="large")
        with left:
            section_header("Behavioural map", "K-Means on scaled engagement and funnel features, projected to two dimensions with PCA.")
            color_map = {
                int(profile["cluster"]): SERIES_COLORS[i % len(SERIES_COLORS)]
                for i, profile in enumerate(clusters["profiles"])
            }
            pieces = [
                {
                    "value": int(profile["cluster"]),
                    "label": profile["name"],
                    "color": color_map[int(profile["cluster"])],
                }
                for profile in clusters["profiles"]
            ]
            st.echarts_chart(
                {
                    **chart_base(),
                    "grid": {"left": 8, "right": 8, "top": 12, "bottom": 30, "containLabel": True},
                    "tooltip": {
                        **chart_base()["tooltip"],
                        "trigger": "item",
                        "formatter": "{@[4]} · converted: {@[3]}",
                    },
                    "xAxis": {"type": "value", "name": "Component 1", "nameTextStyle": {"color": COLORS["slate"]}, **axis_style()},
                    "yAxis": {"type": "value", "name": "Component 2", "nameTextStyle": {"color": COLORS["slate"]}, **axis_style()},
                    "visualMap": {
                        "type": "piecewise",
                        "dimension": 2,
                        "pieces": pieces,
                        "orient": "horizontal",
                        "left": "center",
                        "bottom": 0,
                        "textStyle": {"fontSize": 10, "color": COLORS["slate"]},
                    },
                    "dataset": {"source": points.to_dict("records")},
                    "series": [
                        {
                            "type": "scatter",
                            "encode": {"x": "x", "y": "y", "tooltip": ["cluster_name", "converted"]},
                            "symbolSize": 6,
                            "itemStyle": {"opacity": 0.65},
                        }
                    ],
                },
                height=390,
                alt="PCA scatter of session segments.",
            )
        with right:
            section_header("Segment profiles", "Mean behaviour and conversion rate by segment.")
            st.dataframe(
                profiles[["name", "size", "share", "conversion_rate"]].rename(
                    columns={"name": "Segment", "size": "Sessions", "share": "Share", "conversion_rate": "Conversion"}
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "Share": st.column_config.NumberColumn("Share", format="percent"),
                    "Conversion": st.column_config.NumberColumn("Conversion", format="percent"),
                },
            )
            order = profiles.sort_values("conversion_rate")
            st.echarts_chart(
                {
                    **chart_base(),
                    "grid": {"left": 4, "right": 40, "top": 8, "bottom": 4, "containLabel": True},
                    "xAxis": {"type": "value", "axisLabel": {"formatter": "{value}%"}, **axis_style()},
                    "yAxis": {
                        "type": "category",
                        "data": order["name"].tolist(),
                        "axisLine": {"show": False},
                        "axisTick": {"show": False},
                        "axisLabel": {"fontSize": 10, "color": COLORS["ink"]},
                    },
                    "tooltip": {**chart_base()["tooltip"], "trigger": "item", "formatter": "{b}: {c}%"},
                    "series": [
                        {
                            "type": "bar",
                            "data": (order["conversion_rate"] * 100).round(2).tolist(),
                            "itemStyle": {"color": COLORS["primary"], "borderRadius": [0, 4, 4, 0]},
                            "label": {"show": True, "position": "right", "formatter": "{c}%", "fontSize": 9, "color": COLORS["slate"]},
                        }
                    ],
                },
                height=210,
                alt="Conversion rate by session segment.",
            )
        st.caption(
            "Clusters are descriptive, not causal. Silhouette scores near 0.5 indicate reasonably separated groups; "
            "the dashboard keeps the cluster count that maximises silhouette over k = 3…5."
        )
    else:
        st.caption(clusters.get("reason", "Session clustering is unavailable for this dataset."))

# ---------------------------------------------------------------------------
# Customer segments
# ---------------------------------------------------------------------------
with tabs[4]:
    if customers.get("available"):
        profiles = pd.DataFrame(customers["profiles"])
        top = st.columns(3)
        top[0].metric("Customers", fmt_int(customers["total_customers"]))
        top[1].metric("Revenue", f"${customers['total_revenue']:,.0f}")
        top[2].metric("Segments", len(profiles))
        left, right = st.columns([1.2, 1], gap="large")
        with left:
            section_header("Value versus loyalty", "Bubble position shows average frequency and spend; bubble size is the segment's share of customers.")
            st.echarts_chart(
                {
                    **chart_base(),
                    "grid": {"left": 8, "right": 12, "top": 20, "bottom": 8, "containLabel": True},
                    "tooltip": {
                        **chart_base()["tooltip"],
                        "trigger": "item",
                        "formatter": "{b}<br/>Frequency: {@[1]}<br/>Monetary: ${@[2]}",
                    },
                    "xAxis": {"type": "value", "name": "Sessions per customer", "nameTextStyle": {"color": COLORS["slate"]}, **axis_style()},
                    "yAxis": {"type": "value", "name": "Revenue per customer ($)", "nameTextStyle": {"color": COLORS["slate"]}, **axis_style()},
                    "series": [
                        {
                            "type": "scatter",
                            "symbolSize": 22,
                            "label": {"show": True, "formatter": "{b}", "position": "top", "fontSize": 9, "color": COLORS["ink"]},
                            "itemStyle": {"color": COLORS["amber"], "opacity": 0.8},
                            "data": [
                                {
                                    "name": row["segment"],
                                    "value": [row["frequency"], row["monetary"], row["size"]],
                                }
                                for row in customers["profiles"]
                            ],
                        }
                    ],
                },
                height=330,
                alt="Scatter of customer segments by frequency and revenue.",
            )
        with right:
            section_header("RFM segments", "Recency, frequency and monetary value, clustered and ranked.")
            st.dataframe(
                profiles[["segment", "size", "recency", "frequency", "monetary", "conversion_rate", "revenue_share"]].rename(
                    columns={
                        "segment": "Segment",
                        "size": "Customers",
                        "recency": "Recency (days)",
                        "frequency": "Sessions",
                        "monetary": "Revenue",
                        "conversion_rate": "Conversion",
                        "revenue_share": "Revenue share",
                    }
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "Revenue": st.column_config.NumberColumn("Revenue", format="$%.0f"),
                    "Conversion": st.column_config.NumberColumn("Conversion", format="percent"),
                    "Revenue share": st.column_config.NumberColumn("Revenue share", format="percent"),
                },
            )
        st.caption(
            "Customer ids exist only in the synthetic log. The UCI dataset has one row per session and no visitor identifier, "
            "so retention analysis is out of scope there."
        )
    else:
        st.caption(customers.get("reason", "Customer segmentation requires a visitor identifier."))
