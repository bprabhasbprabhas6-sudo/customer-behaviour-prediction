from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from webmining.app_utils import (
    COLORS,
    axis_style,
    chart_base,
    dataset_label,
    fmt_metric,
    fmt_money,
    fmt_pct,
    load_bundle,
    load_metrics,
    load_sessions,
    page_header,
    section_header,
)
from webmining.config import TARGET_COLUMN
from webmining.modeling import explain_prediction, predict_probability

dataset = st.session_state.get("dataset", "synthetic")
bundle = load_bundle(dataset)
metrics = load_metrics(dataset)
sessions = load_sessions(dataset)
defaults = bundle["defaults"]
numeric = bundle["numeric_features"]
categorical = bundle["categorical_features"]
is_synthetic = dataset == "synthetic"
base_rate = float(metrics["positive_rate"])
threshold = float(bundle["threshold"])

page_header(
    "Score",
    "Score a live session",
    "Describe a visit as it stands today. The calibrated model returns a purchase probability, the drivers behind it and the next best action.",
)

avg_order_value = (
    float(sessions.loc[sessions[TARGET_COLUMN] == 1, "revenue"].mean()) if is_synthetic else None
)

LABELS = {
    "n_pageviews": "Pageviews so far",
    "unique_pages": "Distinct pages viewed",
    "duration_min": "Time on site (minutes)",
    "pages_per_min": "Pages per minute",
    "bounce": "Single-page visit",
    "product_views": "Product pages viewed",
    "category_views": "Category pages viewed",
    "search_count": "Searches run",
    "wishlist_adds": "Wishlist saves",
    "content_views": "Blog / guide pages",
    "support_views": "Support pages",
    "account_views": "Account pages",
    "max_funnel_stage": "Deepest funnel stage",
    "hour": "Hour of day",
    "day_of_week": "Day of week",
    "month": "Month",
    "is_weekend": "Weekend",
    "recency_days": "Days since last visit",
    "past_sessions": "Previous sessions",
    "past_conversions": "Previous purchases",
    "past_avg_pages": "Historical pages / session",
    "past_avg_duration": "Historical minutes / session",
    "conversion_history": "Historical conversion rate",
    "session_index": "Lifetime session number",
    "days_since_start": "Days since first seen",
    "administrative": "Administrative pages",
    "administrative_duration": "Administrative duration (s)",
    "informational": "Informational pages",
    "informational_duration": "Informational duration (s)",
    "product_related": "Product pages",
    "product_related_duration": "Product duration (s)",
    "bounce_rates": "Bounce rate",
    "exit_rates": "Exit rate",
    "page_values": "Page value",
    "special_day": "Closeness to special day",
    "traffic_source": "Traffic source",
    "device_type": "Device",
    "browser": "Browser",
    "os": "Operating system",
    "country": "Country / region",
    "campaign": "Campaign",
    "entry_page": "Entry page",
    "exit_page": "Last page seen",
    "visitor_type": "Visitor type",
    "month": "Month",
    "operating_systems": "Operating system",
    "region": "Region code",
    "traffic_type": "Traffic type code",
    "weekend": "Weekend",
}


def label(column: str) -> str:
    return LABELS.get(column, column.replace("_", " ").title())


def options_for(column: str, limit: int = 20) -> list[str]:
    if column not in sessions:
        return [str(defaults.get(column, "Unknown"))]
    counts = sessions[column].astype(str).value_counts().head(limit)
    values = counts.index.tolist()
    default = str(defaults.get(column, values[0]))
    if default not in values:
        values.insert(0, default)
    return values


# ---------------------------------------------------------------------------
# Form definition
# ---------------------------------------------------------------------------

SYNTHETIC_CORE_NUMERIC = [
    "n_pageviews",
    "duration_min",
    "unique_pages",
    "product_views",
    "category_views",
    "search_count",
    "wishlist_adds",
]
SYNTHETIC_HISTORY_NUMERIC = ["past_sessions", "recency_days", "conversion_history"]
SYNTHETIC_CORE_CATEGORICAL = ["traffic_source", "device_type", "campaign", "entry_page", "exit_page"]

UCI_CORE_NUMERIC = [
    "administrative",
    "administrative_duration",
    "informational",
    "informational_duration",
    "product_related",
    "product_related_duration",
    "bounce_rates",
    "exit_rates",
    "page_values",
    "special_day",
]
UCI_CORE_CATEGORICAL = ["month", "visitor_type", "weekend"]

core_numeric = SYNTHETIC_CORE_NUMERIC if is_synthetic else UCI_CORE_NUMERIC
core_categorical = SYNTHETIC_CORE_CATEGORICAL if is_synthetic else UCI_CORE_CATEGORICAL
history_numeric = SYNTHETIC_HISTORY_NUMERIC if is_synthetic else []
remaining_numeric = [c for c in numeric if c not in core_numeric + history_numeric]
remaining_categorical = [c for c in categorical if c not in core_categorical]

widget_values: dict[str, object] = {}

left, right = st.columns([1.08, 1], gap="large")

with left:
    with st.form("score_session", border=True):
        st.markdown("**Describe the visit**")
        st.caption("Values start at the median session. Adjust what you know and leave the rest.")

        if is_synthetic:
            cols = st.columns(2)
            for i, column in enumerate(core_numeric):
                target = cols[i % 2]
                default = float(defaults.get(column, 0.0))
                upper = float(max(sessions[column].quantile(0.995) if column in sessions else 30, default, 1))
                if column == "duration_min":
                    widget_values[column] = target.slider(
                        label(column), 0.0, round(upper, 1), round(default, 1), 0.5, key=f"{dataset}_{column}"
                    )
                else:
                    step = 1
                    widget_values[column] = target.slider(
                        label(column),
                        0,
                        int(np.ceil(upper)),
                        int(round(default)),
                        step,
                        key=f"{dataset}_{column}",
                    )
        else:
            cols = st.columns(2)
            for i, column in enumerate(core_numeric):
                target = cols[i % 2]
                default = float(defaults.get(column, 0.0))
                widget_values[column] = target.number_input(
                    label(column),
                    min_value=0.0,
                    value=round(default, 3),
                    step=0.5 if column.endswith("duration") else 0.01,
                    key=f"{dataset}_{column}",
                    help="Units follow the original UCI dataset.",
                )

        cols = st.columns(2)
        for i, column in enumerate(core_categorical):
            target = cols[i % 2]
            widget_values[column] = target.selectbox(
                label(column), options_for(column), key=f"{dataset}_{column}"
            )

        if is_synthetic:
            with st.expander("Customer history", icon=":material/history:"):
                hist_cols = st.columns(3)
                past = float(defaults.get("past_sessions", 0.0))
                widget_values["past_sessions"] = hist_cols[0].number_input(
                    label("past_sessions"), min_value=0, max_value=200, value=int(round(past)), step=1, key=f"{dataset}_past_sessions"
                )
                widget_values["recency_days"] = hist_cols[1].slider(
                    label("recency_days"), 0.0, 365.0, float(np.clip(defaults.get("recency_days", 30.0), 0, 365)), 1.0, key=f"{dataset}_recency_days"
                )
                widget_values["conversion_history"] = hist_cols[2].slider(
                    label("conversion_history"),
                    0.0,
                    0.6,
                    float(np.clip(defaults.get("conversion_history", 0.0), 0.0, 0.6)),
                    0.01,
                    key=f"{dataset}_conversion_history",
                    help="Share of the customer's previous sessions that ended in a purchase.",
                )

        with st.expander("Advanced inputs", icon=":material/tune:"):
            adv_cols = st.columns(3)
            for i, column in enumerate(remaining_numeric):
                target = adv_cols[i % 3]
                default = float(defaults.get(column, 0.0))
                widget_values[column] = target.number_input(
                    label(column),
                    min_value=0.0,
                    value=round(default, 4),
                    step=1.0 if default >= 2 else 0.1,
                    key=f"{dataset}_adv_{column}",
                )
            for i, column in enumerate(remaining_categorical):
                target = adv_cols[(len(remaining_numeric) + i) % 3]
                widget_values[column] = target.selectbox(
                    label(column), options_for(column), key=f"{dataset}_adv_{column}"
                )

        submitted = st.form_submit_button(
            "Score this session",
            type="primary",
            icon=":material/bolt:",
            width="stretch",
        )

# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

with right:
    if not submitted:
        st.markdown(
            f"""
            <div class="hero">
              <h3>From behaviour to a decision</h3>
              <p>Beacon scores the visit <b>before the visitor reaches the checkout</b>. The model never
              sees cart, checkout or purchase events, so the prediction reflects intent you can still act on.</p>
              <p style="margin-top:0.6rem">Base purchase rate in this workspace:
              <b>{fmt_pct(base_rate)}</b>. Decision threshold: <b>{threshold:.2f}</b>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="hero">
              <h3>Why a pre-checkout snapshot?</h3>
              <p>Including checkout completion would leak the outcome into the features and produce
              impressive but useless accuracy. Beacon freezes the session before the first cart or
              checkout event, which keeps the score honest and the intervention timely.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("Fill in the form and select **Score this session** to see the calibrated probability, SHAP drivers and recommended action.")
    else:
        row = {column: defaults.get(column) for column in numeric + categorical}
        row.update(widget_values)

        # Derived fields keep the snapshot internally consistent.
        if is_synthetic:
            pages = float(row["n_pageviews"])
            duration = max(float(row["duration_min"]), 0.05)
            row["pages_per_min"] = float(np.clip(pages / duration, 0, 60))
            row["bounce"] = int(pages <= 1)
            row["session_index"] = int(row["past_sessions"]) + 1
            row["is_new_visitor"] = int(row["past_sessions"] == 0)
            row["visitor_type"] = "New" if row["past_sessions"] == 0 else "Returning"
            row["past_conversions"] = round(float(row["conversion_history"]) * float(row["past_sessions"]))
            day_of_week = int(row.get("day_of_week", 2))
            row["is_weekend"] = int(day_of_week >= 5)
            entry = str(row.get("entry_page", "home"))
            exit_page = str(row.get("exit_page", "product"))
            stage = 0
            if pages > 1:
                stage = 1
            if float(row["category_views"]) > 0 or float(row["search_count"]) > 0 or entry in {"category", "search"}:
                stage = 2
            if float(row["product_views"]) > 0 or exit_page == "product" or entry == "product":
                stage = 3
            row["max_funnel_stage"] = min(stage, 3)
        else:
            pages = float(row["administrative"]) + float(row["informational"]) + float(row["product_related"])
            duration = (
                float(row["administrative_duration"])
                + float(row["informational_duration"])
                + float(row["product_related_duration"])
            ) / 60.0
            row["n_pageviews"] = int(round(pages))
            row["unique_pages"] = int(round(pages))
            row["duration_min"] = duration
            row["pages_per_min"] = float(np.clip(pages / max(duration, 0.05), 0, 60))
            row["bounce"] = int(pages <= 1)
            row["is_new_visitor"] = int(str(row.get("visitor_type", "New")) == "New")
            row["is_weekend"] = int(str(row.get("weekend", "No")) == "Yes")
            row["traffic_source"] = str(row.get("traffic_type"))
            row["os"] = str(row.get("operating_systems"))
            row["country"] = str(row.get("region"))

        frame = pd.DataFrame([row])
        for column in numeric:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        for column in categorical:
            frame[column] = frame[column].astype(str)

        probability = float(predict_probability(bundle, frame[bundle["feature_columns"]])[0])
        explanation = explain_prediction(bundle, frame[bundle["feature_columns"]])

        if probability >= threshold:
            band, tone, advice = (
                "High intent",
                "good",
                "Prioritise this visitor now: keep the checkout frictionless and surface the strongest product benefit.",
            )
        elif probability >= threshold * 0.55:
            band, tone, advice = (
                "Warm",
                "warn",
                "Nudge with proof: reviews, stock urgency or a small shipping incentive rather than a deep discount.",
            )
        else:
            band, tone, advice = (
                "Low intent",
                "muted",
                "Do not discount yet. Keep the experience fast and let the visitor browse; retarget later.",
            )

        st.markdown(
            f'<span class="badge {tone}">{band}</span>'
            f'<span class="badge muted">threshold {threshold:.2f}</span>',
            unsafe_allow_html=True,
        )
        st.write("")

        gauge_color = COLORS["primary"] if probability >= threshold else COLORS["teal"]
        st.echarts_chart(
            {
                "backgroundColor": "transparent",
                "series": [
                    {
                        "type": "gauge",
                        "startAngle": 220,
                        "endAngle": -40,
                        "min": 0,
                        "max": 100,
                        "radius": "94%",
                        "center": ["50%", "58%"],
                        "progress": {"show": True, "width": 16, "itemStyle": {"color": gauge_color}},
                        "axisLine": {"lineStyle": {"width": 16, "color": [[1, "#EEF2FF"]]}},
                        "pointer": {"show": False},
                        "axisTick": {"show": False},
                        "splitLine": {"show": False},
                        "axisLabel": {"show": False},
                        "anchor": {"show": False},
                        "detail": {
                            "valueAnimation": True,
                            "offsetCenter": [0, "-4%"],
                            "fontSize": 36,
                            "fontWeight": "700",
                            "color": COLORS["ink"],
                            "formatter": "{value}%",
                        },
                        "title": {
                            "offsetCenter": [0, "30%"],
                            "fontSize": 12,
                            "color": COLORS["slate"],
                        },
                        "data": [{"value": round(probability * 100, 1), "name": "purchase probability"}],
                    }
                ],
            },
            height=250,
            alt="Gauge showing the predicted purchase probability.",
        )

        cols = st.columns(2)
        cols[0].metric("Lift vs average", f"{probability / max(base_rate, 1e-6):.1f}x", help="Predicted probability divided by the base purchase rate.")
        cols[1].metric("Probability", fmt_pct(probability), help="Isotonic-calibrated output.")
        if is_synthetic and avg_order_value:
            st.metric("Expected order value", fmt_money(probability * avg_order_value), help="Probability × average order value of converting sessions.")

        st.info(advice, icon=":material/recommend:")

        contributions = explanation.get("contributions", [])[:10] if explanation.get("available") else []
        section_header("Why this score", "Largest SHAP contributions in log-odds. Positive values push the probability up.")
        if contributions:
            ordered = list(reversed(contributions))
            st.echarts_chart(
                {
                    **chart_base(),
                    "grid": {"left": 4, "right": 26, "top": 8, "bottom": 4, "containLabel": True},
                    "xAxis": {"type": "value", **axis_style()},
                    "yAxis": {
                        "type": "category",
                        "data": [c["feature"].replace("_", " ") for c in ordered],
                        "axisLine": {"show": False},
                        "axisTick": {"show": False},
                        "axisLabel": {"fontSize": 10, "color": COLORS["ink"]},
                    },
                    "tooltip": {**chart_base()["tooltip"], "trigger": "item", "formatter": "{b}: {c}"},
                    "series": [
                        {
                            "type": "bar",
                            "data": [
                                {
                                    "value": c["contribution"],
                                    "itemStyle": {
                                        "color": COLORS["rose"] if c["contribution"] >= 0 else COLORS["emerald"],
                                        "borderRadius": [0, 4, 4, 0],
                                    },
                                }
                                for c in ordered
                            ],
                            "barWidth": 10,
                        }
                    ],
                },
                height=280,
                alt="SHAP contribution bar chart for the scored session.",
            )
            st.caption(
                f"Base value {fmt_metric(explanation.get('base_value_log_odds'))} log-odds · "
                "contributions are additive; correlated inputs can share credit."
            )
        else:
            st.caption("SHAP explanation unavailable for this model type.")

        with st.expander("What the model received", icon=":material/data_object:"):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Feature": c["feature"],
                            "Value": str(c["value"]),
                            "SHAP": c["contribution"],
                        }
                        for c in contributions
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
        st.caption(
            "Scores are decision support, not decisions. Treat them as one signal alongside margin, inventory and consent."
        )
