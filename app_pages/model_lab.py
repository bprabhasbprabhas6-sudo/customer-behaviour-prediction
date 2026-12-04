from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from webmining.app_utils import (
    COLORS,
    SERIES_COLORS,
    axis_style,
    chart_base,
    dataset_label,
    fmt_int,
    fmt_metric,
    fmt_pct,
    load_holdout_predictions,
    load_metrics,
    page_header,
    section_header,
    threshold_metrics,
    with_title,
)
from webmining.config import TARGET_COLUMN

dataset = st.session_state.get("dataset", "synthetic")
metrics = load_metrics(dataset)
y_true, probabilities = load_holdout_predictions(dataset)
tuned_threshold = float(metrics["threshold"])
is_synthetic = dataset == "synthetic"

page_header(
    "Model lab",
    f"Purchase propensity · {dataset_label(dataset)}",
    "Four classifiers compete on identical folds. The winner is calibrated, its decision threshold is tuned on out-of-fold predictions, and every score is explained.",
)

split = metrics["split"]
split_text = (
    f"Temporal holdout · train ends {split['train_end'][:10]}"
    if split.get("type") == "time"
    else "Stratified 80/20 holdout"
)

kpis = st.columns(5)
kpis[0].metric("ROC-AUC", fmt_metric(metrics["holdout"]["roc_auc"]), help="Ranking quality across all thresholds.")
kpis[1].metric("PR-AUC", fmt_metric(metrics["holdout"]["pr_auc"]), help="Precision-recall area; the honest metric for rare purchases.")
kpis[2].metric("F1", fmt_metric(metrics["holdout"]["f1"]), help=f"At the tuned threshold of {tuned_threshold:.2f}.")
kpis[3].metric("Brier", fmt_metric(metrics["holdout"]["brier"]), help="Probability calibration error; lower is better.")
kpis[4].metric("Lift @10%", f"{metrics['curves']['lift']['lift_at_10']:.1f}x", help="How much better than random targeting the top decile is.")
st.caption(
    f"{metrics['best_model']} · {split_text} · {fmt_int(metrics['n_train'])} train / {fmt_int(metrics['n_test'])} test sessions · "
    f"base rate {fmt_pct(metrics['positive_rate'])}."
)

tabs = st.tabs(
    [
        ":material/leaderboard: Model comparison",
        ":material/show_chart: Discrimination",
        ":material/balance: Calibration & lift",
        ":material/tune: Threshold simulator",
        ":material/psychology: Explainability",
    ]
)

# ---------------------------------------------------------------------------
# Model comparison
# ---------------------------------------------------------------------------
with tabs[0]:
    section_header("Cross-validated comparison", "PR-AUC on the training folds is the selection metric; holdout scores are reported for context.")
    models = metrics["models"]
    names = [m["name"] for m in models]
    chart = {
        **chart_base(),
        "legend": {
            "data": ["CV PR-AUC", "Holdout ROC-AUC", "Holdout PR-AUC"],
            "right": 0,
            "top": 0,
            "itemWidth": 10,
            "itemHeight": 10,
            "textStyle": {"color": COLORS["slate"], "fontSize": 11},
        },
        "tooltip": {**chart_base()["tooltip"], "trigger": "axis"},
        "xAxis": {
            "type": "category",
            "data": names,
            "axisLabel": {"color": COLORS["slate"], "fontSize": 10, "interval": 0, "rotate": 15},
            "axisLine": {"lineStyle": {"color": COLORS["muted"]}},
            "axisTick": {"show": False},
        },
        "yAxis": {"type": "value", "min": 0, "max": 1, **axis_style()},
        "series": [
            {
                "name": "CV PR-AUC",
                "type": "bar",
                "data": [m["cv"]["average_precision"]["mean"] for m in models],
                "itemStyle": {"color": COLORS["primary"], "borderRadius": [3, 3, 0, 0]},
            },
            {
                "name": "Holdout ROC-AUC",
                "type": "bar",
                "data": [m["holdout"]["roc_auc"] for m in models],
                "itemStyle": {"color": COLORS["teal"], "borderRadius": [3, 3, 0, 0]},
            },
            {
                "name": "Holdout PR-AUC",
                "type": "bar",
                "data": [m["holdout"]["pr_auc"] for m in models],
                "itemStyle": {"color": COLORS["amber"], "borderRadius": [3, 3, 0, 0]},
            },
        ],
    }
    st.echarts_chart(chart, height=360, alt="Grouped bar chart comparing four classifiers.")
    table = pd.DataFrame(
        [
            {
                "Model": m["name"],
                "CV PR-AUC": f"{m['cv']['average_precision']['mean']:.3f} ± {m['cv']['average_precision']['std']:.3f}",
                "CV ROC-AUC": f"{m['cv']['roc_auc']['mean']:.3f}",
                "Holdout ROC-AUC": m["holdout"]["roc_auc"],
                "Holdout PR-AUC": m["holdout"]["pr_auc"],
                "F1 @ 0.5": m["holdout"]["f1"],
                "Precision": m["holdout"]["precision"],
                "Recall": m["holdout"]["recall"],
            }
            for m in models
        ]
    )
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "Holdout ROC-AUC": st.column_config.NumberColumn(format="%.3f"),
            "Holdout PR-AUC": st.column_config.NumberColumn(format="%.3f"),
            "F1 @ 0.5": st.column_config.NumberColumn(format="%.3f"),
            "Precision": st.column_config.NumberColumn(format="%.3f"),
            "Recall": st.column_config.NumberColumn(format="%.3f"),
        },
    )
    with st.expander("How the competition is run", icon=":material/science:"):
        st.markdown(
            f"""
            - **Folds:** {metrics['cv']['folds']} × {metrics['cv']['type']}.
            - **Class imbalance:** {metrics['class_balance']['negatives']:,} negatives vs
              {metrics['class_balance']['positives']:,} positives in training.
            - **Tuning:** {"XGBoost randomized search · best CV PR-AUC " + str(metrics['tuning']['best_cv_pr_auc']) if metrics.get('tuning') else "default hyperparameters (fast mode)."}
            - **Selection:** highest mean CV average precision, not the holdout score.
            - **Calibration:** isotonic regression fitted on out-of-fold predictions.
            - **Threshold:** chosen to maximise F1 on the calibrated out-of-fold predictions.
            """
        )

# ---------------------------------------------------------------------------
# Discrimination
# ---------------------------------------------------------------------------
with tabs[1]:
    roc = metrics["curves"]["roc"]
    pr = metrics["curves"]["pr"]
    left, right = st.columns(2, gap="large")
    with left:
        section_header("ROC curve", "True-positive rate against false-positive rate.")
        st.echarts_chart(
            with_title(
                {
                    **chart_base(),
                    "grid": {"left": 8, "right": 12, "top": 34, "bottom": 8, "containLabel": True},
                    "tooltip": {**chart_base()["tooltip"], "trigger": "item"},
                    "xAxis": {"type": "value", "min": 0, "max": 1, "name": "False positive rate", "nameTextStyle": {"color": COLORS["slate"]}, **axis_style()},
                    "yAxis": {"type": "value", "min": 0, "max": 1, "name": "True positive rate", "nameTextStyle": {"color": COLORS["slate"]}, **axis_style()},
                    "series": [
                        {
                            "type": "line",
                            "showSymbol": False,
                            "data": [[f, t] for f, t in zip(roc["fpr"], roc["tpr"], strict=True)],
                            "lineStyle": {"width": 2.6, "color": COLORS["primary"]},
                            "areaStyle": {"color": "rgba(79, 70, 229, 0.10)"},
                        },
                        {
                            "type": "line",
                            "showSymbol": False,
                            "data": [[0, 0], [1, 1]],
                            "lineStyle": {"width": 1, "type": "dashed", "color": COLORS["muted"]},
                            "silent": True,
                        },
                    ],
                },
                "ROC curve",
                f"AUC {metrics['holdout']['roc_auc']:.3f}",
            ),
            height=360,
            alt="ROC curve for the selected model.",
        )
    with right:
        section_header("Precision-recall curve", "More informative than ROC when purchases are rare.")
        st.echarts_chart(
            with_title(
                {
                    **chart_base(),
                    "grid": {"left": 8, "right": 12, "top": 34, "bottom": 8, "containLabel": True},
                    "tooltip": {**chart_base()["tooltip"], "trigger": "item"},
                    "xAxis": {"type": "value", "min": 0, "max": 1, "name": "Recall", "nameTextStyle": {"color": COLORS["slate"]}, **axis_style()},
                    "yAxis": {"type": "value", "min": 0, "max": 1, "name": "Precision", "nameTextStyle": {"color": COLORS["slate"]}, **axis_style()},
                    "series": [
                        {
                            "type": "line",
                            "showSymbol": False,
                            "data": [[r, p] for r, p in zip(pr["recall"], pr["precision"], strict=True)],
                            "lineStyle": {"width": 2.6, "color": COLORS["teal"]},
                            "areaStyle": {"color": "rgba(14, 165, 233, 0.12)"},
                        },
                        {
                            "type": "line",
                            "showSymbol": False,
                            "data": [[0, metrics["test_positive_rate"]], [1, metrics["test_positive_rate"]]],
                            "lineStyle": {"width": 1, "type": "dashed", "color": COLORS["muted"]},
                            "silent": True,
                        },
                    ],
                },
                "Precision-recall curve",
                f"AP {metrics['holdout']['pr_auc']:.3f} · baseline {fmt_pct(metrics['test_positive_rate'])}",
            ),
            height=360,
            alt="Precision-recall curve for the selected model.",
        )

# ---------------------------------------------------------------------------
# Calibration and lift
# ---------------------------------------------------------------------------
with tabs[2]:
    calibration = metrics["curves"]["calibration"]
    lift = metrics["curves"]["lift"]
    left, right = st.columns(2, gap="large")
    with left:
        section_header("Reliability curve", "Predicted probability against observed conversion, in deciles.")
        series = [
            {
                "type": "line",
                "showSymbol": False,
                "data": [[0, 0], [1, 1]],
                "lineStyle": {"width": 1, "type": "dashed", "color": COLORS["muted"]},
                "silent": True,
            }
        ]
        if calibration["prob_pred"]:
            series.append(
                {
                    "name": "Calibrated model",
                    "type": "line",
                    "symbolSize": 7,
                    "data": [
                        [p, t]
                        for p, t in zip(calibration["prob_pred"], calibration["prob_true"], strict=True)
                    ],
                    "lineStyle": {"width": 2.4, "color": COLORS["primary"]},
                    "itemStyle": {"color": COLORS["primary"]},
                }
            )
        st.echarts_chart(
            with_title(
                {
                    **chart_base(),
                    "grid": {"left": 8, "right": 12, "top": 34, "bottom": 8, "containLabel": True},
                    "tooltip": {**chart_base()["tooltip"], "trigger": "item"},
                    "xAxis": {"type": "value", "min": 0, "max": 1, "name": "Predicted", "nameTextStyle": {"color": COLORS["slate"]}, **axis_style()},
                    "yAxis": {"type": "value", "min": 0, "max": 1, "name": "Observed", "nameTextStyle": {"color": COLORS["slate"]}, **axis_style()},
                    "series": series,
                },
                "Reliability curve",
                f"Brier score {metrics['holdout']['brier']:.3f}",
            ),
            height=360,
            alt="Calibration reliability diagram.",
        )
    with right:
        section_header("Lift curve", "How many buyers are captured when targeting the top X% of scored sessions.")
        st.echarts_chart(
            with_title(
                {
                    **chart_base(),
                    "grid": {"left": 8, "right": 12, "top": 34, "bottom": 8, "containLabel": True},
                    "tooltip": {**chart_base()["tooltip"], "trigger": "item"},
                    "xAxis": {
                        "type": "value",
                        "min": 0,
                        "max": 1,
                        "name": "Share targeted",
                        "axisLabel": {"formatter": "{value}", "color": COLORS["slate"]},
                        **axis_style(),
                    },
                    "yAxis": {"type": "value", "name": "Lift", "nameTextStyle": {"color": COLORS["slate"]}, **axis_style()},
                    "series": [
                        {
                            "type": "line",
                            "showSymbol": False,
                            "data": [[f, l] for f, l in zip(lift["fraction"], lift["lift"], strict=True)],
                            "lineStyle": {"width": 2.6, "color": COLORS["amber"]},
                            "areaStyle": {"color": "rgba(245, 158, 11, 0.12)"},
                            "markLine": {
                                "silent": True,
                                "symbol": "none",
                                "data": [{"yAxis": 1}],
                                "lineStyle": {"type": "dashed", "color": COLORS["muted"]},
                            },
                        }
                    ],
                },
                "Lift curve",
                f"{lift['lift_at_10']:.1f}x at the top 10% · captures {fmt_pct(lift['capture_at_10'])} of buyers",
            ),
            height=360,
            alt="Lift curve showing gain over random targeting.",
        )
    deciles = pd.DataFrame(
        {
            "Top share": [f"{f * 100:.0f}%" for f in lift["fraction"]],
            "Buyers captured": [f"{c * 100:.0f}%" for c in lift["capture"]],
            "Lift": [f"{l:.1f}x" for l in lift["lift"]],
        }
    )
    st.dataframe(deciles.iloc[::5].reset_index(drop=True), hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# Threshold simulator
# ---------------------------------------------------------------------------
with tabs[3]:
    section_header("Choose an operating point", "The tuned threshold maximises F1, but the right cut-off depends on the cost of outreach versus the value of a buyer.")
    threshold = st.slider(
        "Decision threshold",
        min_value=0.01,
        max_value=0.90,
        value=float(np.clip(tuned_threshold, 0.01, 0.90)),
        step=0.005,
        format="%.3f",
    )
    current = threshold_metrics(y_true, probabilities, threshold)
    tuned = threshold_metrics(y_true, probabilities, tuned_threshold)
    cols = st.columns(6)
    cols[0].metric("Precision", fmt_pct(current["precision"]), help="Of flagged sessions, how many really buy.")
    cols[1].metric("Recall", fmt_pct(current["recall"]), help="Of all buyers, how many are flagged.")
    cols[2].metric("F1", fmt_metric(current["f1"]), delta=f"{(current['f1'] - tuned['f1']) * 100:+.1f} pts vs tuned")
    cols[3].metric("Flagged", fmt_int(current["flagged"]), help=f"{fmt_pct(current['flagged_rate'])} of holdout sessions.")
    cols[4].metric("Buyers captured", fmt_int(current["tp"]), help="True positives at this threshold.")
    cols[5].metric("Missed buyers", fmt_int(current["fn"]))

    left, right = st.columns([1, 1], gap="large")
    with left:
        section_header("Confusion matrix", "Holdout sessions scored with the saved calibrated model.")
        cm = current
        matrix = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
        values = []
        for row_idx, row_vals in enumerate(matrix):
            for col_idx, value in enumerate(row_vals):
                values.append([col_idx, row_idx, int(value)])
        st.echarts_chart(
            {
                **chart_base(),
                "grid": {"left": 8, "right": 8, "top": 12, "bottom": 30, "containLabel": True},
                "tooltip": {**chart_base()["tooltip"], "trigger": "item"},
                "xAxis": {
                    "type": "category",
                    "data": ["Predicted no", "Predicted yes"],
                    "axisLine": {"lineStyle": {"color": COLORS["muted"]}},
                    "axisTick": {"show": False},
                },
                "yAxis": {
                    "type": "category",
                    "data": ["Actual no", "Actual yes"],
                    "axisLine": {"lineStyle": {"color": COLORS["muted"]}},
                    "axisTick": {"show": False},
                },
                "visualMap": {
                    "min": 0,
                    "max": max(max(row) for row in matrix) or 1,
                    "show": False,
                    "inRange": {"color": ["#F8FAFC", "#E0E7FF", "#6366F1"]},
                },
                "series": [
                    {
                        "type": "heatmap",
                        "data": values,
                        "label": {"show": True, "fontSize": 16, "fontWeight": "600", "color": COLORS["ink"]},
                        "itemStyle": {"borderColor": "white", "borderWidth": 3, "borderRadius": 8},
                    }
                ],
            },
            height=300,
            alt="Confusion matrix at the selected threshold.",
        )
    with right:
        section_header("What this operating point means", "A practical translation of the metrics.")
        st.markdown(
            f"""
            <div class="hero">
              <h3>{fmt_int(current['flagged'])} of {fmt_int(len(y_true))} holdout sessions flagged</h3>
              <p>About <b>{fmt_pct(current['precision'])}</b> of them are expected to purchase.
              The model captures <b>{fmt_pct(current['recall'])}</b> of all buyers while
              missing <b>{fmt_int(current['fn'])}</b>.</p>
              <p style="margin-top:0.5rem">At the tuned threshold ({tuned_threshold:.2f}) the model flags
              <b>{fmt_int(tuned['flagged'])}</b> sessions with <b>{fmt_pct(tuned['precision'])}</b>
              precision and <b>{fmt_pct(tuned['recall'])}</b> recall.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            "Thresholds are tuned on out-of-fold training predictions. The holdout set is only used to report performance, "
            "so these numbers are an honest estimate."
        )

# ---------------------------------------------------------------------------
# Explainability
# ---------------------------------------------------------------------------
with tabs[4]:
    importance = metrics.get("feature_importance", [])
    shap_values = metrics.get("shap", {}).get("mean_abs", [])
    left, right = st.columns(2, gap="large")
    with left:
        section_header("Permutation importance", "Drop in holdout average precision when a feature is shuffled.")
        if importance:
            top = importance[:12][::-1]
            st.echarts_chart(
                {
                    **chart_base(),
                    "grid": {"left": 8, "right": 30, "top": 10, "bottom": 8, "containLabel": True},
                    "tooltip": {**chart_base()["tooltip"], "trigger": "item", "formatter": "{b}: {c}"},
                    "xAxis": {"type": "value", **axis_style()},
                    "yAxis": {
                        "type": "category",
                        "data": [row["feature"].replace("_", " ") for row in top],
                        "axisLine": {"show": False},
                        "axisTick": {"show": False},
                        "axisLabel": {"fontSize": 10, "color": COLORS["ink"]},
                    },
                    "series": [
                        {
                            "type": "bar",
                            "data": [max(row["importance"], 0) for row in top],
                            "itemStyle": {"color": COLORS["teal"], "borderRadius": [0, 4, 4, 0]},
                            "label": {"show": True, "position": "right", "formatter": "{c}", "fontSize": 8, "color": COLORS["slate"]},
                        }
                    ],
                },
                height=390,
                alt="Permutation feature importance bar chart.",
            )
        else:
            st.caption("Permutation importance is unavailable for this run.")
    with right:
        section_header("SHAP importance", "Mean absolute contribution to the model's log-odds, aggregated to input features.")
        if shap_values:
            top = shap_values[:12][::-1]
            st.echarts_chart(
                {
                    **chart_base(),
                    "grid": {"left": 8, "right": 30, "top": 10, "bottom": 8, "containLabel": True},
                    "tooltip": {**chart_base()["tooltip"], "trigger": "item", "formatter": "{b}: {c}"},
                    "xAxis": {"type": "value", **axis_style()},
                    "yAxis": {
                        "type": "category",
                        "data": [row["feature"].replace("_", " ") for row in top],
                        "axisLine": {"show": False},
                        "axisTick": {"show": False},
                        "axisLabel": {"fontSize": 10, "color": COLORS["ink"]},
                    },
                    "series": [
                        {
                            "type": "bar",
                            "data": [row["mean_abs_shap"] for row in top],
                            "itemStyle": {"color": COLORS["primary"], "borderRadius": [0, 4, 4, 0]},
                            "label": {"show": True, "position": "right", "formatter": "{c}", "fontSize": 8, "color": COLORS["slate"]},
                        }
                    ],
                },
                height=390,
                alt="SHAP feature importance bar chart.",
            )
        else:
            st.caption("SHAP values are unavailable for this run.")

    sample = metrics.get("shap", {}).get("sample")
    if sample:
        section_header("One scored session, explained", "The holdout session with the largest total SHAP magnitude.")
        cols = st.columns(3)
        cols[0].metric("Predicted probability", fmt_pct(sample["predicted_probability"]))
        cols[1].metric("Actual outcome", "Purchased" if sample["actual"] else "Did not purchase")
        cols[2].metric("Base value (log-odds)", fmt_metric(sample["base_value_log_odds"]))
        contributions = pd.DataFrame(sample["contributions"])
        contributions["direction"] = np.where(contributions["contribution"] >= 0, "Pushes up", "Pushes down")
        contributions["contribution"] = contributions["contribution"].round(3)
        contributions["value"] = contributions["value"].astype(str)
        st.dataframe(
            contributions.rename(
                columns={
                    "feature": "Feature",
                    "contribution": "SHAP (log-odds)",
                    "value": "Observed value",
                    "direction": "Direction",
                }
            ),
            hide_index=True,
            width="stretch",
        )
    st.caption(
        "SHAP contributions are additive in log-odds. Positive values increase the predicted purchase probability, "
        "negative values decrease it. Correlated features can share credit."
    )
