"""Static report figures rendered with matplotlib.

The Streamlit app draws its own interactive ECharts charts; these PNGs are
used by the written report and the README so the repository is readable
without starting the dashboard.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIGURE_DIR, PAGE_TYPE_LABELS, TARGET_COLUMN

PALETTE = {
    "indigo": "#4F46E5",
    "indigo_light": "#A5B4FC",
    "teal": "#0EA5E9",
    "teal_light": "#7DD3FC",
    "amber": "#F59E0B",
    "rose": "#F43F5E",
    "emerald": "#10B981",
    "slate": "#64748B",
    "ink": "#0F172A",
    "muted": "#CBD5E1",
}
SERIES = [
    PALETTE["indigo"],
    PALETTE["teal"],
    PALETTE["amber"],
    PALETTE["rose"],
    PALETTE["emerald"],
    PALETTE["slate"],
]


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 170,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#E2E8F0",
            "axes.labelcolor": PALETTE["ink"],
            "axes.titlecolor": PALETTE["ink"],
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.color": "#EEF2F7",
            "grid.linewidth": 1.0,
            "xtick.color": PALETTE["slate"],
            "ytick.color": PALETTE["slate"],
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "font.family": "DejaVu Sans",
        }
    )


def _save(fig: plt.Figure, dataset: str, name: str) -> str:
    out = FIGURE_DIR / dataset / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(out)


def _human(number: float) -> str:
    if abs(number) >= 1_000_000:
        return f"{number / 1_000_000:.1f}M"
    if abs(number) >= 1_000:
        return f"{number / 1_000:.1f}k"
    return f"{number:,.0f}"


# ---------------------------------------------------------------------------
# Behaviour overview
# ---------------------------------------------------------------------------


def plot_daily_trend(sessions: pd.DataFrame, dataset: str) -> str | None:
    """Sessions and daily conversion rate over time."""
    if "start_time" not in sessions or sessions["start_time"].isna().all():
        return None
    _style()
    frame = sessions.dropna(subset=["start_time"]).copy()
    frame["day"] = frame["start_time"].dt.floor("D")
    daily = frame.groupby("day", observed=True).agg(
        sessions=("session_id", "nunique"),
        conversions=(TARGET_COLUMN, "sum"),
    )
    daily["rate"] = daily["conversions"] / daily["sessions"].clip(lower=1)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 5.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]}
    )
    ax1.bar(daily.index, daily["sessions"], color=ALPHA(PALETTE["indigo_light"], 0.75), width=1.0)
    ax1.plot(
        daily.index,
        daily["sessions"].rolling(7, min_periods=1).mean(),
        color=PALETTE["indigo"],
        linewidth=2.2,
        label="7-day average",
    )
    ax1.set_ylabel("Sessions")
    ax1.set_title("Daily traffic and conversion")
    ax1.legend(loc="upper left")
    ax1.yaxis.set_major_formatter(lambda x, _: _human(x))

    ax2.plot(daily.index, daily["rate"] * 100, color=PALETTE["teal"], linewidth=1.6)
    ax2.fill_between(daily.index, daily["rate"] * 100, color=ALPHA(PALETTE["teal"], 0.16))
    ax2.set_ylabel("Conversion (%)")
    ax2.set_xlabel("Date")
    ax2.yaxis.set_major_formatter(lambda x, _: f"{x:.1f}%")
    fig.autofmt_xdate(rotation=0, ha="center")
    return _save(fig, dataset, "daily_trend.png")


def plot_conversion_breakdown(sessions: pd.DataFrame, dataset: str) -> str:
    """Conversion rate by acquisition source and device/visitor type."""
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    second = "device_type" if sessions.get("device_type", pd.Series(dtype=object)).nunique() > 1 else "visitor_type"
    specs = [
        ("traffic_source", "Traffic source", axes[0]),
        (second, second.replace("_", " ").title(), axes[1]),
    ]
    for col, title, ax in specs:
        if col not in sessions:
            ax.axis("off")
            continue
        grouped = (
            sessions.groupby(col, observed=True)
            .agg(sessions=("session_id", "nunique"), rate=(TARGET_COLUMN, "mean"))
            .sort_values("sessions", ascending=False)
            .head(8)
            .sort_values("rate", ascending=True)
        )
        bars = ax.barh(grouped.index.astype(str), grouped["rate"] * 100, color=PALETTE["indigo"])
        for bar, value, n in zip(bars, grouped["rate"] * 100, grouped["sessions"], strict=True):
            ax.text(
                value + max(grouped["rate"] * 100) * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}%  (n={_human(n)})",
                va="center",
                fontsize=8,
                color=PALETTE["slate"],
            )
        ax.set_title(f"Conversion by {title.lower()}")
        ax.set_xlabel("Conversion rate (%)")
        ax.set_xlim(0, max(grouped["rate"] * 100) * 1.34 if len(grouped) else 1)
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return _save(fig, dataset, "conversion_breakdown.png")


def plot_funnel(mining: dict[str, Any], dataset: str) -> str | None:
    funnel = mining.get("funnel") or []
    if not funnel or not any(row["sessions"] for row in funnel):
        return None
    _style()
    labels = [row["stage"] for row in funnel]
    counts = [row["sessions"] for row in funnel]
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    colors = [PALETTE["indigo"], PALETTE["indigo"], PALETTE["teal"], PALETTE["teal"], PALETTE["amber"], PALETTE["rose"]]
    bars = ax.barh(range(len(counts)), counts, color=colors[: len(counts)])
    ax.set_yticks(range(len(counts)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    top = max(counts) or 1
    for idx, (bar, count) in enumerate(zip(bars, counts, strict=True)):
        share = count / top * 100
        ax.text(
            count + top * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{_human(count)}  ({share:.0f}% of landed)",
            va="center",
            fontsize=9,
            color=PALETTE["slate"],
        )
    ax.set_xlim(0, top * 1.35)
    ax.set_xlabel("Sessions reaching the stage")
    ax.set_title("Purchase funnel: how far sessions get")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return _save(fig, dataset, "funnel.png")


# ---------------------------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------------------------


def plot_model_comparison(metrics: dict[str, Any], dataset: str) -> str:
    _style()
    models = metrics["models"]
    names = [m["name"] for m in models]
    cv_ap = [m["cv"]["average_precision"]["mean"] for m in models]
    cv_ap_std = [m["cv"]["average_precision"]["std"] for m in models]
    roc = [m["holdout"]["roc_auc"] for m in models]
    pr = [m["holdout"]["pr_auc"] for m in models]

    x = np.arange(len(names))
    width = 0.26
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.bar(x - width, cv_ap, width, yerr=cv_ap_std, capsize=3, label="CV PR-AUC (mean ± sd)", color=PALETTE["indigo"])
    ax.bar(x, roc, width, label="Holdout ROC-AUC", color=PALETTE["teal"])
    ax.bar(x + width, pr, width, label="Holdout PR-AUC", color=PALETTE["amber"])
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison")
    ax.legend(ncol=3, loc="upper left")
    best = metrics.get("best_model")
    if best in names:
        idx = names.index(best)
        ax.annotate(
            "selected",
            xy=(idx, max(roc[idx], pr[idx]) + 0.03),
            ha="center",
            fontsize=8,
            color=PALETTE["rose"],
            fontweight="bold",
        )
    fig.tight_layout()
    return _save(fig, dataset, "model_comparison.png")


def plot_roc_pr(metrics: dict[str, Any], dataset: str) -> str:
    _style()
    curves = metrics["curves"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.3))
    ax1.plot(curves["roc"]["fpr"], curves["roc"]["tpr"], color=PALETTE["indigo"], linewidth=2.2)
    ax1.plot([0, 1], [0, 1], linestyle="--", color=PALETTE["muted"], linewidth=1)
    ax1.set_xlabel("False positive rate")
    ax1.set_ylabel("True positive rate")
    ax1.set_title(f"ROC curve · AUC {metrics['holdout']['roc_auc']:.3f}")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1.01)

    ax2.plot(curves["pr"]["recall"], curves["pr"]["precision"], color=PALETTE["teal"], linewidth=2.2)
    baseline = metrics["test_positive_rate"]
    ax2.axhline(baseline, linestyle="--", color=PALETTE["muted"], linewidth=1, label=f"Baseline {baseline:.1%}")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title(f"Precision-recall · AP {metrics['holdout']['pr_auc']:.3f}")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1.01)
    ax2.legend()
    fig.tight_layout()
    return _save(fig, dataset, "roc_pr.png")


def plot_calibration_lift(metrics: dict[str, Any], dataset: str) -> str:
    _style()
    curves = metrics["curves"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.3))

    cal = curves["calibration"]
    if cal["prob_pred"]:
        ax1.plot([0, 1], [0, 1], linestyle="--", color=PALETTE["muted"], linewidth=1, label="Perfect")
        ax1.plot(cal["prob_pred"], cal["prob_true"], marker="o", color=PALETTE["indigo"], linewidth=2, label="Calibrated model")
    ax1.set_xlabel("Predicted probability")
    ax1.set_ylabel("Observed conversion")
    ax1.set_title(f"Calibration · Brier {metrics['holdout']['brier']:.3f}")
    ax1.legend()
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)

    lift = curves["lift"]
    ax2.plot(lift["fraction"], lift["lift"], color=PALETTE["amber"], linewidth=2.2)
    ax2.axhline(1.0, linestyle="--", color=PALETTE["muted"], linewidth=1)
    ax2.set_xlabel("Share of sessions targeted")
    ax2.set_ylabel("Lift over random")
    ax2.set_title(f"Lift · {lift['lift_at_10']:.1f}x at top 10%")
    fig.tight_layout()
    return _save(fig, dataset, "calibration_lift.png")


def plot_feature_importance(metrics: dict[str, Any], dataset: str) -> str | None:
    importance = metrics.get("feature_importance") or []
    if not importance:
        return None
    _style()
    top = list(reversed(importance[:15]))
    labels = [row["feature"].replace("_", " ") for row in top]
    values = [row["importance"] for row in top]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.barh(labels, values, color=PALETTE["teal"])
    ax.set_xlabel("Drop in average precision when shuffled")
    ax.set_title("Permutation importance")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return _save(fig, dataset, "feature_importance.png")


def plot_shap_importance(metrics: dict[str, Any], dataset: str) -> str | None:
    values = (metrics.get("shap") or {}).get("mean_abs") or []
    if not values:
        return None
    _style()
    top = list(reversed(values[:15]))
    labels = [row["feature"].replace("_", " ") for row in top]
    magnitudes = [row["mean_abs_shap"] for row in top]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.barh(labels, magnitudes, color=PALETTE["indigo"])
    ax.set_xlabel("Mean |SHAP value| (log-odds)")
    ax.set_title("What drives the model's decisions")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return _save(fig, dataset, "shap_importance.png")


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------


def plot_clusters(mining: dict[str, Any], dataset: str) -> str | None:
    clusters = mining.get("clusters") or {}
    if not clusters.get("available"):
        return None
    points = pd.DataFrame(clusters["points"])
    if points.empty:
        return None
    _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))

    names = list(dict.fromkeys(points["cluster_name"]))
    for idx, name in enumerate(names):
        subset = points.loc[points["cluster_name"] == name]
        ax1.scatter(
            subset["x"],
            subset["y"],
            s=9,
            alpha=0.55,
            color=SERIES[idx % len(SERIES)],
            label=f"{name} ({len(subset):,})",
            linewidths=0,
        )
    ax1.set_xlabel("Behavioural component 1")
    ax1.set_ylabel("Behavioural component 2")
    ax1.set_title("Session segments (PCA projection)")
    ax1.legend(markerscale=2.2, fontsize=7.5, loc="best")

    profiles = pd.DataFrame(clusters["profiles"])
    order = profiles.sort_values("conversion_rate", ascending=True)
    bars = ax2.barh(order["name"], order["conversion_rate"] * 100, color=PALETTE["teal"])
    for bar, value, size in zip(bars, order["conversion_rate"] * 100, order["size"], strict=True):
        ax2.text(value + 0.25, bar.get_y() + bar.get_height() / 2, f"{value:.1f}%  (n={size:,})", va="center", fontsize=8, color=PALETTE["slate"])
    ax2.set_xlabel("Conversion rate (%)")
    ax2.set_title("Conversion by segment")
    ax2.set_xlim(0, max(order["conversion_rate"] * 100) * 1.35 if len(order) else 1)
    ax2.grid(axis="y", visible=False)
    fig.tight_layout()
    return _save(fig, dataset, "clusters.png")


def plot_customer_segments(mining: dict[str, Any], dataset: str) -> str | None:
    customers = mining.get("customers") or {}
    if not customers.get("available"):
        return None
    profiles = pd.DataFrame(customers["profiles"])
    if profiles.empty:
        return None
    _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))

    ax1.scatter(
        profiles["frequency"],
        profiles["monetary"],
        s=profiles["share"] * 2_900 + 60,
        color=PALETTE["indigo"],
        alpha=0.75,
        edgecolor="white",
        linewidth=1.4,
    )
    for row in profiles.itertuples(index=False):
        ax1.annotate(row.segment, (row.frequency, row.monetary), textcoords="offset points", xytext=(0, 11), ha="center", fontsize=8, color=PALETTE["ink"])
    ax1.set_xlabel("Average sessions per customer")
    ax1.set_ylabel("Average revenue ($)")
    ax1.set_title("Customer value map")

    bars = ax2.bar(profiles["segment"], profiles["share"] * 100, color=PALETTE["amber"])
    for bar, share in zip(bars, profiles["share"] * 100, strict=True):
        ax2.text(bar.get_x() + bar.get_width() / 2, share + 0.4, f"{share:.1f}%", ha="center", fontsize=8, color=PALETTE["slate"])
    ax2.set_ylabel("Share of customers (%)")
    ax2.set_title("Segment size")
    ax2.tick_params(axis="x", rotation=18)
    ax2.grid(axis="x", visible=False)
    fig.tight_layout()
    return _save(fig, dataset, "customer_segments.png")


def generate_all_figures(
    dataset: str,
    sessions: pd.DataFrame,
    mining: dict[str, Any],
    metrics: dict[str, Any],
) -> list[str]:
    """Render every figure that the dataset supports and return their paths."""
    _style()
    outputs: list[str | None] = [
        plot_daily_trend(sessions, dataset),
        plot_conversion_breakdown(sessions, dataset),
        plot_funnel(mining, dataset),
        plot_model_comparison(metrics, dataset),
        plot_roc_pr(metrics, dataset),
        plot_calibration_lift(metrics, dataset),
        plot_feature_importance(metrics, dataset),
        plot_shap_importance(metrics, dataset),
        plot_clusters(mining, dataset),
        plot_customer_segments(mining, dataset),
    ]
    return [path for path in outputs if path]


def figure_dir(dataset: str) -> Path:
    path = FIGURE_DIR / dataset
    path.mkdir(parents=True, exist_ok=True)
    return path


def ALPHA(color: str, alpha: float) -> tuple[float, float, float, float]:
    """Apply an alpha channel to a hex colour."""
    color = color.lstrip("#")
    r, g, b = (int(color[i : i + 2], 16) / 255 for i in (0, 2, 4))
    return (r, g, b, alpha)
