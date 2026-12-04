"""Shared helpers for the Streamlit dashboard.

Everything that touches disk or a model goes through a cached loader so page
switches stay fast.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from .config import (
    ARTIFACT_DIR,
    DATASET_LABELS,
    FEATURE_SPECS,
    PROCESSED_DIR,
    PROJECT_ROOT,
    TARGET_COLUMN,
)
from .modeling import predict_probability

# ---------------------------------------------------------------------------
# Visual language
# ---------------------------------------------------------------------------

COLORS = {
    "primary": "#4F46E5",
    "primary_soft": "#EEF2FF",
    "teal": "#0EA5E9",
    "teal_soft": "#E0F2FE",
    "amber": "#F59E0B",
    "rose": "#F43F5E",
    "emerald": "#10B981",
    "slate": "#64748B",
    "ink": "#0F172A",
    "muted": "#E2E8F0",
    "surface": "#FFFFFF",
}
SERIES_COLORS = [
    COLORS["primary"],
    COLORS["teal"],
    COLORS["amber"],
    COLORS["rose"],
    COLORS["emerald"],
    "#8B5CF6",
    "#14B8A6",
    "#F97316",
]


def dataset_label(dataset: str) -> str:
    return DATASET_LABELS.get(dataset, dataset)


def fmt_int(value: float | int | None) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{value:,.0f}"


def fmt_pct(value: float | None, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{value * 100:.{digits}f}%"


def fmt_money(value: float | None) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    if value >= 1_000_000:
        return f"${value / 1_000_000:.2f}M"
    if value >= 10_000:
        return f"${value / 1_000:.1f}k"
    return f"${value:,.0f}"


def fmt_metric(value: float | None, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{value:.{digits}f}"


# ---------------------------------------------------------------------------
# Artifact discovery and loading
# ---------------------------------------------------------------------------


def artifact_status(dataset: str) -> dict[str, bool]:
    out = PROCESSED_DIR / dataset
    artifacts = ARTIFACT_DIR / dataset
    return {
        "sessions": (out / "sessions.csv").exists(),
        "model_features": (out / "model_features.csv").exists(),
        "model": (artifacts / "model.joblib").exists(),
        "metrics": (artifacts / "metrics.json").exists(),
        "mining": (artifacts / "mining.json").exists(),
    }


def dataset_ready(dataset: str) -> bool:
    status = artifact_status(dataset)
    return status["sessions"] and status["model"] and status["metrics"] and status["mining"]


def available_datasets() -> list[str]:
    return [d for d in ("synthetic", "uci") if dataset_ready(d)]


def pipeline_command(dataset: str) -> str:
    return f"python -m webmining.pipeline --dataset {dataset}"


@st.cache_data(show_spinner=False)
def load_metrics(dataset: str) -> dict[str, Any]:
    path = ARTIFACT_DIR / dataset / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_mining(dataset: str) -> dict[str, Any]:
    path = ARTIFACT_DIR / dataset / "mining.json"
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_sessions(dataset: str) -> pd.DataFrame:
    path = PROCESSED_DIR / dataset / "sessions.csv"
    frame = pd.read_csv(path, parse_dates=["start_time", "end_time"])
    return frame


@st.cache_data(show_spinner=False)
def load_model_features(dataset: str) -> pd.DataFrame:
    path = PROCESSED_DIR / dataset / "model_features.csv"
    return pd.read_csv(path, parse_dates=["start_time", "end_time"])


@st.cache_resource(show_spinner=False)
def load_bundle(dataset: str) -> dict[str, Any]:
    return joblib.load(ARTIFACT_DIR / dataset / "model.joblib")


@st.cache_data(show_spinner=False)
def load_holdout_predictions(dataset: str) -> tuple[np.ndarray, np.ndarray]:
    """Recreate the holdout split and score it with the saved bundle."""
    bundle = load_bundle(dataset)
    frame = load_model_features(dataset)
    metrics = load_metrics(dataset)
    split = metrics["split"]
    seed = int(metrics.get("seed", 42))
    columns = bundle["feature_columns"]
    if split.get("type") == "time" and split.get("cutoff"):
        cutoff = pd.Timestamp(split["cutoff"])
        test = frame.loc[frame["start_time"] > cutoff].copy()
    else:
        from sklearn.model_selection import train_test_split

        _, test = train_test_split(
            frame,
            test_size=0.2,
            stratify=frame[TARGET_COLUMN],
            random_state=seed,
        )
    y = test[TARGET_COLUMN].astype(int).to_numpy()
    probabilities = predict_probability(bundle, test[columns])
    return y, probabilities


def threshold_metrics(y: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, Any]:
    predictions = (probabilities >= threshold).astype(int)
    tp = int(((predictions == 1) & (y == 1)).sum())
    fp = int(((predictions == 1) & (y == 0)).sum())
    fn = int(((predictions == 0) & (y == 1)).sum())
    tn = int(((predictions == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / max(len(y), 1)
    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "flagged": tp + fp,
        "flagged_rate": (tp + fp) / max(len(y), 1),
        "captured": tp / max(tp + fn, 1),
    }


# ---------------------------------------------------------------------------
# ECharts scaffolding
# ---------------------------------------------------------------------------


def chart_base() -> dict[str, Any]:
    return {
        "backgroundColor": "transparent",
        "textStyle": {
            "fontFamily": "Inter, 'Segoe UI', sans-serif",
            "color": COLORS["ink"],
        },
        "grid": {"left": 8, "right": 16, "top": 34, "bottom": 8, "containLabel": True},
        "tooltip": {
            "backgroundColor": "rgba(15, 23, 42, 0.94)",
            "borderWidth": 0,
            "padding": [8, 12],
            "textStyle": {"color": "#F8FAFC", "fontSize": 12},
        },
    }


def with_title(option: dict[str, Any], title: str, subtitle: str | None = None) -> dict[str, Any]:
    spec = dict(option)
    title_obj: dict[str, Any] = {
        "text": title,
        "left": 0,
        "top": 0,
        "textStyle": {"fontSize": 14, "fontWeight": "600", "color": COLORS["ink"]},
    }
    if subtitle:
        title_obj["subtext"] = subtitle
        title_obj["subtextStyle"] = {"fontSize": 11, "color": COLORS["slate"]}
    spec["title"] = title_obj
    grid = dict(spec.get("grid", chart_base()["grid"]))
    grid["top"] = 58 if subtitle else 40
    spec["grid"] = grid
    return spec


def axis_style() -> dict[str, Any]:
    return {
        "axisLine": {"lineStyle": {"color": COLORS["muted"]}},
        "axisTick": {"show": False},
        "axisLabel": {"color": COLORS["slate"], "fontSize": 11},
        "splitLine": {"lineStyle": {"color": "#F1F5F9"}},
    }


# ---------------------------------------------------------------------------
# Page furniture
# ---------------------------------------------------------------------------


def page_header(eyebrow: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="page-head">
          <div class="eyebrow">{eyebrow}</div>
          <h1>{title}</h1>
          <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(title: str, description: str | None = None) -> None:
    subtitle = f"<p>{description}</p>" if description else ""
    st.markdown(
        f'<div class="section-head"><h2>{title}</h2>{subtitle}</div>',
        unsafe_allow_html=True,
    )


def require_dataset(dataset: str) -> bool:
    if dataset_ready(dataset):
        return True
    st.warning(
        f"No processed artifacts found for **{dataset_label(dataset)}**. "
        f"Run `{pipeline_command(dataset)}` from the project root, then reload this page.",
        icon=":material/database_off:",
    )
    return False


def insight(text: str, kind: str = "info") -> None:
    icon = {
        "info": ":material/lightbulb:",
        "success": ":material/check_circle:",
        "warning": ":material/warning:",
    }.get(kind, ":material/lightbulb:")
    st.info(text, icon=icon)
