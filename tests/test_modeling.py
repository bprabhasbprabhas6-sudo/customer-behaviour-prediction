"""Tests for metrics, thresholding, prediction and SHAP explanations."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from webmining.modeling import (
    _best_threshold,
    _make_pipeline,
    binary_metrics,
    explain_prediction,
    feature_defaults,
    predict_probability,
)


def _toy_frame(n: int = 80, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    cat = rng.choice(["A", "B"], size=n)
    logits = 1.4 * x + np.where(cat == "A", 0.8, -0.8)
    y = (rng.random(n) < 1 / (1 + np.exp(-logits))).astype(int)
    # Guarantee both classes for the test.
    y[0], y[-1] = 0, 1
    return pd.DataFrame({"x": x, "cat": cat, "converted": y})


def _fitted_bundle(frame: pd.DataFrame) -> dict[str, object]:
    pipeline = _make_pipeline(
        "synthetic",
        LogisticRegression(max_iter=1_000, class_weight="balanced", random_state=0),
        ["x"],
        ["cat"],
    )
    pipeline.fit(frame[["x", "cat"]], frame["converted"])
    raw = pipeline.predict_proba(frame[["x", "cat"]])[:, 1]
    calibrator = IsotonicRegression(out_of_bounds="clip").fit(raw, frame["converted"])
    background = pipeline.named_steps["preprocess"].transform(frame[["x", "cat"]])
    return {
        "pipeline": pipeline,
        "calibrator": calibrator,
        "numeric_features": ["x"],
        "categorical_features": ["cat"],
        "feature_columns": ["x", "cat"],
        "defaults": feature_defaults(frame, ["x"], ["cat"]),
        "shap_background": np.asarray(background),
        "threshold": 0.5,
    }


def test_binary_metrics_perfect_ranking() -> None:
    y = np.array([0, 0, 1, 1])
    probabilities = np.array([0.05, 0.1, 0.9, 0.95])

    metrics = binary_metrics(y, probabilities, threshold=0.5)

    assert metrics["roc_auc"] == 1.0
    assert metrics["pr_auc"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}


def test_best_threshold_maximises_f1() -> None:
    y = np.array([0, 0, 0, 1, 1])
    probabilities = np.array([0.05, 0.2, 0.45, 0.8, 0.95])

    threshold, f1 = _best_threshold(y, probabilities)

    assert 0.4 < threshold <= 0.8
    assert f1 == 1.0


def test_feature_defaults_use_median_and_mode() -> None:
    frame = pd.DataFrame(
        {"x": [1.0, 2.0, 9.0, np.nan], "cat": ["B", "B", "A", "B"]}
    )
    defaults = feature_defaults(frame, ["x"], ["cat"])

    assert defaults["x"] == 2.0
    assert defaults["cat"] == "B"


def test_bundle_round_trip_preserves_probabilities(tmp_path) -> None:
    frame = _toy_frame()
    bundle = _fitted_bundle(frame)

    expected = predict_probability(bundle, frame[["x", "cat"]])
    assert expected.shape == (len(frame),)
    assert ((expected >= 0) & (expected <= 1)).all()

    path = tmp_path / "model.joblib"
    joblib.dump(bundle, path)
    restored = joblib.load(path)
    actual = predict_probability(restored, frame[["x", "cat"]])

    np.testing.assert_allclose(actual, expected, rtol=1e-9)


def test_explain_prediction_returns_signed_contributions() -> None:
    frame = _toy_frame()
    bundle = _fitted_bundle(frame)

    explanation = explain_prediction(bundle, frame[["x", "cat"]].iloc[[3]])

    assert explanation["available"] is True
    assert explanation["contributions"]
    assert {"feature", "contribution", "value"}.issubset(explanation["contributions"][0])
    assert isinstance(explanation["base_value_log_odds"], float)
