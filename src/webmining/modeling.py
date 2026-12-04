"""Model training, evaluation, calibration and explainability.

Four classifiers are compared under a leakage-aware split:

* Logistic regression (interpretable baseline)
* Random forest
* Histogram gradient boosting (scikit-learn)
* XGBoost (tuned with a small randomized search)

The best model by cross-validated PR-AUC is calibrated with isotonic
regression on out-of-fold predictions, a decision threshold is optimised for
F1, and the final bundle is written with joblib.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import xgboost as xgb

from .config import (
    ARTIFACT_DIR,
    DATASET_LABELS,
    FEATURE_SPECS,
    SEED,
    TARGET_COLUMN,
    feature_spec,
)

SCORING = {
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "f1": "f1",
    "precision": "precision",
    "recall": "recall",
}


# ---------------------------------------------------------------------------
# Preprocessing and model zoo
# ---------------------------------------------------------------------------


def make_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=15,
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric_pipe, numeric),
            ("cat", categorical_pipe, categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def _make_pipeline(
    dataset: str, classifier: Any, numeric: list[str], categorical: list[str]
) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", make_preprocessor(numeric, categorical)),
            ("model", classifier),
        ]
    )


def build_model_zoo(
    dataset: str,
    numeric: list[str],
    categorical: list[str],
    scale_pos_weight: float,
    seed: int = SEED,
    quick: bool = False,
) -> dict[str, Pipeline]:
    """Return fresh, unfitted pipelines for every candidate model."""
    trees = 120 if quick else 350
    xgb_trees = 200 if quick else 550
    models: dict[str, Pipeline] = {
        "Logistic Regression": _make_pipeline(
            dataset,
            LogisticRegression(
                C=1.0,
                class_weight="balanced",
                max_iter=2_000,
                solver="lbfgs",
                random_state=seed,
            ),
            numeric,
            categorical,
        ),
        "Random Forest": _make_pipeline(
            dataset,
            RandomForestClassifier(
                n_estimators=trees,
                min_samples_leaf=4,
                max_features="sqrt",
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=seed,
            ),
            numeric,
            categorical,
        ),
        "Hist Gradient Boosting": _make_pipeline(
            dataset,
            HistGradientBoostingClassifier(
                max_iter=120 if quick else 320,
                learning_rate=0.06,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                class_weight="balanced",
                early_stopping=True,
                validation_fraction=0.1,
                random_state=seed,
            ),
            numeric,
            categorical,
        ),
        "XGBoost": _make_pipeline(
            dataset,
            xgb.XGBClassifier(
                n_estimators=xgb_trees,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.8,
                min_child_weight=2,
                reg_lambda=1.0,
                scale_pos_weight=scale_pos_weight,
                eval_metric="aucpr",
                tree_method="hist",
                n_jobs=-1,
                random_state=seed,
                verbosity=0,
            ),
            numeric,
            categorical,
        ),
    }
    return models


def tune_xgboost(
    model: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups: pd.Series | None,
    seed: int = SEED,
) -> tuple[Pipeline, dict[str, Any]]:
    """Small randomized search around sensible XGBoost defaults."""
    param_distributions = {
        "model__n_estimators": [350, 500, 650],
        "model__max_depth": [3, 4, 5],
        "model__learning_rate": [0.03, 0.05, 0.08],
        "model__subsample": [0.8, 0.9, 1.0],
        "model__colsample_bytree": [0.7, 0.8, 1.0],
        "model__min_child_weight": [1, 2, 4],
    }
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed) if groups is not None else StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    search = RandomizedSearchCV(
        model,
        param_distributions=param_distributions,
        n_iter=6,
        scoring="average_precision",
        cv=cv,
        random_state=seed,
        n_jobs=1,
        refit=False,
        verbose=0,
    )
    fit_params = {"groups": groups} if groups is not None else {}
    search.fit(X_train, y_train, **fit_params)
    best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    return model.set_params(**search.best_params_), {
        "best_params": best_params,
        "best_cv_pr_auc": round(float(search.best_score_), 4),
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def binary_metrics(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= threshold).astype(int)
    cm = confusion_matrix(y_true, predictions, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probabilities)), 4),
        "accuracy": round(float(accuracy_score(y_true, predictions)), 4),
        "precision": round(float(precision_score(y_true, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, predictions, zero_division=0)), 4),
        "brier": round(float(brier_score_loss(y_true, probabilities)), 4),
        "log_loss": round(float(log_loss(y_true, np.clip(probabilities, 1e-6, 1 - 1e-6))), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "predicted_positive_rate": round(float(predictions.mean()), 4),
        "support": int(len(y_true)),
        "positives": int(y_true.sum()),
    }


def _best_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> tuple[float, float]:
    thresholds = np.linspace(0.005, 0.9, 180)
    scores = [
        f1_score(y_true, (probabilities >= t).astype(int), zero_division=0)
        for t in thresholds
    ]
    best_idx = int(np.argmax(scores))
    return float(thresholds[best_idx]), float(scores[best_idx])


def _curves(y_true: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    fpr, tpr, _ = roc_curve(y_true, p)
    precision, recall, _ = precision_recall_curve(y_true, p)

    def downsample(arrays: list[np.ndarray], n: int = 200) -> list[list[float]]:
        length = len(arrays[0])
        if length <= n:
            return [arr.tolist() for arr in arrays]
        idx = np.linspace(0, length - 1, n).astype(int)
        return [arr[idx].tolist() for arr in arrays]

    fpr_s, tpr_s = downsample([fpr, tpr])
    prec_s, rec_s = downsample([precision, recall])

    try:
        prob_true, prob_pred = calibration_curve(
            y_true, p, n_bins=10, strategy="quantile"
        )
        calibration = {
            "prob_true": np.round(prob_true, 4).tolist(),
            "prob_pred": np.round(prob_pred, 4).tolist(),
        }
    except ValueError:
        calibration = {"prob_true": [], "prob_pred": []}

    thresholds = np.linspace(0.005, 0.9, 90)
    f1s, precisions, recalls = [], [], []
    for t in thresholds:
        pred = (p >= t).astype(int)
        f1s.append(float(f1_score(y_true, pred, zero_division=0)))
        precisions.append(float(precision_score(y_true, pred, zero_division=0)))
        recalls.append(float(recall_score(y_true, pred, zero_division=0)))

    order = np.argsort(-p)
    y_sorted = y_true[order]
    cumulative = np.cumsum(y_sorted)
    total_pos = max(int(y_sorted.sum()), 1)
    fractions = np.linspace(0.01, 1.0, 50)
    capture = []
    lift = []
    for frac in fractions:
        k = max(1, int(round(frac * len(y_sorted))))
        cap = cumulative[k - 1] / total_pos
        capture.append(float(cap))
        lift.append(float(cap / frac))
    capture_at_10 = capture[9] if len(capture) > 9 else capture[-1]
    lift_at_10 = lift[9] if len(lift) > 9 else lift[-1]

    return {
        "roc": {
            "fpr": np.round(fpr_s, 4).tolist(),
            "tpr": np.round(tpr_s, 4).tolist(),
        },
        "pr": {
            "precision": np.round(prec_s, 4).tolist(),
            "recall": np.round(rec_s, 4).tolist(),
        },
        "calibration": calibration,
        "threshold_curve": {
            "threshold": np.round(thresholds, 3).tolist(),
            "f1": np.round(f1s, 4).tolist(),
            "precision": np.round(precisions, 4).tolist(),
            "recall": np.round(recalls, 4).tolist(),
        },
        "lift": {
            "fraction": np.round(fractions, 3).tolist(),
            "capture": np.round(capture, 4).tolist(),
            "lift": np.round(lift, 3).tolist(),
            "capture_at_10": round(capture_at_10, 4),
            "lift_at_10": round(lift_at_10, 3),
        },
    }


# ---------------------------------------------------------------------------
# SHAP helpers
# ---------------------------------------------------------------------------


def _strip_feature_prefix(name: str) -> str:
    return name.split("__", 1)[1] if "__" in name else name


def _original_feature(name: str, numeric: list[str], categorical: list[str]) -> str:
    stripped = _strip_feature_prefix(name)
    if stripped.startswith("missingindicator_"):
        candidate = stripped.replace("missingindicator_", "", 1)
        if candidate in numeric:
            return candidate
    if stripped in numeric:
        return stripped
    for cat in sorted(categorical, key=len, reverse=True):
        if stripped == cat or stripped.startswith(f"{cat}_"):
            return cat
    return stripped


def _shap_matrix(explainer: Any, transformed: np.ndarray) -> np.ndarray:
    values = explainer.shap_values(transformed)
    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]
    values = np.asarray(values)
    if values.ndim == 3:
        # Some libraries return (samples, features, outputs).
        values = values[:, :, 1] if values.shape[2] > 1 else values[:, :, 0]
    return values


def _aggregate_shap(
    values: np.ndarray,
    feature_names: np.ndarray,
    numeric: list[str],
    categorical: list[str],
) -> dict[str, np.ndarray]:
    aggregated: dict[str, np.ndarray] = {}
    for idx, name in enumerate(feature_names):
        original = _original_feature(str(name), numeric, categorical)
        aggregated.setdefault(original, np.zeros(values.shape[0]))
        aggregated[original] += values[:, idx]
    return aggregated


def _mean_shap(
    pipeline: Pipeline,
    X_sample: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, str]:
    pre = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    transformed = pre.transform(X_sample)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed)
    feature_names = pre.get_feature_names_out()

    explainer_kind = "tree"
    try:
        if isinstance(model, LogisticRegression):
            explainer_kind = "linear"
            background = transformed[: min(200, len(transformed))]
            masker = shap.maskers.Independent(background, max_samples=len(background))
            explainer = shap.LinearExplainer(model, masker)
        else:
            explainer = shap.TreeExplainer(model)
        values = _shap_matrix(explainer, transformed)
    except Exception:
        return [], None, "unavailable"

    aggregated = _aggregate_shap(values, feature_names, numeric, categorical)
    mean_abs = [
        {"feature": feature, "mean_abs_shap": round(float(np.abs(vals).mean()), 5)}
        for feature, vals in aggregated.items()
    ]
    mean_abs.sort(key=lambda r: -r["mean_abs_shap"])

    sample_explanation = None
    if values.shape[0]:
        importance = np.abs(values).sum(axis=1)
        row_idx = int(np.argmax(importance))
        contributions = []
        for feature, vals in aggregated.items():
            contributions.append(
                {
                    "feature": feature,
                    "contribution": round(float(vals[row_idx]), 5),
                    "value": _json_scalar(X_sample.iloc[row_idx][feature])
                    if feature in X_sample.columns
                    else None,
                }
            )
        contributions.sort(key=lambda r: -abs(float(r["contribution"])))
        base = explainer.expected_value
        if isinstance(base, (list, np.ndarray)):
            base = float(np.asarray(base).ravel()[0])
        else:
            base = float(base)
        sample_explanation = {
            "base_value_log_odds": round(base, 4),
            "predicted_probability": round(float(pipeline.predict_proba(X_sample.iloc[[row_idx]])[:, 1][0]), 4),
            "actual": int(X_sample.iloc[row_idx].get("_actual", 0)) if "_actual" in X_sample else 0,
            "contributions": contributions[:15],
        }
    return mean_abs[:25], sample_explanation, explainer_kind


def explain_prediction(
    bundle: dict[str, Any],
    row: pd.DataFrame,
) -> dict[str, Any]:
    """Explain one prediction with SHAP, aggregated back to input features."""
    pipeline: Pipeline = bundle["pipeline"]
    numeric = bundle["numeric_features"]
    categorical = bundle["categorical_features"]
    pre = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    transformed = pre.transform(row)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed)
    feature_names = pre.get_feature_names_out()

    try:
        if isinstance(model, LogisticRegression):
            background = bundle.get("shap_background")
            if background is None:
                return {"available": False, "contributions": []}
            background = np.asarray(background)
            masker = shap.maskers.Independent(background, max_samples=len(background))
            explainer = shap.LinearExplainer(model, masker)
        else:
            explainer = shap.TreeExplainer(model)
        values = _shap_matrix(explainer, transformed)
    except Exception as exc:  # pragma: no cover - depends on optional tree types
        return {"available": False, "reason": str(exc), "contributions": []}

    aggregated = _aggregate_shap(values, feature_names, numeric, categorical)
    contributions = []
    for feature, vals in aggregated.items():
        contributions.append(
            {
                "feature": feature,
                "contribution": round(float(vals[0]), 5),
                "value": _json_scalar(row.iloc[0][feature]) if feature in row.columns else None,
            }
        )
    contributions.sort(key=lambda r: -abs(float(r["contribution"])))
    base = explainer.expected_value
    if isinstance(base, (list, np.ndarray)):
        base = float(np.asarray(base).ravel()[0])
    return {
        "available": True,
        "base_value_log_odds": round(float(base), 4),
        "contributions": contributions[:12],
    }


def predict_probability(bundle: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    """Predict calibrated conversion probability for one or more rows."""
    probabilities = bundle["pipeline"].predict_proba(X)[:, 1]
    calibrator = bundle.get("calibrator")
    if calibrator is not None:
        probabilities = calibrator.predict(probabilities)
    return np.clip(np.asarray(probabilities, dtype=float), 0.0, 1.0)


def _json_scalar(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return round(float(value), 4)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    if pd.isna(value) if not isinstance(value, (list, dict)) else False:
        return None
    return value


# ---------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------


def _split_data(
    sessions: pd.DataFrame, dataset: str, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    if dataset == "synthetic" and "start_time" in sessions and sessions["start_time"].notna().any():
        cutoff = sessions["start_time"].quantile(0.8)
        train = sessions.loc[sessions["start_time"] <= cutoff].copy()
        test = sessions.loc[sessions["start_time"] > cutoff].copy()
        if train[TARGET_COLUMN].sum() >= 20 and test[TARGET_COLUMN].sum() >= 20:
            split = {
                "type": "time",
                "cutoff": pd.Timestamp(cutoff).isoformat(),
                "train_start": train["start_time"].min().isoformat(),
                "train_end": train["start_time"].max().isoformat(),
                "test_start": test["start_time"].min().isoformat(),
                "test_end": test["start_time"].max().isoformat(),
            }
            return train, test, split

    train, test = train_test_split(
        sessions, test_size=0.2, stratify=sessions[TARGET_COLUMN], random_state=seed
    )
    return train.copy(), test.copy(), {
        "type": "stratified random",
        "cutoff": None,
        "train_start": None,
        "train_end": None,
        "test_start": None,
        "test_end": None,
    }


def feature_defaults(
    sessions: pd.DataFrame, numeric: list[str], categorical: list[str]
) -> dict[str, Any]:
    defaults: dict[str, Any] = {}
    for col in numeric:
        series = pd.to_numeric(sessions[col], errors="coerce")
        defaults[col] = round(float(series.median()), 4) if series.notna().any() else 0.0
    for col in categorical:
        series = sessions[col].dropna().astype(str)
        defaults[col] = series.mode().iat[0] if not series.mode().empty else "Unknown"
    return defaults


def train_and_evaluate(
    dataset: str,
    sessions: pd.DataFrame,
    output_dir: Path | None = None,
    seed: int = SEED,
    quick: bool = False,
    tune: bool = True,
) -> dict[str, Any]:
    """Train, compare, calibrate, explain and persist the behaviour model."""
    if dataset not in FEATURE_SPECS:
        raise ValueError(f"Unknown dataset {dataset!r}")
    numeric, categorical = feature_spec(dataset)
    missing = [c for c in numeric + categorical + [TARGET_COLUMN] if c not in sessions.columns]
    if missing:
        raise KeyError(f"Missing modelling columns: {missing}")

    output_dir = output_dir or (ARTIFACT_DIR / dataset)
    output_dir.mkdir(parents=True, exist_ok=True)
    sessions = sessions.loc[sessions[TARGET_COLUMN].notna()].copy()
    sessions[TARGET_COLUMN] = sessions[TARGET_COLUMN].astype(int)
    train, test, split_info = _split_data(sessions, dataset, seed=seed)

    X_train = train[numeric + categorical].copy()
    y_train = train[TARGET_COLUMN].astype(int)
    X_test = test[numeric + categorical].copy()
    y_test = test[TARGET_COLUMN].astype(int)
    groups_train = train["user_id"].astype(str) if dataset == "synthetic" else None

    neg = int((y_train == 0).sum())
    pos = max(int((y_train == 1).sum()), 1)
    scale_pos_weight = neg / pos

    models = build_model_zoo(
        dataset, numeric, categorical, scale_pos_weight, seed=seed, quick=quick
    )
    tuning_info: dict[str, Any] = {}
    if tune and not quick and dataset in {"synthetic", "uci"}:
        models["XGBoost"], tuning_info = tune_xgboost(
            models["XGBoost"], X_train, y_train, groups_train, seed=seed
        )

    n_splits = 2 if quick else 3
    if groups_train is not None:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    else:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    comparison: list[dict[str, Any]] = []
    fitted: dict[str, Pipeline] = {}
    for name, pipeline in models.items():
        cv_result = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            groups=groups_train if groups_train is not None else None,
            scoring=SCORING,
            n_jobs=1,
            error_score="raise",
        )
        cv_summary = {
            metric: {
                "mean": round(float(np.mean(cv_result[f"test_{metric}"])), 4),
                "std": round(float(np.std(cv_result[f"test_{metric}"])), 4),
            }
            for metric in SCORING
        }
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        holdout = binary_metrics(y_test, probabilities, threshold=0.5)
        comparison.append(
            {
                "name": name,
                "cv": cv_summary,
                "holdout": holdout,
            }
        )
        fitted[name] = pipeline

    best_row = max(comparison, key=lambda r: r["cv"]["average_precision"]["mean"])
    best_name = str(best_row["name"])
    best_pipeline = fitted[best_name]

    # Out-of-fold probabilities on the training set are used for calibration
    # and threshold selection, never the test set.
    oof = cross_val_predict(
        best_pipeline,
        X_train,
        y_train,
        cv=cv,
        groups=groups_train if groups_train is not None else None,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(oof, y_train)
    oof_calibrated = calibrator.predict(oof)
    threshold, oof_f1 = _best_threshold(y_train.to_numpy(), oof_calibrated)

    raw_test = best_pipeline.predict_proba(X_test)[:, 1]
    calibrated_test = calibrator.predict(raw_test)
    holdout_raw_05 = binary_metrics(y_test, raw_test, threshold=0.5)
    holdout_cal_05 = binary_metrics(y_test, calibrated_test, threshold=0.5)
    holdout = binary_metrics(y_test, calibrated_test, threshold=threshold)
    curves = _curves(y_test.to_numpy(), calibrated_test)

    # Permutation importance in the original feature space.
    sample_size = min(2_500 if not quick else 500, len(X_test))
    importance_sample = X_test.sample(sample_size, random_state=seed)
    importance_y = y_test.loc[importance_sample.index]
    try:
        permutation = permutation_importance(
            best_pipeline,
            importance_sample,
            importance_y,
            scoring="average_precision",
            n_repeats=1 if quick else 3,
            random_state=seed,
            n_jobs=1,
        )
        feature_importance = [
            {
                "feature": feature,
                "importance": round(float(mean), 5),
                "std": round(float(std), 5),
            }
            for feature, mean, std in zip(
                numeric + categorical, permutation.importances_mean, permutation.importances_std, strict=True
            )
        ]
        feature_importance.sort(key=lambda r: -r["importance"])
    except Exception:
        feature_importance = []

    # SHAP summary and one worked example.
    shap_sample_size = min(250 if not quick else 60, len(X_test))
    shap_sample = X_test.sample(shap_sample_size, random_state=seed).copy()
    shap_sample["_actual"] = y_test.loc[shap_sample.index].to_numpy()
    try:
        mean_shap, sample_explanation, explainer_kind = _mean_shap(
            best_pipeline, shap_sample.drop(columns=["_actual"]), numeric, categorical
        )
    except Exception:
        mean_shap, sample_explanation, explainer_kind = [], None, "unavailable"

    background = None
    if explainer_kind == "linear":
        pre = best_pipeline.named_steps["preprocess"]
        background = pre.transform(X_train.sample(min(150, len(X_train)), random_state=seed))
        if hasattr(background, "toarray"):
            background = background.toarray()

    defaults = feature_defaults(sessions, numeric, categorical)
    trained_at = datetime.now().isoformat(timespec="seconds")
    bundle = {
        "dataset": dataset,
        "pipeline": best_pipeline,
        "calibrator": calibrator,
        "threshold": float(threshold),
        "numeric_features": numeric,
        "categorical_features": categorical,
        "feature_columns": numeric + categorical,
        "defaults": defaults,
        "best_model": best_name,
        "trained_at": trained_at,
        "shap_background": background,
        "explainer_kind": explainer_kind,
        "metrics": {
            "roc_auc": holdout["roc_auc"],
            "pr_auc": holdout["pr_auc"],
            "f1": holdout["f1"],
            "precision": holdout["precision"],
            "recall": holdout["recall"],
            "brier": holdout["brier"],
            "threshold": threshold,
        },
    }
    joblib.dump(bundle, output_dir / "model.joblib")

    metrics: dict[str, Any] = {
        "dataset": dataset,
        "dataset_label": DATASET_LABELS.get(dataset, dataset),
        "generated_at": trained_at,
        "seed": seed,
        "n_sessions": int(len(sessions)),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "positive_rate": round(float(sessions[TARGET_COLUMN].mean()), 4),
        "train_positive_rate": round(float(y_train.mean()), 4),
        "test_positive_rate": round(float(y_test.mean()), 4),
        "split": split_info,
        "features": {
            "numeric": numeric,
            "categorical": categorical,
            "n_features": len(numeric) + len(categorical),
        },
        "class_balance": {"negatives": neg, "positives": pos, "scale_pos_weight": round(scale_pos_weight, 3)},
        "cv": {
            "folds": n_splits,
            "type": "StratifiedGroupKFold (customer groups)" if groups_train is not None else "StratifiedKFold",
            "scoring": "average_precision",
        },
        "tuning": tuning_info,
        "models": comparison,
        "best_model": best_name,
        "threshold": round(float(threshold), 4),
        "threshold_selection": "maximum F1 on calibrated out-of-fold predictions",
        "oof_f1_at_threshold": round(float(oof_f1), 4),
        "holdout": holdout,
        "holdout_at_0_5": {
            "raw": holdout_raw_05,
            "calibrated": holdout_cal_05,
        },
        "curves": curves,
        "feature_importance": feature_importance[:20],
        "shap": {
            "explainer": explainer_kind,
            "mean_abs": mean_shap,
            "sample": sample_explanation,
        },
        "artifacts": {
            "model": str((output_dir / "model.joblib").relative_to(output_dir.parent.parent)),
            "metrics": str((output_dir / "metrics.json").relative_to(output_dir.parent.parent)),
        },
        "notes": _dataset_notes(dataset),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(_to_json_safe(metrics), indent=2), encoding="utf-8"
    )
    return metrics


def _dataset_notes(dataset: str) -> list[str]:
    if dataset == "synthetic":
        return [
            "Event-level clickstream with 180 days of history and 30-minute sessionization.",
            "Split is temporal: the last 20% of sessions form the holdout set.",
            "Customer history features only use sessions that occurred earlier.",
            "Target is derived from /checkout/success events; revenue comes from the order value.",
        ]
    return [
        "UCI Online Shoppers Purchasing Intention dataset (12,330 sessions).",
        "Already session-level, so no page-path mining or customer features are available.",
        "Split is stratified random with a 20% holdout.",
        "Revenue is not present in the source data; the dashboard marks it as unavailable.",
    ]


def _to_json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    if value is pd.NA:
        return None
    return value
