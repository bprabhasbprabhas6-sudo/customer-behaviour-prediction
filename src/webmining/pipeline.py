"""End-to-end command line pipeline.

Usage
-----
    python -m webmining.pipeline --dataset all
    python -m webmining.pipeline --dataset synthetic --sessions 12000 --days 90 --quick
    python -m webmining.pipeline --download-uci

Each run writes:

* ``data/processed/<dataset>/`` - cleaned events, session tables and reports
* ``artifacts/<dataset>/`` - trained model bundle and metrics
* ``reports/figures/<dataset>/`` - static figures for the written report
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

from .cleaning import clean_web_logs
from .config import (
    ARTIFACT_DIR,
    DATASETS,
    DATASET_LABELS,
    PROCESSED_DIR,
    SEED,
    SYNTHETIC_RAW_DIR,
    TARGET_COLUMN,
)
from .datasets import ensure_uci_dataset
from .features import build_session_features, load_uci_sessions
from .generate import generate_and_save
from .mining import build_mining_report
from .modeling import train_and_evaluate
from .plots import generate_all_figures


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _processed_dir(dataset: str) -> Path:
    path = PROCESSED_DIR / dataset
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save_frame(frame: pd.DataFrame, path: Path) -> Path:
    """Persist a table as CSV.

    Parquet is preferred in many projects, but some locked-down Windows
    environments block the Arrow Parquet DLL, so the pipeline writes portable
    CSV files instead.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def _mining_split(events: pd.DataFrame, sessions: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Temporal split used only for evaluating the Markov next-page model."""
    if "start_time" not in sessions or sessions["start_time"].isna().all():
        cutoff = events["timestamp"].quantile(0.8)
    else:
        cutoff = sessions["start_time"].quantile(0.8)
    train_ids = set(sessions.loc[sessions["start_time"] <= cutoff, "session_id"]) if "start_time" in sessions else set()
    if not train_ids:
        train = events.sample(frac=0.8, random_state=seed)
        test = events.drop(train.index)
        return train, test
    train = events.loc[events["session_id"].isin(train_ids)]
    test = events.loc[~events["session_id"].isin(train_ids)]
    return train, test


def run_synthetic(
    n_sessions: int = 36_000,
    days: int = 180,
    seed: int = SEED,
    quick: bool = False,
    tune: bool = True,
    force_generate: bool = False,
    skip_figures: bool = False,
) -> dict[str, Any]:
    started = time.time()
    dataset = "synthetic"
    raw_path = SYNTHETIC_RAW_DIR / "web_logs.csv"

    print(f"\n[{dataset}] preparing raw web logs")
    if force_generate or not raw_path.exists():
        path, summary = generate_and_save(
            n_sessions=n_sessions, days=days, seed=seed, output_dir=SYNTHETIC_RAW_DIR
        )
        print(
            f"  generated {summary.n_events:,} events across {summary.n_sessions:,} visits "
            f"({summary.conversion_rate:.2%} purchases) -> {path.relative_to(path.parents[2])}"
        )
    else:
        print(f"  reusing existing log file {raw_path.relative_to(raw_path.parents[2])}")

    logs = pd.read_csv(raw_path, parse_dates=["timestamp"])

    print(f"[{dataset}] cleaning and sessionizing events")
    events, cleaning_report = clean_web_logs(logs)
    print(
        f"  kept {cleaning_report['clean_events']:,} of {cleaning_report['input_events']:,} events; "
        f"{cleaning_report['n_sessions']:,} sessions, {cleaning_report['n_purchases']:,} purchases"
    )

    print(f"[{dataset}] engineering features")
    full_sessions = build_session_features(events, snapshot="full")
    model_sessions = build_session_features(events, snapshot="pre_cart")
    out = _processed_dir(dataset)
    _save_frame(events, out / "events.csv")
    _save_frame(full_sessions, out / "sessions.csv")
    _save_frame(model_sessions, out / "model_features.csv")
    _write_json(out / "cleaning_report.json", cleaning_report)

    print(f"[{dataset}] mining navigation patterns")
    train_events, test_events = _mining_split(events, full_sessions, seed)
    mining = build_mining_report(
        full_sessions, events, train_events, test_events, dataset=dataset, seed=seed
    )
    _write_json(ARTIFACT_DIR / dataset / "mining.json", mining)
    rules = len(mining.get("associations", {}).get("rules", []))
    markov = mining.get("markov_evaluation", {})
    print(
        f"  {rules} association rules, {len(mining.get('frequent_paths', []))} frequent paths, "
        f"Markov top-1 {markov.get('top1', 0):.1%}"
    )

    print(f"[{dataset}] training and evaluating models")
    metrics = train_and_evaluate(
        dataset, model_sessions, seed=seed, quick=quick, tune=tune
    )
    tr = metrics["holdout"]
    print(
        f"  best={metrics['best_model']}  ROC-AUC={tr['roc_auc']:.3f}  "
        f"PR-AUC={tr['pr_auc']:.3f}  F1={tr['f1']:.3f}  lift@10%={metrics['curves']['lift']['lift_at_10']:.2f}x"
    )

    figures: list[str] = []
    if not skip_figures:
        print(f"[{dataset}] rendering report figures")
        figures = generate_all_figures(dataset, full_sessions, mining, metrics)

    elapsed = round(time.time() - started, 1)
    print(f"[{dataset}] done in {elapsed}s -> {display_path(PROCESSED_DIR / dataset)}")
    return {
        "dataset": dataset,
        "elapsed_seconds": elapsed,
        "cleaning": cleaning_report,
        "metrics": {
            "best_model": metrics["best_model"],
            "roc_auc": tr["roc_auc"],
            "pr_auc": tr["pr_auc"],
            "f1": tr["f1"],
            "threshold": metrics["threshold"],
            "lift_at_10": metrics["curves"]["lift"]["lift_at_10"],
        },
        "figures": figures,
    }


def run_uci(
    seed: int = SEED,
    quick: bool = False,
    tune: bool = True,
    skip_figures: bool = False,
) -> dict[str, Any]:
    started = time.time()
    dataset = "uci"
    print(f"\n[{dataset}] loading UCI online shoppers dataset")
    csv_path = ensure_uci_dataset()
    sessions = load_uci_sessions(csv_path)
    print(f"  {len(sessions):,} sessions, {sessions[TARGET_COLUMN].mean():.2%} purchases")

    out = _processed_dir(dataset)
    _save_frame(sessions, out / "sessions.csv")
    _save_frame(sessions, out / "model_features.csv")

    print(f"[{dataset}] mining session segments")
    mining = build_mining_report(sessions, None, None, None, dataset=dataset, seed=seed)
    _write_json(ARTIFACT_DIR / dataset / "mining.json", mining)

    print(f"[{dataset}] training and evaluating models")
    metrics = train_and_evaluate(dataset, sessions, seed=seed, quick=quick, tune=tune)
    tr = metrics["holdout"]
    print(
        f"  best={metrics['best_model']}  ROC-AUC={tr['roc_auc']:.3f}  "
        f"PR-AUC={tr['pr_auc']:.3f}  F1={tr['f1']:.3f}  lift@10%={metrics['curves']['lift']['lift_at_10']:.2f}x"
    )

    figures: list[str] = []
    if not skip_figures:
        print(f"[{dataset}] rendering report figures")
        figures = generate_all_figures(dataset, sessions, mining, metrics)

    elapsed = round(time.time() - started, 1)
    print(f"[{dataset}] done in {elapsed}s -> {display_path(PROCESSED_DIR / dataset)}")
    return {
        "dataset": dataset,
        "elapsed_seconds": elapsed,
        "metrics": {
            "best_model": metrics["best_model"],
            "roc_auc": tr["roc_auc"],
            "pr_auc": tr["pr_auc"],
            "f1": tr["f1"],
            "threshold": metrics["threshold"],
            "lift_at_10": metrics["curves"]["lift"]["lift_at_10"],
        },
        "figures": figures,
    }


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROCESSED_DIR.parents[1]))
    except ValueError:
        return str(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m webmining.pipeline",
        description="Run the customer behaviour web-mining pipeline end to end.",
    )
    parser.add_argument(
        "--dataset",
        choices=(*DATASETS, "all"),
        default="all",
        help="Which dataset to process (default: all).",
    )
    parser.add_argument("--sessions", type=int, default=36_000, help="Synthetic sessions to generate.")
    parser.add_argument("--days", type=int, default=180, help="Length of the synthetic period in days.")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed.")
    parser.add_argument("--quick", action="store_true", help="Smaller models and fewer tuning rounds.")
    parser.add_argument("--no-tune", action="store_true", help="Skip the XGBoost randomized search.")
    parser.add_argument(
        "--force-generate",
        action="store_true",
        help="Regenerate the synthetic log even if it already exists.",
    )
    parser.add_argument("--skip-figures", action="store_true", help="Do not render static report figures.")
    parser.add_argument(
        "--download-uci",
        action="store_true",
        help="Only download the UCI dataset and exit.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.dataset == "all":
        ensure_uci_dataset()
    if args.download_uci:
        path = ensure_uci_dataset()
        print(f"UCI dataset ready at {path}")
        return 0

    results: list[dict[str, Any]] = []
    if args.dataset in {"all", "synthetic"}:
        results.append(
            run_synthetic(
                n_sessions=args.sessions,
                days=args.days,
                seed=args.seed,
                quick=args.quick,
                tune=not args.no_tune,
                force_generate=args.force_generate,
                skip_figures=args.skip_figures,
            )
        )
    if args.dataset in {"all", "uci"}:
        results.append(
            run_uci(
                seed=args.seed,
                quick=args.quick,
                tune=not args.no_tune,
                skip_figures=args.skip_figures,
            )
        )

    print("\nSummary")
    for result in results:
        m = result["metrics"]
        print(
            f"  {DATASET_LABELS[result['dataset']]:<26} "
            f"ROC-AUC {m['roc_auc']:.3f}  PR-AUC {m['pr_auc']:.3f}  "
            f"F1 {m['f1']:.3f}  ({m['best_model']})"
        )
    print("\nLaunch the dashboard with: python -m streamlit run streamlit_app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
