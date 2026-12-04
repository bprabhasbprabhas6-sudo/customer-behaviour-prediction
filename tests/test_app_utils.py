"""Tests for dashboard formatting helpers and threshold maths."""

from __future__ import annotations

import numpy as np
import pytest

from webmining.app_utils import fmt_int, fmt_metric, fmt_money, fmt_pct, threshold_metrics


def test_numeric_formatters() -> None:
    assert fmt_int(1234) == "1,234"
    assert fmt_int(None) == "—"
    assert fmt_pct(0.1234) == "12.3%"
    assert fmt_pct(None) == "—"
    assert fmt_metric(0.91234) == "0.912"
    assert fmt_money(15_500) == "$15.5k"
    assert fmt_money(2_500_000) == "$2.50M"
    assert fmt_money(None) == "—"


def test_threshold_metrics_confusion_counts() -> None:
    y = np.array([0, 0, 1, 1, 0, 1])
    probabilities = np.array([0.1, 0.4, 0.8, 0.6, 0.9, 0.2])

    result = threshold_metrics(y, probabilities, threshold=0.5)

    assert result["tp"] == 2
    assert result["fp"] == 1
    assert result["fn"] == 1
    assert result["tn"] == 2
    assert result["flagged"] == 3
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["f1"] == pytest.approx(2 / 3)
    assert result["captured"] == pytest.approx(2 / 3)
