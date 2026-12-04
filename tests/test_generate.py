"""Tests for the synthetic web-log generator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from webmining.generate import generate_web_logs


def test_generator_schema_and_outcome() -> None:
    logs, summary = generate_web_logs(
        n_sessions=140, days=10, end_date="2026-02-10", seed=7
    )

    expected = {
        "event_id",
        "timestamp",
        "cookie_id",
        "ip_address",
        "user_agent",
        "method",
        "url",
        "referrer",
        "status_code",
        "bytes_sent",
        "country",
        "device_type",
        "browser",
        "os",
        "traffic_source",
        "campaign",
        "order_value",
    }
    assert expected.issubset(logs.columns)
    assert logs["event_id"].is_unique
    assert logs["timestamp"].is_monotonic_increasing
    assert len(logs) > summary.n_sessions  # every visit has at least one page

    purchases = logs["url"].str.contains("/checkout/success", regex=False)
    assert purchases.any()
    assert logs.loc[purchases, "order_value"].notna().all()
    assert logs.loc[purchases, "order_value"].gt(0).all()
    assert logs.loc[~purchases, "order_value"].isna().all()

    assert 0 < summary.conversion_rate < 0.25
    assert summary.revenue > 0
    assert summary.n_bots > 0


def test_generator_is_reproducible() -> None:
    first, first_summary = generate_web_logs(
        n_sessions=120, days=8, end_date="2026-03-01", seed=123
    )
    second, second_summary = generate_web_logs(
        n_sessions=120, days=8, end_date="2026-03-01", seed=123
    )

    assert first_summary.as_dict() == second_summary.as_dict()
    pd.testing.assert_frame_equal(first, second)
    assert np.isclose(first_summary.conversion_rate, second_summary.conversion_rate)


def test_generator_rejects_tiny_inputs() -> None:
    import pytest

    with pytest.raises(ValueError):
        generate_web_logs(n_sessions=50, days=10)
    with pytest.raises(ValueError):
        generate_web_logs(n_sessions=200, days=3)
