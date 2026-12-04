"""Feature-engineering tests, with a focus on pre-cart leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from webmining.features import build_customer_table, build_session_features


def _events() -> pd.DataFrame:
    rows = [
        # s1: full purchase journey
        ("s1", "u1", "2026-01-01 10:00:00", "e1", "home", False, "/", np.nan),
        ("s1", "u1", "2026-01-01 10:03:00", "e2", "product", False, "/product/electronics/1", np.nan),
        ("s1", "u1", "2026-01-01 10:05:00", "e3", "cart", False, "/cart", np.nan),
        ("s1", "u1", "2026-01-01 10:06:00", "e4", "checkout", False, "/checkout", np.nan),
        ("s1", "u1", "2026-01-01 10:07:00", "e5", "purchase", True, "/checkout/success", 120.0),
        # s2: browse-only visit
        ("s2", "u1", "2026-01-02 11:00:00", "e6", "home", False, "/", np.nan),
        ("s2", "u1", "2026-01-02 11:02:00", "e7", "category", False, "/category/home", np.nan),
        # s3: lands directly on the cart, then buys
        ("s3", "u2", "2026-01-03 12:00:00", "e8", "cart", False, "/cart", np.nan),
        ("s3", "u2", "2026-01-03 12:01:00", "e9", "checkout", False, "/checkout", np.nan),
        ("s3", "u2", "2026-01-03 12:02:00", "e10", "purchase", True, "/checkout/success", 80.0),
    ]
    events = pd.DataFrame(
        rows,
        columns=[
            "session_id",
            "user_id",
            "timestamp",
            "event_id",
            "page_type",
            "is_purchase",
            "url",
            "order_value",
        ],
    )
    events["timestamp"] = pd.to_datetime(events["timestamp"])
    events["traffic_source"] = "Organic Search"
    events["device_type"] = "Desktop"
    events["browser"] = "Chrome"
    events["os"] = "Windows"
    events["country"] = "United States"
    events["campaign"] = "none"
    return events


@pytest.fixture(scope="module")
def feature_views() -> tuple[pd.DataFrame, pd.DataFrame]:
    events = _events()
    return (
        build_session_features(events, snapshot="full").set_index("session_id"),
        build_session_features(events, snapshot="pre_cart").set_index("session_id"),
    )


def test_full_snapshot_sees_the_whole_funnel(feature_views) -> None:
    full, _ = feature_views
    row = full.loc["s1"]

    assert row["n_pageviews"] == 5
    assert row["cart_adds"] == 1
    assert row["checkout_starts"] == 1
    assert row["max_funnel_stage"] == 5
    assert row["reached_cart"] == 1
    assert row["reached_checkout"] == 1
    assert row["converted"] == 1
    assert row["revenue"] == pytest.approx(120.0)


def test_pre_cart_snapshot_has_no_cart_or_checkout_leakage(feature_views) -> None:
    _, pre = feature_views
    row = pre.loc["s1"]

    assert row["n_pageviews"] == 2
    assert row["cart_adds"] == 0
    assert row["checkout_starts"] == 0
    assert row["max_funnel_stage"] == 3
    assert row["reached_cart"] == 0
    assert row["reached_checkout"] == 0
    # The label still comes from the full visit.
    assert row["converted"] == 1
    assert row["revenue"] == pytest.approx(120.0)


def test_pre_cart_keeps_sessions_that_land_on_the_cart(feature_views) -> None:
    _, pre = feature_views
    row = pre.loc["s3"]

    assert row["n_pageviews"] == 1
    assert row["entry_page"] == "cart"
    assert row["converted"] == 1


def test_customer_history_is_causal(feature_views) -> None:
    _, pre = feature_views
    first = pre.loc["s1"]
    second = pre.loc["s2"]

    assert first["past_sessions"] == 0
    assert first["past_conversions"] == 0
    assert second["past_sessions"] == 1
    assert second["past_conversions"] == 1
    assert second["conversion_history"] == pytest.approx(1.0)
    assert second["visitor_type"] == "Returning"
    assert first["visitor_type"] == "New"


def test_customer_table_aggregates_rfm(feature_views) -> None:
    full, _ = feature_views
    customers = build_customer_table(full.reset_index()).set_index("user_id")

    assert customers.loc["u1", "frequency"] == 2
    assert customers.loc["u1", "conversions"] == 1
    assert customers.loc["u2", "monetary"] == pytest.approx(80.0)
    assert customers.loc["u1", "conversion_rate"] == pytest.approx(0.5)


def test_unknown_snapshot_raises() -> None:
    with pytest.raises(ValueError):
        build_session_features(_events(), snapshot="tomorrow")
