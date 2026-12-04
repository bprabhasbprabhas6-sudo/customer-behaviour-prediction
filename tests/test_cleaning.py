"""Tests for URL classification and the cleaning / sessionization stage."""

from __future__ import annotations

import pandas as pd
import pytest

from webmining.cleaning import classify_page, clean_web_logs, normalize_url, sessionize_events


@pytest.mark.parametrize(
    ("path", "page", "category"),
    [
        ("/", "home", None),
        ("/search?q=shoes", "search", None),
        ("/category/electronics", "category", "electronics"),
        ("/product/fashion/1234", "product", "fashion"),
        ("/wishlist", "wishlist", None),
        ("/blog/gift-guide-2026", "content", None),
        ("/account/orders", "account", None),
        ("/support/faq", "support", None),
        ("/cart", "cart", None),
        ("/checkout", "checkout", None),
        ("/checkout/success", "purchase", None),
        ("/about", "other", None),
    ],
)
def test_classify_page(path: str, page: str, category: str | None) -> None:
    assert classify_page(path) == (page, category)


def test_normalize_url_strips_noise() -> None:
    assert normalize_url("HTTPS://Shop.Example.com/Category/Electronics/?sort=popular#top") == (
        "/category/electronics"
    )
    assert normalize_url("") == "/"
    assert normalize_url("/product/electronics/12?ref=home") == "/product/electronics/12"


def _log_row(
    event_id: str,
    timestamp: str,
    url: str,
    *,
    cookie_id: str | None = "u1",
    user_agent: str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0",
    status_code: int = 200,
    campaign: str = "none",
    referrer: str = "",
) -> dict[str, object]:
    return {
        "event_id": event_id,
        "timestamp": timestamp,
        "cookie_id": cookie_id,
        "ip_address": "10.0.0.1",
        "user_agent": user_agent,
        "method": "GET",
        "url": url,
        "referrer": referrer,
        "status_code": status_code,
        "bytes_sent": 1000,
        "country": "United States",
        "device_type": "Desktop",
        "browser": "Chrome",
        "os": "Windows",
        "traffic_source": "Direct",
        "campaign": campaign,
        "order_value": None,
    }


def test_clean_web_logs_removes_noise_and_classifies_pages() -> None:
    logs = pd.DataFrame(
        [
            _log_row("e1", "2026-01-01 10:00:00", "/"),
            _log_row("e2", "2026-01-01 10:05:00", "/product/electronics/1"),
            _log_row("e3", "2026-01-01 10:06:00", "/assets/app.css"),
            _log_row("e4", "2026-01-01 10:07:00", "/product/electronics/1", status_code=404),
            _log_row(
                "e5",
                "2026-01-01 10:08:00",
                "/",
                user_agent="Mozilla/5.0 (compatible; Googlebot/2.1; +http://google.com/bot)",
            ),
            _log_row("e2", "2026-01-01 10:05:00", "/product/electronics/1"),  # duplicate id
            _log_row("e6", "2026-01-01 10:09:00", "/category/electronics"),
        ]
    )

    events, report = clean_web_logs(logs)

    assert report["input_events"] == 7
    assert report["duplicate_events"] == 1
    assert report["bot_events"] == 1
    assert report["failed_requests"] == 1
    assert report["static_requests"] == 1
    assert len(events) == 3
    assert events["page_type"].tolist() == ["home", "product", "category"]
    assert report["n_sessions"] == 1
    assert events["session_id"].nunique() == 1


def test_sessionization_splits_on_inactivity_and_purchase() -> None:
    events = pd.DataFrame(
        [
            _log_row("e1", "2026-01-01 10:00:00", "/"),
            _log_row("e2", "2026-01-01 10:10:00", "/category/electronics"),
            # 40-minute gap -> new session
            _log_row("e3", "2026-01-01 10:50:00", "/product/electronics/1"),
            _log_row("e4", "2026-01-01 10:51:00", "/checkout/success"),
            # anything after a purchase starts a new visit
            _log_row("e5", "2026-01-01 10:52:00", "/"),
        ]
    )
    events["timestamp"] = pd.to_datetime(events["timestamp"])
    events["page_type"] = [
        classify_page(normalize_url(url))[0] for url in events["url"]
    ]
    events["user_id"] = events["cookie_id"]

    sessionized = sessionize_events(events)

    assert sessionized["session_id"].nunique() == 3
    sizes = sessionized.groupby("session_id", observed=True).size().tolist()
    assert sizes == [2, 2, 1]


def test_missing_cookie_falls_back_to_fingerprint() -> None:
    logs = pd.DataFrame(
        [
            _log_row("e1", "2026-01-01 10:00:00", "/", cookie_id=None),
            _log_row("e2", "2026-01-01 10:01:00", "/wishlist", cookie_id=None),
        ]
    )
    events, report = clean_web_logs(logs)

    assert report["missing_cookie_events"] == 2
    assert events["cookie_id"].nunique() == 1
    assert events["cookie_id"].iat[0].startswith("anon-")
    assert events["session_id"].nunique() == 1
