"""Web log cleaning and sessionization.

The raw log contains noise that a real analytics pipeline must remove before
mining:

* crawler requests (user-agent based),
* failed requests (4xx/5xx),
* duplicate request ids,
* static asset requests,
* missing cookies (fall back to an IP + user-agent fingerprint),
* visits split by 30 minutes of inactivity, a new campaign, an external
  referrer, or a completed purchase.

The output is event-level data with ``session_id`` and ``page_type`` columns.
"""

from __future__ import annotations

import hashlib
import re
from urllib.parse import unquote, urlparse

import numpy as np
import pandas as pd

from .config import SESSION_TIMEOUT_MINUTES

BOT_PATTERN = re.compile(
    r"(?:bot|crawler|crawl|spider|slurp|bingpreview|headless|python-requests|"
    r"python-urllib|curl/|wget|scrapy|ahrefs|semrush|facebookexternalhit|"
    r"monitor|uptime|pingdom|gtmetrix)",
    flags=re.IGNORECASE,
)
STATIC_PATTERN = re.compile(
    r"\.(?:css|js|mjs|map|png|jpe?g|gif|svg|ico|webp|avif|woff2?|ttf|eot|mp4|pdf)$",
    flags=re.IGNORECASE,
)


def normalize_url(url: str) -> str:
    """Lower-case a URL and strip query strings, fragments and trailing slash."""
    if not isinstance(url, str) or not url.strip():
        return "/"
    parsed = urlparse(url.strip())
    path = unquote(parsed.path or "/").lower()
    path = re.sub(r"/{2,}", "/", path)
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    return path or "/"


def classify_page(path: str) -> tuple[str, str | None]:
    """Map a normalized URL path to ``(page_type, product_category)``."""
    if path == "/":
        return "home", None
    if path.startswith("/search"):
        return "search", None
    if path.startswith("/category/"):
        parts = path.split("/")
        category = parts[2] if len(parts) > 2 and parts[2] else None
        return "category", category
    if path.startswith("/product/"):
        parts = path.split("/")
        category = parts[2] if len(parts) > 2 and parts[2] else None
        return "product", category
    if path.startswith("/wishlist"):
        return "wishlist", None
    if path.startswith("/blog"):
        return "content", None
    if path.startswith("/account") or path in {"/login", "/register"}:
        return "account", None
    if path.startswith("/support") or path.startswith("/faq"):
        return "support", None
    if path.startswith("/cart"):
        return "cart", None
    if path.startswith("/checkout/success") or path.startswith("/order/confirmation"):
        return "purchase", None
    if path.startswith("/checkout"):
        return "checkout", None
    if path in {"/about", "/contact", "/shipping", "/returns", "/privacy"}:
        return "other", None
    return "other", None


def _is_external_referrer(referrer: object) -> bool:
    if not isinstance(referrer, str) or not referrer.strip():
        return False
    parsed = urlparse(referrer.strip())
    host = (parsed.netloc or "").lower()
    if not host:
        return False
    return not host.endswith("shop.example.com")


def _fingerprint_user(row: pd.Series) -> str:
    raw = f"{row.get('ip_address', '')}|{row.get('user_agent', '')}".encode("utf-8")
    return "anon-" + hashlib.sha1(raw).hexdigest()[:12]


def sessionize_events(events: pd.DataFrame, timeout_minutes: int = SESSION_TIMEOUT_MINUTES) -> pd.DataFrame:
    """Assign session ids using a 30-minute inactivity window.

    A new session also starts when the visitor arrives from an external
    referrer, when the campaign changes, or immediately after a purchase.
    """
    if events.empty:
        return events.assign(session_id=pd.Series(dtype="string"))

    events = events.sort_values(["user_id", "timestamp", "event_id"], kind="mergesort").reset_index(drop=True)
    prev_user = events["user_id"].shift()
    prev_time = events["timestamp"].shift()
    prev_page = events["page_type"].shift()
    prev_campaign = events["campaign"].shift() if "campaign" in events else pd.Series(index=events.index, dtype=object)

    same_user = events["user_id"].eq(prev_user)
    gap = events["timestamp"] - prev_time
    new_session = ~same_user | gap.isna() | (gap > pd.Timedelta(minutes=timeout_minutes))
    new_session |= same_user & events["referrer"].map(_is_external_referrer)
    new_session |= same_user & prev_page.eq("purchase")
    if "campaign" in events:
        campaign_now = events["campaign"]
        campaign_changed = (
            same_user
            & campaign_now.notna()
            & prev_campaign.notna()
            & campaign_now.ne(prev_campaign)
        )
        new_session |= campaign_changed
    new_session.iloc[0] = True

    session_number = new_session.cumsum().astype(int)
    events["session_id"] = (
        events["user_id"].astype(str) + "-S" + session_number.astype(str).str.zfill(5)
    )
    return events


def clean_web_logs(
    logs: pd.DataFrame,
    timeout_minutes: int = SESSION_TIMEOUT_MINUTES,
    drop_bots: bool = True,
    drop_failed_requests: bool = True,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Clean raw logs and return ``(clean_events, report)``.

    Parameters
    ----------
    logs:
        Event-level log with at least ``timestamp``, ``cookie_id``, ``url``,
        ``user_agent`` and ``status_code``.
    timeout_minutes:
        Inactivity window used for sessionization.
    drop_bots, drop_failed_requests:
        Mostly useful for tests and sensitivity analysis; leave on in
        production.
    """
    report: dict[str, object] = {"input_events": int(len(logs))}
    if logs.empty:
        report["clean_events"] = 0
        return logs.copy(), report

    df = logs.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    report["invalid_timestamps"] = int(df["timestamp"].isna().sum())
    df = df.dropna(subset=["timestamp"])

    if "event_id" in df:
        before = len(df)
        df = df.drop_duplicates(subset=["event_id"])
        report["duplicate_events"] = int(before - len(df))
    else:
        report["duplicate_events"] = 0

    if "user_agent" not in df:
        df["user_agent"] = ""
    df["user_agent"] = df["user_agent"].fillna("").astype(str)
    report["missing_user_agent"] = int(df["user_agent"].str.strip().eq("").sum())

    if drop_bots:
        bot_mask = df["user_agent"].str.contains(BOT_PATTERN, regex=True, na=False)
        report["bot_events"] = int(bot_mask.sum())
        df = df.loc[~bot_mask]
    else:
        report["bot_events"] = 0

    if drop_failed_requests and "status_code" in df:
        status = pd.to_numeric(df["status_code"], errors="coerce")
        bad_mask = status.isna() | (status >= 400)
        report["failed_requests"] = int(bad_mask.sum())
        df = df.loc[~bad_mask]
    else:
        report["failed_requests"] = 0

    df["url"] = df["url"].map(normalize_url)
    static_mask = df["url"].str.contains(STATIC_PATTERN, regex=True, na=False)
    report["static_requests"] = int(static_mask.sum())
    df = df.loc[~static_mask].copy()

    if "cookie_id" not in df:
        df["cookie_id"] = np.nan
    missing_cookie = df["cookie_id"].isna() | df["cookie_id"].astype(str).str.strip().eq("")
    report["missing_cookie_events"] = int(missing_cookie.sum())
    if missing_cookie.any():
        df.loc[missing_cookie, "cookie_id"] = df.loc[missing_cookie].apply(_fingerprint_user, axis=1)
    df["cookie_id"] = df["cookie_id"].astype(str)

    if "referrer" not in df:
        df["referrer"] = ""
    df["referrer"] = df["referrer"].fillna("").astype(str)

    page_info = df["url"].map(classify_page)
    df["page_type"] = [p[0] for p in page_info]
    df["page_category"] = [p[1] for p in page_info]
    df["is_purchase"] = df["page_type"].eq("purchase")

    if "order_value" in df:
        df["order_value"] = pd.to_numeric(df["order_value"], errors="coerce")
    else:
        df["order_value"] = np.nan

    df["user_id"] = df["cookie_id"]
    df = sessionize_events(df, timeout_minutes=timeout_minutes)
    df = df.sort_values(["timestamp", "event_id"], kind="mergesort").reset_index(drop=True)

    # A session must contain at least one valid page view.
    session_sizes = df.groupby("session_id", observed=True).size()
    report["sessions_dropped_short"] = int((session_sizes < 1).sum())

    report.update(
        {
            "clean_events": int(len(df)),
            "dropped_events": int(len(logs) - len(df)),
            "n_sessions": int(df["session_id"].nunique()),
            "n_users": int(df["user_id"].nunique()),
            "n_purchases": int(df["is_purchase"].sum()),
            "median_pages_per_session": float(session_sizes.median()) if len(session_sizes) else 0.0,
        }
    )
    return df, report
