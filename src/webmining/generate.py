"""Synthetic web-server log generator.

Real web logs are rarely publishable, so this module simulates a mid-sized
e-commerce site with realistic traffic seasonality, customer loyalty and a
purchase funnel. The output is an *event-level* log (one row per page view)
without session ids, which lets the cleaning and sessionization stage do real
work instead of being a no-op.

The generator deliberately plants a few artefacts that a mining pipeline has
to deal with:

* bot traffic (detected from the user agent),
* failed requests (404/500),
* external referrers that start a new visit,
* customers with multiple visits over 180 days,
* cart abandonment and checkout abandonment,
* logged-in and new visitors.

The target label (``converted``) is *not* written to the raw log. It is
derived later from ``/checkout/success`` events, exactly as a real analytics
pipeline would do.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    BROWSER_WEIGHTS,
    BROWSERS,
    CAMPAIGNS,
    CATEGORIES,
    COUNTRY_WEIGHTS,
    COUNTRIES,
    DEVICE_WEIGHTS,
    DEVICES,
    SEED,
    SYNTHETIC_RAW_DIR,
    TRAFFIC_SOURCE_WEIGHTS,
    TRAFFIC_SOURCES,
)

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

PAGE_BYTES = {
    "home": (18_000, 55_000),
    "search": (25_000, 70_000),
    "category": (30_000, 95_000),
    "product": (45_000, 160_000),
    "wishlist": (20_000, 60_000),
    "content": (35_000, 120_000),
    "account": (15_000, 45_000),
    "support": (22_000, 60_000),
    "cart": (28_000, 80_000),
    "checkout": (32_000, 90_000),
    "purchase": (12_000, 28_000),
    "other": (10_000, 30_000),
}

SEARCH_TERMS = (
    "wireless headphones",
    "running shoes",
    "coffee machine",
    "office chair",
    "skincare set",
    "yoga mat",
    "smart watch",
    "winter jacket",
    "bluetooth speaker",
    "kitchen knife",
    "gaming mouse",
    "travel backpack",
)

BLOG_SLUGS = (
    "gift-guide-2026",
    "how-to-choose-headphones",
    "sustainable-materials",
    "home-office-setup",
    "winter-style-lookbook",
    "best-running-shoes",
)

# External referrers used for the first request of a visit.
REFERRERS = {
    "Organic Search": "https://www.google.com/search?q={q}",
    "Paid Search": "https://www.google.com/aclk?sa=l&q={q}",
    "Social": "https://www.instagram.com/p/{q}",
    "Email": "https://mail.google.com/mail/u/0/#inbox/{q}",
    "Referral": "https://www.digitalcommerce.example.org/reviews/{q}",
    "Display": "https://ads.example.net/click?id={q}",
    "Direct": "",
}

INTERNAL_REFERRER = "https://shop.example.com{path}"

# Transition weights for ordinary browsing. Purchase is never sampled here:
# buying is a separate outcome and successful paths are built explicitly.
BROWSE_TRANSITIONS: dict[str, list[tuple[str, float]]] = {
    "home": [
        ("search", 0.27),
        ("category", 0.35),
        ("product", 0.13),
        ("content", 0.10),
        ("account", 0.04),
        ("support", 0.04),
        ("wishlist", 0.02),
        ("cart", 0.05),
    ],
    "search": [
        ("product", 0.50),
        ("category", 0.24),
        ("search", 0.09),
        ("home", 0.06),
        ("content", 0.04),
        ("support", 0.04),
        ("cart", 0.03),
    ],
    "category": [
        ("product", 0.64),
        ("category", 0.09),
        ("search", 0.08),
        ("cart", 0.09),
        ("home", 0.05),
        ("wishlist", 0.03),
        ("support", 0.02),
    ],
    "product": [
        ("product", 0.29),
        ("cart", 0.27),
        ("category", 0.14),
        ("search", 0.08),
        ("wishlist", 0.08),
        ("home", 0.05),
        ("support", 0.05),
        ("checkout", 0.04),
    ],
    "wishlist": [
        ("product", 0.60),
        ("cart", 0.18),
        ("category", 0.10),
        ("home", 0.12),
    ],
    "content": [
        ("product", 0.38),
        ("category", 0.20),
        ("home", 0.20),
        ("search", 0.10),
        ("support", 0.12),
    ],
    "account": [
        ("home", 0.32),
        ("product", 0.29),
        ("category", 0.19),
        ("search", 0.20),
    ],
    "support": [
        ("home", 0.38),
        ("product", 0.30),
        ("category", 0.18),
        ("search", 0.14),
    ],
    "cart": [
        ("checkout", 0.54),
        ("product", 0.26),
        ("category", 0.10),
        ("home", 0.10),
    ],
    "checkout": [
        ("cart", 0.40),
        ("product", 0.30),
        ("home", 0.30),
    ],
    "other": [
        ("home", 0.45),
        ("product", 0.30),
        ("category", 0.15),
        ("search", 0.10),
    ],
}


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def _weighted_choice(rng: np.random.Generator, options: list[str], weights: dict[str, float]) -> str:
    probs = np.array([weights[o] for o in options], dtype=float)
    probs /= probs.sum()
    return str(rng.choice(np.asarray(options, dtype=object), p=probs))


def _ua_for(rng: np.random.Generator, device: str, browser: str) -> tuple[str, str]:
    """Return a plausible (os, user_agent) pair for a device/browser."""
    if device == "Mobile":
        os_name = _weighted_choice(rng, ["iOS", "Android"], {"iOS": 0.42, "Android": 0.58})
    elif device == "Tablet":
        os_name = _weighted_choice(rng, ["iPadOS", "Android"], {"iPadOS": 0.55, "Android": 0.45})
    else:
        os_name = _weighted_choice(
            rng, ["Windows", "macOS", "Linux"], {"Windows": 0.68, "macOS": 0.26, "Linux": 0.06}
        )

    if os_name in {"iOS", "iPadOS"}:
        version = f"{rng.integers(16, 19)}.{rng.integers(0, 7)}"
        ua = (
            f"Mozilla/5.0 (iPhone; CPU iPhone OS {version} like Mac OS X) "
            "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1"
        )
        return os_name, ua

    chrome_version = f"{rng.integers(118, 133)}.0.{rng.integers(0, 9)}.{rng.integers(0, 120)}"
    if os_name == "Android":
        ua = (
            "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 "
            f"(KHTML, like Gecko) Chrome/{chrome_version} Mobile Safari/537.36"
        )
    elif os_name == "Windows":
        ua = (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            f"(KHTML, like Gecko) Chrome/{chrome_version} Safari/537.36"
        )
    elif os_name == "macOS":
        ua = (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
            f"(KHTML, like Gecko) Chrome/{chrome_version} Safari/537.36"
        )
    else:
        ua = (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            f"(KHTML, like Gecko) Chrome/{chrome_version} Safari/537.36"
        )
    if browser == "Firefox":
        ua = ua.replace(f"Chrome/{chrome_version}", f"Firefox/{rng.integers(115, 135)}.0")
    elif browser == "Edge":
        ua = ua.replace("Safari/537.36", f"Edg/{rng.integers(118, 133)}.0.0.0")
    elif browser == "Samsung Internet":
        ua = ua.replace("Safari/537.36", f"SamsungBrowser/{rng.integers(19, 25)}.0")
    return os_name, ua


def _external_referrer(rng: np.random.Generator, source: str) -> str:
    template = REFERRERS[source]
    if not template:
        return ""
    return template.format(q=rng.integers(100_000, 9_999_999))


def _page_url(rng: np.random.Generator, page_type: str, category: str, product_id: int) -> str:
    if page_type == "home":
        return "/"
    if page_type == "search":
        term = str(rng.choice(SEARCH_TERMS)).replace(" ", "+")
        return f"/search?q={term}"
    if page_type == "category":
        suffix = "" if rng.random() < 0.75 else "?sort=popular"
        return f"/category/{category}{suffix}"
    if page_type == "product":
        suffix = "" if rng.random() < 0.7 else f"?ref={rng.choice(['home', 'search', 'email'])}"
        return f"/product/{category}/{product_id}{suffix}"
    if page_type == "wishlist":
        return "/wishlist"
    if page_type == "content":
        return f"/blog/{rng.choice(BLOG_SLUGS)}"
    if page_type == "account":
        return "/account" if rng.random() < 0.6 else "/account/orders"
    if page_type == "support":
        return "/support" if rng.random() < 0.7 else "/support/faq"
    if page_type == "cart":
        return "/cart"
    if page_type == "checkout":
        return "/checkout"
    if page_type == "purchase":
        return "/checkout/success"
    return "/about" if rng.random() < 0.5 else "/contact"


def _start_page(rng: np.random.Generator, source: str) -> str:
    if source in {"Paid Search", "Display"}:
        return str(rng.choice(["category", "product"], p=[0.55, 0.45]))
    if source == "Email":
        return str(rng.choice(["product", "category", "cart"], p=[0.6, 0.3, 0.1]))
    if source == "Referral":
        return str(rng.choice(["category", "product", "content"], p=[0.45, 0.35, 0.2]))
    if source == "Social":
        return str(rng.choice(["content", "product"], p=[0.62, 0.38]))
    if source == "Organic Search":
        return str(rng.choice(["home", "search", "category"], p=[0.42, 0.34, 0.24]))
    return "home"


def _next_browse_page(rng: np.random.Generator, current: str, high_intent: bool) -> str:
    transitions = BROWSE_TRANSITIONS.get(current, BROWSE_TRANSITIONS["home"])
    pages = [p for p, _ in transitions]
    weights = np.array([w for _, w in transitions], dtype=float)
    if high_intent:
        for idx, page in enumerate(pages):
            if page == "cart":
                weights[idx] *= 2.4
            elif page == "checkout":
                weights[idx] *= 3.2
            elif page == "product":
                weights[idx] *= 1.15
    weights /= weights.sum()
    return str(rng.choice(np.asarray(pages, dtype=object), p=weights))


def _next_discovery_page(rng: np.random.Generator, current: str) -> str:
    """Next page while still exploring: cart/checkout are reserved for later."""
    transitions = BROWSE_TRANSITIONS.get(current, BROWSE_TRANSITIONS["home"])
    pages = [p for p, _ in transitions if p not in {"cart", "checkout"}]
    weights = np.array(
        [w for p, w in transitions if p not in {"cart", "checkout"}], dtype=float
    )
    weights /= weights.sum()
    return str(rng.choice(np.asarray(pages, dtype=object), p=weights))


def _purchase_path(rng: np.random.Generator, start: str, depth: int) -> list[str]:
    """Build a path that always ends in a successful purchase."""
    core = [start]
    # Reserve the final cart -> checkout -> success tail.
    while len(core) < max(1, depth - 3):
        core.append(_next_discovery_page(rng, core[-1]))
    if "product" not in core:
        core.append("product")
    if rng.random() < 0.18:
        core.extend(["cart", "product"])
    # Trim from the middle, never the terminal purchase pages.
    room = 22 - 3
    if len(core) > room:
        core = core[:room]
    return core + ["cart", "checkout", "purchase"]


def _non_purchase_path(
    rng: np.random.Generator, start: str, depth: int, high_intent: bool
) -> list[str]:
    path = [start]
    while len(path) < depth:
        nxt = _next_browse_page(rng, path[-1], high_intent=high_intent)
        path.append(nxt)
        # Most checkout starts are abandoned instead of followed by a purchase.
        if nxt == "checkout" and rng.random() < 0.78:
            break
    return path[:26]


def _make_events_for_path(
    rng: np.random.Generator,
    path: list[str],
    start_time: pd.Timestamp,
    source: str,
    campaign: str,
    device: str,
    browser: str,
    os_name: str,
    country: str,
    user: str,
    ip: str,
    ua: str,
) -> tuple[list[dict[str, object]], bool, float]:
    """Convert a page-type path into raw log rows."""
    category = str(rng.choice(CATEGORIES))
    product_id = int(rng.integers(1000, 9999))
    events: list[dict[str, object]] = []
    purchased = path[-1] == "purchase"
    order_value = 0.0
    if purchased:
        order_value = float(np.clip(rng.lognormal(mean=4.15, sigma=0.55), 12.0, 950.0))
        order_value = round(order_value, 2)

    # A small share of requests fail. This should be removed during cleaning.
    fail_404 = rng.random(len(path)) < 0.012
    fail_500 = rng.random(len(path)) < 0.003

    ts = start_time
    previous_url = ""
    for idx, page in enumerate(path):
        if idx:
            gap = rng.exponential(42 if page != "purchase" else 30)
            if rng.random() < 0.06:
                gap += rng.uniform(90, 420)  # reading / comparison pause
            ts = ts + pd.Timedelta(seconds=float(np.clip(gap, 2, 1_200)))
        url = _page_url(rng, page, category, product_id)
        low, high = PAGE_BYTES.get(page, (10_000, 30_000))
        status = 200
        if fail_500[idx]:
            status = 500
        elif fail_404[idx] and page not in {"purchase", "checkout"}:
            status = 404
        events.append(
            {
                "timestamp": ts.floor("s"),
                "cookie_id": user,
                "ip_address": ip,
                "user_agent": ua,
                "method": "GET",
                "url": url,
                "referrer": _external_referrer(rng, source) if idx == 0 else (
                    INTERNAL_REFERRER.format(path=previous_url) if previous_url else ""
                ),
                "status_code": status,
                "bytes_sent": int(rng.integers(low, high)),
                "country": country,
                "device_type": device,
                "browser": browser,
                "os": os_name,
                "traffic_source": source,
                "campaign": campaign,
                "order_value": order_value if page == "purchase" else np.nan,
            }
        )
        previous_url = url
    return events, purchased, order_value if purchased else 0.0


@dataclass
class GenerationSummary:
    n_sessions: int
    n_events: int
    n_users: int
    n_bots: int
    conversion_rate: float
    revenue: float
    start_date: str
    end_date: str

    def as_dict(self) -> dict[str, object]:
        return {
            "n_sessions": self.n_sessions,
            "n_events": self.n_events,
            "n_users": self.n_users,
            "n_bots": self.n_bots,
            "conversion_rate": self.conversion_rate,
            "revenue": self.revenue,
            "start_date": self.start_date,
            "end_date": self.end_date,
        }


def _daily_weights(days: pd.DatetimeIndex) -> np.ndarray:
    """Traffic seasonality: weekly rhythm, gentle growth and holiday lift."""
    dow = days.dayofweek.to_numpy()
    weights = np.where(dow <= 3, 1.00, np.where(dow == 4, 1.06, np.where(dow == 5, 0.88, 0.94)))
    weights = weights * (1.0 + 0.0025 * np.arange(len(days)))
    holiday = ((days.month == 11) & (days.day >= 15)) | ((days.month == 12) & (days.day <= 18))
    weights = weights * np.where(holiday, 1.28, 1.0)
    # Smooth deterministic wobble so trends look organic.
    weights = weights * (1.0 + 0.07 * np.sin(np.arange(len(days)) / 9.0))
    return weights / weights.sum()


HOUR_WEIGHTS = np.array(
    [0.3, 0.22, 0.16, 0.12, 0.11, 0.15, 0.34, 0.62, 1.15, 1.75, 2.15, 2.30,
     2.15, 2.05, 2.10, 2.25, 2.35, 2.45, 2.60, 2.80, 2.55, 1.95, 1.25, 0.70],
    dtype=float,
)
HOUR_WEIGHTS = HOUR_WEIGHTS / HOUR_WEIGHTS.sum()

SOURCE_EFFECT = {
    "Organic Search": 0.16,
    "Direct": 0.02,
    "Paid Search": 0.0,
    "Social": -0.42,
    "Email": 0.58,
    "Referral": 0.10,
    "Display": -0.18,
}
DEVICE_EFFECT = {"Mobile": -0.26, "Desktop": 0.16, "Tablet": -0.04}


def generate_web_logs(
    n_sessions: int = 36_000,
    days: int = 180,
    end_date: date | str | None = None,
    seed: int = SEED,
    include_bots: bool = True,
    bot_rate: float = 0.02,
) -> tuple[pd.DataFrame, GenerationSummary]:
    """Generate event-level web logs.

    Parameters
    ----------
    n_sessions:
        Number of human sessions to create (bots are added on top).
    days:
        Length of the simulated period ending on ``end_date``.
    end_date:
        Last day of the simulation. Defaults to today.
    seed:
        Seed for reproducibility.
    include_bots:
        Inject crawler traffic so the cleaning stage has something to remove.
    bot_rate:
        Bot sessions as a fraction of human sessions.
    """
    if n_sessions < 100:
        raise ValueError("n_sessions must be at least 100")
    if days < 7:
        raise ValueError("days must be at least 7")

    rng = np.random.default_rng(seed)
    end = pd.Timestamp(end_date or date.today()).normalize()
    start = end - pd.Timedelta(days=days - 1)
    day_index = pd.date_range(start, end, freq="D")

    # ------------------------------------------------------------------
    # Customers and their latent propensity / loyalty
    # ------------------------------------------------------------------
    n_users = max(100, int(n_sessions / 1.61))
    sessions_per_user = np.clip(rng.geometric(p=0.62, size=n_users), 1, 25)
    total = int(sessions_per_user.sum())
    if total < n_sessions:
        extra = rng.integers(0, n_users, size=n_sessions - total)
        np.add.at(sessions_per_user, extra, 1)
    elif total > n_sessions:
        # Remove sessions from the most loyal customers first.
        remove = total - n_sessions
        order = np.argsort(-sessions_per_user)
        for idx in order:
            if remove <= 0:
                break
            take = min(remove, sessions_per_user[idx] - 1)
            sessions_per_user[idx] -= take
            remove -= take

    user_ids = np.array([f"u{i:06d}" for i in range(n_users)], dtype=object)
    user_sources = rng.choice(
        np.asarray(TRAFFIC_SOURCES, dtype=object),
        size=n_users,
        p=np.array([TRAFFIC_SOURCE_WEIGHTS[s] for s in TRAFFIC_SOURCES]),
    )
    user_devices = rng.choice(
        np.asarray(DEVICES, dtype=object),
        size=n_users,
        p=np.array([DEVICE_WEIGHTS[d] for d in DEVICES]),
    )
    user_countries = rng.choice(
        np.asarray(COUNTRIES, dtype=object),
        size=n_users,
        p=np.array([COUNTRY_WEIGHTS[c] for c in COUNTRIES]),
    )
    user_propensity = rng.normal(0.0, 0.72, size=n_users)
    user_ips = np.array(
        [f"10.{rng.integers(0, 255)}.{rng.integers(0, 255)}.{rng.integers(1, 254)}" for _ in range(n_users)],
        dtype=object,
    )

    # ------------------------------------------------------------------
    # Place sessions on the calendar, with daily and hourly seasonality
    # ------------------------------------------------------------------
    day_weights = _daily_weights(day_index)
    day_counts = rng.multinomial(n_sessions, day_weights)
    pool = np.repeat(user_ids, sessions_per_user)
    rng.shuffle(pool)

    records: list[dict[str, object]] = []
    cursor = 0
    for day, count in zip(day_index, day_counts, strict=True):
        count = int(count)
        if count == 0:
            continue
        chunk = pool[cursor : cursor + count]
        cursor += count
        hours = rng.choice(24, size=count, p=HOUR_WEIGHTS)
        minutes = rng.integers(0, 60, size=count)
        seconds = rng.integers(0, 60, size=count)
        for uid, hour, minute, second in zip(chunk, hours, minutes, seconds, strict=True):
            records.append(
                {
                    "user_id": str(uid),
                    "start_time": day + pd.Timedelta(hours=int(hour), minutes=int(minute), seconds=int(second)),
                }
            )

    # A multinomial can occasionally leave a few sessions unassigned because of
    # rounding in tiny categories; top up from the pool.
    while cursor < len(pool):
        uid = str(pool[cursor])
        day = day_index[rng.integers(0, len(day_index))]
        records.append(
            {
                "user_id": uid,
                "start_time": day
                + pd.Timedelta(
                    hours=int(rng.choice(24, p=HOUR_WEIGHTS)),
                    minutes=int(rng.integers(0, 60)),
                    seconds=int(rng.integers(0, 60)),
                ),
            }
        )
        cursor += 1

    sessions = pd.DataFrame(records).sort_values(["user_id", "start_time"]).reset_index(drop=True)
    sessions["session_ordinal"] = sessions.groupby("user_id", sort=False).cumcount()
    user_lookup = pd.DataFrame(
        {
            "user_id": user_ids,
            "source": user_sources,
            "device": user_devices,
            "country": user_countries,
            "propensity": user_propensity,
            "ip": user_ips,
        }
    )
    sessions = sessions.merge(user_lookup, on="user_id", how="left", validate="many_to_one")

    # ------------------------------------------------------------------
    # Generate one click path per session
    # ------------------------------------------------------------------
    all_events: list[list[dict[str, object]]] = []
    n_purchases = 0
    revenue = 0.0
    n_events = 0
    n_bots = int(round(n_sessions * bot_rate)) if include_bots else 0

    for row in sessions.itertuples(index=False):
        ordinal = int(row.session_ordinal)
        is_returning = ordinal > 0
        start_time = row.start_time

        source = str(row.source)
        if rng.random() < 0.16:
            source = _weighted_choice(rng, list(TRAFFIC_SOURCES), TRAFFIC_SOURCE_WEIGHTS)
        device = str(row.device)
        if rng.random() < 0.12:
            device = _weighted_choice(rng, list(DEVICES), DEVICE_WEIGHTS)
        country = str(row.country)
        if rng.random() < 0.05:
            country = _weighted_choice(rng, list(COUNTRIES), COUNTRY_WEIGHTS)
        browser = _weighted_choice(rng, list(BROWSERS), BROWSER_WEIGHTS)
        os_name, ua = _ua_for(rng, device, browser)

        campaign_options = CAMPAIGNS[source]
        campaign = (
            str(rng.choice(campaign_options))
            if campaign_options != ("none",) and rng.random() < 0.72
            else "none"
        )

        month = int(start_time.month)
        weekend = int(start_time.dayofweek >= 5)
        holiday = 1 if (month == 11 and start_time.day >= 15) or (month == 12 and start_time.day <= 18) else 0

        logit = (
            -3.60
            + 0.55 * is_returning
            + SOURCE_EFFECT[source]
            + DEVICE_EFFECT[device]
            + 0.20 * holiday
            + 0.07 * weekend
            + 0.24 * np.log1p(ordinal)
            + float(row.propensity)
            + rng.normal(0, 0.34)
        )
        p_purchase = float(np.clip(_sigmoid(logit), 0.004, 0.62))
        purchased = bool(rng.random() < p_purchase)
        # Engaged visitors browse more before they decide. This makes the
        # pre-cart behaviour genuinely predictive instead of relying on the
        # checkout pages themselves.
        engagement = max(0.0, float(row.propensity)) + 0.35 * is_returning

        if purchased:
            depth = int(np.clip(6 + rng.poisson(2.6 + 1.25 * engagement), 6, 24))
            path = _purchase_path(rng, _start_page(rng, source), depth)
            # A purchase path must end at the success page.
            if path[-1] != "purchase":
                path.append("purchase")
        else:
            p_bounce = float(
                np.clip(
                    0.42
                    - 0.10 * is_returning
                    - 0.06 * np.log1p(ordinal)
                    - 0.16 * float(row.propensity)
                    + (0.10 if source == "Social" else 0.0)
                    - (0.06 if source == "Email" else 0.0),
                    0.07,
                    0.68,
                )
            )
            if rng.random() < p_bounce:
                depth = 1
            else:
                high_intent = p_purchase > 0.09
                depth = int(
                    np.clip(
                        2
                        + rng.poisson(
                            2.8 + 1.15 * engagement + (1.0 if high_intent else 0.0)
                        ),
                        2,
                        20,
                    )
                )
            path = _non_purchase_path(rng, _start_page(rng, source), depth, p_purchase > 0.09)

        events, bought, order_value = _make_events_for_path(
            rng=rng,
            path=path,
            start_time=start_time,
            source=source,
            campaign=campaign,
            device=device,
            browser=browser,
            os_name=os_name,
            country=country,
            user=str(row.user_id),
            ip=str(row.ip),
            ua=ua,
        )
        all_events.append(events)
        n_events += len(events)
        if bought:
            n_purchases += 1
            revenue += order_value

    # ------------------------------------------------------------------
    # Bot traffic (removed later by the cleaning stage)
    # ------------------------------------------------------------------
    if n_bots:
        bot_agents = (
            "Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)",
            "Mozilla/5.0 (compatible; bingbot/2.0; +http://www.bing.com/bingbot.htm)",
            "python-requests/2.31.0",
            "Mozilla/5.0 (compatible; AhrefsBot/7.0; +http://ahrefs.com/robot/)",
        )
        for b in range(n_bots):
            day = day_index[rng.integers(0, len(day_index))]
            start_time = day + pd.Timedelta(
                hours=int(rng.integers(0, 24)),
                minutes=int(rng.integers(0, 60)),
                seconds=int(rng.integers(0, 60)),
            )
            depth = int(rng.integers(20, 90))
            path = [str(rng.choice(PAGE_TYPES_WITHOUT_PURCHASE)) for _ in range(depth)]
            events, _, _ = _make_events_for_path(
                rng=rng,
                path=path,
                start_time=start_time,
                source="Direct",
                campaign="none",
                device="Desktop",
                browser="Chrome",
                os_name="Linux",
                country="Other",
                user=f"bot-{b:05d}",
                ip=f"10.250.{b % 255}.{rng.integers(1, 254)}",
                ua=str(rng.choice(bot_agents)),
            )
            all_events.append(events)
            n_events += len(events)

    # ------------------------------------------------------------------
    # Flatten, sort and add log-file style identifiers
    # ------------------------------------------------------------------
    rows = [ev for session_events in all_events for ev in session_events]
    logs = pd.DataFrame(rows)
    logs["timestamp"] = pd.to_datetime(logs["timestamp"])
    logs = logs.sort_values(["timestamp", "cookie_id"], kind="mergesort").reset_index(drop=True)
    logs.insert(0, "event_id", [f"evt-{i:09d}" for i in range(len(logs))])
    logs["order_value"] = pd.to_numeric(logs["order_value"], errors="coerce")

    ordered_columns = [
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
    ]
    logs = logs[ordered_columns]

    summary = GenerationSummary(
        n_sessions=n_sessions + n_bots,
        n_events=len(logs),
        n_users=n_users,
        n_bots=n_bots,
        conversion_rate=float(n_purchases / max(n_sessions, 1)),
        revenue=float(revenue),
        start_date=start.strftime("%Y-%m-%d"),
        end_date=end.strftime("%Y-%m-%d"),
    )
    return logs, summary


# Bots should not touch the checkout; this also avoids accidental "sales".
PAGE_TYPES_WITHOUT_PURCHASE = (
    "home",
    "search",
    "category",
    "product",
    "wishlist",
    "content",
    "account",
    "support",
    "cart",
    "checkout",
    "other",
)


def generate_and_save(
    n_sessions: int = 36_000,
    days: int = 180,
    end_date: date | str | None = None,
    seed: int = SEED,
    output_dir: Path | None = None,
) -> tuple[Path, GenerationSummary]:
    """Generate logs and write ``web_logs.csv`` plus a summary JSON."""
    output_dir = output_dir or SYNTHETIC_RAW_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    logs, summary = generate_web_logs(
        n_sessions=n_sessions,
        days=days,
        end_date=end_date,
        seed=seed,
    )
    path = output_dir / "web_logs.csv"
    logs.to_csv(path, index=False)
    (output_dir / "generation_summary.json").write_text(
        json.dumps(summary.as_dict(), indent=2), encoding="utf-8"
    )
    return path, summary
